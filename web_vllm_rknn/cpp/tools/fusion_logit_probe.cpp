// 「GENERATE 模式下 RKLLM 回调是否带 logits」板端探针（Phase 2，见 PLAN 12-29 融合接线）。
// 背景：reranker.cpp 已证明 GET_LOGITS(max_new_tokens=0) 纯 prefill 可取 yes(9693)/no(2152)
// logit softmax；融合裁判需要的是「生成描述+判定行的同时」逐 token 拿到 logits，
// rkllm 1.3.1 在 GENERATE 模式下的行为无文档保证（BUILD_CHANGES 12-28 ④ 待实测项）。
// 复刻 vlm_describer.cpp 的调用面（MULTIMODAL 输入 / special token / imgenc 预处理），
// 仅换回调：逐次记录 logits 是否非空 + 在 yes/no 上的概率。
//
// 板上用法（停服务跑，独占 NPU）：
//   export VLM_MODEL_NAME=models/zkteco-person-describe-ft-vl-2b-rk3588.rknn
//   export VLM_MMPROJ_PATH=models/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm
//   ./fusion_logit_probe <roi.jpg> ["融合prompt"]      # prompt 缺省读 VLM_DESCRIPTION_PROMPT
// 判读：
//   GENERATE logits_cb>0  → 逐 token 连续分可行，matcher 的 p_f 换 logit
//   GENERATE logits_cb=0 且 GET_LOGITS 对照 ok → 回退「同图采样3次 yes 比例」/单规则追问
#include "frame.h"
#include "rknn_image_enc.h"
#include "rkllm.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>

static const char * env_or(const char * key, const char * def) {
    const char * v = getenv(key);
    return (v && v[0]) ? v : def;
}

// 与 reranker.cpp 同源：Qwen3 词表 yes/no token id（描述塔同词表，探针里顺手核验）
static const int YES_ID = 9693;
static const int NO_ID  = 2152;

namespace {

struct ProbeCtx {
    std::string text;
    int cb_total = 0;
    int logits_cb = 0;                    // 带 logits 的回调次数
    int vocab = 0, tok_rows_seen = 0;
    // 每条带 logits 的回调：当时的文本长度 + yes/no logit（行末行）
    std::vector<std::pair<size_t, double>> p_yes_track;  // {text_len, P(yes)}
    int argmax_hit_yes = 0, argmax_hit_no = 0;           // 逐行 argmax 恰为 yes/no 的次数（词表核验）
};

int probe_cb(RKLLMResult * r, void * ud, LLMCallState state) {
    auto * c = static_cast<ProbeCtx *>(ud);
    c->cb_total++;
    if (state != RKLLM_RUN_NORMAL || !r) return 0;
    if (r->text) c->text += r->text;
    if (r->logits.logits && r->logits.vocab_size > 0 && r->logits.num_tokens > 0) {
        c->logits_cb++;
        c->vocab = r->logits.vocab_size;
        c->tok_rows_seen += r->logits.num_tokens;
        // 末行 = 最新 token 的分布（reranker.cpp 同款取法）
        const float * row = r->logits.logits +
                            (size_t)(r->logits.num_tokens - 1) * r->logits.vocab_size;
        double p = 1.0 / (1.0 + std::exp(row[NO_ID] - row[YES_ID]));
        c->p_yes_track.emplace_back(c->text.size(), p);
        int am = (int)(std::max_element(row, row + r->logits.vocab_size) - row);
        if (am == YES_ID) c->argmax_hit_yes++;
        if (am == NO_ID) c->argmax_hit_no++;
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "用法: %s <roi.jpg> [prompt]   (模型路径走 VLM_MODEL_NAME/VLM_MMPROJ_PATH)\n",
                argv[0]);
        return 2;
    }
    std::string img_path = argv[1];
    std::string prompt = argc > 2 ? argv[2] : env_or("VLM_DESCRIPTION_PROMPT",
        "一句中文详细描述这张图像，不用解释。\n然后另起一行，逐条判断以下规则是否在图中成立，"
        "按编号输出 数字:yes 或 数字:no，用空格分隔，不要其他文字。\n"
        "规则：1.背包的人 2.玩手机的人\n要求：每条独立判断，以图中事实为准，看不清或不确定就输出 no。");
    std::string vision_path = env_or("VLM_MODEL_NAME", "models/zkteco-person-describe-ft-vl-2b-rk3588.rknn");
    std::string llm_path = env_or("VLM_MMPROJ_PATH", "models/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm");

    // ---- 图像：与生产 describe 同预处理（attr_pad 线上启用：expand2square→448）----
    std::ifstream f(img_path, std::ios::binary);
    std::vector<uint8_t> jpg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    ImageRGB img;
    if (!f.good() || jpg.empty() || !decode_jpeg(jpg, img)) {
        fprintf(stderr, "读图/解码失败: %s\n", img_path.c_str());
        return 2;
    }

    int core_num = atoi(env_or("RKLLM_NPU_CORE_NUM", "3"));
    rknn_app_context_t vision{};
    if (init_imgenc(vision_path.c_str(), &vision, core_num) != 0) { fprintf(stderr, "imgenc init 失败\n"); return 1; }
    size_t n_image_tokens = (size_t)vision.model_image_token;
    int embed_len = (int)(n_image_tokens * (size_t)vision.io_num.n_output * (size_t)vision.model_embed_size);
    std::vector<float> embed((size_t)embed_len, 0.0f);
    ImageRGB resized = resize_bilinear(expand2square(img), vision.model_width, vision.model_height);
    if (run_imgenc(&vision, resized.rgb.data(), embed.data()) != 0) { fprintf(stderr, "imgenc run 失败\n"); return 1; }

    // ---- RKLLM：init 参数逐一同 vlm_describer.cpp ----
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = llm_path.c_str();
    param.max_context_len = 4096;
    param.max_new_tokens = 512;
    param.top_k = 1;
    param.temperature = 0.0f;
    param.repeat_penalty = 1.2f;
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 1;
    RKLLMCallback cbs = {};
    cbs.result_callback = probe_cb;
    LLMHandle llm = nullptr;
    if (rkllm_init(&llm, &param, &cbs) != 0 || !llm) { fprintf(stderr, "rkllm_init 失败\n"); return 1; }

    auto make_input = [&](const std::string & full) {
        static RKLLMInput in;   // 生命期到下一次调用前
        in = {};
        in.input_type = RKLLM_INPUT_MULTIMODAL;
        in.role = "user";
        in.multimodal_input.prompt = (char *)full.c_str();
        in.multimodal_input.image.image_embed = embed.data();
        in.multimodal_input.image.n_image_tokens = n_image_tokens;
        in.multimodal_input.image.n_image = 1;
        in.multimodal_input.image.image_start = env_or("VLM_IMG_START", " vision_start");
        in.multimodal_input.image.image_end = env_or("VLM_IMG_END", " vision_end");
        in.multimodal_input.image.image_content = env_or("VLM_IMG_CONTENT", " vision");
        in.multimodal_input.image.image_height = (size_t)vision.model_height;
        in.multimodal_input.image.image_width = (size_t)vision.model_width;
        return in;
    };
    std::string full_prompt = "<image>" + prompt;

    // ---- A. GENERATE 模式（生产路径）：回调里有 logits 吗？ ----
    {
        ProbeCtx ctx;
        RKLLMInput in = make_input(full_prompt);
        RKLLMSamplingParam sp = {};
        sp.top_k = 1; sp.temperature = 0.0f; sp.repeat_penalty = 1.2f;
        RKLLMInferParam ip = {};
        ip.mode = RKLLM_INFER_GENERATE;
        ip.keep_history = 0;
        ip.max_new_tokens = 170;
        ip.sampling_params = &sp;
        int ret = rkllm_run(llm, &in, &ip, &ctx);
        printf("=== A. GENERATE: ret=%d 回调=%d 次，其中带logits=%d 次\n",
               ret, ctx.cb_total, ctx.logits_cb);
        printf("    生成文本(%zu 字): %s\n", ctx.text.size(), ctx.text.c_str());
        if (ctx.logits_cb > 0) {
            printf("    vocab=%d logit行数≈%d argmax==yes:%d argmax==no:%d\n",
                   ctx.vocab, ctx.tok_rows_seen, ctx.argmax_hit_yes, ctx.argmax_hit_no);
            size_t from = ctx.p_yes_track.size() > 24 ? ctx.p_yes_track.size() - 24 : 0;
            for (size_t i = from; i < ctx.p_yes_track.size(); i++)
                printf("      txtlen=%zu P(yes)=%.3f\n", ctx.p_yes_track[i].first, ctx.p_yes_track[i].second);
        }
    }

    // ---- B. GET_LOGITS 对照（reranker 同款）：证明 logits 通道本身可用 ----
    {
        ProbeCtx ctx;
        RKLLMInput in = make_input(full_prompt);
        RKLLMInferParam ip = {};
        ip.mode = RKLLM_INFER_GET_LOGITS;
        ip.keep_history = 0;
        ip.max_new_tokens = 0;
        int ret = rkllm_run(llm, &in, &ip, &ctx);
        printf("=== B. GET_LOGITS(prefill): ret=%d 回调=%d 带logits=%d vocab=%d 行=%d\n",
               ret, ctx.cb_total, ctx.logits_cb, ctx.vocab, ctx.tok_rows_seen);
        for (auto & t : ctx.p_yes_track)
            printf("      prefill末行 P(yes)=%.3f\n", t.second);
    }

    rkllm_destroy(llm);
    release_imgenc(&vision);
    return 0;
}
