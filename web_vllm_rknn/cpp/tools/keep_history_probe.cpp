// keep_history 两轮模式板端探针（12-30 用户提议：描述轮+判定轮共享图像向量）。
// 背景：save_prompt_cache 多模态段是 1.3.1 静默 no-op（11-03 判废），但同进程
// RKLLMInferParam.keep_history 走会话 KV——demo REPL 多轮即此。若复用有效，
// 第二轮追问只付文本 prefill（实测文本 prefill 全程 ~0.3s）+ decode，免二次
// 视觉塔(1.9s)+图像 embedding prefill(~3s)。风险=板上每条生成伴随
// "KV cache reuse failed" W 线，若多模态历史 KV 实际被回退则收益归零。
//
// 板上用法（停服务跑，独占 NPU；模型 env 同 fusion_logit_probe）：
//   ./keep_history_probe <roi.jpg>
// 判读（脚本自动打结论）：
//   T2 << T3 且追问输出含 N:yes/no  → 两轮模式成立：判定轮按需追问、描述轮免规则污染
//   T2 ≈ T3                         → KV 复用被回退，省时无收益（质量收益仍在，另行权衡）
#include "frame.h"
#include "rknn_image_enc.h"
#include "rkllm.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const char * env_or(const char * key, const char * def) {
    const char * v = getenv(key);
    return (v && v[0]) ? v : def;
}

namespace {
struct Ctx { std::string text; };
int cb(RKLLMResult * r, void * ud, LLMCallState state) {
    auto * c = static_cast<Ctx *>(ud);
    if (state == RKLLM_RUN_NORMAL && r && r->text) c->text += r->text;
    return 0;
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "用法: %s <roi.jpg>   (模型路径走 VLM_MODEL_NAME/VLM_MMPROJ_PATH)\n", argv[0]);
        return 2;
    }
    // 描述轮 prompt：行人锚定、无规则（=生产 VLM_FUSION_DESC_PROMPT 默认句）
    std::string p1 = "先输出一句中文描述该行人的外观与动作。";
    // 判定轮追问 prompt：12-28 离线陈述句（与单次融合同措辞便于对照）
    std::string p2 =
        "然后另起一行，逐条判断以下规则是否在图中成立，按编号输出 数字:yes 或 数字:no，"
        "用空格分隔，不要其他文字。\n"
        "规则：1.此人背着背包 2.此人用手提着包 3.此人穿黑色上衣 4.此人穿蓝色上衣 "
        "5.此人是长头发的女性 6.此人戴眼镜 7.此人正在使用手机 8.此人手里拿着餐盘 "
        "9.此人戴帽子 10.此人穿裙子\n"
        "要求：每条独立判断，以图中事实为准，看不清或不确定就输出 no。";

    std::string vision_path = env_or("VLM_MODEL_NAME", "models/zkteco-person-describe-ft-vl-2b-rk3588.rknn");
    std::string llm_path = env_or("VLM_MMPROJ_PATH", "models/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm");

    std::ifstream f(argv[1], std::ios::binary);
    std::vector<uint8_t> jpg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    ImageRGB img;
    if (!f.good() || jpg.empty() || !decode_jpeg(jpg, img)) {
        fprintf(stderr, "读图/解码失败: %s\n", argv[1]);
        return 2;
    }

    int core_num = atoi(env_or("RKLLM_NPU_CORE_NUM", "3"));
    rknn_app_context_t vision{};
    if (init_imgenc(vision_path.c_str(), &vision, core_num) != 0) { fprintf(stderr, "imgenc init 失败\n"); return 1; }
    size_t n_image_tokens = (size_t)vision.model_image_token;
    int embed_len = (int)(n_image_tokens * (size_t)vision.io_num.n_output * (size_t)vision.model_embed_size);
    std::vector<float> embed((size_t)embed_len, 0.0f);
    ImageRGB resized = resize_bilinear(expand2square(img), vision.model_width, vision.model_height);

    double t_enc0 = now_ms();
    if (run_imgenc(&vision, resized.rgb.data(), embed.data()) != 0) { fprintf(stderr, "imgenc run 失败\n"); return 1; }
    printf("视觉塔编码(两轮共用，只付一次): %.0f ms\n", now_ms() - t_enc0);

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
    cbs.result_callback = cb;
    LLMHandle llm = nullptr;
    if (rkllm_init(&llm, &param, &cbs) != 0 || !llm) { fprintf(stderr, "rkllm_init 失败\n"); return 1; }

    auto mm_input = [&](const std::string & full) {
        static RKLLMInput in;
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
    auto sampling = [] {
        static RKLLMSamplingParam sp;
        sp = {};
        sp.top_k = 1; sp.temperature = 0.0f; sp.repeat_penalty = 1.2f;
        return sp;
    };

    double t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    std::string desc1, verdict2, verdict3, desc4;

    // ---- 两轮组：轮1 图像+描述 keep_history=1 → 轮2 纯文本追问 keep_history=1 ----
    {
        Ctx c; std::string full = "<image>" + p1;
        RKLLMInput in = mm_input(full);
        RKLLMSamplingParam sp = sampling();
        RKLLMInferParam ip = {};
        ip.mode = RKLLM_INFER_GENERATE; ip.keep_history = 1; ip.max_new_tokens = 120;
        ip.sampling_params = &sp;
        double a = now_ms();
        int ret = rkllm_run(llm, &in, &ip, &c);
        t1 = now_ms() - a; desc1 = c.text;
        printf("\n=== 轮1 描述(multimodal, keep_history=1) ret=%d  %.0f ms\n    %s\n", ret, t1, desc1.c_str());
    }
    {
        Ctx c;
        RKLLMInput in = {};
        in.input_type = RKLLM_INPUT_PROMPT;
        in.role = "user";
        in.prompt_input = p2.c_str();          // 不传图：图像应在轮1 KV 历史里
        RKLLMSamplingParam sp = sampling();
        RKLLMInferParam ip = {};
        ip.mode = RKLLM_INFER_GENERATE; ip.keep_history = 1; ip.max_new_tokens = 120;
        ip.sampling_params = &sp;
        double a = now_ms();
        int ret = rkllm_run(llm, &in, &ip, &c);
        t2 = now_ms() - a; verdict2 = c.text;
        printf("\n=== 轮2 纯文本追问(keep_history=1) ret=%d  %.0f ms\n    %s\n", ret, t2, verdict2.c_str());
    }

    // ---- 对照：keep_history=0 单轮直接判（丢弃历史，重新付图像 prefill）----
    {
        Ctx c; std::string full = "<image>" + p2;
        RKLLMInput in = mm_input(full);
        RKLLMSamplingParam sp = sampling();
        RKLLMInferParam ip = {};
        ip.mode = RKLLM_INFER_GENERATE; ip.keep_history = 0; ip.max_new_tokens = 120;
        ip.sampling_params = &sp;
        double a = now_ms();
        int ret = rkllm_run(llm, &in, &ip, &c);
        t3 = now_ms() - a; verdict3 = c.text;
        printf("\n=== 对照A 单轮图像+判定(keep_history=0) ret=%d  %.0f ms\n    %s\n", ret, t3, verdict3.c_str());
    }
    // ---- 对照：keep_history=0 单轮描述（轮1 时间基准 sanity，与单次融合同量级）----
    {
        Ctx c; std::string full = "<image>" + p1;
        RKLLMInput in = mm_input(full);
        RKLLMSamplingParam sp = sampling();
        RKLLMInferParam ip = {};
        ip.mode = RKLLM_INFER_GENERATE; ip.keep_history = 0; ip.max_new_tokens = 120;
        ip.sampling_params = &sp;
        double a = now_ms();
        int ret = rkllm_run(llm, &in, &ip, &c);
        t4 = now_ms() - a; desc4 = c.text;
        printf("\n=== 对照B 单轮图像+描述(keep_history=0) ret=%d  %.0f ms\n    %s\n", ret, t4, desc4.c_str());
    }

    bool has_verdict = verdict2.find("yes") != std::string::npos ||
                       verdict2.find("no") != std::string::npos;
    printf("\n================ 判读 ================\n");
    printf("轮2(追问 %.0f ms) vs 对照A(带图重判 %.0f ms)\n", t2, t3);
    if (t2 + 1500 < t3 && has_verdict)
        printf("→ KV 复用生效：两轮模式省 ~%.1fs/追问（且轮2输出含判定）\n", (t3 - t2) / 1000.0);
    else if (!has_verdict)
        printf("→ 轮2 输出无 yes/no：历史里图像可能丢失/答非所问，两轮模式不成立\n");
    else
        printf("→ 轮2 未显著快于带图重判：KV 复用疑似被回退（核对该轮日志 KV cache reuse failed）\n");
    printf("轮1 %.0f ms ≈ 对照B %.0f ms ?= 是则首轮无额外开销\n", t1, t4);

    rkllm_destroy(llm);
    release_imgenc(&vision);
    return 0;
}
