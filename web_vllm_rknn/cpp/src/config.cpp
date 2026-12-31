#include "config.h"

#include <cstdlib>
#include <climits>
#include <filesystem>
#include <regex>
#include <unistd.h>

std::string getenv_str(const char *name, const std::string &fallback) {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    return v;
}

int64_t getenv_int(const char *name, int64_t fallback) {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    try { return std::stoll(v); } catch (...) { return fallback; }
}

double getenv_double(const char *name, double fallback) {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    try { return std::stod(v); } catch (...) { return fallback; }
}

bool getenv_bool(const char *name, bool fallback) {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    std::string s(v);
    for (auto &c : s) c = (char)tolower(c);
    return !(s == "0" || s == "false" || s == "no");
}

std::string strip_image_placeholder(const std::string &prompt) {
    // 对齐 processor.py strip_image_placeholder：
    //   re.sub(r"[ \t]*<\s*image\s*>[ \t]*", "\n", prompt, IGNORECASE) 后 re.sub(r"[ \t]+", " ")
    static const std::regex img_re("[ \t]*<[ \t\r\n]*image[ \t\r\n]*>[ \t]*",
                                   std::regex::icase);
    std::string s = std::regex_replace(prompt, img_re, "\n");
    static const std::regex ws_re("[ \t]+");
    s = std::regex_replace(s, ws_re, " ");
    // strip()
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

static std::string detect_exe_dir() {  // 避免与成员 Config::exe_dir 同名冲突
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    buf[n] = '\0';
    return std::filesystem::path(buf).parent_path().string();
}

Config Config::load() {
    Config c;
    c.exe_dir = detect_exe_dir();

    namespace fs = std::filesystem;
    // 项目根目录：deploy/ 的上一级（web_vllm_cpp/），可用 WEB_VLLM_ROOT 覆盖
    std::string root = getenv_str("WEB_VLLM_ROOT",
        fs::path(c.exe_dir).parent_path().string());
    // 数据默认用本项目自带的 data/ 目录（不再依赖 Python 版 web_vllm/）
    c.data_dir = getenv_str("WEB_VLLM_DATA_DIR", root + "/data");
    c.static_dir = getenv_str("WEB_VLLM_STATIC_DIR", c.exe_dir + "/static");
    c.port = (int)getenv_int("WEB_VLLM_PORT", 5003);
    // URL_PREFIX：反向代理前缀（如 /x-search）。非空时后端接受带/不带前缀两种路径
    // （pre-routing 剥前缀），页面里的绝对 URL 统一重写为带前缀；off/空 = 关闭
    c.url_prefix = getenv_str("URL_PREFIX", "");
    if (c.url_prefix == "off") c.url_prefix.clear();
    while (!c.url_prefix.empty() && c.url_prefix.back() == '/') c.url_prefix.pop_back();
    if (!c.url_prefix.empty() && c.url_prefix.front() != '/') c.url_prefix = "/" + c.url_prefix;

    std::string models_dir = getenv_str("WEB_VLLM_MODELS_DIR", root + "/models");
    if (models_dir.empty()) models_dir = c.exe_dir + "/models";

    // VLM：同名环境变量复用，值换成 RKNN/RKLLM 产物（板上路径）
    // vlm_model_path -> 视觉塔 .rknn；mmproj_path -> 语言塔 .rkllm
    // 默认=未微调基座 Qwen3-VL-2B-Instruct（2026-10-29 起；实际运行以 run_web_rk.sh 导出为准）
    c.vlm_model_path = getenv_str("VLM_MODEL_NAME",
        "/home/pi/output_rk3588/models/zkteco-person-describe-ft-vl-2b-rk3588.rknn");
    c.mmproj_path = getenv_str("VLM_MMPROJ_PATH",
        "/home/pi/output_rk3588/models/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm");
    c.n_ctx = (int)getenv_int("VLM_GGUF_N_CTX", 4096);

    std::string mode = getenv_str("VLM_MATCH_MODE", "combined");
    for (auto &ch : mode) ch = (char)tolower(ch);
    if (mode != "description" && mode != "combined") {
        printf("未知的VLM_MATCH_MODE: %s，回退到 combined\n", mode.c_str());
        mode = "combined";
    }
    c.match_mode = mode;

    // 代码级默认与 processor.py DEFAULT_DESCRIPTION_PROMPT 一致（英文）；
    // 实际部署由 run_web_rk.sh 注入中文提示词
    std::string desc_prompt = getenv_str("VLM_DESCRIPTION_PROMPT",
        "Describe the pedestrian in the image in detail, including gender, age range, "
        "view direction, clothing, colors, carried objects, current actions/behavior "
        "(e.g. walking, standing, talking on the phone, carrying a bag), and other visible attributes.");
    c.description_prompt = strip_image_placeholder(desc_prompt);

    c.vlm_max_new_tokens = (int)getenv_int("VLM_MAX_NEW_TOKENS", 120);
    c.vlm_temperature = getenv_double("VLM_GENERATION_TEMPERATURE", 0.0);
    c.vlm_repetition_penalty = getenv_double("VLM_REPETITION_PENALTY", 1.2);

    // 看图裁判融合链路：VLM_FUSION_MODE=off|shadow|active（默认 off=零行为变化）
    std::string fm = getenv_str("VLM_FUSION_MODE", "off");
    for (auto & ch : fm) ch = (char)tolower(ch);
    if (fm != "shadow" && fm != "active") {
        if (fm != "off") printf("未知的VLM_FUSION_MODE: %s，回退 off\n", fm.c_str());
        fm = "off";
    }
    c.fusion_mode = fm;
    c.fusion_strong_thr = getenv_double("VLM_FUSION_STRONG_THR", 0.7);
    c.fusion_weak_thr = getenv_double("VLM_FUSION_WEAK_THR", 0.5);
    c.fusion_weak_bge_support = getenv_double("VLM_FUSION_WEAK_BGE_SUPPORT", 0.45);
    c.fusion_t2_rerank_thr = getenv_double("VLM_FUSION_T2_RERANK_THR", 0.85);
    c.fusion_max_new_tokens = (int)getenv_int("VLM_FUSION_MAX_TOKENS", 170);
    // 融合路径专用描述段：行人锚定+强时序（离线 129 张验证句式）。
    // 描述半段照常喂 BGE；换措辞对 BGE 分数分布的影响在 shadow 期对比观测。
    c.fusion_desc_prompt = strip_image_placeholder(getenv_str(
        "VLM_FUSION_DESC_PROMPT", "先输出一句中文描述该行人的外观与动作。"));

    // 属性线性头（qwen_classifer/export_head.py 导出）；VLM_ATTR_HEAD_PATH=off 显式禁用
    // （getenv_str 把空串当未设置，禁用哨兵值用 "off"）
    c.attr_head_path = getenv_str("VLM_ATTR_HEAD_PATH", models_dir + "/attr_head.bin");
    if (c.attr_head_path == "off") c.attr_head_path.clear();

    c.bge_onnx_path = getenv_str("EMBEDDING_ONNX_PATH", models_dir + "/onnx/bge-small-zh.onnx");
    c.bge_vocab_path = getenv_str("EMBEDDING_VOCAB_PATH",
        "/data/yuesang/LLM/FG-CLIP/models/bge-small-zh-v1.5/vocab.txt");
    // BGE 官方检索用法：query 侧加指令前缀，doc 侧不加（非对称）。置空回到对称。
    c.embed_query_prefix = getenv_str("BGE_QUERY_PREFIX", "为这个句子生成表示以用于检索相关文章：");

    // 二次核验（Qwen3-Reranker）：默认禁用（空路径），板端 run_web_rk.sh 指模型开启；
    // "off" 显式禁用（getenv_str 把空串当未设置，与 attr_head 同款哨兵惯例）
    c.reranker_model_path = getenv_str("RERANKER_MODEL_PATH", "");
    if (c.reranker_model_path == "off") c.reranker_model_path.clear();
    c.reranker_default_threshold = getenv_double("RERANKER_DEFAULT_THRESHOLD", 0.5);

    // 调试捕获开关（web /debug 页）；默认关闭。上限 VLM_DEBUG_LOG_MAX 默认 0=不限
    c.debug_capture = getenv_bool("VLM_DEBUG_CAPTURE", false);
    c.debug_log_max = (int)getenv_int("VLM_DEBUG_LOG_MAX", 0);
    // 人头检测（默认 rknn 版；bbox 输出=头框外扩后的人体框，见 detector.cpp）
    c.yolo_onnx_path = getenv_str("DETECTOR_ONNX_PATH", models_dir + "/head_detection_tiny_rk3588.rknn");
    c.det_conf = (float)getenv_double("DET_CONF", c.det_conf);
    c.det_iou = (float)getenv_double("DET_IOU", c.det_iou);
    c.det_body_top_pad = (float)getenv_double("DET_BODY_TOP_PAD", c.det_body_top_pad);
    c.det_body_h_ratio = (float)getenv_double("DET_BODY_H_RATIO", c.det_body_h_ratio);
    c.det_body_w_ratio = (float)getenv_double("DET_BODY_W_RATIO", c.det_body_w_ratio);

    // 文搜图（/search 页 + /api/search）：上线头来自 vit_align runs/mars_zh300，
    // VPROJ_HEAD_PATH=off 显式禁用（与 attr_head/reranker 同款哨兵惯例）
    c.search_enabled = getenv_bool("SEARCH_ENABLED", true);
    c.vproj_head_path = getenv_str("VPROJ_HEAD_PATH", models_dir + "/vproj_head.bin");
    if (c.vproj_head_path == "off") c.vproj_head_path.clear();
    c.gallery_dirs = getenv_str("GALLERY_DIRS", "debug_images");
    c.gallery_cache_dir = getenv_str("GALLERY_CACHE_DIR", c.data_dir + "/gallery_search");
    c.search_topk = (int)getenv_int("SEARCH_TOPK", 10);
    c.search_scan_interval_sec = (int)getenv_int("SEARCH_SCAN_INTERVAL_SEC", 120);
    c.search_build_batch = (int)getenv_int("SEARCH_BUILD_BATCH", 32);
    c.search_build_sleep_ms = (int)getenv_int("SEARCH_BUILD_SLEEP_MS", 500);
    // 注意：默认必须为空（doc 空间对齐）。setenv 官方前缀会让中文 t2i R@1 从 0.38 掉到 0.22。
    c.search_query_prefix = getenv_str("SEARCH_QUERY_PREFIX", "");

    return c;
}
