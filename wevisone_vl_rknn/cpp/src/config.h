#pragma once
// 全局配置：环境变量解析，与 use_vllm_web.sh / processor.py 同名变量对齐。
#include <string>
#include <vector>

std::string getenv_str(const char *name, const std::string &fallback = "");
int64_t getenv_int(const char *name, int64_t fallback);
double getenv_double(const char *name, double fallback);
bool getenv_bool(const char *name, bool fallback);

// 去掉提示词里的 <image> 占位符；图片由 VlmDescriber 自行插入（对齐 processor.py strip_image_placeholder）
std::string strip_image_placeholder(const std::string &prompt);

struct Config {
    std::string exe_dir;              // 二进制所在目录，用于解析相对路径
    std::string data_dir;             // 共享 JSON 数据目录（同 Python 版 data/）
    std::string static_dir;           // 前端静态目录
    int port = 5003;
    std::string url_prefix;           // 反向代理前缀（如 /x-search）；空=根路径部署

    // VLM
    std::string vlm_model_path;       // RKNN 视觉塔
    std::string mmproj_path;          // RKLLM 语言塔
    int n_ctx = 4096;                 // -> RKLLM max_context_len
    std::string match_mode = "combined";  // description | combined
    std::string attr_head_path;             // 属性线性头 bin（qwen_classifer 导出），空=禁用

    std::string description_prompt;   // 已剥掉 <image>

    int vlm_max_new_tokens = 120;
    double vlm_temperature = 0.0;
    double vlm_repetition_penalty = 1.2;

    // 嵌入模型
    std::string bge_onnx_path;
    std::string bge_vocab_path;
    int bge_max_length = 512;
    // 非对称检索：规则文本=query（加前缀），图像描述=doc（不加）。BGE 官方用法。
    // 置空 = 对称编码（旧行为）。加前缀会整体抬升/移动分数，需重校 threshold。
    std::string embed_query_prefix;

    // 二次核验（Qwen3-Reranker-0.6B w8a8，RKLLM NPU 第二实例）：
    // BGE 初筛达标的语义规则，再用 P(描述符合规则) 与规则字段 rerank_threshold 比对。
    // RERANKER_MODEL_PATH 空=整个功能禁用（代码默认）；"off" 显式禁用；板端由 run 脚本指路径开启。
    std::string reranker_model_path;
    double reranker_default_threshold = 0.5;    // RERANKER_DEFAULT_THRESHOLD：展示/兜底值，生效以规则字段为准

    // 调试捕获：VLM_DEBUG_CAPTURE=1 时，所有检测到的行人（无论是否命中规则）
    // 都存图 + 描述进 data/debug_log.jsonl（追加写），web /debug 页查看。默认关闭。
    bool debug_capture = false;
    // 调试捕获日志条数上限；0=不限（默认）。>0 时回退头插截断策略，
    // 被逐出条目的图片一并删除（防板端磁盘堆积）。
    int debug_log_max = 0;

    // 检测（人头模型 head_detection_tiny；bbox 输出为人头框按比例外扩并夹取到帧内的人体框）
    std::string yolo_onnx_path;              // DETECTOR_ONNX_PATH（字段名沿用，向后兼容）
    float det_conf = 0.5f;                   // DET_CONF（头模型 conf 偏低，板端建议 0.35）
    float det_iou = 0.7f;                    // DET_IOU
    // 头框→人体框外扩比例：top=y1−pad·头高，bottom=top+h_ratio·头高，宽=w_ratio·头宽
    float det_body_top_pad = 0.3f;           // DET_BODY_TOP_PAD
    float det_body_h_ratio = 7.2f;           // DET_BODY_H_RATIO
    float det_body_w_ratio = 2.8f;           // DET_BODY_W_RATIO

    // 文搜图（vit_align 双塔：视觉塔复用 describer + VPROJ1 头；文本塔复用 BGE + text_proj）
    bool search_enabled = true;              // SEARCH_ENABLED；关=路由 503、建库线程不启
    std::string vproj_head_path;             // VPROJ_HEAD_PATH；"off"=禁用；加载失败仅降级
    std::string gallery_dirs;                // GALLERY_DIRS：逗号分隔，data_dir 下目录名（tag=目录名）
    std::string gallery_cache_dir;           // GALLERY_CACHE_DIR：manifest.json + vectors.bin
    int search_topk = 10;                    // SEARCH_TOPK：请求未带 topk 时的默认
    int search_scan_interval_sec = 120;      // 空闲时的增量扫描周期
    int search_build_batch = 32;             // 每轮最多编码张数（让出 NPU）
    int search_build_sleep_ms = 500;         // 每张之间的间隔
    // 查询前缀：必须为空（训练对齐 BGE doc 空间，加前缀 t2i R@1 腰斩）；
    // 仅作板端 A/B 逃生门，默认空串。
    std::string search_query_prefix;

    // 布控 referring（WeVisOne，见 refer_service.h）：文本→逐张核验→出框=命中
    std::string refer_prompt;                // VLM_REFER_PROMPT；%s 占位=布控文本
    int refer_max_new_tokens = 256;          // REFER_MAX_NEW_TOKENS（四坐标多框输出较长）
    int refer_scan_sleep_ms = 0;             // REFER_SCAN_SLEEP_MS：逐张间隔（多实例让 NPU 用）
    bool surveillance_enabled = false;       // SURVEILLANCE_ENABLED：fork 缺省关=不自动起告警链

    static Config load();
};
