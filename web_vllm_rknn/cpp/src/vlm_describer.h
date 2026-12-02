#pragma once
// RKLLM 后端封装（RK3588 NPU）：图像 + 提示词 -> 生成文本。
// 公共接口与 web_vllm_cpp 的 llama/mtmd 版 VlmDescriber 完全一致，
// matcher/monitor/server 等上游零改动。
// 构造参数：vision_path -> .rknn 视觉塔；llm_path -> .rkllm 语言塔；
// n_ctx -> RKLLM max_context_len。
// 行为对齐 rknn-llm v1.3.1 multimodal_model_demo：
//   视觉 448x448 固定分辨率（ROI 直接 bilinear resize），
//   embedding 以 RKLLM_INPUT_MULTIMODAL 喂入，Qwen3-VL special token 占位。
#include "frame.h"
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class VlmDescriber {
public:
    VlmDescriber(const std::string & vision_path, const std::string & llm_path,
                 int n_ctx, double temperature, double repetition_penalty);
    ~VlmDescriber();
    VlmDescriber(const VlmDescriber &) = delete;
    VlmDescriber & operator=(const VlmDescriber &) = delete;

    bool ok() const;

    // 单轮生成。prompt 须已剥掉 <image>；内部在文首拼 <image> 占位符。
    // 多线程共用同一实例，内部加锁串行生成。
    // attrs_out 非空且属性头已加载时，顺带输出本次图像的属性（锁内计算，出参归调用方）。
    std::string describe(const ImageRGB & img, const std::string & prompt,
                         int max_new_tokens, double temperature, double repetition_penalty,
                         std::vector<std::string> * attrs_out = nullptr);

    // 属性线性头（qwen_classifer 导出，可选件）。必须在构造后调用（需视觉 embed_size）。
    // path 为空或加载失败：attrs_out 恒为空，预处理保持旧行为（拉伸 resize）。
    void setAttrHead(const std::string & path);
    bool attrHeadReady() const;

    // 文搜图建库：图像 → 固定分辨率（expand2square+resize，训练口径）→ 视觉塔
    // → 段 0 mean-pool 出 embed_size 维特征（不做投影，ProjMLP 由调用方叠加）。
    // 与 describe() 共用 mu_：NPU 串行，只应被后台建库线程调用（查询路径不碰 NPU）。
    bool visionPool(const ImageRGB & img, std::vector<float> * pooled);

    // 视觉塔输出 embedding 维度（embed_size）；0 = 视觉塔未就绪
    int visionEmbedDim() const;

    // 全局 NPU 门：describe/visionPool 在 mu_ 内提交 rknn/rkllm 任务。
    // 其他任何直接提交 NPU 的调用（如 Reranker 的独立 rkllm 实例）必须持此锁提交——
    // rkllm 实例与 rknn 视觉 context 并发提交会触发 rknpu 驱动挂死
    // （线程 D 死在 rknpu_submit_ioctl、devfreq 钉 100%、无超时兜底、只能重启，2026-11-27 板上实锤）。
    std::mutex & npuGate() { return mu_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::mutex mu_;  // 对应 python VLMDescriber._lock
};
