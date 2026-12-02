#pragma once
// 文搜图图像侧（vit_align 双塔，见其 README）：
//   图 = VlmDescriber::visionPool（复用板上视觉塔, 段0 mean-pool 2048）
//        → VprojHead ProjMLP(Linear→LN→GELU→Linear) → L2 → 512
//   文 = 生产 TextEmbedder（CLS+L2 512）→ VprojHead::applyTextProj(Wt·x+bt 再 L2)
// 两侧同空间，点积即 cosine。VPROJ1 bin 由 vit_align/tools/export_head.py 导出
// （上线件 = runs/mars_zh300/best.pt；训练对齐 doc 空间，查询不加 BGE 前缀）。
#include "vlm_describer.h"

#include <string>
#include <vector>

// VPROJ1 权重头（加载惯例仿 AttrHead：magic/version + in_dim 双校验 + 尾检）
class VprojHead {
public:
    // expect_in_dim 传运行时视觉 embed_size；has_text_proj=0 也合法（早期无轻投影 run）
    bool load(const std::string & path, int expect_in_dim);
    bool ready() const { return ready_; }
    bool hasTextProj() const { return has_tp_; }
    int inDim() const { return in_dim_; }
    int outDim() const { return out_dim_; }

    // pooled[in_dim] → out[out_dim]（LayerNorm eps/GELU 精确 erf 式；不做 L2，调用方归一化）
    void forward(const float * pooled, float * out) const;
    // 文本轻投影：in[out_dim] → out[out_dim]（BGE CLS 向量专用，之后需 L2）
    void textProj(const float * in, float * out) const;

private:
    bool ready_ = false;
    bool has_tp_ = false;
    int in_dim_ = 0, hidden_ = 0, out_dim_ = 0;
    float eps_ = 1e-5f;
    std::vector<float> w1_, b1_, gamma_, beta_, w2_, b2_, wt_, bt_;
};

// 组合件：借用 Monitor 的 VlmDescriber 单例（不重复加载模型）+ VprojHead
class ImageEmbedder {
public:
    ImageEmbedder(VlmDescriber * describer, const std::string & vproj_path);
    bool ready() const { return head_.ready(); }
    int dim() const { return head_.outDim(); }

    // 文件路径 → 512 维归一化向量；失败抛 std::runtime_error（gallery 捕获计失败）
    std::vector<float> embedFile(const std::string & abs_path);

    // 文本侧：BGE CLS+L2 的 512 向量就地过 text_proj 并重新 L2（无 text_proj 时空操作）
    void applyTextProj(std::vector<float> & v) const;

private:
    VlmDescriber * vlm_;
    VprojHead head_;
};
