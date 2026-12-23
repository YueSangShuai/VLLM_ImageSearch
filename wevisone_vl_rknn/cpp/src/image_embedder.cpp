// VPROJ1 加载 + ProjMLP/text_proj CPU 推理（ProjMLP ~3.2M MACs、text_proj 0.26M，A55 毫秒级）。
#include "image_embedder.h"
#include "frame.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace {
const char MAGIC[6] = {'V', 'P', 'R', 'O', 'J', '1'};
const uint32_t VERSION = 1;

bool read_u32(std::ifstream & f, uint32_t & v) {
    return !!f.read(reinterpret_cast<char *>(&v), 4);
}
bool read_f32(std::ifstream & f, float & v) {
    return !!f.read(reinterpret_cast<char *>(&v), 4);
}

void l2n(std::vector<float> & v) {
    double s = 0;
    for (float x : v) s += (double)x * x;
    s = std::sqrt(s);
    if (s < 1e-12) return;
    float inv = (float)(1.0 / s);
    for (auto & x : v) x *= inv;
}
}  // namespace

bool VprojHead::load(const std::string & path, int expect_in_dim) {
    ready_ = false;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        printf("[vproj_head] 未加载（文件不存在）: %s\n", path.c_str());
        return false;
    }
    char magic[6] = {};
    uint32_t version = 0, in_dim = 0, hidden = 0, out_dim = 0;
    if (!f.read(magic, 6) || memcmp(magic, MAGIC, 6) != 0 ||
        !read_u32(f, version) || version != VERSION ||
        !read_u32(f, in_dim) || !read_u32(f, hidden) || !read_u32(f, out_dim) ||
        !read_f32(f, eps_)) {
        fprintf(stderr, "[vproj_head] %s: magic/version/头部读取失败\n", path.c_str());
        return false;
    }
    if (in_dim == 0 || hidden == 0 || out_dim == 0 ||
        (expect_in_dim > 0 && (int)in_dim != expect_in_dim)) {
        fprintf(stderr, "[vproj_head] %s: in_dim=%u 与视觉 embed_size=%d 不匹配，禁用\n",
                path.c_str(), in_dim, expect_in_dim);
        return false;
    }
    auto rd = [&](std::vector<float> & v, size_t n) {
        v.resize(n);
        return !!f.read(reinterpret_cast<char *>(v.data()), 4 * (std::streamsize)n);
    };
    if (!rd(w1_, (size_t)hidden * in_dim) || !rd(b1_, hidden) ||
        !rd(gamma_, hidden) || !rd(beta_, hidden) ||
        !rd(w2_, (size_t)out_dim * hidden) || !rd(b2_, out_dim)) {
        fprintf(stderr, "[vproj_head] %s: 权重段截断\n", path.c_str());
        return false;
    }
    uint32_t has_tp = 0;
    if (!read_u32(f, has_tp)) {
        fprintf(stderr, "[vproj_head] %s: has_text_proj 段缺失\n", path.c_str());
        return false;
    }
    if (has_tp && (!rd(wt_, (size_t)out_dim * out_dim) || !rd(bt_, out_dim))) {
        fprintf(stderr, "[vproj_head] %s: text_proj 段截断\n", path.c_str());
        return false;
    }
    char extra = 0;
    if (f.read(&extra, 1)) {
        fprintf(stderr, "[vproj_head] %s: 尾部多余字节，格式版本不符，禁用\n", path.c_str());
        return false;
    }
    in_dim_ = (int)in_dim;
    hidden_ = (int)hidden;
    out_dim_ = (int)out_dim;
    has_tp_ = has_tp != 0;
    ready_ = true;
    printf("[vproj_head] 已加载 %s: %d->%d->%d text_proj=%s\n",
           path.c_str(), in_dim_, hidden_, out_dim_, has_tp_ ? "on" : "off");
    return true;
}

void VprojHead::forward(const float * pooled, float * out) const {
    // x@W1.T+b1 → LayerNorm(γ,β,eps) → GELU(erf 精确式) → h@W2.T+b2（对齐 export_head.py np_forward）
    std::vector<float> h((size_t)hidden_);
    for (int j = 0; j < hidden_; j++) {
        const float * w = w1_.data() + (size_t)j * in_dim_;
        double acc = b1_[j];
        for (int d = 0; d < in_dim_; d++) acc += (double)w[d] * pooled[d];
        h[j] = (float)acc;
    }
    double mean = 0;
    for (float v : h) mean += v;
    mean /= hidden_;
    double var = 0;
    for (float v : h) var += (v - mean) * (v - mean);
    var /= hidden_;
    const float rstd = (float)(1.0 / std::sqrt(var + eps_));
    for (int j = 0; j < hidden_; j++)
        h[j] = (h[j] - (float)mean) * rstd * gamma_[j] + beta_[j];
    for (int j = 0; j < hidden_; j++) {
        float x = h[j];
        h[j] = 0.5f * x * (1.0f + (float)std::erf((double)x * 0.70710678118654752440));
    }
    for (int j = 0; j < out_dim_; j++) {
        const float * w = w2_.data() + (size_t)j * hidden_;
        double acc = b2_[j];
        for (int d = 0; d < hidden_; d++) acc += (double)w[d] * h[d];
        out[j] = (float)acc;
    }
}

void VprojHead::textProj(const float * in, float * out) const {
    for (int j = 0; j < out_dim_; j++) {
        const float * w = wt_.data() + (size_t)j * out_dim_;
        double acc = bt_[j];
        for (int d = 0; d < out_dim_; d++) acc += (double)w[d] * in[d];
        out[j] = (float)acc;
    }
}

ImageEmbedder::ImageEmbedder(VlmDescriber * describer, const std::string & vproj_path)
    : vlm_(describer) {
    if (vlm_ && !vproj_path.empty())
        head_.load(vproj_path, vlm_->visionEmbedDim());
}

std::vector<float> ImageEmbedder::embedFile(const std::string & abs_path) {
    if (!ready()) throw std::runtime_error("vproj head 未加载");
    std::ifstream f(abs_path, std::ios::binary);
    if (!f) throw std::runtime_error("图片读取失败");
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                               std::istreambuf_iterator<char>());
    ImageRGB img;
    if (!decode_jpeg(bytes, img)) throw std::runtime_error("JPEG 解码失败");

    std::vector<float> pooled;
    if (!vlm_->visionPool(img, &pooled) || (int)pooled.size() != head_.inDim())
        throw std::runtime_error("visionPool 失败/维度不符");

    std::vector<float> emb((size_t)head_.outDim());
    head_.forward(pooled.data(), emb.data());
    l2n(emb);
    return emb;
}

void ImageEmbedder::applyTextProj(std::vector<float> & v) const {
    if (!ready() || !head_.hasTextProj() || (int)v.size() != head_.outDim()) return;
    std::vector<float> out(v.size());
    head_.textProj(v.data(), out.data());
    v.swap(out);
    l2n(v);
}
