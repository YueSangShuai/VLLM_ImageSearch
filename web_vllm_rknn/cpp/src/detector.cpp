#include "detector.h"
#include "frame.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
constexpr int kConfChannel = 64;  // [1,65,Ns]：ch0..63=DFL 距离，ch64=conf logit
constexpr int kDflBins = 16;

// DFL：16 bin logits 的 softmax 加权和（bin 序号即距离值），letterbox 像素距离
float dfl_dist(const float *buf, size_t N, size_t idx, int side) {
    const float *p = buf + (size_t)side * kDflBins * N + idx;
    float mx = p[0];
    for (int i = 1; i < kDflBins; i++) mx = std::max(mx, p[(size_t)i * N]);
    float v[kDflBins], sum = 0;
    for (int i = 0; i < kDflBins; i++) { v[i] = std::exp(p[(size_t)i * N] - mx); sum += v[i]; }
    float acc = 0;
    for (int i = 0; i < kDflBins; i++) acc += i * v[i];
    return acc / sum;
}

float iou(const float *a, const float *b) {
    float ix1 = std::max(a[0], b[0]), iy1 = std::max(a[1], b[1]);
    float ix2 = std::min(a[2], b[2]), iy2 = std::min(a[3], b[3]);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0;
}

int round_half_up(double v) { return (int)std::lround(v); }  // 近 round()
}  // namespace

Detector::Detector(const std::string &onnx_path, float conf_th, float iou_th,
                   float body_top_pad, float body_h_ratio, float body_w_ratio)
    : conf_th_(conf_th), iou_th_(iou_th),
      body_top_pad_(body_top_pad), body_h_ratio_(body_h_ratio), body_w_ratio_(body_w_ratio) {
    int ret = rknn_init(&rknn_ctx_, (void *)onnx_path.c_str(), 0, 0, NULL);
    if (ret < 0) throw std::runtime_error("rknn_init 头检模型失败 ret=" + std::to_string(ret));
    const char *cores = getenv("RKNN_YOLO_CORE_NUM");
    int core = (cores && atoi(cores) > 0) ? atoi(cores) : 1;  // 默认单核，给 LLM 留核
    ret = rknn_set_core_mask(rknn_ctx_, core == 3 ? RKNN_NPU_CORE_0_1_2
                             : core == 2 ? RKNN_NPU_CORE_0_1
                                         : RKNN_NPU_CORE_0);
    if (ret < 0) throw std::runtime_error("rknn_set_core_mask 头检模型失败");
    rknn_query(rknn_ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    in_attr_.index = 0;
    rknn_query(rknn_ctx_, RKNN_QUERY_INPUT_ATTR, &in_attr_, sizeof(in_attr_));
    fprintf(stderr, "头检 rknn in: dims=[%d,%d,%d,%d] type=%d size=%d n_out=%d\n",
            in_attr_.dims[0], in_attr_.dims[1], in_attr_.dims[2], in_attr_.dims[3],
            (int)in_attr_.type, in_attr_.size, (int)io_num_.n_output);
    // 按 n_elems==65*(640/stride)^2 把 stride 8/16/32 三路映射到输出下标
    // （toolkit 可能残留中间张量输出，不能按位置取 index）
    out_attrs_.resize(io_num_.n_output);
    for (uint32_t j = 0; j < io_num_.n_output; j++) {
        out_attrs_[j].index = j;
        rknn_query(rknn_ctx_, RKNN_QUERY_OUTPUT_ATTR, &out_attrs_[j], sizeof(rknn_tensor_attr));
        fprintf(stderr, "头检 rknn out[%d]: dims=[%d,%d,%d,%d] n_elems=%d\n", (int)j,
                out_attrs_[j].dims[0], out_attrs_[j].dims[1], out_attrs_[j].dims[2],
                out_attrs_[j].dims[3], (int)out_attrs_[j].n_elems);
        for (int s = 0; s < 3; s++) {
            int gw = max_side_ / (8 << s);
            if (out_attrs_[j].n_elems == (uint32_t)(kConfChannel + 1) * gw * gw) out_idx_[s] = (int)j;
        }
    }
    if (out_idx_[0] < 0 || out_idx_[1] < 0 || out_idx_[2] < 0)
        throw std::runtime_error("头检模型输出不匹配：需 3 路 [1,65,Ns]（用 tools/convert_head_rknn_opt.py 转换）");
}

Detector::~Detector() {
    if (rknn_ctx_) rknn_destroy(rknn_ctx_);
}

Detector::Letterboxed Detector::letterbox(const ImageRGB &frame) const {
    // 对齐 Python PersonDetector.detect 的预缩放 + ultralytics LetterBox(auto=True)
    // RKNN 后端：固定 640x640 方形（auto 语义等价于 padding 到正方形）
    Letterboxed out;
    int w = frame.w, h = frame.h;
    double scale1 = std::min((double)max_side_ / std::max(w, h), 1.0);
    ImageRGB f1 = frame;
    if (scale1 < 1.0) {
        f1 = resize_bilinear(frame, (int)(w * scale1), (int)(h * scale1));
    }

    int new_w = max_side_, new_h = max_side_;
    double r = std::min((double)max_side_ / f1.w, (double)max_side_ / f1.h);
    int new_w_un = (int)std::lround(f1.w * r);
    int new_h_un = (int)std::lround(f1.h * r);
    double dw = (new_w - new_w_un) / 2.0, db = (new_h - new_h_un) / 2.0;
    int left = round_half_up(dw), top = round_half_up(db);

    ImageRGB resized = resize_bilinear(f1, new_w_un, new_h_un);
    out.img.w = new_w; out.img.h = new_h;
    out.img.rgb.assign((size_t)new_w * new_h * 3, 114);
    for (int y = 0; y < new_h_un; y++) {
        memcpy(&out.img.rgb[((size_t)(y + top) * new_w + left) * 3],
               &resized.rgb[(size_t)y * new_w_un * 3], (size_t)new_w_un * 3);
    }
    out.ratio = (float)r;
    out.pad_l = left; out.pad_t = top;
    return out;
}

std::vector<Detection> Detector::detect(const ImageRGB &frame) {
    std::lock_guard<std::mutex> lk(mu_);
    auto lb = letterbox(frame);
    int H = lb.img.h, W = lb.img.w;

    // uint8 NHWC 原图直喂：/255 已折进模型归一化（convert_head_rknn_opt.py mean/std）
    // float NCHW 在 NHWC 模型上触发 "unsupported src layout for normalize"
    struct Cand { float box[4]; float conf; };
    std::vector<Cand> cands;
    {
        rknn_input in = {};
        in.index = 0;
        in.type = RKNN_TENSOR_UINT8;
        in.fmt = RKNN_TENSOR_NHWC;
        in.size = (uint32_t)lb.img.rgb.size();
        in.pass_through = 0;
        in.buf = lb.img.rgb.data();
        int ret = rknn_inputs_set(rknn_ctx_, 1, &in);
        if (ret < 0) throw std::runtime_error("头检 rknn_inputs_set 失败");
        ret = rknn_run(rknn_ctx_, nullptr);
        if (ret < 0) throw std::runtime_error("头检 rknn_run 失败");
        // 本库版本要求请求数 == n_output 且 want_float=1（raw 路径对含中间张量输出
        // 的模型报 "output index(127) out of range"）；随后按下标映射取三路
        std::vector<rknn_output> os(io_num_.n_output);
        for (uint32_t j = 0; j < io_num_.n_output; j++) {
            os[j] = rknn_output{};
            os[j].index = j;
            os[j].want_float = 1;
        }
        ret = rknn_outputs_get(rknn_ctx_, io_num_.n_output, os.data(), NULL);
        if (ret < 0) throw std::runtime_error("头检 rknn_outputs_get 失败 ret=" + std::to_string(ret));
        // 预缩放比例（PersonDetector 的第一次 resize）
        double scale1 = std::min((double)max_side_ / std::max(frame.w, frame.h), 1.0);
        // sigmoid 单调：logit > ln(t/(1-t)) 等价 conf > t，先比 logit 省得全图算 exp
        float logit_th = std::log(conf_th_ / (1.0f - conf_th_));
        // 三路 [1,65,Ns]（NCHW，行优先网格）：DFL 距离 → letterbox 像素框 → 原帧坐标
        for (int s_idx = 0; s_idx < 3; s_idx++) {
            int stride = 8 << s_idx;
            int gh = H / stride, gw = W / stride;
            size_t N = (size_t)gh * gw;
            const float *buf = (const float *)os[out_idx_[s_idx]].buf;  // want_float=1 → 恒为 float32
            for (int gy = 0; gy < gh; gy++)
                for (int gx = 0; gx < gw; gx++) {
                    size_t idx = (size_t)gx + gy * gw;
                    float logit = buf[(size_t)kConfChannel * N + idx];
                    if (logit < logit_th) continue;
                    float dl = dfl_dist(buf, N, idx, 0), dt = dfl_dist(buf, N, idx, 1);
                    float dr = dfl_dist(buf, N, idx, 2), db = dfl_dist(buf, N, idx, 3);
                    float ax = gx + 0.5f, ay = gy + 0.5f;
                    float x1 = ((ax - dl) * stride - lb.pad_l) / lb.ratio / (float)scale1;
                    float y1 = ((ay - dt) * stride - lb.pad_t) / lb.ratio / (float)scale1;
                    float x2 = ((ax + dr) * stride - lb.pad_l) / lb.ratio / (float)scale1;
                    float y2 = ((ay + db) * stride - lb.pad_t) / lb.ratio / (float)scale1;
                    cands.push_back({{x1, y1, x2, y2}, 1.0f / (1.0f + std::exp(-logit))});
                }
        }
        rknn_outputs_release(rknn_ctx_, io_num_.n_output, os.data());
    }

    // NMS（贪心，IoU > 阈值丢弃），对齐 ultralytics max_det=300
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        return a.conf > b.conf;
    });
    std::vector<int> keep;
    for (size_t i = 0; i < cands.size() && keep.size() < 300; i++) {
        bool ok = true;
        for (int j : keep) {
            if (iou(cands[i].box, cands[j].box) > iou_th_) { ok = false; break; }
        }
        if (ok) keep.push_back((int)i);
    }

    // 头框 → 人体框：以头顶为锚按身高比例外扩（默认标准站姿 ≈1:7），并夹取到帧内。
    // NMS 已在头框上完成；下游（裁剪/ROI 脚点/描述）拿到的 bbox 语义仍是人体框。
    std::vector<Detection> dets;
    for (int i : keep) {
        const float *hb = cands[i].box;
        float head_w = hb[2] - hb[0], head_h = hb[3] - hb[1];
        float top = hb[1] - body_top_pad_ * head_h;
        float bottom = top + body_h_ratio_ * head_h;
        float cx = (hb[0] + hb[2]) / 2.0f;
        float half_w = body_w_ratio_ * head_w / 2.0f;
        float bx1 = std::max(0.0f, std::min(cx - half_w, (float)frame.w));
        float bx2 = std::max(0.0f, std::min(cx + half_w, (float)frame.w));
        float by1 = std::max(0.0f, std::min(top, (float)frame.h));
        float by2 = std::max(0.0f, std::min(bottom, (float)frame.h));
        Detection d;
        d.bbox[0] = (int)bx1;
        d.bbox[1] = (int)by1;
        d.bbox[2] = (int)bx2;
        d.bbox[3] = (int)by2;
        // 头框原样保留（夹取到帧内），调试页红色画框用
        d.head_bbox[0] = (int)std::max(0.0f, std::min(hb[0], (float)frame.w));
        d.head_bbox[1] = (int)std::max(0.0f, std::min(hb[1], (float)frame.h));
        d.head_bbox[2] = (int)std::max(0.0f, std::min(hb[2], (float)frame.w));
        d.head_bbox[3] = (int)std::max(0.0f, std::min(hb[3], (float)frame.h));
        d.confidence = cands[i].conf;
        dets.push_back(d);
    }
    return dets;
}
