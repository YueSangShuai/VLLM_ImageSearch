#pragma once
// 人头检测（head_detection_tiny）：复刻 ultralytics 的 letterbox(auto) + 解码 + NMS，
// 再把头框按比例外扩成人体框并夹取到帧内（下游 bbox 语义仍是人体框）。
// 接口对齐 Python PersonDetector.detect：输入帧（RGB），输出原帧坐标 bbox + conf。
// 后端固定 RKNN C API（固定 640x640 方形 letterbox，后处理几何不变；
// ORT-CPU 后端见 web_vllm_cpp 仓库）。
#include "frame.h"
#include "rknn_api.h"
#include <string>
#include <vector>
#include <memory>
#include <mutex>

struct Detection {
    int bbox[4];       // 人体框：头框外扩+夹取后的结果（原帧坐标，int 截断）
    int head_bbox[4];  // 人头原始框（夹取到帧内，仅调试画框用）
    float confidence;
};

class Detector {
public:
    // rknn 后端时 onnx_path 传 .rknn 模型路径
    // 头框→人体框：top = y1 − body_top_pad·头高，bottom = top + body_h_ratio·头高，
    // 宽 = body_w_ratio·头宽（以头框中心为轴），最后夹取到帧内。默认≈标准站姿 1:7。
    Detector(const std::string &onnx_path, float conf_th = 0.5f, float iou_th = 0.7f,
             float body_top_pad = 0.3f, float body_h_ratio = 7.2f, float body_w_ratio = 2.8f);
    ~Detector();
    std::vector<Detection> detect(const ImageRGB &frame);

private:
    struct Letterboxed {
        ImageRGB img;
        float ratio;   // 原图/缩放后 的逆（=1/r）
        float pad_l, pad_t;
    };
    Letterboxed letterbox(const ImageRGB &frame) const;

    rknn_context rknn_ctx_ = 0;
    rknn_input_output_num io_num_{};
    rknn_tensor_attr in_attr_{};
    // 3 输出模型（tools/convert_head_rknn_opt.py）：每 stride 一路 [1,65,Ns]
    // （ch0..63=4 边×16 bin DFL 距离，ch64=conf logit）。out_idx_[s]=对应输出下标。
    std::vector<rknn_tensor_attr> out_attrs_;
    int out_idx_[3] = {-1, -1, -1};
    float conf_th_, iou_th_;
    float body_top_pad_, body_h_ratio_, body_w_ratio_;
    int max_side_ = 640, stride_ = 32;
    std::mutex mu_;
};
