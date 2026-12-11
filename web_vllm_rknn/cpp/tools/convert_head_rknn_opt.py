#!/usr/bin/env python3
# 头检 onnx → rk3588 rknn（替代 tools/convert_yolo_rknn.py 的行人默认口径）。
# 为什么单独一个脚本：完整图末端有 N=8400 的展平张量（>13bit 寄存器上限 0x1fff），
# build 报 REGTASK bit-width 溢出，CPU 仿真正常但 NPU 实算崩坏（空场景 454 假检）。
# 解决：在三个 stride 展平节点裁剪输出（6400/1600/400 各 <8191），
#       DFL softmax + conf sigmoid 移到 C++ detector 解码（detector.cpp）。
# 输出约定：3 个 [1,65,Ns]，ch0..63=4 边×16 bin 的 DFL 距离（side-major），
#           ch64=conf logit；顺序 stride 8/16/32。
# 用法（rknn env, PYTHONNOUSERSITE=1）：
#   python convert_head_rknn_opt.py head/head_detection_tiny_241217.onnx out.rknn
import sys

from rknn.api import RKNN

onnx, out = sys.argv[1], sys.argv[2]

rknn = RKNN(verbose=False)
# mean/std：板侧直喂 uint8 NHWC RGB，/255 折进模型归一化（同行人模型口径）
rknn.config(target_platform="rk3588", mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]], optimization_level=1)
# 输入静态 [1,3,640,640]，无需 inputs/input_size_list（避免 toolkit 的 crop 警告）
assert rknn.load_onnx(model=onnx, outputs=["onnx::Concat_385", "onnx::Concat_392",
                                           "onnx::Concat_399"]) == 0
assert rknn.build(do_quantization=False) == 0
assert rknn.export_rknn(out) == 0
print("OK ->", out)
