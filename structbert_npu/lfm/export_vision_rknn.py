#!/usr/bin/env python
"""LFM2.5-VL 视觉塔 ONNX → RKNN (rk3588, 3核, fp16)。
输入 (1,1024,768) fp32 patch 序列（均值方差在 processor/CPU 侧做完，rknn 不再归一化）。
用法（rknn env，CWD 任意 ext4）：python export_vision_rknn.py
"""
import numpy as np
from rknn.api import RKNN

ONNX = "/data/yuesang/LLM/FG-CLIP/structbert_npu/lfm/onnx/lfm25vl-1.6b_vision.onnx"
OUT = "/data/yuesang/LLM/FG-CLIP/structbert_npu/lfm/onnx/lfm25vl-1.6b_vision_rk3588.rknn"

rknn = RKNN()
rknn.config(mean_values=[[0] * 768], std_values=[[1] * 768],
            target_platform="rk3588", optimizations=3)
assert rknn.load_onnx(model=ONNX) == 0, "load_onnx 失败"
assert rknn.build(do_quantization=False) == 0, "build 失败"  # fp16 先行，w8a8 视精度再谈
assert rknn.export_rknn(OUT) == 0
print("DONE:", OUT)
