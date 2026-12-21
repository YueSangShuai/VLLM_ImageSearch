#!/usr/bin/env python3
"""把 data/npu_emb/<key>.npy（4×[196,2048]，板端 NPU 出厂视觉塔实算）打包成
rkllm multimodal image_embed 的交错布局 raw float32 bin：out[i*4*2048 + j*2048 + d]
（与 rknn-llm image_enc.cc::run_imgenc 的 concat 写法逐元素一致）。
产物 data/probe_emb/<key>.f32，供板端 rkllm_logit_probe.py 直读。
用法：python3 scripts/make_probe_emb.py
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "data", "npu_emb")
DST = os.path.join(HERE, "data", "probe_emb")
os.makedirs(DST, exist_ok=True)

for fn in sorted(os.listdir(SRC)):
    if not fn.endswith(".npy"):
        continue
    key = fn[:-4]
    arr = np.load(os.path.join(SRC, fn), allow_pickle=True)
    assert len(arr) == 4, f"{key}: expect 4 outputs, got {len(arr)}"
    outs = [np.asarray(a, dtype=np.float32).reshape(196, 2048) for a in arr]
    interleaved = np.stack(outs, axis=1).reshape(-1)  # (196,4,2048) -> 196*4*2048
    assert interleaved.shape == (196 * 4 * 2048,)
    out = os.path.join(DST, f"{key}.f32")
    interleaved.tofile(out)
    print(f"{key}: {out} {interleaved.size*4} B")
print("done")
