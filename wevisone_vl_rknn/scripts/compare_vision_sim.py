"""视觉塔 ONNX vs RKNN(CPU 仿真) 对拍：同输入同 seed，报 max|Δ| / 相对误差 / 余弦。
注意：load_rknn 的产物不能跑仿真（需真机），仿真必须 load_onnx+build（不带 target），
      与 export_vision_rknn.py 的 config/load 参数保持一致；数值与板端 build 可能有细微差异，
      真机验收在阶段 2。
用法（conda rknn env）：python scripts/compare_vision_sim.py
"""
import os
import sys
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN

# 仓库根自定位 + 环境变量覆盖（#187）：默认与 export_vision.sh 同侧的 demo 目录，
# 换机器不再抛裸的 ONNX 加载错误。
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.environ.get("DEMO", os.path.join(
    os.path.dirname(_HERE), "web_vllm_rknn", "rknn-llm",
    "examples", "multimodal_model_demo"))
ONNX = f"{DEMO}/onnx/wevisone_vl_vision.onnx"
if not os.path.exists(ONNX):
    raise SystemExit(f"缺 ONNX: {ONNX}（先跑 export_vision.sh，或用环境变量 DEMO=<demo 目录> 覆盖）")
H = W = 448

rng = np.random.default_rng(0)
pixel = rng.standard_normal((1, 3, H, W), dtype=np.float32)
grid = np.array([[1, H // 16, W // 16]], dtype=np.int64)

s_out = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
o_ref = s_out.run(None, {"pixel": pixel, "grid_thw": grid})[0].astype(np.float32)

rk = RKNN(verbose=False)
# 对拍须恒等预处理（ONNX 直接吃归一化后的 float）；板端 .rknn 出厂用 mean/std=0.5*255 是给 uint8 原图用的，互不冲突
rk.config(target_platform="rk3588", mean_values=[[0, 0, 0]], std_values=[[1, 1, 1]])
assert rk.load_onnx(ONNX, inputs=["pixel", "grid_thw"],
                    input_size_list=[[1, 3, H, W], [1, 3]],
                    input_initial_val=[None, grid]) == 0
assert rk.build(do_quantization=False) == 0
o_npu = np.array(rk.inference(inputs=[pixel, grid])[0]).astype(np.float32)
rk.release_runtime()

assert o_ref.shape == o_npu.shape, (o_ref.shape, o_npu.shape)
d = np.abs(o_ref - o_npu)
rel = d.max() / (np.abs(o_ref).max() + 1e-9)
# #77：任一侧塌成全零时 cos 为 nan 却仍退出码 0，会被误读成「对拍通过」——显式 FAIL
nrm = np.linalg.norm(o_ref) * np.linalg.norm(o_npu)
if nrm < 1e-12:
    sys.exit(f"FAIL: 输出塌缩 ref‖·‖={np.linalg.norm(o_ref):.3g} npu‖·‖={np.linalg.norm(o_npu):.3g}，"
             f"cosine 无意义（dump 截断/量化塔退化？）")
cos = (o_ref.ravel() @ o_npu.ravel()) / nrm
print(f"shape        : {o_ref.shape}")
print(f"max|Δ|       : {d.max():.5f}")
print(f"max abs ref  : {np.abs(o_ref).max():.3f}   max abs npu: {np.abs(o_npu).max():.3f}")
print(f"rel max|Δ|   : {rel*100:.2f}%")
print(f"cosine       : {cos:.6f}")
print(f"mean|Δ|      : {d.mean():.6f}")
