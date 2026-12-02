#!/usr/bin/env python3
"""LFM2.5-VL 视觉塔定形导出：SigLIP2-NaFlex(512×512 单 tile) + projector → ONNX。

固定 32×32 patch 网格（ROI 实际走单 tile 路径，processor 对告警图只出一个 512 tile），
无 padding → 不需要 attention mask，位置插值退化为常量，整图可 trace。
输入  pixel_values (1,1024,768) fp32  = 1024 个 patch × (3×16×16)，processor 已 patchify
输出  image_embeddings (256,2048)      = downsample(2) 后直接可拼进 LFM2 LM
用法（llama env）：python export_vision_onnx.py
"""
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "/data/yuesang/LLM/FG-CLIP/structbert_npu/models/LFM2.5-VL-1.6B"
OUT = "/data/yuesang/LLM/FG-CLIP/structbert_npu/lfm/onnx/lfm25vl-1.6b_vision.onnx"
H = W = 32  # 512 / patch16


class Vis(nn.Module := torch.nn.Module):
    def __init__(self, full):
        super().__init__()
        self.vision = full.model.vision_tower
        self.proj = full.model.multi_modal_projector
        self.register_buffer("sp", torch.tensor([[H, W]], dtype=torch.int64))

    def forward(self, pixel_values):
        hs = self.vision(pixel_values=pixel_values, spatial_shapes=self.sp,
                         return_dict=True).last_hidden_state
        feat = hs.reshape(1, H, W, -1)
        emb = self.proj(feat)
        return emb.reshape(-1, emb.size(-1))


def main():
    import os
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    full = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    vis = Vis(full).float().eval()

    # 真实输入：取一张告警 ROI 的 processor 产物（若维度不符则随机同形输入）
    from PIL import Image
    proc = AutoProcessor.from_pretrained(MODEL)
    img = Image.open("/data/yuesang/LLM/FG-CLIP/web_vllm_rknn/scripts/eval/w8a8_ab/images/001_090662.jpg").convert("RGB")
    conv = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": "x"}]}]
    text = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
    enc = proc(images=[img], text=[text])
    px = enc["pixel_values"].float().cuda()
    print("processor pixel_values:", tuple(px.shape))
    assert tuple(px.shape) == (1, H * W, 768), "ROI 非单 tile，需按 (1,1024,768) 随机输入继续"

    with torch.no_grad():
        ref = vis(px)
    print("embed out:", tuple(ref.shape))  # 期望 (256, 2048)

    torch.onnx.export(
        vis, (px,), OUT,
        input_names=["pixel_values"], output_names=["image_embeddings"],
        opset_version=17, dynamo=False,
    )
    print("saved:", OUT, os.path.getsize(OUT), "bytes")

    # 自检：onnxruntime 对拍
    import onnxruntime as ort
    import numpy as np
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"pixel_values": px.cpu().numpy()})[0]
    d = np.abs(got - ref.float().cpu().numpy()).max()
    print(f"ort max|diff| = {d:.5f}")


main()
