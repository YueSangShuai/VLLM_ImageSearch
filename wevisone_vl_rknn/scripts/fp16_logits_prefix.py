#!/usr/bin/env python3
"""bf16_logits_prefix.py 的 fp16 权重版：审「权重 bf16→fp16 转换是否翻转协议决策」。
同 NPU embedding、同 chat 前缀、teacher-force，唯一变量 = 模型 dtype float16。
判定：fp16 的 step0 若跟板端一样翻向 <point> → 元凶=fp16 精度前向（权重转换或 fp16 激活）；
     若仍稳定 <ref> → 权重转换无罪，rkllm 栈内部嫌疑加重。
注意：host fp16 = 权重+激活全 fp16，比板端（fp16 权重+rkllm 自有激活布局）更强；
     故另出 --wonly 模式：权重 fp16 存、前向 bf16（近似「只换权重不换激活」，取 top1 一致性）。
用法（Qwen env）：
  /home/yuesang/miniconda3/envs/Qwen/bin/python -u scripts/fp16_logits_prefix.py \
      --key 04 --prefix "" --mode fp16
"""
import argparse, json, os
import numpy as np
import torch
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "models", "WeVisOne-VL-2B-compat457")
IMGDIR = os.path.join(HERE, "data", "full_imgs")
EMBDIR = os.path.join(HERE, "data", "npu_emb")
PROMPT = "Detect all persons in the image and output their boxes."

ap = argparse.ArgumentParser()
ap.add_argument("--key", default="04")
ap.add_argument("--prefix", default="")
ap.add_argument("--mode", choices=["fp16", "wonly"], default="fp16",
                help="fp16=权重+激活全fp16；wonly=权重fp16+前向bf16")
a = ap.parse_args()

proc = Qwen3VLProcessor.from_pretrained(MODEL)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL, dtype=torch.float16, device_map="cuda")
if a.mode == "wonly":
    # 权重保持 fp16，前向 cast 回 bf16：只审权重转换本身
    model = model.to(torch.bfloat16)  # 注意：这会把 fp16 权重就近舍入到 bf16
    # 更精确做法：逐模块保留 fp16 存储、算时按 bf16 输入——实现复杂且意义有限，
    # 这里退化为「fp16→bf16 二次量化」对照，作为下界参考。
model.eval()

arr = np.load(os.path.join(EMBDIR, f"{a.key}.npy"), allow_pickle=True)
main = torch.from_numpy(np.asarray(arr[0], np.float32).reshape(196, 2048))
ds = [torch.from_numpy(np.asarray(arr[i], np.float32).reshape(196, 2048)) for i in range(1, 4)]

orig = model.model.get_image_features
def patched(pixel_values, image_grid_thw=None):
    image_embeds, deepstack = orig(pixel_values, image_grid_thw)
    image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
                               (image_grid_thw.prod(-1) // 4).tolist())
    deepstack = [d.to(pixel_values.dtype).cuda() for d in ds]
    return image_embeds, deepstack
model.model.get_image_features = patched

img = Image.open(os.path.join(IMGDIR, next(
    f for f in os.listdir(IMGDIR) if f.startswith(a.key)))).convert("RGB").resize((448, 448))
msgs = [{"role": "user", "content": [
    {"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + a.prefix
inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
with torch.no_grad():
    logits = model(**inputs).logits[0, -1].float()
topv, topi = logits.topk(32)
out = {"key": a.key, "prefix": a.prefix, "mode": a.mode,
       "top": [[int(i), float(v)] for i, v in zip(topi.tolist(), topv.tolist())]}
path = os.path.join(HERE, "data", f"fp16_logits_{a.key}_{a.mode}.json")
json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
for i, v in out["top"][:10]:
    print(i, proc.tokenizer.convert_ids_to_tokens(i), f"{v:.3f}")
print("saved", path)
