#!/usr/bin/env python3
"""与板端 rkllm GET_LOGITS 探针同前缀的 bf16 logits 对照。
同 NPU embedding 注入 + chat 前缀后 teacher-force assistant 前缀（--prefix），
输出最后一步 next-token top-K，供与板端 steps.jsonl 的 top 直接对表。
用法（Qwen env）：
  /home/yuesang/miniconda3/envs/Qwen/bin/python -u scripts/bf16_logits_prefix.py \
      --key 04 --prefix "<point><608><293>"
"""
import argparse, os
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
ap.add_argument("--prefix", required=True)
ap.add_argument("--nods", action="store_true", help="deepstack 置零（模拟 rkllm 不融合）")
a = ap.parse_args()

proc = Qwen3VLProcessor.from_pretrained(MODEL)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda")
model.eval()

_emb = os.path.join(EMBDIR, f"{a.key}.npy")
arr = np.load(_emb, allow_pickle=True)
# board_vision_npu.py 只在拿到全部 4 段(main+3 deepstack)时才写 4 段；段数不足=板端 dump
# 未写全/视觉塔输出段数不符，直接 arr[1..3] 会 IndexError。先校验数量与每段尺寸。
if len(arr) < 4:
    raise SystemExit(f"{_emb} 段数={len(arr)} < 4(需 main+3 deepstack)——"
                     f"板端 board_vision_npu dump 未写全，请确认 --want_float/多输出落盘")
main = torch.from_numpy(np.asarray(arr[0], np.float32).reshape(196, 2048))
ds = [torch.from_numpy(np.asarray(arr[i], np.float32).reshape(196, 2048)) for i in range(1, 4)]

orig = model.model.get_image_features
def patched(pixel_values, image_grid_thw=None):
    image_embeds, deepstack = orig(pixel_values, image_grid_thw)
    image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
                               (image_grid_thw.prod(-1) // 4).tolist())
    if a.nods:
        deepstack = [torch.zeros_like(d) for d in deepstack]
    else:
        deepstack = [d.to(pixel_values.dtype).cuda() for d in ds]
    return image_embeds, deepstack
model.model.get_image_features = patched

if not os.path.isdir(IMGDIR):
    raise SystemExit(f"图像目录不存在: {IMGDIR}（先拉 full_imgs）")
_m = next((f for f in os.listdir(IMGDIR) if f.startswith(a.key)), None)
if _m is None:
    raise SystemExit(f"{IMGDIR} 下无 {a.key}_* 图（--key 与文件名前缀不符）")
img = Image.open(os.path.join(IMGDIR, _m)).convert("RGB").resize((448, 448))
msgs = [{"role": "user", "content": [
    {"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + a.prefix
inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
with torch.no_grad():
    logits = model(**inputs).logits[0, -1].float()
topv, topi = logits.topk(32)
out = {"key": a.key, "prefix": a.prefix,
       "top": [[int(i), float(v)] for i, v in zip(topi.tolist(), topv.tolist())]}
path = os.path.join(HERE, "data", f"bf16_logits_{a.key}{'_nods' if a.nods else ''}.json")
import json
json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
for i, v in out["top"][:10]:
    print(i, proc.tokenizer.convert_ids_to_tokens(i), f"{v:.3f}")
print("saved", path)
