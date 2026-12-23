#!/usr/bin/env python3
"""主机 bf16 原模直推：判定板端「整图框」退化来自哪里。
模式：
  native  —— Qwen 官方 smart_resize（min=4*28*28, max=1280*28*28，保长宽比、对齐 28 倍数）
  fixed448 —— 强制 resize 448x448（复刻板端视觉塔固定输入）
同 20 张 ROI 裁剪图、同 detection prompt，输出与板端 A/B 结果直接对照。
用法: python3 infer_host_bf16.py --mode native|fixed448 [--limit N]
"""
import argparse, glob, json, math, os, re, sys
import numpy as np
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

# ⚠️ transformers 4.57 直载原目录会栽 extra_special_tokens(list→dict) + rope_parameters 两坑，
#    必须用 make_compat_dir.sh 产出的 compat457（权重软链原目录，数值无损）。
MODEL = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/models/WeVisOne-VL-2B-compat457"
IMGDIR = "/tmp/wevisone_ab"
PROMPT = "Detect all persons in the image and output their boxes."
REP_PENALTY = 1.2  # 与板端一致（结构化输出下限）

# Qwen2/2.5/3-VL smart_resize 参数
FACTOR, MIN_TOKENS, MAX_TOKENS = 28, 4 * 28 * 28, 1280 * 28 * 28

def smart_resize(h, w, factor=FACTOR, min_pixels=MIN_TOKENS, max_pixels=MAX_TOKENS):
    if max(h, w) / min(h, w) > 200:
        raise ValueError("aspect ratio too large")
    hbar = max(factor, round(h / factor) * factor)
    wbar = max(factor, round(w / factor) * factor)
    if hbar * wbar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hbar = math.floor(h / beta / factor) * factor
        wbar = math.floor(w / beta / factor) * factor
    elif hbar * wbar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hbar = math.ceil(h * beta / factor) * factor
        wbar = math.ceil(w * beta / factor) * factor
    return hbar, wbar

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["native", "fixed448"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--imgdir", default=IMGDIR)
    ap.add_argument("--tag", default="", help="输出 json 后缀")
    ap.add_argument("--prompt", default=PROMPT, help="覆盖默认 detection prompt（referring 对照用）")
    args = ap.parse_args()

    proc = Qwen3VLProcessor.from_pretrained(MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    files = sorted(glob.glob(os.path.join(args.imgdir, "*.jpg")))
    if args.limit: files = files[:args.limit]
    out = {}
    for f in files:
        key = os.path.basename(f)[:8]
        img = Image.open(f).convert("RGB")
        w0, h0 = img.size
        if args.mode == "native":
            h1, w1 = smart_resize(h0, w0)
        else:
            w1, h1 = 448, 448
        img_r = img.resize((w1, h1), Image.BICUBIC)
        # 与板端一致的 message 结构：图 + 文本
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img_r},
            {"type": "text", "text": args.prompt}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inputs = proc(images=[img_r], text=[text], return_tensors="pt").to(model.device, torch.bfloat16)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                 repetition_penalty=REP_PENALTY)
        new = gen[0][inputs["input_ids"].shape[1]:]
        txt = proc.tokenizer.decode(new, skip_special_tokens=False)
        out[key] = {"input": [w1, h1], "out": txt}
        print(f"{key} [{w1}x{h1}] {txt[:120]}", flush=True)
        del inputs, gen
        torch.cuda.empty_cache()

    tag = args.tag or args.mode
    with open(f"/tmp/wevisone_ab/host_{tag}.json", "w") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("saved", f"/tmp/wevisone_ab/host_{tag}.json")

if __name__ == "__main__":
    main()
