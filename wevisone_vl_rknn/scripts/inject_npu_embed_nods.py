#!/usr/bin/env python3
"""消融实验：与 inject_npu_embed_bf16.py 同数据同解码（NPU embedding + bf16 greedy），
唯一变量 = deepstack 置零（模拟 rkllm 若只融合 main 路、忽略 deepstack 三路的喂入语义）。
判定：
  截断复现（box→point / 12 号拒识丢失）→ 元凶收窄为「deepstack 未被融合」，rkllm 解码本身无罪；
  截断不现（与 full-inject 一致出完整框）→ deepstack 非关键，元凶仍在 rkllm 解码内部逻辑。
用法（Qwen env，须已有 data/npu_emb/<key>.npy）：
  /home/yuesang/miniconda3/envs/Qwen/bin/python scripts/inject_npu_embed_nods.py
"""
import glob, json, os
import numpy as np
import torch
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

MODEL = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/models/WeVisOne-VL-2B-compat457"
IMGDIR = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/data/full_imgs"
EMBDIR = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/data/npu_emb"
OUT = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/data/host_inject_nods.json"
PROMPT = "Detect all persons in the image and output their boxes."

def main():
    proc = Qwen3VLProcessor.from_pretrained(MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    state = {"emb": None}

    orig = model.model.get_image_features
    def patched(pixel_values, image_grid_thw=None):
        image_embeds, deepstack = orig(pixel_values, image_grid_thw)
        if state["emb"] is not None:
            main = state["emb"]
            image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
                                       (image_grid_thw.prod(-1) // 4).tolist())
            # deepstack 置零 = 模拟不融合（add 0 等价于恒等）
            deepstack = [torch.zeros_like(d) for d in deepstack]
        return image_embeds, deepstack
    model.model.get_image_features = patched

    from PIL import Image
    out = {}
    for f in sorted(glob.glob(os.path.join(IMGDIR, "*.jpg"))):
        key = os.path.basename(f)[:2]
        ep = os.path.join(EMBDIR, f"{key}.npy")
        if not os.path.exists(ep):
            print(f"[{key}] 缺 embedding {ep}，跳过"); continue
        arr = np.load(ep, allow_pickle=True)
        main = arr[0].reshape(196, 2048)
        state["emb"] = torch.from_numpy(main)

        img = Image.open(f).convert("RGB").resize((448, 448))
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                 repetition_penalty=1.2)
        txt = proc.tokenizer.decode(gen[0][inputs.input_ids.shape[1]:],
                                    skip_special_tokens=False)
        out[key] = txt
        print(f"[{key}] {txt[:150]}", flush=True)

    with open(OUT, "w") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(f"saved {OUT}")

if __name__ == "__main__":
    main()
