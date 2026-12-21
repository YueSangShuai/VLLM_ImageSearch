#!/usr/bin/env python3
"""决定性实验：板端 NPU 视觉 embedding 注入主机 bf16 LLM，判定截断（box→point）锅在谁。
流程（对每张截断图）：
  1) 主机 PIL fixed448 resize → NHWC uint8（推板端）
  2) 板端 board_vision_npu.py 出 4×[196,2048]（拉回 data/npu_emb/）
  3) 覆盖 get_image_features 返回（main+deepstack）→ bf16 greedy 解码
判定：截断复现 → 锅在视觉 embedding/喂入；不复现（出完整框）→ 锅在 rkllm 解码。
用法（Qwen env，须先跑 scripts/board_pull_npu_emb.sh 备好 data/npu_emb/<key>.npy）：
  python scripts/inject_npu_embed_bf16.py
"""
import glob, json, os, sys
import numpy as np
import torch
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

MODEL = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/models/WeVisOne-VL-2B-compat457"
IMGDIR = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/data/full_imgs"
EMBDIR = "/data/yuesang/LLM/FG-CLIP/wevisone_vl_rknn/data/npu_emb"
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
            main, ds = state["emb"]
            image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
                                       (image_grid_thw.prod(-1) // 4).tolist())
            deepstack = [d.to(pixel_values.dtype).cuda() for d in ds]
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
        ds = [arr[i].reshape(196, 2048) for i in range(1, 4)]
        state["emb"] = (torch.from_numpy(main), [torch.from_numpy(d) for d in ds])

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

    with open("/tmp/wevisone_ab/host_inject_npu.json", "w") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print("saved /tmp/wevisone_ab/host_inject_npu.json")

if __name__ == "__main__":
    main()
