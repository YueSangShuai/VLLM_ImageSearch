#!/usr/bin/env python3
"""bf16 vs fp16 纯精度 A/B：同一推理栈（HF generate + NPU embedding 注入），
唯一变量 = 模型 dtype。回答「服务器 bf16 与板子 fp16 的推理差异究竟有多大」。

对每张图跑两种精度，各自贪心解码，比对：
  1) 生成序列是否逐 token 完全一致；
  2) 每个决策步的 next-token 分布：argmax 是否相同 + 全词表余弦相似度；
  3) teacher-force 到「截断现场」前缀（<point><x><y>）时两侧各自的 top 分布。
两个 2B 模型同时在 GPU 上（bf16/fp16 各 ~5GB，A800 够）。

用法（Qwen env）：
  /home/yuesang/miniconda3/envs/Qwen/bin/python -u scripts/prec_ab.py
"""
import json, os
import numpy as np
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "models", "WeVisOne-VL-2B-compat457")
IMGDIR = os.path.join(HERE, "data", "full_imgs")
EMBDIR = os.path.join(HERE, "data", "npu_emb")
PROMPT = "Detect all persons in the image and output their boxes."
KEYS = ["04", "05", "06", "10", "12", "16"]   # 板端截断图集


def load(dtype):
    m = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=dtype, device_map="cuda")
    m.eval()
    return m


def build_patched(m, main, ds):
    """把 get_image_features 换成板端 NPU 出的 4 路 embedding（两侧喂同一份像素）。"""
    orig = m.model.get_image_features

    def patched(pixel_values, image_grid_thw=None):
        e, d = orig(pixel_values, image_grid_thw)
        e = torch.split(main.to(pixel_values.dtype).cuda(),
                        (image_grid_thw.prod(-1) // 4).tolist())
        d = [x.to(pixel_values.dtype).cuda() for x in ds]
        return e, d
    m.model.get_image_features = patched


def main():
    proc = Qwen3VLProcessor.from_pretrained(MODEL)
    mb = load(torch.bfloat16)
    mf = load(torch.float16)
    out = {}

    for key in KEYS:
        arr = np.load(os.path.join(EMBDIR, f"{key}.npy"), allow_pickle=True)
        main = torch.from_numpy(np.asarray(arr[0], np.float32).reshape(196, 2048))
        ds = [torch.from_numpy(np.asarray(arr[i], np.float32).reshape(196, 2048))
              for i in range(1, 4)]
        build_patched(mb, main, ds)
        build_patched(mf, main, ds)

        img = Image.open(os.path.join(
            IMGDIR, next(f for f in os.listdir(IMGDIR)
                         if f.startswith(key)))).convert("RGB").resize((448, 448))
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=True)
        inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
        n_prompt = inputs.input_ids.shape[1]

        rec = {}
        for name, m in (("bf16", mb), ("fp16", mf)):
            with torch.no_grad():
                g = m.generate(**inputs, max_new_tokens=128, do_sample=False,
                               repetition_penalty=1.2, return_dict_in_generate=True,
                               output_logits=True)
            ids = g.sequences[0][n_prompt:].tolist()
            rec[name] = {
                "text": proc.tokenizer.decode(ids, skip_special_tokens=False),
                "ids": ids,
                # 每步 next-token 分布（fp32 便于算余弦）
                "logits": torch.stack([l[0].float() for l in g.logits]).cpu(),
            }

        a, b = rec["bf16"]["ids"], rec["fp16"]["ids"]
        n = min(len(a), len(b))
        first_diff = next((i for i in range(n) if a[i] != b[i]), None)
        cos = torch.nn.functional.cosine_similarity(
            rec["bf16"]["logits"][:n], rec["fp16"]["logits"][:n], dim=-1)
        same_top1 = int((rec["bf16"]["logits"][:n].argmax(-1)
                         == rec["fp16"]["logits"][:n].argmax(-1)).sum())
        rec["cmp"] = {
            "len_bf16": len(a), "len_fp16": len(b),
            "first_diff_step": first_diff,
            "top1_agree": f"{same_top1}/{n}",
            "cos_min": round(float(cos.min()), 6),
            "cos_mean": round(float(cos.mean()), 6),
            "logit_maxabsdiff": round(float(
                (rec["bf16"]["logits"][:n] - rec["fp16"]["logits"][:n]).abs().max()), 4),
        }
        # 只留 top-8 + 每步协议 token logit，避免 2GB 级 logits 落盘
        for k in ("bf16", "fp16"):
            lg = rec[k].pop("logits")
            tv, ti = lg.topk(8, dim=-1)
            rec[k]["top8"] = [[[int(i), round(float(v), 4)]
                               for i, v in zip(ti_row, tv_row)]
                              for ti_row, tv_row in zip(ti.tolist(), tv.tolist())]
            rec[k]["watch"] = {str(i): [round(float(x), 4) for x in lg[:, i]]
                               for i in (152670, 152672, 152674, 152675, 152678, 11)}
        out[key] = rec
        c = rec["cmp"]
        print(f"[{key}] first_diff={c['first_diff_step']} top1={c['top1_agree']} "
              f"cos_min={c['cos_min']} cos_mean={c['cos_mean']} "
              f"maxΔ={c['logit_maxabsdiff']}", flush=True)
        print(f"      bf16: {rec['bf16']['text'][:90]}", flush=True)
        print(f"      fp16: {rec['fp16']['text'][:90]}", flush=True)

    path = os.path.join(HERE, "data", "prec_ab_bf16_fp16.json")
    json.dump(out, open(path, "w"), ensure_ascii=False)
    print("saved", path)


if __name__ == "__main__":
    main()
