# -*- coding: utf-8 -*-
"""评估：test 集 i2t / t2i 的 R@1/5/10 + mAP；有前缀版 query 缓存时另报上线口径。

例：
  python eval.py --ckpt runs/full/best.pt
  python eval.py --ckpt runs/full/best.pt --prefix-cache cache/test_t_q_*

口径：图像向量 = ProjMLP(视觉塔 mean-pool)，文本向量 = BGE CLS（冻结）。
中文查询上线时应加官方前缀（query 空间）检索图像——--prefix-cache 即该口径的预演。
"""
import argparse
import os

import torch

from common import abspath, expand_cache_paths, load_config, read_chunk, stack_cache
from core.metrics import recall_ap_from_emb
from core.model import load_model
from data.dataset import build_index


def eval_attr(model, img, img_ids, pattern, device="cuda"):
    """属性短 query 口径：query 检索整个 test gallery，按 id 判相关（真实检索语义）。
    缓存自带 ids，不依赖 test caption 行序；entry_pos 仅作溯源校验。"""
    feats, ids, pos = [], [], []
    for p in expand_cache_paths([pattern] if isinstance(pattern, str) else pattern):
        d = read_chunk(p)
        feats.append(d["feats"])
        ids.append(d["ids"])
        pos.append(d["entry_pos"].long())
    # 校验改用 raise SystemExit（与 train.py 缓存校验风格一致）：assert 在 `python -O`
    # 下被整体剥离，会拿错配缓存算出假指标。glob 零文件时 pos 为空 list、pos.max() 空张量
    # 时都会崩，须分别拦。指标本身 id-based（q_ids=e["id"] 判相关），行序无关，故 pos 仅溯源。
    if not pos:
        raise SystemExit(f"{pattern} 未匹配到任何缓存文件，无可评测 query")
    pos = torch.cat(pos)
    if pos.numel() == 0:
        raise SystemExit(f"{pattern} 缓存为空（可生成 query 的条目为 0），无可评测 query")
    if int(pos.max()) >= img.shape[0]:
        raise SystemExit(f"{pattern} entry_pos 越界，缓存与图像不匹配")
    q = model.encode_text(torch.cat(feats).to(device))
    return recall_ap_from_emb(q, img, torch.cat(ids).to(device), img_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default="runs/full/best.pt")
    ap.add_argument("--prefix-cache", default=None,
                    help="test caption 加前缀的文本缓存 glob（extract_text_feats.py --prefix 产物）")
    ap.add_argument("--attr-cache", default=None,
                    help="属性短 query 缓存 glob（extract_attr_query.py 产物，行序自描述）")
    ap.add_argument("--attr-prefix-cache", default=None,
                    help="属性短 query 加前缀版 glob（线上短查询口径）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(abspath(args.ckpt), cfg, device)
    if ck.get("i2t"):
        print(f"ckpt 记录: epoch {ck.get('epoch')} i2t R@1 {ck['i2t']['R@1']:.4f} "
              f"t2i R@1 {ck['t2i']['R@1']:.4f}")

    json_dir = abspath(cfg["data"]["json_dir"])
    tj = cfg["data"].get("test_jsons", "test.json")
    tj = tj if isinstance(tj, list) else [tj]
    entries, caps, cap_ids, _ = build_index([os.path.join(json_dir, x) for x in tj])
    img_x, img_ids = stack_cache(cfg["eval"]["img_cache"], cfg["vision"]["feat_dim"])
    live_txt = str(cfg["text"].get("live", False)).lower() == "true"
    if live_txt:
        from core.text import live_encode
        txt_x = live_encode(caps, cfg["text"], device=device)
    else:
        txt_x, _ = stack_cache(cfg["eval"]["txt_cache"], cfg["text"]["feat_dim"])
    assert img_x.shape[0] == len(entries) and txt_x.shape[0] == len(caps)

    img_ids, cap_ids = img_ids.to(device), cap_ids.to(device)
    with torch.no_grad():
        img = model.encode_image(img_x.to(device))
        txt = model.encode_text(txt_x.to(device))
        i2t = recall_ap_from_emb(img, txt, img_ids, cap_ids)
        t2i = recall_ap_from_emb(txt, img, cap_ids, img_ids)
    print(f"[无前缀] i2t: " + "  ".join(f"{k} {v:.4f}" for k, v in i2t.items()))
    print(f"[无前缀] t2i: " + "  ".join(f"{k} {v:.4f}" for k, v in t2i.items()))

    qx = None
    if args.prefix_cache:
        qx, _ = stack_cache(args.prefix_cache, cfg["text"]["feat_dim"])
        assert qx.shape[0] == len(caps), "前缀缓存与 test.json caption 数不一致"
    elif live_txt:                      # live 模式：前缀 query 也现场推理，免前缀缓存文件
        from core.text import live_encode
        qx = live_encode(caps, cfg["text"], prefix=True, device=device)
    if qx is not None:
        with torch.no_grad():
            q = model.encode_text(qx.to(device))
            t2i_p = recall_ap_from_emb(q, img, cap_ids.to(device), img_ids.to(device))
        print(f"[加前缀 query] t2i: " + "  ".join(f"{k} {v:.4f}" for k, v in t2i_p.items()))

    for label, pat in (("短query", args.attr_cache), ("短query+前缀", args.attr_prefix_cache)):
        if pat:
            with torch.no_grad():
                r = eval_attr(model, img, img_ids, pat, device)
            print(f"[{label}] t2i: " + "  ".join(f"{k} {v:.4f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
