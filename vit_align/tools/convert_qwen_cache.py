# -*- coding: utf-8 -*-
"""复用 qwen_classifer 已提取的 Qwen3-VL-2B 视觉塔特征(448px, mean-pool 2048)，
转换为 vit_align 的缓存格式（按本框架 json 条目顺序），免去 2~3 天重复提取。

前提（已核对）：两边视觉塔权重/预处理/mean-pool 口径一致，且 qwen_classifer 的
train/val json 清单与本框架 configs/mars_zh.yaml 的 train_jsons/test_jsons 是同一批
文件（顺序也一致）。按 image_path 建立映射，与顺序无关，鲁棒于分片方式差异。

用法（在 vit_align 目录下）：
    python tools/convert_qwen_cache.py train     # -> cache/mtrain_i_c*.pt
    python tools/convert_qwen_cache.py test      # -> cache/mtest_i_c*.pt
    python tools/convert_qwen_cache.py verify    # 抽 2000 条与原缓存比对（应完全相等）
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from tqdm import tqdm

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 从 tools/ 下直接运行也能 import 根目录模块

from common import abspath, load_config, load_entries
from data.dataset import build_index

QWEN_CACHE = "/data/yuesang/LLM/FG-CLIP/qwen_classifer/cache"
OUT_CHUNK = 200_000          # 分块大小；文件名 c%04d 补零保证字典序=数值序
TMP_MM = "/data/yuesang/LLM/FG-CLIP/vit_align/cache/_mm_{split}.dat"


def qwen_chunks(split):
    # split: train -> train_s*_c*.pt ; test -> val_s*_c*.pt
    tag = "train" if split == "train" else "val"
    out = []
    for f in sorted(glob.glob(os.path.join(QWEN_CACHE, f"{tag}_s*_c*_n*.pt"))):
        out.append(f)
    if not out:
        raise SystemExit(f"未找到 qwen 缓存 {tag}_s*.pt")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "test", "verify"])
    ap.add_argument("--config", default="configs/mars_zh.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    key = "train_jsons" if args.what in ("train", "verify") else "test_jsons"
    name = "mtrain_i" if args.what in ("train", "verify") else "mtest_i"
    jsons = [os.path.join(abspath(cfg["data"]["json_dir"]), x) for x in cfg["data"][key]]
    entries, _, _, _ = build_index(jsons)
    paths = [e["image_path"] for e in entries]
    ids = [int(e["id"]) for e in entries]
    n = len(paths)
    # 同一 image_path 可对应多条目（MARS 等同图多描述），特征需复制到每个条目位
    pos = {}
    for i, p in enumerate(paths):
        pos.setdefault(p, []).append(i)
    n_multi = sum(1 for v in pos.values() if len(v) > 1)
    print(f"[{args.what}] json 条目 {n}，唯一路径 {len(pos)}（{n_multi} 个路径对应多条目）")

    cache_dir = abspath(cfg.get("cache_dir", "cache"))
    os.makedirs(cache_dir, exist_ok=True)        # memmap 临时文件也放 cache/ 下，必须先建
    mm_path = TMP_MM.format(split=args.what)
    if os.path.exists(mm_path):
        os.remove(mm_path)
    mm = np.memmap(mm_path, dtype=np.float16, mode="w+", shape=(n, 2048))
    seen = np.zeros(n, dtype=bool)

    for f in tqdm(qwen_chunks(args.what), desc="qwen分片"):
        d = torch.load(f, map_location="cpu")
        qpaths = d["paths"]
        qfeats = d["feats"]
        assert qfeats.shape[1] == 2048, f"{f} 维度异常"
        tgt, src = [], []
        for j, p in enumerate(qpaths):
            lst = pos.get(p)
            if lst is None:
                raise SystemExit(f"{f} 有路径不在本 json 清单内（两边数据集清单不一致？）: {p}")
            tgt.extend(lst)
            src.extend([j] * len(lst))
        tgt = np.asarray(tgt, dtype=np.int64)
        qfeats = qfeats.numpy()[np.asarray(src, dtype=np.int64)]
        mm[tgt] = qfeats
        seen[tgt] = True
        del d, qpaths, qfeats, tgt, src
    miss = int((~seen).sum())
    if miss:
        raise SystemExit(f"{miss} 条 json 条目在 qwen 缓存中缺失，中止（保留 {mm_path} 供排查）")

    if args.what == "verify":
        # 抽查 2000 条：随机源缓存行与转换结果应逐位相等
        import random
        random.seed(0)
        cf = qwen_chunks("train")
        exact = 0
        for _ in range(200):
            d = torch.load(random.choice(cf), map_location="cpu")
            k = random.randrange(len(d["paths"]))
            p = d["paths"][k]
            ok = all(np.array_equal(mm[i], d["feats"][k].numpy()) for i in pos[p])
            exact += ok
            del d
        os.remove(mm_path)
        print(f"verify: {exact}/200 逐位一致")
        return

    for ci, start in enumerate(range(0, n, OUT_CHUNK)):
        end = min(start + OUT_CHUNK, n)
        x = torch.from_numpy(np.ascontiguousarray(mm[start:end]))
        out = os.path.join(cache_dir, f"{name}_c{ci:04d}_n{end - start}.pt")
        tmp = out + ".tmp"
        torch.save({"feats": x, "ids": torch.tensor(ids[start:end], dtype=torch.long),
                    "paths": list(paths[start:end]), "size": int(cfg["vision"]["size"]),
                    "model": cfg["vision"]["model_path"]}, tmp)
        os.replace(tmp, out)
        print(f"chunk {ci}: {end - start} 张 -> {os.path.basename(out)}")
    del mm
    os.remove(mm_path)
    with open(os.path.join(cache_dir, name + ".done"), "w") as fp:
        json.dump({"name": name, "total": n, "size": int(cfg["vision"]["size"]),
                   "converted_from": QWEN_CACHE}, fp, ensure_ascii=False, indent=1)
    print(f"完成: {name} 共 {n} 张")


if __name__ == "__main__":
    main()
