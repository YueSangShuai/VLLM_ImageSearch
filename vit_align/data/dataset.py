# -*- coding: utf-8 -*-
"""json 条目 -> (图像, 描述) 样本对索引。

约定：图像缓存按 json 条目顺序对齐（extract_image_feats.py 保序写盘）；
文本缓存按 build_index 展开出的 caption 顺序对齐（extract_text_feats.py 用同一函数）。
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_entries  # noqa: E402


def entry_captions(e):
    """单条目 -> caption 列表（内联 captions / text，或从 text_path 文件读，规范形：
    逐行 strip + 行间空格 join）。build_index 与 make_attr_json 共用保证同口径。"""
    caps = e.get("captions") or ([e["text"]] if "text" in e else None)
    if caps is None:  # 未内联：从 text_path 文件读取（MARS 中文 json 格式），整文件为一条描述
        with open(e["text_path"], "r", encoding="utf-8") as f:
            cap = " ".join(ln.strip() for ln in f if ln.strip())
        if not cap:
            raise SystemExit(f"{e.get('image_path', e.get('id'))} 描述为空，无法构造 caption")
        caps = [cap]
    # [""] 会被调用方的 or 判真而保留，展开成 image↔空串 pair 静默污染训练
    if not [c for c in caps if str(c).strip()]:
        raise SystemExit(f"{e.get('image_path', e.get('id'))} captions 全为空白: {caps}")
    return caps


def build_index(json_paths):
    """-> images (json 条目列表，顺序即图像缓存顺序),
        captions (list[str]), cap_ids (tensor long),
        pairs: list[(img_pos, cap_pos, id)]
    """
    entries = load_entries(json_paths)
    captions, cap_ids, pairs = [], [], []
    for img_pos, e in enumerate(entries):
        for txt in entry_captions(e):
            pairs.append((img_pos, len(captions), int(e["id"])))
            captions.append(txt)
            cap_ids.append(int(e["id"]))
    return entries, captions, torch.tensor(cap_ids, dtype=torch.long), pairs


class PairDataset:
    """缓存矩阵 + pair 索引的轻量训练集（全部驻留内存，batch 时才上 GPU）。"""

    def __init__(self, img_matrix, txt_matrix, pairs):
        """img/txt_matrix 可为 fp16（省显存），batch() 取数后升 fp32。"""
        self.img = img_matrix          # [Ni, 2048] float16/32
        self.txt = txt_matrix          # [Nc, 512]  float16/32
        p = torch.from_numpy(_pairs_np(pairs)).to(self.img.device)   # 千万级 tuple 列表
        self.img_pos = p[:, 0]                                       # 走 numpy 中转，
        self.cap_pos = p[:, 1]                                       # torch.tensor(list) 太慢
        self.ids = p[:, 2]

    def __len__(self):
        return len(self.ids)

    def batch(self, idx):
        ip = self.img_pos[idx]
        cp = self.cap_pos[idx]
        return self.img[ip].float(), self.txt[cp].float(), self.ids[idx]


def _pairs_np(pairs):
    import numpy as np
    return np.asarray(pairs, dtype=np.int64)
