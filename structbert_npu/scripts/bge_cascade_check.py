#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BGE 初筛 + reranker 复筛级联端到端漏检率（同 rr_ab 1202 对）。
口径 = 线上 web_vllm_rknn/cpp：bge-small-zh-v1.5 CLS pooling + L2、
query(规则) 侧加官方前缀、doc(描述) 侧不加（text_embedder.h/.cpp）。
正例 = bf16 reranker P>=0.5（与四档表同口径）。级联漏 = BGE<th_BGE 或 reranker<th_R。
用法：/home/yuesang/miniconda3/envs/llama/bin/python bge_cascade_check.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RKLLM = os.path.join(HERE, "..", "rkllm")
MODEL = "/data/yuesang/LLM/FG-CLIP/models/bge-small-zh-v1.5"
QPRE = "为这个句子生成表示以用于检索相关文章："  # = 线上 BGE_QUERY_PREFIX


def load_board(f):
    w = {}
    for line in open(f):
        if line.startswith("t") and "P(yes)=" in line:
            lab, rest = line.split(None, 1)
            kv = dict(p.split("=") for p in rest.split() if "=" in p)
            w[int(lab[1:])] = float(kv["P(yes)"])
    return w


def main():
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel
    host = {r["idx"]: r for r in json.load(
        open(os.path.join(RKLLM, "rr_ab_host.json")))}
    board = {name: load_board(os.path.join(RKLLM, f))
             for name, f in [("v2 w8a8", "rr_ab_w8a8v2.txt"),
                             ("w16a16", "rr_ab_w16a16.txt")]}
    # idx 须是所有 board 变体的公共键：下方 `for name, w in board.items()` 会遍历全部变体并
    # 用 idx 索引 w[i]，只与单个变体取交集会让其它缺 key 的变体 KeyError。改为与每个变体都取交。
    idx = sorted(set(host).intersection(*[set(b) for b in board.values()])) if board else []
    pos = [i for i in idx if host[i]["P_bf16"] >= .5]
    neg = [i for i in idx if host[i]["P_bf16"] < .5]
    # pos 空 → np.percentile(空) 报错 & miss/len(pos) 除零；neg 空 → max(空) ValueError。
    # 任一侧为空则级联漏检/召回口径无意义，硬失败而非崩在半路。
    if not pos or not neg:
        raise SystemExit(f"idx={len(idx)} pos={len(pos)} neg={len(neg)}："
                         "正/负例有一侧为空，无法计算级联漏检率，请检查输入配对")

    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()

    def enc(texts):
        # 口径对齐线上：text_embedder.cpp:101 逐码点 lower_cp（ASCII+全角拉丁，中文不受影响），
        # 且 cpp:94 注明生产端 SentenceTransformer 读 sentence_bert_config.json 的 do_lower_case=true。
        # 本脚本用的是 AutoTokenizer（不读 sentence_bert_config，故默认不 lower），必须显式补 lower，
        # 否则本校验的 embedding 与线上分叉、初筛阈值失真。中文无大小写，str.lower() 与 lower_cp 对
        # 行人描述这类「中文+ASCII 颜色词」内容等价。
        e = tok([t.lower() for t in texts], padding=True, truncation=True, max_length=512,
                return_tensors="pt")
        with torch.no_grad():
            h = m(**e).last_hidden_state
        return F.normalize(h[:, 0].float(), dim=-1).numpy()  # CLS pooling（线上同款）

    qs = sorted({host[i]["query"] for i in idx})
    ds = sorted({host[i]["doc"] for i in idx})
    Q = {q: v for q, v in zip(qs, enc([QPRE + q for q in qs]))}
    D = {d: v for d, v in zip(ds, enc(ds))}
    s = np.array([float(Q[host[i]["query"]] @ D[host[i]["doc"]]) for i in idx])
    sp = dict(zip(idx, s))
    spos = np.array([sp[i] for i in pos])

    # BGE 单独在正例上的分布 → 可选初筛阈值
    print(f"paired={len(idx)} pos={len(pos)} neg={len(neg)}")
    print("BGE cos 正例分位: " + "  ".join(
        f"p{p}={np.percentile(spos, p):.3f}" for p in (0, 1, 5, 25, 50)))
    print(f"BGE cos 负例 max={max(sp[i] for i in neg):.3f}")

    for name, w in board.items():
        print(f"\n== 级联（初筛 BGE + 复筛 {name}）==")
        # 级联漏检 = BGE 杀掉 OR reranker 杀掉（两者都要放才召回）
        bpos = np.array([sp[i] for i in pos])
        rpos = np.array([w[i] for i in pos])
        bneg = np.array([sp[i] for i in neg])
        print(f"{'th_BGE':>7} {'复筛th':>7} {'级联漏检':>9} {'级联召回':>9} "
              f"{'BGE漏':>7} {'BGE负放行':>9}")
        for th_bge in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
            for th_r in [0.5, 0.45]:
                miss = ((bpos < th_bge) | (rpos < th_r)).sum()
                b_only = (bpos < th_bge).sum()
                neg_pass = (bneg >= th_bge).mean() * 100  # 进 reranker 的负例比例
                print(f"{th_bge:>7.2f} {th_r:>7.2f} {miss/len(pos)*100:>8.1f}% "
                      f"{(1-miss/len(pos))*100:>8.1f}% {b_only/len(pos)*100:>6.1f}% "
                      f"{neg_pass:>8.1f}%")
    np.save(os.path.join(HERE, "bge_rr_scores.npy"),
            np.array([[i, sp[i]] for i in idx], dtype=np.float64))


if __name__ == "__main__":
    main()
