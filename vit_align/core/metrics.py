# -*- coding: utf-8 -*-
"""检索指标：Recall@K 与 mAP（按 id 判相关，同人多图为正例）。

大库（如 mars test 12.7万）下 [Q,G] 相似度矩阵整块物化需几十 GB 显存，
用 recall_ap_from_emb 直接吃嵌入矩阵、按行分块 matmul，峰值显存 ~chunk×G。
"""
import torch


def _accumulate(sim_rows, n, q_ids, g_ids, ks, chunk):
    """流式累积指标：sim_rows(i, j) -> [j-i, G] 相似度块。"""
    device = q_ids.device
    g = g_ids.shape[0]
    ranks = None
    rec = {k: 0.0 for k in ks}
    ap_sum = 0.0
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        s = sim_rows(i, j)
        qi = q_ids[i:j]
        rel = (g_ids.unsqueeze(0) == qi.unsqueeze(1)).float()   # [C,G]
        order = s.argsort(dim=-1, descending=True)
        rel_sorted = torch.gather(rel, 1, order)
        for k in ks:
            rec[k] += rel_sorted[:, :k].sum(-1).gt(0).float().sum().item()
        if ranks is None:
            ranks = torch.arange(1, g + 1, device=device, dtype=rel.dtype).unsqueeze(0)
        prec = rel_sorted.cumsum(-1) / ranks
        ap_sum += (prec * rel_sorted).sum(-1).div(rel.sum(-1).clamp(min=1)).sum().item()
        del s, rel, order, rel_sorted, prec
    return {**{f"R@{k}": rec[k] / n for k in ks}, "mAP": ap_sum / n}


def recall_ap_chunked(sim, q_ids, g_ids, ks=(1, 5, 10), chunk=1024):
    """已物化的 sim [Q,G]（小库适用，如 CUHK），流式分块，返回 dict。"""
    return _accumulate(lambda i, j: sim[i:j], sim.shape[0], q_ids, g_ids, ks, chunk)


def recall_ap_from_emb(q, g, q_ids, g_ids, ks=(1, 5, 10), chunk=1024):
    """q/g 为 L2 归一化嵌入 [N,D]（同设备）：分块 matmul + 指标，不物化整块 sim。"""
    return _accumulate(lambda i, j: q[i:j] @ g.t(), q.shape[0], q_ids, g_ids, ks, chunk)
