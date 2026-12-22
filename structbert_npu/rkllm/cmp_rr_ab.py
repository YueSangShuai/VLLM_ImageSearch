#!/usr/bin/env python3
# 对账 rr_ab_host.json (bf16) vs rr_ab_w8a8.txt (板端 w8a8)。
# 用法：python cmp_rr_ab.py <w8a8.txt>
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
host = {r["idx"]: r for r in json.load(open(os.path.join(HERE, "rr_ab_host.json")))}
w = {}
for line in open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rr_ab_w8a8.txt")):
    if line.startswith("t") and "P(yes)=" in line:
        lab, rest = line.split(None, 1)
        kv = dict(p.split("=") for p in rest.split() if "=" in p)
        w[int(lab[1:])] = float(kv["P(yes)"])

idx = sorted(set(host) & set(w))
print(f"paired={len(idx)}  host={len(host)}  w8a8={len(w)}")
if not idx:
    sys.exit("no pairs")

d = [w[i] - host[i]["P_bf16"] for i in idx]
ad = sorted(abs(x) for x in d)
n = len(d)
print(f"|ΔP|  mean={sum(ad)/n:.4f}  median={ad[n//2]:.4f}  p90={ad[int(n*0.9)]:.4f}  p99={ad[int(n*0.99)]:.4f}  max={ad[-1]:.4f}")

# 相关
def rank(v):
    s = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(s):
        r[i] = k
    return r

a = [host[i]["P_bf16"] for i in idx]
b = [w[i] for i in idx]
ra, rb = rank(a), rank(b)
m = len(idx)
ma, mb = sum(ra) / m, sum(rb) / m
cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
va = sum((x - ma) ** 2 for x in ra) ** 0.5 * sum((y - mb) ** 2 for y in rb) ** 0.5
# 任一侧所有 rank 相同（量化输出全同分 / paired 样本仅 1 条）时 va=0，相关系数无定义
if va == 0:
    print("Spearman=undefined (all ranks identical on at least one side)")
else:
    print(f"Spearman={cov/va:.4f}")
# 近阈值翻转率：两侧判 0.5 是否一致
flip = [(i, host[i]["P_bf16"], w[i]) for i in idx if (host[i]["P_bf16"] >= .5) != (w[i] >= .5)]
print(f"threshold-0.5 flips: {len(flip)}/{n} = {len(flip)/n*100:.2f}%")
for i, p1, p2 in sorted(flip, key=lambda x: -abs(x[1] - x[2]))[:10]:
    print(f"  Δ={p2-p1:+.3f} bf16={p1:.4f} w8a8={p2:.4f}  q=«{host[i]['query'][:30]}» d=«{host[i]['doc'][:40]}»")

# 分带统计：按 bf16 分数分带看漂移（量化最伤的是哪一段）
bands = defaultdict(list)
for i in idx:
    p = host[i]["P_bf16"]
    key = "<0.1" if p < .1 else "0.1-0.4" if p < .4 else "0.4-0.6" if p < .6 else "0.6-0.9" if p < .9 else ">0.9"
    bands[key].append(w[i] - p)
for k in ["<0.1", "0.1-0.4", "0.4-0.6", "0.6-0.9", ">0.9"]:
    if bands[k]:
        v = bands[k]
        print(f"band {k:>7} (n={len(v):4d}): Δ mean={sum(v)/len(v):+.4f} max|Δ|={max(abs(x) for x in v):.4f}")
