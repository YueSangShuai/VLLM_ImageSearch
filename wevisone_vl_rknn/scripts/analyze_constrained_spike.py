#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 分析 rkllm_constrained_probe 的 steps.jsonl：截断是否被治 + 续推/KV 语义判定。
# 用法：python scripts/analyze_constrained_spike.py constraint_out/04 [more_dirs...]
import json
import sys

COORD = (151669, 152669)
OPENS = {152672: "box", 152674: "point", 152670: "ref"}
CLOSES = {152673: "box", 152675: "point", 152671: "ref"}
EOS = 151645


def analyze(path):
    import os
    sp = os.path.join(path, "steps.jsonl")
    recs = [json.loads(l) for l in open(sp) if l.strip()]
    emitted = []       # runtime 逐步发（含被覆盖的非法步）
    injected = []      # 我们 return1 后注入的 token
    events = [r for r in recs if "event" in r]
    steps = [r for r in recs if "step" in r and "emitted" in r]
    for r in steps:
        emitted.append(r["emitted"])
    for e in events:
        if e.get("event") == "resume":
            injected.append(e["injected"])

    # 最终序列 = emitted 去掉每步被覆盖的、补注入（近似；真实序列语义靠板跑判定）
    n_override = sum(1 for r in steps if r.get("overridden"))
    # 框完整性：以最终「有效序列」统计每段开标签到闭合的坐标数
    # 有效序列：emitted 中 overridden 的步用注入值替换（按序对齐注入事件）
    seq, inj = [], iter(injected)
    for r in steps:
        seq.append(next(inj) if r.get("overridden") else r["emitted"])
    boxes = []   # 每个开标签的坐标计数
    cur = None
    for t in seq:
        if t in OPENS:
            cur = [OPENS[t], 0]
            boxes.append(cur)
        elif COORD[0] <= t <= COORD[1] and cur is not None:
            cur[1] += 1
        elif t in CLOSES:
            cur = None
    n4 = sum(1 for b in boxes if b[1] == 4)
    trunc = sum(1 for b in boxes if b[1] < 4)
    over = sum(1 for b in boxes if b[1] > 4)
    return dict(dir=path, n_steps=len(steps), n_override=n_override,
                n_inject=len(injected), n_boxes=len(boxes), box4=n4,
                truncated=trunc, over4=over, seq_len=len(seq),
                res_aborts=sum(1 for e in events
                               if e.get("event") == "resume_abort"))


def main():
    dirs = sys.argv[1:] or ["constraint_out/04"]
    for d in dirs:
        try:
            a = analyze(d)
        except FileNotFoundError:
            print(d, "MISSING steps.jsonl"); continue
        flag = "FIXED" if a["truncated"] == 0 and a["box4"] >= 1 else \
               ("PARTIAL" if a["box4"] >= 1 else "STILL-TRUNC")
        print(f"{a['dir']}: {flag}  steps={a['n_steps']} overrides={a['n_override']} "
              f"boxes={a['n_boxes']} (4coord={a['box4']} trunc={a['truncated']} "
              f"over4={a['over4']}) injects={a['n_inject']} aborts={a['res_aborts']}")
        if a["res_aborts"]:
            print("   ⚠ 有 resume_abort：注入续推被 runtime 拒（ret!=0）→ "
                  "return1 续推路线不通，转 C++ 后处理")
        if a["n_override"] != a["n_inject"]:
            print("   ⚠ override!=inject 计数不等，序列重建可能错位")


if __name__ == "__main__":
    main()
