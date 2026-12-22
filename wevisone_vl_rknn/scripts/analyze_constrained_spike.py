#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 分析 rkllm_constrained_probe 的 steps.jsonl：截断是否被治 + 续推/KV 语义判定。
# 用法：python scripts/analyze_constrained_spike.py constraint_out/04 [more_dirs...] \
#         [--ids data/protocol_ids.json]
# 协议 token id 默认从 dump_protocol_ids.py 产物加载（tokenizer 变动即失效，
# 硬编码字面值仅作 json 缺失时的 fallback，并显式告警）。
import argparse
import json
import os
import sys

# fallback：WeVisOne-VL-2B 当前词表的协议 id（仅当 --ids/默认 json 缺失时兜底）
FALLBACK_COORD = (151669, 152669)
FALLBACK_OPENS = {152672: "box", 152674: "point", 152670: "ref"}
FALLBACK_CLOSES = {152673: "box", 152675: "point", 152671: "ref"}
FALLBACK_EOS = 151645


def load_ids(path):
    """protocol_ids.json -> (COORD, OPENS, CLOSES, EOS)。
    与 rkllm_constrained_probe.load_ids 同口径：只接受编码为单 token 的条目。"""
    with open(path) as f:
        d = json.load(f)
    def one(name):
        v = d.get(name)
        if isinstance(v, list) and len(v) == 1:
            return v[0]
        return None
    opens, closes = {}, {}
    for tag in ("box", "point", "ref"):
        o, c = one(f"<{tag}>"), one(f"</{tag}>")
        if o is not None:
            opens[o] = tag
        if c is not None:
            closes[c] = tag
    c0, c1 = one("<0>"), one("<1000>")
    coord = (c0, c1) if c0 is not None and c1 is not None else FALLBACK_COORD
    eos = d.get("_im_end") or FALLBACK_EOS
    return coord, opens, closes, eos


def resolve_ids(args):
    p = args.ids
    if p is None:
        here = os.path.dirname(os.path.abspath(__file__))
        p = os.path.join(here, "..", "data", "protocol_ids.json")
    if os.path.exists(p):
        return load_ids(p), p
    print(f"⚠ 协议 id json 不存在（{p}），回退硬编码 id——tokenizer 变动时结论不可信，"
          f"请先跑 scripts/dump_protocol_ids.py", file=sys.stderr)
    return (FALLBACK_COORD, FALLBACK_OPENS, FALLBACK_CLOSES, FALLBACK_EOS), None


def analyze(path, coord, opens, closes):
    sp = os.path.join(path, "steps.jsonl")
    with open(sp) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    events = [r for r in recs if "event" in r]
    steps = [r for r in recs if "step" in r and "emitted" in r]

    # 有效序列重建（与 probe 侧 Runner.seq 对齐）：
    #  - emitted=0 的占位步（note=placeholder/freeze-abort）不是真实 token，跳过；
    #  - overridden 步的 token 已被 runtime 回滚、由注入值替代——用 resume 事件
    #    自带的 steps 计数（= 暂停时刻已记账步数，即该 override 步的序号+1）
    #    精确对齐注入值，而非靠 iter 顺序猜（#7：override 仅在有 logits 且
    #    chosen!=emitted 时计数，纯顺序配对遇占位/中止步会整体错位）。
    inj_by_step = {e["steps"]: e["injected"] for e in events
                   if e.get("event") == "resume" and "steps" in e}
    seq, n_ph = [], 0
    for r in steps:
        if r.get("emitted") == 0:
            n_ph += 1
            continue
        if r.get("overridden") and r["step"] + 1 in inj_by_step:
            seq.append(inj_by_step[r["step"] + 1])
        elif r.get("overridden"):
            pass  # override 但无对应注入（如 resume_abort 前未写 steps），不补
        else:
            seq.append(r["emitted"])

    # 框完整性：以最终「有效序列」统计每段开标签到闭合的坐标数
    c0, c1 = coord
    boxes = []   # 每个开标签的坐标计数
    cur = None
    for t in seq:
        if t in opens:
            cur = [opens[t], 0]
            boxes.append(cur)
        elif c0 <= t <= c1 and cur is not None:
            cur[1] += 1
        elif t in closes:
            cur = None
    n4 = sum(1 for b in boxes if b[1] == 4)
    trunc = sum(1 for b in boxes if b[1] < 4)
    over = sum(1 for b in boxes if b[1] > 4)
    return dict(dir=path, n_steps=len(steps), n_placeholder=n_ph,
                n_override=sum(1 for r in steps if r.get("overridden")),
                n_inject=len(inj_by_step), n_boxes=len(boxes), box4=n4,
                truncated=trunc, over4=over, seq_len=len(seq),
                res_aborts=sum(1 for e in events
                               if e.get("event") == "resume_abort"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", default=["constraint_out/04"])
    ap.add_argument("--ids", default=None,
                    help="dump_protocol_ids.py 产物（默认 ../data/protocol_ids.json）")
    a = ap.parse_args()
    (coord, opens, closes, _eos), id_src = resolve_ids(a)
    if id_src:
        print(f"# protocol ids from {id_src}")

    for d in a.dirs:
        try:
            with open(os.path.join(d, "steps.jsonl")) as f:
                pass
            r = analyze(d, coord, opens, closes)
        except FileNotFoundError:
            print(d, "MISSING steps.jsonl"); continue
        except json.JSONDecodeError as e:
            print(f"{d} steps.jsonl 解析失败（板跑中途被杀常留半行）: {e}"); continue
        # tokenizer 错位自检：整份日志里没有协议开标签 id → id 集多半已失效
        if r["n_boxes"] == 0:
            print(f"   ⚠ 序列中未出现任何开标签 token（opens={sorted(opens)}）"
                  f"——协议 id 可能与日志不对应，先跑 dump_protocol_ids.py 再判读")
        flag = "FIXED" if r["truncated"] == 0 and r["box4"] >= 1 else \
               ("PARTIAL" if r["box4"] >= 1 else "STILL-TRUNC")
        print(f"{r['dir']}: {flag}  steps={r['n_steps']} (占位={r['n_placeholder']}) "
              f"overrides={r['n_override']} "
              f"boxes={r['n_boxes']} (4coord={r['box4']} trunc={r['truncated']} "
              f"over4={r['over4']}) injects={r['n_inject']} aborts={r['res_aborts']}")
        if r["res_aborts"]:
            print("   ⚠ 有 resume_abort：注入续推被 runtime 拒（ret!=0）→ "
                  "return1 续推路线不通，转 C++ 后处理")
        if r["n_override"] != r["n_inject"]:
            print("   ⚠ override!=inject 计数不等，序列重建可能错位")


if __name__ == "__main__":
    main()
