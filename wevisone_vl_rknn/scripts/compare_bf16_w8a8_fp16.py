#!/usr/bin/env python3
"""三方对账：bf16 原模 / 板端 w8a8 / 板端 fp16，同 20 全帧图同 prompt。
量化 w8a8 三类退化在 fp16 上的修复情况。"""
import json, re, sys

NUM = re.compile(r"<(\d+)>")
ALPHA = re.compile(r"[A-Za-z]{3,}")

def parse_board(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\[(\d+)_debug[^\]]*\]\s+末次输出\(\d+字\):\s*(.*)", line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out

def parse_bf16(path):
    d = json.load(open(path, encoding="utf-8"))
    return {k.split("_")[0]: v["out"] for k, v in d.items()}

def metrics(txt):
    nums = [int(x) for x in NUM.findall(txt)]
    # 按标签/逗号切段：正常一段=一个 4 坐标框；仅 2 坐标=box→point 截断
    segs = [s for s in re.split(r"[,，]|</?point>|</?box>|</ref>|<ref>.*?</ref>|<OBJ>", txt) if NUM.search(s)]
    counts = [len(NUM.findall(s)) for s in segs]
    n_groups = sum(1 for c in counts if c == 4)
    truncated = any(c == 2 for c in counts)  # 逐段：出现 2 坐标即闭合的段
    stripped = re.sub(r"</?[A-Za-z]+>|<ref>.*?</ref>", " ", txt)
    garbage = len(ALPHA.findall(stripped)) >= 3  # 属性词汤：≥3 个英文词
    mismatch = ("<point>" in txt and "</box>" in txt and "</point>" not in txt)
    trailing_junk = txt.rstrip().endswith(("}", ",", ","))
    return dict(n=len(nums), groups=n_groups, truncated=truncated,
                garbage=garbage, mismatch=mismatch, junk=trailing_junk)

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    bf = parse_bf16("/tmp/wevisone_ab/host_full_native.json")
    w8 = parse_board(f"{base}/full_board.txt")
    fp = parse_board(f"{base}/fp16_board.txt")
    assert len(bf) == len(w8) == len(fp) == 20, (len(bf), len(w8), len(fp))

    rows, agg = [], {k: [0, 0] for k in ("truncated", "garbage", "mismatch", "junk")}
    for k in sorted(bf):
        mb, mw, mf = metrics(bf[k]), metrics(w8[k]), metrics(fp[k])
        # 截断/词汤：以 bf16 为参考，板端比 bf16 差才算退化
        w8_trunc = mw["truncated"] and not mb["truncated"]
        fp_trunc = mf["truncated"] and not mb["truncated"]
        w8_garb = mw["garbage"] and not mb["garbage"]
        fp_garb = mf["garbage"] and not mb["garbage"]
        rows.append((k, mb["n"], mw["n"], mf["n"], mb["groups"], mw["groups"], mf["groups"],
                     w8_trunc, fp_trunc, w8_garb, fp_garb, mw["mismatch"], mf["mismatch"]))
        agg["truncated"][0] += w8_trunc; agg["truncated"][1] += fp_trunc
        agg["garbage"][0] += w8_garb;    agg["garbage"][1] += fp_garb
        agg["mismatch"][0] += mw["mismatch"]; agg["mismatch"][1] += mf["mismatch"]
        agg["junk"][0] += mw["junk"];    agg["junk"][1] += mf["junk"]

    print(f"{'img':>3} {'num bf/w8/fp':>14} {'grp bf/w8/fp':>13}  {'trunc':>10} {'garb':>10} {'mismatch':>10}")
    for r in rows:
        print(f"{r[0]:>3} {r[1]:>4}/{r[2]:>4}/{r[3]:>4} {r[4]:>4}/{r[5]:>4}/{r[6]:>4}  "
              f"{'w8' if r[7] else '':>2}{'fp' if r[8] else '':>2}{'--' if not(r[7] or r[8]) else '':>4}"
              f"   {'w8' if r[9] else '':>2}{'fp' if r[10] else '':>2}{'--' if not(r[9] or r[10]) else '':>4}"
              f"   {'w8' if r[11] else '':>2}{'fp' if r[12] else '':>2}")
    print("\n== 20 图汇总（w8a8 / fp16）==")
    for k, (a, b) in agg.items():
        print(f"  {k:>10}: w8a8={a}/20  fp16={b}/20")

    # 坐标一致性：bf16 vs 各自（框数一致时比坐标，±20 容差）
    for tag, d in (("w8a8", w8), ("fp16", fp)):
        same_g = coord_close = cmp_n = 0
        for k in sorted(bf):
            mb, md = metrics(bf[k]), metrics(d[k])
            if mb["groups"] == md["groups"] and mb["groups"] > 0:
                same_g += 1
                a = sorted(int(x) for x in NUM.findall(bf[k]))
                b = sorted(int(x) for x in NUM.findall(d[k]))
                cmp_n = len(a)
                if len(a) == len(b) and all(abs(x - y) <= 20 for x, y in zip(a, b)):
                    coord_close += 1
        print(f"  {tag}: 与 bf16 框数一致 {same_g}/20，其中坐标 ±20 内全对 {coord_close}/{same_g}")

if __name__ == "__main__":
    main()
