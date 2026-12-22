#!/usr/bin/env python3
"""三方对账：bf16 原模 / 板端 w8a8 / 板端 fp16，同 20 全帧图同 prompt。
量化 w8a8 三类退化在 fp16 上的修复情况。"""
import json, re, sys

NUM = re.compile(r"<(\d+)>")
ALPHA = re.compile(r"[A-Za-z]{3,}")

BOARD_SED = re.compile(r"^\[([^\]_]+)[^\]]*\].*?末次输出\(\d+字\)[:：]\s*(.*)")

def parse_board(path):
    """兼容板端两种行格式：run_wevisone_*_board.sh 的 sed 前缀式
    `[<basename>] ... 末次输出(N字): <输出>`（「末次输出」前可能夹带 bench 计时等文本），
    以及 A/B 日志式 `<basename>|<输出>`。键统一取 basename 首段（与 parse_bf16 的
    k.split("_")[0] 对齐，如 04_debug_xxx→04、0bb57776_alert_xxx→0bb57776）；
    格式不符的行计数告警，不静默丢成空 dict。"""
    out, n_skipped = {}, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = BOARD_SED.match(line)
            if m:
                key, val = m.group(1), m.group(2)
            elif "|" in line:
                key, val = line.split("|", 1)
            else:
                n_skipped += 1
                continue
            out[re.split(r"[_\s.]", key, 1)[0]] = val
    if n_skipped:
        print(f"[warn] parse_board 跳过 {n_skipped} 行（两种格式均不匹配）", file=sys.stderr)
    return out

def parse_bf16(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {k.split("_")[0]: v["out"] for k, v in d.items()}
    print(f"[parse_bf16] {path} -> {len(out)} 条", file=sys.stderr)  # 自检条数(#68)
    return out

def metrics(txt):
    all_nums = [int(x) for x in NUM.findall(txt)]
    # n 只数合法坐标(<=1000)，与 compare_bf16_w8a8 口径一致(#70)；切段仍用全量序列，
    # 不先删后分组（#9 教训：删值再分组会让后续框整体错位）。
    nums = [v for v in all_nums if v <= 1000]
    n_oob = len(all_nums) - len(nums)
    # 按标签/逗号切段：正常一段=一个 4 坐标框；仅 2 坐标=box→point 截断。
    # <ref> 开标签单列兜底(#70)：未闭合 <ref>（板端常见丢闭合）时标签本身也切掉。
    segs = [s for s in re.split(r"[,，]|</?point>|</?box>|</ref>|<ref>.*?</ref>|<ref>|<OBJ>", txt)
            if NUM.search(s)]
    counts = [len(NUM.findall(s)) for s in segs]
    n_groups = sum(1 for c in counts if c == 4)
    truncated = any(c == 2 for c in counts)  # 逐段：出现 2 坐标即闭合的段
    # 闭合并行 + 未闭合到行尾的 ref 文本都剔除后再数英文词(#70)，否则 persons 计入、garbage 偏高
    stripped = re.sub(r"<ref>.*?</ref>|<ref>.*", " ", txt)
    stripped = re.sub(r"</?[A-Za-z]+>", " ", stripped)
    garbage = len(ALPHA.findall(stripped)) >= 3  # 属性词汤：≥3 个英文词
    mismatch = ("<point>" in txt and "</box>" in txt and "</point>" not in txt)
    trailing_junk = txt.rstrip().endswith(("}", ",", ","))
    return dict(n=len(nums), oob=n_oob > 0, groups=n_groups, truncated=truncated,
                garbage=garbage, mismatch=mismatch, junk=trailing_junk)

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    bf = parse_bf16("/tmp/wevisone_ab/host_full_native.json")
    w8 = parse_board(f"{base}/full_board.txt")
    fp = parse_board(f"{base}/fp16_board.txt")
    # 显式校验替代 assert len(...)==20(#67)：-O 下 assert 会被剥离、且只报长度不报缺谁
    N = len(bf)
    if not N:
        sys.exit("bf16 侧未解析出任何条目")
    for tag, d in (("w8a8", w8), ("fp16", fp)):
        missing = sorted(set(bf) - set(d))
        if missing:
            sys.exit(f"{tag} 缺少 {len(missing)}/{N} 张图（bench 失败或格式不符）: {missing[:5]}")
        extra = sorted(set(d) - set(bf))
        if extra:
            print(f"[warn] {tag} 多出 {len(extra)} 张不在 bf16 中，忽略: {extra[:5]}",
                  file=sys.stderr)

    rows = []
    agg = {k: [0, 0] for k in ("truncated", "garbage", "mismatch", "junk", "oob")}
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
        agg["oob"][0] += mw["oob"] and not mb["oob"]    # 越界坐标：板端有而 bf16 没有
        agg["oob"][1] += mf["oob"] and not mb["oob"]

    print(f"{'img':>3} {'num bf/w8/fp':>14} {'grp bf/w8/fp':>13}  {'trunc':>10} {'garb':>10} {'mismatch':>10}")
    for r in rows:
        print(f"{r[0]:>3} {r[1]:>4}/{r[2]:>4}/{r[3]:>4} {r[4]:>4}/{r[5]:>4}/{r[6]:>4}  "
              f"{'w8' if r[7] else '':>2}{'fp' if r[8] else '':>2}{'--' if not(r[7] or r[8]) else '':>4}"
              f"   {'w8' if r[9] else '':>2}{'fp' if r[10] else '':>2}{'--' if not(r[9] or r[10]) else '':>4}"
              f"   {'w8' if r[11] else '':>2}{'fp' if r[12] else '':>2}")
    print(f"\n== {N} 图汇总（w8a8 / fp16）==")
    for k, (a, b) in agg.items():
        print(f"  {k:>10}: w8a8={a}/{N}  fp16={b}/{N}")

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
        print(f"  {tag}: 与 bf16 框数一致 {same_g}/{N}，其中坐标 ±20 内全对 {coord_close}/{same_g}")

if __name__ == "__main__":
    main()
