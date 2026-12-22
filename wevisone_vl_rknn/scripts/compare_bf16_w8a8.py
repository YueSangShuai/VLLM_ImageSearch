#!/usr/bin/env python3
"""全帧图上 bf16(原模) vs 板端 w8a8 的量化损失定量对照。
分类口径：
  format_ok   : 输出为完整 <4坐标框>(可多框,<ref>/</box> 标签容忍)
  trunc_2pt   : 框被截断成 2 坐标即闭合（坐标信息丢失）
  refuse      : 正确拒识（空场景）
  token_soup  : 词汤/结构崩坏（非坐标词元乱码）
  oob_coord   : 含 >1000 越界坐标（不丢弃重分组，否则整框错位却仍算 format_ok）
  other       : 其余
坐标一致性：对 bf16 与 w8a8 都能完整解析出的框，按序做贪心 IoU 配对，报 |Δ坐标|/1000。
"""
import json, re, sys

def parse(txt):
    """返回 (boxes, 分类)。boxes=[(x1,y1,x2,y2)] 完整 4 元组。"""
    # 保留完整坐标序列分组（丢弃越界值再分组会让后续框整体错位）；越界只标记、不改分组。
    n_coord = [int(v) for v in re.findall(r"<(\d+)>", txt)]
    # 词汤判定：去掉标签与合法词(persons/person/none)后，仍残留 >=3 个英文单词才算汤
    bare = re.sub(r"</?\w+>", " ", txt)
    bare = re.sub(r"\b(persons?|none)\b", " ", bare, flags=re.I)
    words = re.findall(r"[a-zA-Z]{3,}", bare)
    soup = len(words) >= 3
    refuse = "none" in txt.lower() or "<box>none" in txt
    if soup and not refuse:
        return [], "token_soup"
    if refuse:
        return [], "refuse"
    boxes = [tuple(n_coord[i:i+4]) for i in range(0, len(n_coord) - 3, 4)]
    leftover = len(n_coord) % 4
    if any(v > 1000 for v in n_coord):
        return boxes, "oob_coord"
    if boxes and leftover in (2, 3):
        return boxes, "trunc_2pt"
    if not boxes and leftover > 0:
        return [], "trunc_2pt"
    return boxes, "format_ok" if boxes else "empty"

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def greedy_match(b1, b2):
    """返回配对 [(i,j,iou)], 贪心取 IoU 最大。"""
    pairs, used2 = [], set()
    for i, a in enumerate(b1):
        best, bj = 0.5, None
        for j, b in enumerate(b2):
            if j in used2: continue
            v = iou(a, b)
            if v > best: best, bj = v, j
        if bj is not None:
            pairs.append((i, bj, best)); used2.add(bj)
    return pairs

BOARD_SED = re.compile(r"^\[([^\]]+)\]\s+末次输出\(\d+字\):\s*(.*)")

def load_board(path):
    """兼容两种板端行格式：`<basename>|<输出>`（A/B 日志式）与 `[<basename>] 末次输出(N字): <输出>`
    （run_wevisone_full_board.sh 的 sed 式）。格式不符的行计数告警，不静默吞。"""
    bd, n_skipped = {}, 0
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
            bd[key[:8]] = val  # 与 bf16 json 键（如 00_debug）对齐
    if n_skipped:
        print(f"[warn] load_board 跳过 {n_skipped} 行（两种格式均不匹配）", file=sys.stderr)
    return bd

def main(bf16_path, board_path):
    bf = json.load(open(bf16_path))
    bd = load_board(board_path)
    rows, deltas, n_both = [], [], 0
    for k, v in bf.items():
        b1, c1 = parse(v["out"])
        b2, c2 = parse(bd.get(k, ""))
        # 拒识口径：bf16 拒识 + w8a8 只出一个点且无意义 → 算丢失拒识
        rows.append((k, c1, c2, len(b1), len(b2)))
        if c1 == "format_ok" and c2 == "format_ok" and b1 and b2:
            n_both += 1
            for i, j, _ in greedy_match(b1, b2):
                deltas += [abs(p - q) / 1000 for p, q in zip(b1[i], b2[j])]
    print(f"{'img':10} {'bf16':>10} {'w8a8':>10}  框数 bf/w8")
    for r in rows:
        flag = "" if r[1] == r[2] else "   <-- 分叉"
        print(f"{r[0]} {r[1]:>10} {r[2]:>10}  {r[3]}/{r[4]}{flag}")
    from collections import Counter
    print("\nbf16 分类:", dict(Counter(r[1] for r in rows)))
    print("w8a8 分类:", dict(Counter(r[2] for r in rows)))
    if deltas:
        import statistics
        print(f"\n完整框配对 {n_both} 图, 配对框 {len(deltas)//4} 对; 坐标 |Δ|/1000: "
              f"mean={statistics.mean(deltas):.3f} median={statistics.median(deltas):.3f} "
              f"p90={sorted(deltas)[int(len(deltas)*0.9)]:.3f} max={max(deltas):.3f}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/wevisone_ab/host_full_native.json",
         sys.argv[2] if len(sys.argv) > 2 else "/tmp/wevisone_ab/full_board.txt")
