#!/usr/bin/env python3
"""阶段 0 referring/描述 结果解析：run_referring_board.sh 的 referring_board.txt
→ 逐图判定（命中/拒识/截断/畸形）+ 与 bf16 全帧参照对账 + D 轮描述可用性与叠框图。

参照基准 = /tmp/wevisone_ab/host_full_native.json（bf16 全帧 native，test.md 一贯参照）。
注意：PLAN 假定 full_imgs「15 空 + 5 有人」，与 bf16 参照（19/20 出框）不符——
两套口径都打出来，判读时以 bf16 为准、空场景争议图靠叠框图人眼核。
复用 compare_bf16_w8a8_fp16.py 的 NUM 正则/切段思路。"""
import json, os, re, sys

NUM = re.compile(r"<(\d+)>")
ALPHA = re.compile(r"[A-Za-z]{3,}")
LINE = re.compile(r"^\[(\d+)\]\[(R|D|T20|N1|TRUE)\]\s+.*?末次输出\(\d+字\)[:：]\s*(.*)")

def parse_log(path):
    R, D, skipped = {}, {}, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = LINE.match(line.strip())
            if not m:
                if line.strip():
                    skipped += 1
                continue
            key, rnd, txt = m.group(1), m.group(2), m.group(3)
            (R if rnd in ("R", "T20", "N1", "TRUE") else D)[key] = txt
    if skipped:
        print(f"[warn] 跳过 {skipped} 行不匹配格式", file=sys.stderr)
    return R, D

def load_ref(path):
    if os.path.exists(path):
        return {k.split("_")[0]: v["out"] for k, v in json.load(open(path)).items()}
    return {}

def judge(txt):
    """→ (verdict, n_groups, n_nums)；verdict ∈ none / hit / truncated / empty / garbage
    一段=逗号/标签切出的坐标段：4 坐标=完整框，2 坐标=截断（box→point 老病）。"""
    if not txt.strip():
        return "empty", 0, 0
    nums = [int(x) for x in NUM.findall(txt)]
    low = txt.lower()
    # none 拒识：box 标签间只有 none，且无任何坐标 token
    if not nums and re.search(r"<box>\s*none\s*</box>|^none\.?$", low.strip()):
        return "none", 0, 0
    segs = [s for s in re.split(r"[,，]|</?box>|</?point>|</ref>|<ref>.*?</ref>|<OBJ>", txt) if NUM.search(s)]
    counts = [len(NUM.findall(s)) for s in segs]
    groups = sum(1 for c in counts if c == 4)
    truncated = any(c == 2 for c in counts) or (nums and len(nums) % 4 != 0)
    if truncated:
        return "truncated", groups, len(nums)
    if groups:
        return "hit", groups, len(nums)
    # 无坐标也无 none：看是不是自然语言（D 轮/词汤）
    if len(ALPHA.findall(re.sub(r"</?[A-Za-z]+>|<ref>.*?</ref>", " ", txt))) >= 3:
        return "text", 0, 0
    return "garbage", 0, len(nums)

def boxes(txt):
    """0-1000 归一化四元组列表"""
    return [tuple(int(x) for x in NUM.findall(s)) for s in
            re.split(r"[,，]|</?box>|</ref>|<ref>.*?</ref>|<OBJ>", txt)
            if len(NUM.findall(s)) == 4]

def draw(imgdir, R, outdir):
    from PIL import Image, ImageDraw
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for key, txt in R.items():
        matches = [f for f in os.listdir(imgdir) if f.startswith(key + "_")]
        if not matches:
            continue
        im = Image.open(os.path.join(imgdir, matches[0])).convert("RGB")
        d = ImageDraw.Draw(im)
        W, H = im.size
        for (x1, y1, x2, y2) in boxes(txt):
            d.rectangle([x1 / 1000 * W, y1 / 1000 * H, x2 / 1000 * W, y2 / 1000 * H],
                        outline=(255, 0, 0), width=3)
        im.save(os.path.join(outdir, f"{key}.jpg"))
        n += 1
    return n

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    fname = sys.argv[2] if len(sys.argv) > 2 else "referring_board.txt"
    R, D = parse_log(os.path.join(base, fname))
    ref = load_ref("/tmp/wevisone_ab/host_full_native.json")      # bf16 detection-prompt 参照
    refR = load_ref("/tmp/wevisone_ab/host_refer_native.json")    # bf16 同 referring prompt 参照

    keys = sorted(R)
    print(f"{'img':>3} {'板R':>9} {'框':>2}  {'bf16R':>9} {'框':>2}  {'bf16检测':>8} 一致R/det  R输出")
    agree = agree_d = trunc = 0
    for k in keys:
        vj, vg, _ = judge(R[k])
        rj, rg, _ = judge(refR.get(k, "")) if refR else ("?", 0, 0)
        rv, rg2, _ = judge(ref.get(k, "")) if ref else ("?", 0, 0)
        # 板 vs 参照：none/hit 口径一致 + 框数一致
        ok = (vj == rj == "hit" and vg == rg) or (vj == rj == "none")
        okd = (vj == rv == "hit") or (vj == rv == "none")
        agree += ok; agree_d += okd
        trunc += vj == "truncated"
        print(f"{k:>3} {vj:>9} {vg:>2}  {rj:>9} {rg:>2}  {rv:>8}   {'✓' if ok else '✗'}{'✓' if okd else '✗'}    {R[k][:52]}")

    print(f"\n== 汇总（{len(keys)} 图，板 w8a8 修标记后）==")
    cnt = {}
    for k in keys:
        vj = judge(R[k])[0]
        cnt[vj] = cnt.get(vj, 0) + 1
    print(f"  板R: {cnt}")
    if ref:
        rcnt = {}
        for k in keys:
            rv = judge(ref[k])[0]
            rcnt[rv] = rcnt.get(rv, 0) + 1
        print(f"  bf16: {rcnt}")
        print(f"  与 bf16 同 prompt：判定+框数一致 {agree}/{len(keys)}；与 bf16 检测prompt 命中/拒识口径一致 {agree_d}/{len(keys)}")
    print(f"  截断: {trunc}/{len(keys)}（门槛=0）")
    # 坐标对账：双方都单框时 ±20 容差
    close = cmpn = 0
    for k in keys:
        vb, rb = boxes(R[k]), boxes(ref.get(k, ""))
        if len(vb) == len(rb) == 1:
            cmpn += 1
            if all(abs(a - b) <= 20 for a, b in zip(vb[0], rb[0])):
                close += 1
    if cmpn:
        print(f"  单框图坐标 ±20 内一致: {close}/{cmpn}")

    print(f"\n== D 轮描述（复核管线可用性，人工判读）==")
    for k in keys:
        txt = D.get(k, "<缺>")
        vj = judge(txt)[0]
        flag = "[协议退化!]" if NUM.search(txt) else ""
        print(f"  {k} {flag} {txt[:120]}")

    outdir = os.path.join(base, "referring_boxed")
    try:
        n = draw(os.path.join(base, "full_imgs"), R, outdir)
        print(f"\n叠框图 {n} 张 → {outdir}/")
    except ImportError:
        print("\n[skip] 无 PIL，跳过叠框图")

if __name__ == "__main__":
    main()
