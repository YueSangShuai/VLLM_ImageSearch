#!/usr/bin/env python3
"""交叉余弦对账：板端 fp16 .rkllm GET_LOGITS 全量 logits  vs  主机 bf16 同前缀 logits。
逐行（step0..N）算：余弦 / argmax 一致性 / top-k 重合 / KL(bf16||board) / 协议 token 名次与差值。
用法：
  python3 scripts/compare_cross_logits.py                    # stepNNN.f32 vs bf16_stepNNN.f32
  python3 scripts/compare_cross_logits.py --bf16-pre w8a8seq_bf16  # 主机侧自定义前缀(dump --prefix)
"""
import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# fallback：WeVisOne-VL-2B 当前词表的协议 id，仅当 protocol_ids.json 缺失/缺项时兜底并告警(#76)
PROT_FALLBACK = {152670: "<ref>", 152671: "</ref>", 152672: "<box>", 152673: "</box>",
                 152674: "<point>", 152675: "</point>", 152678: "<OBJ>", 11: ",",
                 151645: "EOS"}
PROTO_TAGS = ("<ref>", "</ref>", "<box>", "</box>", "<point>", "</point>", "<OBJ>")

def step_filter(board_pre):
    """板端步文件命名（#72）：严格 `^<pre>step\\d+\\.f32$`，
    .bak/半截命名不匹配并计数；板端 dump 默认裸 stepNNN，12-21 起实验用
    fp16_/w8a8_ 前缀落同一目录，故前缀也参数化（--board-pre）。"""
    return re.compile(re.escape(board_pre) + r"step\d+\.f32$")


def load_prot(path):
    """协议 token id 优先从 dump_protocol_ids.py 产物加载（tokenizer 换代即失效，
    三处硬编码默默错位是既定教训 #76）；缺失项回退字面值并显式告警。"""
    prot = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        for tag in PROTO_TAGS:
            v = d.get(tag)
            if isinstance(v, list) and len(v) == 1:
                prot[v[0]] = tag
        if isinstance(d.get("_eos"), int):
            prot[d["_eos"]] = "EOS"
        # 逗号/空格不在协议 json 的 NAMES 里，仍取字面值（tokenizer 相关，见 #202）
        prot.setdefault(11, ",")
    missing = set(PROT_FALLBACK.values()) - set(prot.values())
    if missing:
        print(f"[warn] {path} 缺协议项 {sorted(missing)}，回退硬编码 id"
              f"（tokenizer 换代请重跑 dump_protocol_ids.py）", file=sys.stderr)
        for i, n in PROT_FALLBACK.items():
            if n in missing:
                prot[i] = n
    return prot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default=os.path.join(HERE, "data", "cross_ab"))
    ap.add_argument("--board-pre", default="",
                    help="板端步文件前缀（默认裸 stepNNN.f32；同目录混放时可传 fp16_/w8a8_）")
    ap.add_argument("--bf16-pre", default="bf16",
                    help="主机侧前缀，与 dump_bf16_full_logits.py 的 --prefix/dtype 一致(#73)")
    ap.add_argument("--bf16-suf", default="", help="主机侧后缀（'' 或 _pen）")
    ap.add_argument("--ids", default=os.path.join(HERE, "data", "protocol_ids.json"),
                    help="protocol_ids.json 路径（dump_protocol_ids.py 产物）")
    a = ap.parse_args()

    # #71：目录先校验，给可操作提示（产物靠 run_cross_ab_loop.sh 逐步 pull 才出现）
    if not os.path.isdir(a.board):
        raise SystemExit(f"目录不存在: {a.board}（先跑 deploy/run_cross_ab_loop.sh 拉回 step*.f32）")
    prot = load_prot(a.ids)

    out = {}
    n_skipped = 0
    # 部分结果保护(#71)：中途异常（fromfile 半截文件等）也把已算好的 out 落盘
    try:
        step_re = step_filter(a.board_pre)
        for f in sorted(os.listdir(a.board)):
            if not step_re.match(f):
                n_skipped += 1
                continue
            stem = f[len(a.board_pre):-4]   # step00N（剥板端前缀与 .f32）
            bp = os.path.join(a.board, f)
            hp = os.path.join(a.board, f"{a.bf16_pre}_{stem}{a.bf16_suf}.f32")
            if not os.path.exists(hp):
                print(f"skip {stem}: 主机侧缺 {os.path.basename(hp)}")
                continue
            b = np.fromfile(bp, dtype=np.float32)
            h = np.fromfile(hp, dtype=np.float32)
            # #74：显式校验替代 assert（-O 下 assert 被剥离后默默算错）；
            # 词表 <1024 时 argpartition(-1024) 还会抛 ValueError。
            # 词表语义一致性（同长不同词表）无法从此处判，至少把尺寸打出来供人工核对。
            if b.shape != h.shape or b.size < 1024:
                print(f"skip {stem}: 形状/长度异常 b={b.shape} h={h.shape}"
                      f"（dump 半截或词表不符）", file=sys.stderr)
                continue
            cos = float(b @ h / (np.linalg.norm(b) * np.linalg.norm(h)))
            ab, ah = int(b.argmax()), int(h.argmax())
            tb = set(np.argpartition(b, -32)[-32:])
            th = set(np.argpartition(h, -32)[-32:])
            # KL(h||b) 在 top-1024 并集支撑上近似
            h1024 = np.argpartition(h, -1024)[-1024:]
            b1024 = np.argpartition(b, -1024)[-1024:]
            idx = np.union1d(h1024, b1024)
            inter1024 = len(set(h1024.tolist()) & set(b1024.tolist()))
            lh = h[idx] - h[idx].max(); lh = np.exp(lh); lh /= lh.sum()
            lb = b[idx] - b[idx].max(); lb = np.exp(lb); lb /= lb.sum()
            # #75：lh 侧同样夹下限；KL 可信度取决于两侧支撑重叠度，一并落盘判读
            kl = float((lh * np.log(np.clip(lh, 1e-12, None)
                                    / np.clip(lb, 1e-12, None))).sum())
            rec = {"cos": round(cos, 6), "argmax_board": ab, "argmax_bf16": ah,
                   "top32_overlap": len(tb & th), "KL": round(kl, 6),
                   "kl_support": int(idx.size), "top1024_overlap": inter1024,
                   "vocab": int(b.size),
                   "maxabs": round(float(np.abs(b - h).max()), 4),
                   "rmse": round(float(np.sqrt(((b - h) ** 2).mean())), 4), "prot": {}}
            for tid, name in prot.items():
                if tid >= b.size:
                    continue  # 协议 id 超出本 dump 词表：跳过而非 IndexError
                rec["prot"][name] = {"board": round(float(b[tid]), 3),
                                     "bf16": round(float(h[tid]), 3),
                                     "rank_board": int((b > b[tid]).sum()),
                                     "rank_bf16": int((h > h[tid]).sum())}
            out[stem] = rec
            print(f"\n== {stem} ==  cos={cos:.6f}  argmax board={ab} bf16={ah}  "
                  f"top32∩={len(tb & th)}/32  KL={kl:.4f}  maxΔ={rec['maxabs']}  "
                  f"支撑={idx.size} top1024∩={inter1024}")
            for name, d in rec["prot"].items():
                if d["rank_board"] < 200 or d["rank_bf16"] < 200:
                    print(f"  {name:<9} board {d['board']:8.3f} (#{d['rank_board']})   "
                          f"bf16 {d['bf16']:8.3f} (#{d['rank_bf16']})")
    finally:
        tag = "" if a.bf16_pre == "bf16" else f"_{a.bf16_pre}"
        path = os.path.join(a.board, f"compare_cross{tag}{a.bf16_suf}.json")
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(out, fp, ensure_ascii=False, indent=1)
        print(f"\nsaved {path}（{len(out)} 步"
              + (f"，另有 {n_skipped} 个非 stepNNN.f32 文件未参与" if n_skipped else "") + "）")
        if not out:
            print("[warn] 无任何配对产物，检查 --board 内容与 --bf16-pre/--bf16-suf 拼名",
                  file=sys.stderr)


if __name__ == "__main__":
    main()
