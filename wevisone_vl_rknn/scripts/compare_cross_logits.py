#!/usr/bin/env python3
"""交叉余弦对账：板端 fp16 .rkllm GET_LOGITS 全量 logits  vs  主机 bf16 同前缀 logits。
逐行（step0..N）算：余弦 / argmax 一致性 / top-k 重合 / KL(bf16||board) / 协议 token 名次与差值。
用法：
  python3 scripts/compare_cross_logits.py --prefix board_dir/bf16_step  # 自动配对 stepNNN
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROT = {152670: "<ref>", 152671: "</ref>", 152672: "<box>", 152673: "</box>",
        152674: "<point>", 152675: "</point>", 152678: "<OBJ>", 11: ",",
        151645: "EOS"}

ap = argparse.ArgumentParser()
ap.add_argument("--board", default=os.path.join(HERE, "data", "cross_ab"))
ap.add_argument("--bf16-suf", default="", help="主机侧后缀（'' 或 _pen）")
a = ap.parse_args()

out = {}
for f in sorted(os.listdir(a.board)):
    if not f.startswith("step") or not f.endswith(".f32"):
        continue
    stem = f[:-4]                       # step00N
    bp = os.path.join(a.board, f)
    hp = os.path.join(a.board, f"bf16_{stem}{a.bf16_suf}.f32")
    if not os.path.exists(hp):
        print(f"skip {stem}: 主机侧缺 {os.path.basename(hp)}")
        continue
    b = np.fromfile(bp, dtype=np.float32)
    h = np.fromfile(hp, dtype=np.float32)
    assert b.shape == h.shape, (b.shape, h.shape)
    cos = float(b @ h / (np.linalg.norm(b) * np.linalg.norm(h)))
    ab, ah = int(b.argmax()), int(h.argmax())
    tb = set(np.argpartition(b, -32)[-32:])
    th = set(np.argpartition(h, -32)[-32:])
    # KL(h||b) 在 top-1024 并集支撑上近似
    idx = np.union1d(np.argpartition(h, -1024)[-1024:],
                     np.argpartition(b, -1024)[-1024:])
    lh = h[idx] - h[idx].max(); lh = np.exp(lh); lh /= lh.sum()
    lb = b[idx] - b[idx].max(); lb = np.exp(lb); lb /= lb.sum()
    kl = float((lh * np.log(lh / np.clip(lb, 1e-12, None))).sum())
    rec = {"cos": round(cos, 6), "argmax_board": ab, "argmax_bf16": ah,
           "top32_overlap": len(tb & th), "KL": round(kl, 6),
           "maxabs": round(float(np.abs(b - h).max()), 4),
           "rmse": round(float(np.sqrt(((b - h) ** 2).mean())), 4), "prot": {}}
    for tid, name in PROT.items():
        rec["prot"][name] = {"board": round(float(b[tid]), 3),
                             "bf16": round(float(h[tid]), 3),
                             "rank_board": int((b > b[tid]).sum()),
                             "rank_bf16": int((h > h[tid]).sum())}
    out[stem] = rec
    print(f"\n== {stem} ==  cos={cos:.6f}  argmax board={ab} bf16={ah}  "
          f"top32∩={len(tb & th)}/32  KL={kl:.4f}  maxΔ={rec['maxabs']}")
    for name, d in rec["prot"].items():
        if d["rank_board"] < 200 or d["rank_bf16"] < 200:
            print(f"  {name:<9} board {d['board']:8.3f} (#{d['rank_board']})   "
                  f"bf16 {d['bf16']:8.3f} (#{d['rank_bf16']})")

path = os.path.join(a.board, f"compare_cross{a.bf16_suf}.json")
json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
print("\nsaved", path)
