# -*- coding: utf-8 -*-
"""训练 json -> 属性短 query 变体内联版（data/json_mars_zh_attr/）。

每个条目加 `captions = [长描述原文, 属性短query变体 x K]`，build_index 原生把
captions 列表展开成共享同一 img_pos/id 的多正例 pair（CUHK 一图多描述同路径），
train/dataset/loss 零改动。长描述原文必须调 build_index 取（逐行 strip + 空格
join 的规范形），保证与无前缀基线逐字同口径。

- MARS_* 两个 json 属性歧义高（top1 组合占 13%），按属性组合降采样（每组合
  最多 --mars-cap 条参与变体生成），其余条目原样（仅长描述）；
- SYNTH/PAB 属性全 -1，自动无变体；
- 变体由 seed 决定并冻结落盘（_meta.json 记 seed/词表哈希/条目数），训练期
  不重新生成；改 seed/词表 = 出新缓存。

例：
  python tools/make_attr_json.py --config configs/mars_zh_attr.yaml          # 全量
  python tools/make_attr_json.py --limit 200 --out-dir /tmp/json_attr_smoke  # 冒烟
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import abspath, load_config, load_entries
from data.attr_query import (downsample_by_attrs, load_lexicon, span_queries,
                             variant_queries)
from data.dataset import entry_captions

MARS_PREFIX = "MARS_"          # 高歧义库：按属性组合降采样
K_DEFAULT = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mars_zh_attr.yaml")
    ap.add_argument("--out-dir", default=None, help="默认 cfg data.json_dir_attr")
    ap.add_argument("--k", type=int, default=K_DEFAULT, help="每条目属性变体数")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--mars-cap", type=int, default=100, help="MARS 每属性组合保留条数")
    ap.add_argument("--span-k", type=int, default=0,
                    help="每条目追加的长描述子句 span 数（0=关；v2 建议 1~2，全库生效不限 MARS）")
    ap.add_argument("--limit", type=int, default=0, help="每 json 只处理前 N 条（冒烟）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]
    json_dir = abspath(dcfg["json_dir"])
    out_dir = abspath(args.out_dir or dcfg["json_dir_attr"])
    os.makedirs(out_dir, exist_ok=True)
    lex = load_lexicon()
    rng = random.Random(args.seed)

    names = dcfg["train_jsons"]
    names = names if isinstance(names, list) else [names]
    lex_path = os.path.join(os.path.dirname(os.path.dirname(abspath(__file__))),
                            "configs", "attr_lexicon.yaml")
    with open(lex_path, "rb") as _lex:  # 句柄须释放(异常路径也要关)，哈希输入即词表内容
        lexicon_sha = hashlib.sha1(_lex.read()).hexdigest()[:12]
    meta = {"seed": args.seed, "k": args.k, "span_k": args.span_k, "mars_cap": args.mars_cap,
            "lexicon_sha": lexicon_sha,
            "files": {}}

    for name in names:
        src = os.path.join(json_dir, name)
        entries = load_entries([src])
        if args.limit:
            entries = entries[:args.limit]
        allowed = None
        if name.startswith(MARS_PREFIX):
            allowed = downsample_by_attrs(entries, cap_per_combo=args.mars_cap)

        out, n_var, n_span = [], 0, 0
        for i, e in enumerate(entries):
            e2 = dict(e)
            caps = entry_captions(e)      # 长描述原文（build_index 规范形，共用函数）
            if args.span_k:               # span 只从长描述切；全库生效（SYNTH/PAB 也受益）
                sp = span_queries(" ".join(caps), rng, k=args.span_k)
                caps = caps + sp
                n_span += len(sp)
            if allowed is None or i in allowed:
                vs = variant_queries(e, lex, rng, k=args.k)
                caps = caps + vs
                n_var += len(vs)
            e2["captions"] = caps
            out.append(e2)
        dst = os.path.join(out_dir, name)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        meta["files"][name] = {"entries": len(out), "attr_variants": n_var,
                               "spans": n_span}
        print(f"{name}: 条目 {len(out)}  属性变体 {n_var}  span {n_span}")

    with open(os.path.join(out_dir, "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"-> {out_dir}（_meta.json 已写，变体已冻结）")


if __name__ == "__main__":
    main()
