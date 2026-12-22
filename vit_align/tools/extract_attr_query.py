# -*- coding: utf-8 -*-
"""test split 属性短 query 缓存（上线短查询口径的离线预演）。

对每个 test 条目生成 1 条 canon 属性 query（全属性、词表序、无随机——口径
跨实验可比），BGE 提取后存 cache/{name}_c0_nN.pt（与 extract_text_feats 同
格式），额外记 entry_pos（int32，行 -> test 图像缓存行号）：可生成 query 的
条目会被跳过一部分（正属性<2），布局自描述、eval 端不需要猜对齐。

短 query 绝对值受属性组合共享的检索硬上限约束（127k 里 distinct 串仅 ~33k），
只做实验间相对比较；上线代理主指标仍是加前缀长描述 t2i。

例：
  python tools/extract_attr_query.py --config configs/mars_zh_attr.yaml --name mtest_a
  python tools/extract_attr_query.py --config configs/mars_zh_attr.yaml --name mtest_aq --prefix
"""
import argparse
import glob
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import abspath, load_config, load_entries
from core.text import BGETextTower
from data.attr_query import canon_query, load_lexicon, span_queries
from data.dataset import entry_captions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mars_zh_attr.yaml")
    ap.add_argument("--name", required=True,
                    help="缓存前缀，如 mtest_a / mtest_aq / mtest_s / mtest_sq")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--prefix", action="store_true", help="加生产 query 前缀（上线口径）")
    ap.add_argument("--mode", choices=["canon", "span"], default="canon",
                    help="canon=全属性罗列（词表内）；span=长描述切子句（词表外，"
                         "每条目按 seed 确定性取 1 句，是上线短查询的真实代理尺子）")
    ap.add_argument("--seed", type=int, default=20261127, help="span 模式取句种子")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["text"]
    json_dir = abspath(cfg["data"]["json_dir"])
    names = cfg["data"]["test_jsons"]
    names = names if isinstance(names, list) else [names]
    lex = load_lexicon()

    pfx = tcfg["query_prefix"] if args.prefix else ""
    texts, ids, entry_pos = [], [], []
    img_rows = 0
    for fi, name in enumerate(names):
        entries = load_entries([os.path.join(json_dir, name)])   # canon 只用属性列，免读 txt
        for i, e in enumerate(entries):
            if args.mode == "span":
                # 每条目确定性取 1 句（seed+文件序+条目序，跨实验可复现）
                # entry_captions 未内联时逐条 open(text_path)，缺文件裸抛 FileNotFoundError
                # 且循环内堆栈看不出是哪个 json/哪条——补 name/i 上下文后重抛（#48）。
                try:
                    cap = " ".join(entry_captions(e))
                except FileNotFoundError as ex:
                    raise SystemExit(
                        f"{name} 第 {i} 条 (id={e.get('id')}) 描述文件缺失: "
                        f"{e.get('text_path')!r}") from ex
                got = span_queries(cap, random.Random(args.seed * 1000 + fi * 10**7 + i), k=1)
                q = got[0] if got else None
            else:
                q = canon_query(e, lex)
            if q is None:
                continue
            texts.append(pfx + q)        # 前缀必须在去重/编码之前加（否则 feats 无前缀）
            ids.append(int(e["id"]))
            entry_pos.append(img_rows + i)
        img_rows += len(entries)
        print(f"{name}: 条目 {len(entries)}  累计 query {len(texts)}")

    # 去重编码再 scatter（127k 条 distinct 串约 1/4，省 BGE 时间；缓存仍逐条存）
    uniq, rows = {}, []
    for t in texts:
        r = uniq.get(t)
        if r is None:
            r = uniq[t] = len(uniq)
        rows.append(r)
    print(f"query {len(texts)} -> 去重 {len(uniq)}  prefix={args.prefix}")

    tower = BGETextTower(model_path=tcfg["model_path"],
                         max_length=int(tcfg["max_length"]))
    emb = tower.encode(list(uniq), batch_size=args.batch_size)[
        torch.tensor(rows, dtype=torch.long)]

    full = texts
    cache_dir = abspath(args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    # mode 编入文件名：canon/span 行数与内容都不同却曾共用 {name}_c0_nN.pt，先跑一种再跑另一种
    # 直接互相覆盖、train_mars_zh.sh 的 glob 无从分辨（#45/#47）。canon 保持原名兼容现有接线
    # （train 用 mtest_a_c* / mtest_aq_c* 探测），仅非 canon 加 _{mode} 后缀。
    suffix = "" if args.mode == "canon" else f"_{args.mode}"
    base = f"{args.name}{suffix}"
    # 清同口径旧分片：换 config/seed/mode 重跑后新 _nN 变、旧 _nM 残留会被 `ls {name}_c*.pt`
    # 一并命中，eval_attr 把两份不同口径 query 拼起来算出「看着正常却全错」且绕过 entry_pos
    # 越界校验的假指标（#46）。本工具恒写单分片 _c0，先删同 base 旧片再落盘。
    for old in glob.glob(os.path.join(cache_dir, f"{base}_c*.pt")):
        os.remove(old)
    out = os.path.join(cache_dir, f"{base}_c0_n{len(full)}.pt")
    tmp = out + ".tmp"
    # meta 记 mode 与入口 test_jsons 名/顺序：span 覆盖 canon 之类可事后审计；#44 让 eval/日志
    # 能发现「attr 配置 test_jsons 与建 mtest_i 的 mars_zh.yaml 不同步」导致的 entry_pos 整体偏移。
    torch.save({"feats": emb.half(), "ids": torch.tensor(ids, dtype=torch.long),
                "texts": full, "entry_pos": torch.tensor(entry_pos, dtype=torch.int32),
                "model": tcfg["model_path"], "prefix": bool(args.prefix),
                "mode": args.mode, "test_jsons": names,
                "max_length": int(tcfg["max_length"])}, tmp)
    os.replace(tmp, out)
    print(f"wrote {out}  shape={tuple(emb.shape)}  mode={args.mode}")


if __name__ == "__main__":
    main()
