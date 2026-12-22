# -*- coding: utf-8 -*-
"""attr_query.py 自测（评审报告 858 #37）。

attr_query 直接决定训练样本与评测口径，历史上仅靠人工抽样背书、静默劣化难察觉。
本文件是纯逻辑自测（不依赖 torch / 不读大 json），钉住关键不变式，尤其 #38 的
变体随机降属性。仓库无 pytest 约定，故用裸 assert + `__main__`，可直接运行：

    python vit_align/tests/test_attr_query.py

用带 torch 的 env（llama）或任意有 pyyaml 的 python 皆可（本模块仅 import yaml）。
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import attr_query as A  # noqa: E402

LEX = A.load_lexicon()
# 取词表内、非性别/年龄的真实 key 作正属性，避免依赖外部 json
ATTR_KEYS = [k for k in LEX if k not in A.GENDER_AGE_KEYS]


def _entry(n_attr, female="1"):
    e = {k: "1" for k in ATTR_KEYS[:n_attr]}
    if female is not None:
        e["Female"] = female
        e["Age18-60"] = "1"
    return e


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_pos_attrs_order_and_skip():
    e = _entry(6)
    e["Female"] = "1"
    pa = A.pos_attrs(e, LEX)
    # 顺序 = 词表迭代序（canon 子句序），且性别/年龄列不进子句
    lex_order = [k for k in LEX if k not in A.GENDER_AGE_KEYS and k in e and e[k] == "1"]
    check(pa == [LEX[k] for k in lex_order], "pos_attrs 未按词表序 / 混入性别年龄列")
    check("女性" not in "".join(pa) and "Female" not in pa, "性别列泄漏进属性子句")


def test_canon_query_threshold():
    check(A.canon_query(_entry(1), LEX) is None, "正属性<2 应返回 None")
    check(A.canon_query(_entry(2), LEX) is not None, "正属性=2 应可生成")
    q = A.canon_query(_entry(5, female="1"), LEX)
    check(q.startswith("一名") and q.endswith("。"), f"canon 句式异常: {q}")
    check("行人" in q[:8], f"canon 主语应含『行人』: {q}")


def test_variant_random_keeps_ratio_and_drops():
    """#38 守卫：保留个数须真正随机且满足 >=keep_ratio、能出现 <全量 的降属性。"""
    e = _entry(10)
    pa_len = len(A.pos_attrs(e, LEX))
    check(pa_len == 10, "构造的 10 正属性未被识别")
    lo_bound = 6  # ceil(10*0.6)=6, max(2,6)=6
    counts = set()
    for s in range(400):
        for q in A.variant_queries(e, LEX, random.Random(s), keep_ratio=0.6, min_keep=2):
            n = q.count("，")  # 每个属性前导一个「，」
            counts.add(n)
    check(min(counts) >= lo_bound, f"保留数下界应>=ceil(10*.6)={lo_bound}，实得 {min(counts)}")
    check(min(counts) < pa_len, "变体恒等于全量属性 → 随机降属性失效(#38 回归)")
    check(max(counts) == pa_len, "变体上限应可达全量")


def test_variant_below_min_returns_empty():
    check(A.variant_queries(_entry(1), LEX, random.Random(0)) == [], "正属性不足应返回 []")
    # min_keep 抬高门槛
    check(A.variant_queries(_entry(2), LEX, random.Random(0), min_keep=3) == [],
          "len(pa)<min_keep 应返回 []")


def test_attr_combo_key_extras():
    e = _entry(3)
    e.update(hair_length="2", image_path="/x.jpg", id="7", text_path="/t.txt")
    key = A.attr_combo_key(e)
    # 期望指纹只含：3 个属性列 + Female + Age18-60（均不在 NON_ATTR_KEYS），
    # 排除 hair_length 及 NON_ATTR_KEYS(image_path/id/text_path)
    expected_cols = [k for k in e
                     if k not in A.NON_ATTR_KEYS and k != "hair_length"]
    check(len(key) == len(expected_cols),
          f"指纹列数 {len(key)} != 非排除列数 {len(expected_cols)}")
    check("/x.jpg" not in key and "/t.txt" not in key and "7" not in key,
          "路径/id 列漏进指纹")
    # hair_length 值为 "2" 且被排除：把 hair_length 设成唯一值再验
    e2 = dict(e); e2["hair_length"] = "ZZZ_UNIQUE"
    check("ZZZ_UNIQUE" not in A.attr_combo_key(e2), "hair_length 应被排除出指纹")


def test_downsample_admission_and_cap():
    entries = [_entry(3) for _ in range(250)]            # 同组合 250 条
    entries.append(_entry(1))                             # 不可生成(<2 正属性)
    keep = A.downsample_by_attrs(entries, cap_per_combo=100)
    check(249 not in keep, "正属性<2 的条目不应准入(#3 口径)")
    same_combo = {i for i in keep if i < 250}
    check(len(same_combo) == 100, f"同组合应按 cap 截断到 100，实得 {len(same_combo)}")


def test_span_basic():
    cap = "一名穿红色上衣的中年男性，背着黑色双肩包，背景是街道和商店橱窗。"
    cands = A.span_candidates(cap)
    check(any("红色上衣" in c for c in cands), "人物子句应保留")
    check(all(not ("背景" in c and "商店" in c) for c in cands), "纯背景错位子句应被丢弃")
    rng = random.Random(0)
    q = A.span_queries(cap, rng, k=2)
    check(len(q) >= 1, "span_queries 应至少产出 1 条")
    # 纯背景、无人物视觉词/穿着动词 → 0 候选 → 空
    check(A.span_candidates("背景是街道和商店橱窗。") == [], "纯背景句应 0 候选")
    check(A.span_queries("背景是街道和商店橱窗。", rng, k=2) == [], "0 候选应返回空")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"ALL {len(tests)} attr_query TESTS PASS")


if __name__ == "__main__":
    main()
