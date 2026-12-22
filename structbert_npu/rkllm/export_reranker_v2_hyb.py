#!/usr/bin/env python
"""Qwen3-Reranker-0.6B → RKLLM w8a8 v2：校准集换成线上真实口径（2026-12-16）。

v1 问题：校准=~20 条裸短文本，而运行时是 110~180 token 的完整 ChatML（长描述），
激活量化范围校准在分布外 → 正例带 P 被压（NOTES 12-16：阈值翻转 4.6%、漏检 19%）。
v2 改动【只有校准集】：从 rr_ab_host.json 真实「规则×描述」对采样，拼成与线上
reranker.cpp buildChatML 逐字节同款的完整 prompt。其余参数（w8a8/normal/opt_level=1/
3核/max_context=512）与 v1 完全一致，A/B 可比。

用法：mkdir -p /tmp/rkllm_run_rr_v2 && cd /tmp/rkllm_run_rr_v2 && \
      <rkllm-env-python> export_reranker_v2.py
"""
import json
import os

from rkllm.api import RKLLM

MODEL = "/data/yuesang/LLM/FG-CLIP/models/.ms_cache/models/Qwen--Qwen3-Reranker-0.6B/snapshots/master"
PAIRS = "/data/yuesang/LLM/FG-CLIP/structbert_npu/rkllm/rr_ab_host.json"
OUT = "/data/yuesang/LLM/FG-CLIP/structbert_npu/rkllm/qwen3-reranker-0.6b_w8a8hyb50_rk3588.rkllm"

INSTRUCTION = ("Given a pedestrian rule, retrieve person descriptions that satisfy "
               "the rule. A description satisfies the rule if it contains all "
               "attributes required by the rule (extra attributes are allowed).")

IM_START = "<" + "|im_start|" + ">"
IM_END = "<" + "|im_end|" + ">"
TH_S = "<" + "|think" + ">"
TH_E = "<" + "|/think" + ">"


def build_chatml(query, document):
    s = IM_START + "system\n"
    s += ('Judge whether the Document meets the requirements based on the Query '
          'and the Instruct provided. Note that the answer can only be "yes" or "no".')
    s += IM_END + "\n"
    s += IM_START + "user\n"
    s += "<Instruct>: " + INSTRUCTION + "\n"
    s += "<Query>: " + query + "\n"
    s += "<Document>: " + document
    s += IM_END + "\n"
    s += IM_START + "assistant\n" + TH_S + "\n\n" + TH_E + "\n\n"
    return s


def main():
    # 按 (query, 分数带) 分层采样：每条规则 × 各分数带都要有，长短描述都要有，
    # 激活校准才能罩住线上真实分布。目标 ~64 条。
    rows = json.load(open(PAIRS))
    by_q = {}
    for r in rows:
        band = 0 if r["P_bf16"] < .1 else 1 if r["P_bf16"] < .5 else 2
        by_q.setdefault((r["query"], band), []).append(r)
    calib, seen_docs = [], set()
    qi = 0
    for key in sorted(by_q):
        pool = sorted(by_q[key], key=lambda r: len(r["doc"]))
        picks = [pool[0], pool[len(pool) // 2], pool[-1]] if len(pool) >= 3 else pool
        for p in picks:
            if p["doc"] in seen_docs and key[1] != 2:
                continue
            calib.append({"input": build_chatml(p["query"], p["doc"]), "target": ""})
            seen_docs.add(p["doc"])
        qi += 1
    # 去重 prompt（同 query 同 doc 只留一条）
    calib = [{"input": t, "target": ""} for t in dict.fromkeys(c["input"] for c in calib)]
    ds = os.path.join(os.getcwd(), "calib.json")
    assert os.path.dirname(os.getcwd()) == "/tmp", "必须 cd /tmp/xxx 后运行（ext4 卷）"
    with open(ds, "w") as _cf:  # 完整落盘再进 build：半写 calib.json 会被静默带入量化→产出「看着成功」的劣化模型
        json.dump(calib, _cf, ensure_ascii=False, indent=1)
        _cf.flush()
        os.fsync(_cf.fileno())
    print(f"calib samples: {len(calib)}")

    llm = RKLLM()
    assert llm.load_huggingface(model=MODEL, device="cpu") == 0, "load 失败"
    assert llm.build(do_quantization=True, optimization_level=1,
                     quantized_dtype="w8a8", quantized_algorithm="normal",
                     target_platform="rk3588", num_npu_core=3,
                     extra_qparams=None, dataset=ds, hybrid_rate=0.5,
                     max_context=512) == 0, "build 失败"
    assert llm.export_rkllm(OUT) == 0, "export 失败"
    print("DONE:", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
