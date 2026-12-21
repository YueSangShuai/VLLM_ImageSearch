#!/usr/bin/env python
"""Qwen3-Reranker-0.6B → RKLLM w16a16（诊断用：分离「解码路径」与「量化」误差，2026-12-17）。

问题：v2 w8a8 vs host bf16 仍有 |ΔP| mean 0.033。这误差到底是
  (a) w8a8 量化本身，还是
  (b) rkllm 板端的解码/打分路径（chat template 内部处理 / 末位 logits / softmax）？
方法：导 w16a16（权重&激活都 16 位，量化误差≈0），用与 v2 完全相同的 rkllm 参数，
走同一板端 rerank_bench（同一 rr_ab_tokens.txt、同 GET_LOGITS softmax）。
  - 若 w16a16 ≈ host bf16（Δ≈0.005）→ 解码路径清白，残留是量化，用户「解码问题」假设不成立。
  - 若 w16a16 也 Δ≈0.03 → 误差在 rkllm 解码路径，量化无辜，用户假设成立。
w16a16 不做激活量化 → 校准集无意义，dataset=None（顺带排除校准混淆）。

用法：mkdir -p /tmp/rkllm_run_rr_v3 && cd /tmp/rkllm_run_rr_v3 && \
      <rkllm-env-python> export_reranker_v3_w16a16.py
"""
import os

from rkllm.api import RKLLM

MODEL = "/data/yuesang/LLM/FG-CLIP/models/.ms_cache/models/Qwen--Qwen3-Reranker-0.6B/snapshots/master"
OUT = "/data/yuesang/LLM/FG-CLIP/structbert_npu/rkllm/qwen3-reranker-0.6b_w16a16_rk3588.rkllm"


def main():
    llm = RKLLM()
    assert llm.load_huggingface(model=MODEL, device="cpu") == 0, "load 失败"
    # do_quantization=False → RKLLM 原生 16 位（w16a16），量化误差≈0
    ret = llm.build(do_quantization=False, optimization_level=1,
                    quantized_dtype="w16a16", quantized_algorithm="normal",
                    target_platform="rk3588", num_npu_core=3,
                    extra_qparams=None, dataset=None,
                    max_context=512)
    assert ret == 0, f"build 失败 ret={ret}"
    assert llm.export_rkllm(OUT) == 0, "export 失败"
    print("DONE:", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
