#!/usr/bin/env bash
# 语言塔导出：WeVisOne-VL-2B → fp16 .rkllm（do_quantization=False，对照组）
# 目的：定位 w8a8 的三类格式退化（point 截断/词汤/拒识丢失）是否量化所致。
# 用法：conda activate rkllm && bash scripts/export_rkllm_fp16.sh
# 注意：与 export_rkllm.sh 同套路（/tmp ext4 干活）；不量化则不需要校准集。
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export HERE
export PYTHONNOUSERSITE=1

WORK=/tmp/wevisone_rkllm_fp16_work
mkdir -p "$WORK"
cd "$WORK"
# 后续 mkdir -p rkllm 等相对目标落错目录会静默产出错位产物——断言确认已切入
[ "$(pwd)" = "$WORK" ] || { echo "cd $WORK 失败 (实际 $(pwd))" >&2; exit 1; }
mkdir -p rkllm

"${PYTHON:-python}" - <<'PY'
from rkllm.api import RKLLM
import os
modelpath = os.environ["HERE"] + "/models/WeVisOne-VL-2B"
llm = RKLLM()
ret = llm.load_huggingface(model=modelpath, device="cpu")
assert ret == 0, f"load failed {ret}"
# fp16：不量化、无校准集、无 extra_qparams
ret = llm.build(do_quantization=False, optimization_level=1,
                target_platform="rk3588", num_npu_core=3)
assert ret == 0, f"build failed {ret}"
ret = llm.export_rkllm("rkllm/wevisone-vl-2b_fp16_rk3588.rkllm")
assert ret == 0, f"export failed {ret}"
print("OK")
PY

OUT=rkllm/wevisone-vl-2b_fp16_rk3588.rkllm
[ -f "$OUT" ] || { echo "找不到产物 $OUT"; exit 1; }
mv "$OUT" "$HERE/artifacts/wevisone-vl-2b_fp16_rk3588.rkllm"
ls -l "$HERE/artifacts/wevisone-vl-2b_fp16_rk3588.rkllm"
echo "产物: $HERE/artifacts/wevisone-vl-2b_fp16_rk3588.rkllm"
