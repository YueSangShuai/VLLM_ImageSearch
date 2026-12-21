#!/usr/bin/env bash
# 语言塔导出：WeVisOne-VL-2B → w8a8 .rkllm（conda rkllm env）
# 用法：conda activate rkllm && bash scripts/export_rkllm.sh
# 实测注意（2026-12-15）：
#   1) CWD 必须在 ext4（xfs 会误报空间不足）→ 本脚本去 /tmp/wevisone_rkllm_work 干活
#   2) rkllm-toolkit 无 --lora，只能喂完整权重（WeVisOne 发布即完整权重，天然满足）
#   3) 校准文件：export_rkllm.py 读相对路径 data/inputs.json，需由 llm_inputs.json 软链而来
#   4) export_rkllm.py 的 --savepath 参数是摆设（代码没用），产物固定落在 CWD 的 rkllm/<basename>_w8a8_rk3588.rkllm
#   5) 原模型目录直接用，无需 compat 改写（5.8 认得新版 schema）
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEMO="$HERE/../web_vllm_rknn/rknn-llm/examples/multimodal_model_demo"
export PYTHONNOUSERSITE=1

WORK=/tmp/wevisone_rkllm_work
mkdir -p "$WORK/data"
cd "$WORK"
# 后续 cp 的目标是相对路径，落错目录会产出错位校准集却毫无提示——断言确认已切入
[ "$(pwd)" = "$WORK" ] || { echo "cd $WORK 失败 (实际 $(pwd))" >&2; exit 1; }

# 校准集 = json 索引 + pickle 样本目录，缺一报 No such file or directory: .../sample_0
cp -r "$HERE/data/llm_inputs" data/llm_inputs
cp "$HERE/data/llm_inputs.json" data/llm_inputs.json
ln -sf llm_inputs.json data/inputs.json

python "$DEMO/export/export_rkllm.py" \
  --path="$HERE/models/WeVisOne-VL-2B" \
  --target-platform rk3588 \
  --num_npu_core 3 \
  --quantized_dtype w8a8 \
  --device cpu

OUT=rkllm/wevisone-vl-2b_w8a8_rk3588.rkllm
[ -f "$OUT" ] || { echo "找不到产物 $OUT（rkllm-toolkit 命名可能不同，看 $OUT 同级目录）"; exit 1; }
mv "$OUT" "$HERE/artifacts/wevisone-vl-2b_w8a8_rk3588.rkllm"
echo "产物: $HERE/artifacts/wevisone-vl-2b_w8a8_rk3588.rkllm"
