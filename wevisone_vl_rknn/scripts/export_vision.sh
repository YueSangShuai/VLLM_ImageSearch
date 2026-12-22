#!/usr/bin/env bash
# 视觉塔导出：WeVisOne-VL-2B → ONNX → .rknn（conda rknn env）
# 用法：conda activate rknn && bash scripts/export_vision.sh
# 注意：转换脚本借用 web_vllm_rknn 的 rknn-llm 仓库（同一份工具链，勿重复 clone）
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEMO="$HERE/../web_vllm_rknn/rknn-llm/examples/multimodal_model_demo"
MODEL="$HERE/models/WeVisOne-VL-2B"
export PYTHONNOUSERSITE=1

[ -d "$MODEL" ] || { echo "先跑 scripts/download_model.sh"; exit 1; }

# transformers 4.57 读不了 5.x schema 的 rope/extra_special_tokens，用兼容目录（实测 2026-12-15）
bash "$HERE/scripts/make_compat_dir.sh"
MODEL="$HERE/models/WeVisOne-VL-2B-compat457"

cd "$DEMO"
# ⚠️ ONNX 输出路径由 model_name 硬编码（onnx/qwen3-vl_vision.onnx），与基座重名：
#    先把别人的旧产物挪走保护，再导出（2026-12-15 曾因此覆盖过基座 ONNX 中间产物）
# 注：短路的 [ -e X ] && mv 在 set -e 下不会击穿（bash 对 && 列表的非末命令豁免 errexit，
# 实测验证），评审「脚本在此退出」不实；但依赖该豁免脆弱，改显式 if 更自明。
if [ -e onnx/qwen3-vl_vision.onnx ]; then
  mv onnx/qwen3-vl_vision.onnx onnx/qwen3-vl_vision.onnx.foreign
fi
# 1) ONNX（fp32, opset15; 架构同名，直接走 qwen3-vl 分支）
python export/export_vision.py \
  --path="$MODEL" --model_name=qwen3-vl --height=448 --width=448
# 改名隔离
mv onnx/qwen3-vl_vision.onnx onnx/wevisone_vl_vision.onnx

# 2) ONNX → RKNN（注意是连字符 --target-platform，脚本作者没收下划线版）
python export/export_vision_rknn.py \
  --path=onnx/wevisone_vl_vision.onnx --model_name=qwen3-vl \
  --target-platform rk3588 --height=448 --width=448

OUT=$(ls -t rknn/*.rknn | head -1)
mv "$OUT" "$HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
echo "产物: $HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
echo "下一步 CPU 仿真对拍: cd $DEMO && python infer.py --target onnx / --target rknn （见其 README）"
