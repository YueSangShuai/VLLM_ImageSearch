#!/usr/bin/env bash
# 下载 tencent/WeVisOne-VL-2B → models/WeVisOne-VL-2B/
# 注意：用 llama env 的 hf CLI（Qwen env 的 CLI 坏；hub>=1.x 后 huggingface-cli 已废弃，用 hf download）
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_ENDPOINT=https://hf-mirror.com
CLI=/home/yuesang/miniconda3/envs/llama/bin/hf

if [ -s models/WeVisOne-VL-2B/model.safetensors ]; then
  echo "已存在 models/WeVisOne-VL-2B/，跳过下载"
  exit 0
fi

"$CLI" download tencent/WeVisOne-VL-2B \
  --local-dir models/WeVisOne-VL-2B

echo "OK:"; ls -l models/WeVisOne-VL-2B
