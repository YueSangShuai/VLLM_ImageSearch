#!/usr/bin/env bash
# 下载 tencent/WeVisOne-VL-2B → models/WeVisOne-VL-2B/
# 注意：用 llama env 的 hf CLI（Qwen env 的 CLI 坏；hub>=1.x 后 huggingface-cli 已废弃，用 hf download）
set -euo pipefail
cd "$(dirname "$0")/.."

export HF_ENDPOINT=https://hf-mirror.com
# #193：默认仍指 llama env，但可 CLI= 覆盖；缺失时报可读错误而非 set -e 下裸 127
CLI="${CLI:-$(command -v hf 2>/dev/null || echo /home/yuesang/miniconda3/envs/llama/bin/hf)}"
[ -x "$CLI" ] || { echo "找不到 hf CLI（可用 CLI=/path/to/hf 覆盖；推荐 llama env）" >&2; exit 1; }

# #97：只查 model.safetensors 会被半途中断的下载蒙过（4.88GB 大文件常在 safetensors
# 已落盘后断掉，tokenizer/config 缺失，下游 make_compat_dir/导出才以难定位方式失败）。
M=models/WeVisOne-VL-2B
if [ -s "$M/model.safetensors" ] && [ -s "$M/config.json" ] \
   && [ -s "$M/tokenizer.json" ] && [ -s "$M/tokenizer_config.json" ]; then
  echo "已存在 $M/（关键文件齐全），跳过下载"
  exit 0
fi

"$CLI" download tencent/WeVisOne-VL-2B \
  --local-dir models/WeVisOne-VL-2B

echo "OK:"; ls -l models/WeVisOne-VL-2B
