#!/usr/bin/env bash
# MARS 中文大库全链路 = 提取 + 训练评测，即依次调用两个分段脚本；
# 想分两步控制就单独跑：
#   bash scripts/extract_mars_zh.sh all    # 图像转换 + 文本提取（幂等可断跑）
#   bash scripts/train_mars_zh.sh          # 训练 + 评测（缺缓存会提示先提取）
set -e
cd "$(dirname "$0")/.."
bash scripts/extract_mars_zh.sh all
exec bash scripts/train_mars_zh.sh
