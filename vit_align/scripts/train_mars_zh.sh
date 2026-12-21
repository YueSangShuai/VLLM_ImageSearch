#!/usr/bin/env bash
# MARS 中文大库：训练 ProjMLP + 评测（前置：bash scripts/extract_mars_zh.sh all）
# 缓存不齐会直接报错提示先跑提取，不会再静默重提。
set -uo pipefail
PY=${PY:-/home/yuesang/miniconda3/envs/llama/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-6}
cd "$(dirname "$0")/.."
CFG=${CFG:-configs/mars_zh.yaml}       # attr 实验: CFG=configs/mars_zh_attr.yaml NAME=mars_zh_attr
NAME=${NAME:-mars_zh}                  # runs/<NAME>；不同实验用 NAME=xxx 隔离，防止互相覆盖 best.pt
LOG=${LOG:-logs/train_mars_zh.log}; mkdir -p logs

run() { echo "== $(date '+%m-%d %H:%M') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "!! 失败: $*" | tee -a "$LOG"; exit 1; }; }

# ---- 缓存完整性检查 ----
LIVE=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CFG'))['text'].get('live',False))")
for f in cache/mtrain_i.done cache/mtest_i.done; do
  [ -f "$f" ] || { echo "缺 $f —— 先跑: bash scripts/extract_mars_zh.sh image"; exit 1; }
done
if [ "$LIVE" != "True" ]; then
  TXTG=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CFG'))['train']['txt_cache'])")
  [ -n "$(ls $TXTG 2>/dev/null || ls ${TXTG}_*.pt 2>/dev/null)" ] \
    || { echo "缺文本缓存($TXTG) —— 先跑: bash scripts/extract_mars_zh.sh text（attr 配置用 attr 模式）"; exit 1; }
fi

run "$PY" train.py --config $CFG --name "$NAME"

# 评测：无前缀 + 加前缀双口径（live 模式前缀 query 现场推理，免缓存）；
# 有属性短 query 缓存时附带短query/短query+前缀两口径（短query 绝对值受属性
# 组合歧义硬上限约束，只做实验间相对比较）
ATTRS=""
[ -n "$(ls cache/mtest_a_c*.pt 2>/dev/null)" ] && ATTRS="--attr-cache cache/mtest_a_c*"
[ -n "$(ls cache/mtest_aq_c*.pt 2>/dev/null)" ] && ATTRS="$ATTRS --attr-prefix-cache cache/mtest_aq_c*"
if [ "$LIVE" = "True" ]; then
  run "$PY" eval.py --config $CFG --ckpt "runs/$NAME/best.pt" $ATTRS
else
  run "$PY" eval.py --config $CFG --ckpt "runs/$NAME/best.pt" --prefix-cache "cache/mtest_t_q_c*" $ATTRS
fi
echo "== 训练+评测完成 $(date '+%m-%d %H:%M')" | tee -a "$LOG"
