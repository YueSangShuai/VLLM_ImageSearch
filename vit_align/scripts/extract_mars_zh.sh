#!/usr/bin/env bash
# MARS 中文大库特征提取（split/缓存名与 configs/mars_zh.yaml 对应），只提取、不训练。
# 用法: bash scripts/extract_mars_zh.sh text    # BGE 文本向量（默认；train ~30min + test ~5min）
#       bash scripts/extract_mars_zh.sh image   # 图像向量：复用 qwen_classifer 旧缓存转换（~40-60min）
#       bash scripts/extract_mars_zh.sh all     # 先 image 后 text
#       bash scripts/extract_mars_zh.sh attr    # 属性短 query：内联训练 json + 全量文本(mtrain_at) + test 短query缓存
# 全程幂等：.done / 分块已存在即跳过，中断重跑同命令续上。
# （不复用旧缓存时才需要 tools/extract_image_feats.py 从视觉塔硬提，要几天）
set -uo pipefail
PY=${PY:-/home/yuesang/miniconda3/envs/llama/bin/python}
export CUDA_VISIBLE_DEVICES=${GPU:-6}
cd "$(dirname "$0")/.."
CFG=configs/mars_zh.yaml
LOG=logs/extract_mars_zh.log; mkdir -p logs
J=data/json_mars_zh
TRAIN="$J/SYNTH_train_zh.json $J/MARS_val_zh.json $J/MARS_train_zh.json $J/PAB_val_zh.json $J/PAB_train_zh.json $J/PA100K_train_zh.json $J/19w_train_zh.json $J/T4V1_train_zh.json $J/T4V2_train_zh.json"
TEST="$J/PA100K_test_zh.json $J/PA100K_val_zh.json $J/19w_val_zh.json $J/T4V1_val_zh.json"
MODE=${1:-text}

run() { echo "== $(date '+%m-%d %H:%M') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "!! 失败: $*" | tee -a "$LOG"; exit 1; }; }

if [[ "$MODE" == all || "$MODE" == image ]]; then
  [ -f cache/mtrain_i.done ] || run "$PY" tools/convert_qwen_cache.py train
  [ -f cache/mtest_i.done ]  || run "$PY" tools/convert_qwen_cache.py test
fi
if [[ "$MODE" == all || "$MODE" == text ]]; then
  # 注意 mtest_t_q_* 不与 mtest_t_c* 冲突（build_index 会重读 635万 txt，一次几分钟）
  [ -z "$(ls cache/mtrain_t_c*.pt 2>/dev/null)" ]  && run "$PY" tools/extract_text_feats.py --config $CFG --json $TRAIN --name mtrain_t --batch-size 512
  [ -z "$(ls cache/mtest_t_c*.pt  2>/dev/null)" ]  && run "$PY" tools/extract_text_feats.py --config $CFG --json $TEST  --name mtest_t --batch-size 512
  [ -z "$(ls cache/mtest_t_q_c*.pt 2>/dev/null)" ] && run "$PY" tools/extract_text_feats.py --config $CFG --json $TEST  --name mtest_t_q --prefix --batch-size 512
fi
CFG_ATTR=configs/mars_zh_attr.yaml
JA=data/json_mars_zh_attr
TRAIN_ATTR="$JA/SYNTH_train_zh.json $JA/MARS_val_zh.json $JA/MARS_train_zh.json $JA/PAB_val_zh.json $JA/PAB_train_zh.json $JA/PA100K_train_zh.json $JA/19w_train_zh.json $JA/T4V1_train_zh.json $JA/T4V2_train_zh.json"
if [[ "$MODE" == attr ]]; then
  # 属性短 query 全链路（幂等）：内联 json -> 全量文本缓存 mtrain_at（captions 展开~13.5M）
  #                     -> test 短 query 缓存 mtest_a / mtest_aq（上线短查询口径，与 t 系命名隔离）
  [ -f "$JA/_meta.json" ] || run "$PY" tools/make_attr_json.py --config $CFG_ATTR
  [ -f cache/mtrain_at.done ] || {
    run "$PY" tools/extract_text_feats.py --config $CFG_ATTR --json $TRAIN_ATTR --name mtrain_at --batch-size 512
    touch cache/mtrain_at.done; }
  [ -f cache/mtest_a.done ] || {
    run "$PY" tools/extract_attr_query.py --config $CFG_ATTR --name mtest_a
    run "$PY" tools/extract_attr_query.py --config $CFG_ATTR --name mtest_aq --prefix
    touch cache/mtest_a.done; }
fi
echo "== 提取完成 ($MODE) $(date '+%m-%d %H:%M')" | tee -a "$LOG"
