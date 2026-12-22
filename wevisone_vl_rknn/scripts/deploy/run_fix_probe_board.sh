#!/bin/bash
# 2026-12-18 实验 A/B 板端 runner（rkllm_logit_probe.py 的镜像标记 / chat template 选项）。
# env:
#   IMGS=spec|old    spec=HF 特殊 token（<|vision_start|>/<|vision_end|>/<|image_pad|>）(默认)
#                    old=原来的文本串（" vision_start" 等，对照组）
#   OUTNAME=...      probe_out 子目录名（默认 fix_<key>）
#   MODE=2 MAXNEW=8 DUMP=""   透传 probe 参数（DUMP=0,1 等）
#   TMPL=1           调 rkllm_set_chat_template 设 WeVisOne HF 等价模板（实验 A）
#   RKLLM_LOG_LEVEL  默认 2（打 Prompt text/Prompt tokens 对账）
#   MODEL=...        .rkllm 路径（默认 fp16）
# 用法：run_fix_probe_board.sh <key>
set -uo pipefail
KEY="${1:?usage: $0 <key>}"
T=/home/pi/wevisone_test
OUT="$T/probe_out/${OUTNAME:-fix_${KEY}}"
LOG="$OUT/console.log"
mkdir -p "$OUT"

if [ "${IMGS:-spec}" = spec ]; then
  A_START='<|vision_start|>'; A_END='<|vision_end|>'; A_CONTENT='<|image_pad|>'
else
  A_START=' vision_start'; A_END=' vision_end'; A_CONTENT=' vision'
fi
TARGS=()
if [ "${TMPL:-0}" = 1 ]; then
  TARGS=(--tmpl-sys "" --tmpl-pre $'<|im_start|>user\n' --tmpl-post $'<|im_end|>\n<|im_start|>assistant\n')
fi
DARGS=()
if [ -n "${DUMP:-}" ]; then DARGS=(--dump-steps "$DUMP"); fi

pkill -x web_vllm_rknn || true
sleep 2

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
export RKLLM_LOG_LEVEL="${RKLLM_LOG_LEVEL:-2}"
python3 -u "$T/rkllm_logit_probe.py" \
  --model "${MODEL:-$T/wevisone-vl-2b_fp16_rk3588.rkllm}" \
  --emb "$T/probe_emb/${KEY}.f32" \
  --outdir "$OUT" \
  --modes "${MODE:-2}" \
  --max-new "${MAXNEW:-8}" \
  --img-start "$A_START" --img-end "$A_END" --img-content "$A_CONTENT" \
  ${TARGS[@]+"${TARGS[@]}"} ${DARGS[@]+"${DARGS[@]}"} > "$LOG" 2>&1
RC=$?
echo "probe rc=$RC"
grep -a "Prompt text\|Prompt tokens\|Prefill\|chat_template\|chat template" "$LOG" | head -8
ls -la "$OUT"/*.f32 2>/dev/null || true
echo DONE
