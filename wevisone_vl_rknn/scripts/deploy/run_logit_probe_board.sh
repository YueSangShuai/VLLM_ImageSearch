#!/bin/bash
# 板端 rkllm logits 探针：复现截断 + 抓每步 logits。用法：run_logit_probe_board.sh <key> [modes]
# 例：run_logit_probe_board.sh 04 0   （仅 GENERATE 复现）；run_logit_probe_board.sh 04 0,2
set -uo pipefail
KEY="${1:?usage: $0 <key> [modes, e.g. 0,2]}"
MODES="${2:-0,2}"
T=/home/pi/wevisone_test
LOG="$T/probe_out/${KEY}_console.log"
mkdir -p "$T/probe_out/${KEY}"

# 内存互斥：线上服务不关，探针必被 OOM（表现为整机假死，见 [[web-vllm-rknn]] 记忆）
pkill -x web_vllm_rknn || true
sleep 3

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
python3 -u "$T/rkllm_logit_probe.py" \
  --model "$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
  --emb "$T/probe_emb/${KEY}.f32" \
  --outdir "$T/probe_out/${KEY}" \
  --modes "$MODES" > "$LOG" 2>&1
RC=$?
echo "probe rc=$RC"

flock -u 9 2>/dev/null || true
bash start_svc_board.sh
echo "DONE rc=$RC log=$LOG"
