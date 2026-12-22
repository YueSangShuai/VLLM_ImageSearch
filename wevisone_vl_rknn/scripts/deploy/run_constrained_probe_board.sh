#!/bin/bash
# 板端约束解码 spike：mode2 回调 return1 暂停 + token 注入续推，治 box->point 截断。
# 用法：run_constrained_probe_board.sh <key>   （key = probe_emb/<key>.f32）
set -uo pipefail
KEY="${1:?usage: $0 <key, e.g. 04>}"
T=/home/pi/wevisone_test
OUT="$T/constraint_out/${KEY}"
LOG="$OUT/console.log"
mkdir -p "$OUT"

# 内存互斥：线上服务不关，探针必被 OOM（整机假死老账）
pkill -x web_vllm_rknn || true
sleep 3

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
timeout 600 python3 -u "$T/rkllm_constrained_probe.py" \
  --model "$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
  --emb "$T/probe_emb/${KEY}.f32" \
  --ids "$T/protocol_ids.json" \
  --outdir "$OUT"
RC=$?
echo "probe rc=$RC"

flock -u 9 2>/dev/null || true   # 本脚本未 exec 9>，仅防继承自父进程的锁
# #82：与 smoke/loop 同款绝对路径；set -uo 下失败不退出，必须显式判退出码，
# 否则 pkill 过的线上服务没拉起还打 DONE，服务默默下线。
bash /home/web_vllm_rknn/start_svc_board.sh \
  || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo "DONE rc=$RC out=$OUT"