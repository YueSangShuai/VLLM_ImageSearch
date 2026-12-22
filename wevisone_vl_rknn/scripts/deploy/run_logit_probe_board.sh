#!/bin/bash
# 板端 rkllm logits 探针：复现截断 + 抓每步 logits。用法：run_logit_probe_board.sh <key> [modes]
# 例：run_logit_probe_board.sh 04 0   （仅 GENERATE 复现）；run_logit_probe_board.sh 04 0,2
set -uo pipefail
KEY="${1:?usage: $0 <key> [modes, e.g. 0,2]}"
MODES="${2:-0,2}"
T=/home/pi/wevisone_test
LOG="$T/probe_out/${KEY}_console.log"
mkdir -p "$T/probe_out/${KEY}"

# #191：与 smoke/ab 同款入口锁——本脚本此前不抢锁却在末尾 flock -u 9（从未持有），
# 并发两个 runner 会同时 pkill 服务并抢 NPU（驱动挂死/OOM 老坑）。
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "FAIL: bench 锁被占（另一板端 runner 在跑）"; exit 1; }
trap 'flock -u 9 2>/dev/null || true' EXIT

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

# #86：绝对路径 + 显式判退出码（set -uo 下失败不退出；曾因 cd 副作用生效才碰巧能用），
# 锁释放交给 EXIT trap。
bash /home/web_vllm_rknn/start_svc_board.sh \
  || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo "DONE rc=$RC log=$LOG"
