#!/bin/bash
# 交叉余弦板端侧：fp16 .rkllm GET_LOGITS dump 全量 logits（152680×4B ≈ 0.61MB/步，
# #83：旧注释「610MB/步、板盘装不下」系笔误已在 test.md 12-21 勘误，不存在盘约束）。
# 新用法建议一次传逗号列表（如 <key> 0,1,2,3,4）跑完再批量 pull，单次 rkllm_init 即可；
# 逐步 <dump-step> 参数保留仅为兼容旧主机流水（见 run_cross_ab_loop.sh，5 次 init/重启
# 的成本并无必要）。
# env SKIP_SVC=1：不 pkill/重启线上服务（主机循环自行管理）。
# 用法：run_cross_ab_dump_board.sh <key> <dump-step[,step...]>
set -uo pipefail
# NPU/内存互斥（#84）：与 run_wevisone_*_board.sh 同款入口锁，防并发抢 NPU 触发 OOM 假死
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "FAIL: bench 锁被占（另一板端 runner 在跑）"; exit 1; }
trap 'flock -u 9 2>/dev/null || true' EXIT
T=/home/pi/wevisone_test
KEY="${1:?usage: $0 <key> <dump-step>}"
DUMP="${2:?usage: $0 <key> <dump-step>}"
MODEL="${MODEL:-$T/wevisone-vl-2b_fp16_rk3588.rkllm}"
OUT="$T/probe_out/cross_${KEY}_fp16"
LOG="$OUT/console_${DUMP}.log"
mkdir -p "$OUT"

SVC_NOTE=""
if [ "${SKIP_SVC:-0}" != 1 ]; then
  pkill -x web_vllm_rknn || true
  sleep 3
else
  # #84：SKIP_SVC 模式下服务若仍在跑，与探针并发抢 NPU/内存会 OOM 整机假死；
  # 输出里区分标注，让主机侧能分清「已确认服务停着」与「没人管服务状态」。
  if pgrep -x web_vllm_rknn >/dev/null; then
    echo "WARN: SKIP_SVC=1 但线上服务仍在跑，NPU/内存争用会 OOM" >&2
    SVC_NOTE=" WARN:svc-running"
  else
    SVC_NOTE=" svc-stopped(已确认)"
  fi
fi

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
# 先清同名残留：rkllm_run 失败时 probe 仍退出 0、不会落盘，若上一轮/上一次运行留有
# 同名 stepNNN.f32，下面成功性校验会被残留蒙过，交叉对拍静默拿陈旧 logits。
# #83：DUMP 支持逗号列表（0,1,2,3,4），一次 rkllm_init 跑完全部步。
IFS=',' read -ra DUMP_STEPS <<< "$DUMP"
for s in "${DUMP_STEPS[@]}"; do
  rm -f "$OUT/mode2/step$(printf '%03d' "$s").f32"
done
python3 -u "$T/rkllm_logit_probe.py" \
  --model "$MODEL" \
  --emb "$T/probe_emb/${KEY}.f32" \
  --outdir "$OUT" \
  --modes 2 \
  --max-new 8 \
  --dump-steps "$DUMP" \
  --watch 152670,152672,152674,152675,152678,11 > "$LOG" 2>&1
RC=$?
echo "probe rc=$RC"
ls -la "$OUT"/mode2/step*.f32 2>/dev/null || echo "(no dump file)"
# rkllm_run 返回非 0 时回调一次都不执行、probe 仍退出 0——以产物存在性为准判成败，
# 失败必须以非 0 退出，绝不能再打 DONE rc=0 骗过主机侧循环。
BAD=""
for s in "${DUMP_STEPS[@]}"; do
  F="$OUT/mode2/step$(printf '%03d' "$s").f32"
  [ -s "$F" ] || BAD="$BAD step$s"
done
if [ "$RC" -ne 0 ] || [ -n "$BAD" ]; then
  echo "FAIL dump${BAD:-} 未落盘（probe rc=$RC, out=$OUT/mode2）"
  exit 1
fi
echo "DONE rc=$RC${SVC_NOTE}"
