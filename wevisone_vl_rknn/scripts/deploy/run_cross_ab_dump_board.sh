#!/bin/bash
# 交叉余弦板端侧：fp16 .rkllm GET_LOGITS dump 单步全量 logits（610MB/步）。
# 板盘装不下 4 步全 dump（w8a8 保留、fp16 4.1G 在场），故一次只 dump 一步：
# 主机循环 S=0..4 调本脚本 → pull step00S.f32 → 板删该文件 → 下一步。
# env SKIP_SVC=1：不 pkill/重启线上服务（主机循环自行管理，避免 5 次重启）。
# 用法：run_cross_ab_dump_board.sh <key> <dump-step>
set -uo pipefail
T=/home/pi/wevisone_test
KEY="${1:?usage: $0 <key> <dump-step>}"
DUMP="${2:?usage: $0 <key> <dump-step>}"
MODEL="${MODEL:-$T/wevisone-vl-2b_fp16_rk3588.rkllm}"
OUT="$T/probe_out/cross_${KEY}_fp16"
LOG="$OUT/console_${DUMP}.log"
mkdir -p "$OUT"

if [ "${SKIP_SVC:-0}" != 1 ]; then
  pkill -x web_vllm_rknn || true
  sleep 3
fi

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
# 先清同名残留：rkllm_run 失败时 probe 仍退出 0、不会落盘，若上一轮/上一次运行留有
# 同名 step00${DUMP}.f32，下面成功性校验会被残留蒙过，交叉对拍静默拿陈旧 logits。
rm -f "$OUT/mode2/step$(printf '%03d' "$DUMP").f32"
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
F="$OUT/mode2/step$(printf '%03d' "$DUMP").f32"
if [ "$RC" -ne 0 ] || [ ! -s "$F" ]; then
  echo "FAIL dump step$DUMP 未落盘（probe rc=$RC, file=$F）"
  exit 1
fi
echo "DONE rc=$RC"
