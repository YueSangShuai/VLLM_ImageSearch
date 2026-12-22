#!/bin/bash
# 路线②prompt A/B：治 box->point 截断——把首 token 从 <point> 推向 <ref>…<box>。
# 6 张已知截断图 × 3 版 prompt，bench_models 收末行。跑完自动拉线上。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/prompt_ab.txt"

# #87 同型：EXIT trap 兜底恢复服务 + 入口 bench 锁（此前只 flock -u 9 从未持有）
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "FAIL: bench 锁被占（另一板端 runner 在跑）"; exit 1; }
NEED_SVC=0
restore_svc() {
  flock -u 9 2>/dev/null || true
  [ "$NEED_SVC" = 1 ] || return 0   # pkill 前的退出路径（如抢锁失败）不必拉服务
  if pgrep -x bench_models >/dev/null; then
    echo "WARN: 锁被占且 bench 仍在跑，线上服务交由该 runner 结束后拉起" >&2
    return 0
  fi
  bash /home/web_vllm_rknn/start_svc_board.sh \
    || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
}
trap restore_svc EXIT

: > "$L"
pkill -x web_vllm_rknn || true
NEED_SVC=1
sleep 3
cd /home/web_vllm_rknn || exit 1
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"

P0="Detect all persons in the image and output their boxes."
P1="Detect all persons in the image. For each person output <ref>persons</ref><box><x1><y1><x2><y2></box> with four coordinate tokens."
P2="Locate every person with a bounding box. Format: <ref>persons</ref><box><x1><y1><x2><y2></box>. Never close a box before four coordinates."

ERR="$T/prompt_ab_bench.err"
: > "$ERR"
TOTAL=0; DONE_N=0
for img in 04 05 06 10 12 16; do
  # #89：缺图显式跳过（旧写法 --image "" 静默用合成图跑完整轮、结果照常落 L）
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg 2>/dev/null | head -1)
  if [ -z "$F" ]; then
    echo "[$img] 缺 ${img}_debug_*.jpg，跳过 3 个 prompt（不计入结果）" >&2
    TOTAL=$((TOTAL + 3)); continue
  fi
  for tag in P0 P1 P2; do
    case $tag in
      P0) PV="$P0";; P1) PV="$P1";; P2) PV="$P2";;
    esac
    BOUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
      VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
      VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
      VLM_DESCRIPTION_PROMPT="$PV" \
      ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>>"$ERR")
    BRC=$?
    TOTAL=$((TOTAL + 1))
    if [ "$BRC" -ne 0 ]; then
      echo "[$img][$tag] bench rc=$BRC（stderr 见 $ERR），本轮该 prompt 无结果" >> "$L"
      continue
    fi
    OUT=$(printf '%s\n' "$BOUT" | grep 末次输出 || true)
    [ -n "$OUT" ] || OUT="(无末次输出行：零输出/崩溃，见 $ERR)"
    DONE_N=$((DONE_N + 1))
    echo "[$img][$tag] $OUT" >> "$L"
  done
  echo "$DONE_N/$TOTAL"
done
echo DONE