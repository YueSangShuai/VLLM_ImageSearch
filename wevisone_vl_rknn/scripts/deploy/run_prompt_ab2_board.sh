#!/bin/bash
# 路线②第二轮（P3 组）：P2 已证「never close before four coordinates」3/6 修复，
# 本轮直接轰闭合决策 + few-shot 示例 + 拒识规则。6 张截断图 × 3 版，跑完自动拉线上。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/prompt_ab2.txt"

# #87：pkill 之后任何退出路径（cd 失败/目录缺失/Ctrl-C）都必须把线上服务拉回来，
# 统一交 EXIT trap；入口补同款 bench 锁（此前只 flock -u 9 从未持有）。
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

# Q0: P2 换 <point> 协议书写（协议不翻就顺着它），坐标数说死
Q0="Locate every person with a bounding box. Output each box as <point><x1><y1><x2><y2></point> with exactly four coordinate tokens. Never emit </point> until four coordinates are written."
# Q1: P2 + few-shot 示例（P1 证明裸 in-context 无效，但那次给的是 <ref> 协议，顺着 <point> 再试一次）
Q1="Locate every person with a bounding box. Example: <point><120><30><480><260></point>. Format: <point><x1><y1><x2><y2></point>. Never close a box before four coordinates."
# Q2: P2 + 拒识规则（治 12 号空场景幻觉框）
Q2="Locate every person with a bounding box. Format: <point><x1><y1><x2><y2></point>. Never close a box before four coordinates. If nobody is visible, output <box>none</box>."

ERR="$T/prompt_ab2_bench.err"
: > "$ERR"
TOTAL=0; DONE_N=0
for img in 04 05 06 10 12 16; do
  # #88：缺图/多匹配显式处理——旧写法 F 为空时 --image "" 会静默用合成图跑完整轮，
  # 结果照样落 L、18/18 满额完成但全是无效样本。多匹配取第一个。
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg 2>/dev/null | head -1)
  if [ -z "$F" ]; then
    echo "[$img] 缺 ${img}_debug_*.jpg，跳过 3 个 prompt（不计入结果）" >&2
    TOTAL=$((TOTAL + 3)); continue
  fi
  for tag in Q0 Q1 Q2; do
    case $tag in
      Q0) PV="$Q0";; Q1) PV="$Q1";; Q2) PV="$Q2";;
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
