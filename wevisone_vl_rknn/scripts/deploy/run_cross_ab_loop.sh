#!/bin/bash
# 主机侧流水：板端 fp16 GET_LOGITS 逐步 dump（每步全词表 f32≈0.61MB，610MB 系笔误已勘误，
# 逐步流水现仅属保守用法；板端 runner 已支持逗号列表一次 dump，见 run_cross_ab_dump_board.sh）。
# 全程 pkill 线上服务，跑完重启。用法：bash run_cross_ab_loop.sh [key] [steps]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
KEY="${1:-04}"
STEPS="${2:-0 1 2 3 4}"
OUT="$HERE/../../data/cross_ab"
# board_steps 必须是目录：scp_pi.py 把远端文件放进 --dest 目录，目录不存在时
# scp 会退化成「写成名为 board_steps 的单文件」，与后续步骤互相覆盖。
mkdir -p "$OUT/board_steps"

echo "== 拉板端 runner =="
python3 "$HERE/scp_pi.py" push --dest /home/pi/wevisone_test/ "$HERE/run_cross_ab_dump_board.sh"

# 先停服务一次，之后 SKIP_SVC=1 逐步跑
python3 "$HERE/ssh_pi.py" "pkill -x web_vllm_rknn || true; sleep 2; true" >/dev/null 2>&1 || true

for S in $STEPS; do
  # #85：步数必须是十进制整数；文件名用 printf %03d 生成，与板端 step{n:03d} 对齐
  #（旧拼法 step00${S} 在 S>=10 时拼出 step0010.f32，pull 打到不存在的路径）
  case "$S" in ('' | *[!0-9]*) echo "非法步数 '$S'（steps 须为非负整数列表）"; exit 1 ;; esac
  F="step$(printf '%03d' "$S").f32"
  echo "== board dump step $S =="
  python3 "$HERE/ssh_pi.py" "SKIP_SVC=1 bash /home/pi/wevisone_test/run_cross_ab_dump_board.sh $KEY $S" 2>&1 | tail -4
  python3 "$HERE/scp_pi.py" pull "/home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/$F" --dest "$OUT" || { echo "pull $F 失败"; exit 1; }
  python3 "$HERE/ssh_pi.py" "rm -f /home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/$F" >/dev/null 2>&1
  ls -la "$OUT/$F"
done

echo "== 拉 steps.jsonl =="
python3 "$HERE/scp_pi.py" pull "/home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/steps.jsonl" --dest "$OUT/board_steps" || true
echo "== 重启线上服务 =="
python3 "$HERE/ssh_pi.py" "bash /home/web_vllm_rknn/start_svc_board.sh" 2>&1 | tail -1 || true
echo LOOP_DONE
