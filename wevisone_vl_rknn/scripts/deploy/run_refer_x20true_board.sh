#!/bin/bash
# 全帧 20 张真相轮：真 marker（eval 提取，勿手拼——见 test.md 12-22 marker 事故）
# × 官方 X1 句式 + none 出口（N1 轮验证格式无损）。逐张 bench，stderr 落盘防空输出。
# 用途：full_imgs 真值重标（哪些图真有人）+ 拒识/命中/截断三指标 + 叠框底稿。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/refer_x20true.txt"
: > "$L"

pkill -x web_vllm_rknn || true
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"

eval "$(grep -m1 "A_START='" "$T/run_fix_probe_board.sh")"
[ -n "${A_START:-}" ] || { echo "A_START 提取失败"; exit 1; }

X="Locate the instances that match the following description: a person. If no instance matches, output <box>none</box>."

shopt -s nullglob
FILES=("$T"/full_imgs/*.jpg)
TOTAL=${#FILES[@]}
[ "$TOTAL" -gt 0 ] || { echo "full_imgs 为空"; exit 1; }
n=0
for F in "${FILES[@]}"; do
  KEY=$(basename "$F" | grep -o '^[0-9]*')
  OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
    VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
    VLM_IMG_START="$A_START" VLM_IMG_END="$A_END" VLM_IMG_CONTENT="$A_CONTENT" \
    VLM_DESCRIPTION_PROMPT="$X" \
    ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>"/tmp/x20t_err_$KEY.log" \
    | grep 末次输出)
  echo "[${KEY}][T20] ${OUT}" >> "$L"
  [ -n "$OUT" ] || { echo "[${KEY}][T20-ERR] $(tail -2 /tmp/x20t_err_$KEY.log | tr '\n' ' ')" >> "$L"; }
  n=$((n+1)); echo "$n/$TOTAL"
done
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh
echo DONE
