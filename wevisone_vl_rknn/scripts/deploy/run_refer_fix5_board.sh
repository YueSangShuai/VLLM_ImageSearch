#!/bin/bash
# 新 bench（VLM_USE_INIT_SAMPLING=1 跳过 per-run sampling struct）验证轮：
# 官方 X 模板 × 5 代表图。预期恢复 ref/box 协议、12 出 none、四坐标完整。
# 纪律同前：停线上→抢锁→bench→放锁→拉回。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/refer_fix5.txt"
: > "$L"

pkill -x web_vllm_rknn || true
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
LT=$(printf '<%s')
X="Locate the instances that match the following description: a person."

n=0; TOTAL=5
for img in 00 02 04 12 18; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
    VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
    VLM_USE_INIT_SAMPLING=1 \
    VLM_IMG_START="${LT}im_start>" VLM_IMG_END="${LT}im_end>" VLM_IMG_CONTENT="${LT}vision>" \
    VLM_DESCRIPTION_PROMPT="$X" \
    ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
    | grep 末次输出)
  echo "[${img}][FIX] ${OUT}" >> "$L"
  n=$((n+1)); echo "$n/$TOTAL"
done
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh
echo DONE
