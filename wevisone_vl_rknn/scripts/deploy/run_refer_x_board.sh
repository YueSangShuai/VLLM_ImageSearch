#!/bin/bash
# 措辞第四轮 X：官方 prompts.py 原句（github Tencent/WeVisOne-VL wevisone_vl/prompts.py）。
# 前几轮（含自造金标准句）凡加手写格式规则板端就翻 point 截断；官方模板=训练分布，零格式指令。
# X1=referring 模板 X2=detection 模板（TEXT=a person / person）。
# 纪律同前：停线上→抢锁→bench→放锁→拉回。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/refer_x_board.txt"
: > "$L"

pkill -x web_vllm_rknn || true
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
LT=$(printf '<%s')
IMG_S="${LT}im_start>"
IMG_E="${LT}im_end>"
IMG_C="${LT}vision>"

X1="Locate the instances that match the following description: a person."
X2="Locate all the instances that match the following description: person."

n=0; TOTAL=10
for img in 00 02 04 12 18; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  for tag in X1 X2; do
    case $tag in
      X1) PV="$X1";; X2) PV="$X2";;
    esac
    OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
      VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
      VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
      VLM_IMG_START="$IMG_S" VLM_IMG_END="$IMG_E" VLM_IMG_CONTENT="$IMG_C" \
      VLM_DESCRIPTION_PROMPT="$PV" \
      ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
      | grep 末次输出)
    echo "[${img}][${tag}] ${OUT}" >> "$L"
    n=$((n+1)); echo "$n/$TOTAL"
  done
done
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh
echo DONE
