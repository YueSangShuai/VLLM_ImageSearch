#!/bin/bash
# X 全量轮：官方 referring 模板（bf16 端全对含拒识）跑全部 20 图；
# 再用旧自造 detection 句（12-21 板端健康基线）跑 5 代表图做对照。
# 纪律同前：停线上→抢锁→bench→放锁→拉回。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/refer_x20_board.txt"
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

X="Locate the instances that match the following description: a person."
OLD="Detect all persons in the image and output their boxes."

n=0; TOTAL=25
for F in "$T"/full_imgs/*.jpg; do
  KEY=$(basename "$F" | grep -o '^[0-9]*')
  OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
    VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
    VLM_IMG_START="$IMG_S" VLM_IMG_END="$IMG_E" VLM_IMG_CONTENT="$IMG_C" \
    VLM_DESCRIPTION_PROMPT="$X" \
    ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
    | grep 末次输出)
  echo "[${KEY}][X] ${OUT}" >> "$L"
  n=$((n+1)); echo "$n/$TOTAL"
done
for img in 00 02 04 12 18; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
    VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
    VLM_IMG_START="$IMG_S" VLM_IMG_END="$IMG_E" VLM_IMG_CONTENT="$IMG_C" \
    VLM_DESCRIPTION_PROMPT="$OLD" \
    ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
    | grep 末次输出)
  echo "[${img}][OLD] ${OUT}" >> "$L"
  n=$((n+1)); echo "$n/$TOTAL"
done
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh
echo DONE
