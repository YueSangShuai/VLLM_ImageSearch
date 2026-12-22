#!/bin/bash
# 一锤定音：bench_models 是否真的读 VLM_IMG_START/END/CONTENT env？
# RKLLM_LOG_LEVEL=2 打 Prompt text/tokens（12-21 工具）。若 Prompt 里出现 " vision_start"
# 文本串 → env 未生效（二进制默认值写死），今天所有 bench 轮都在吃错标记。
set -uo pipefail
T=/home/pi/wevisone_test
pkill -x web_vllm_rknn || true
sleep 3
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
LT=$(printf '<%s')
F=$(ls "$T"/full_imgs/04_debug_*.jpg)
RKLLM_LOG_LEVEL=2 \
VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
VLM_IMG_START="${LT}im_start>" VLM_IMG_END="${LT}im_end>" VLM_IMG_CONTENT="${LT}vision>" \
VLM_DESCRIPTION_PROMPT="Locate the instances that match the following description: a person." \
./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 64 2>&1 \
  | grep -m2 -E "Prompt text|Prompt tokens" | cut -c1-320
bash /home/web_vllm_rknn/start_svc_board.sh
echo CHECK_DONE
