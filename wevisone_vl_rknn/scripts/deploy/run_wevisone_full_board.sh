#!/bin/bash
# WeVisOne w8a8 板上全帧对照：与主机 bf16 full_native 同图同 prompt，逐图 bench 出末行。
set -uo pipefail
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
L=/home/pi/wevisone_test/full_board.txt
: > "$L"
pkill -x web_vllm_rknn || true
sleep 3
for img in /home/pi/wevisone_test/full_imgs/*.jpg; do
  VLM_MODEL_NAME=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn \
  VLM_MMPROJ_PATH=/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm \
  VLM_IMG_START="<|vision_start|>" VLM_IMG_END="<|vision_end|>" VLM_IMG_CONTENT="<|image_pad|>" \
  VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
  VLM_DESCRIPTION_PROMPT="Detect all persons in the image and output their boxes." \
  ./bench_models --skip yolo,bge --image "$img" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
  | grep 末次输出 | sed "s|^|[$(basename "$img" .jpg)] |" >> "$L"
  echo "$(wc -l < "$L")/20"
done
flock -u 9 2>/dev/null || true
bash start_svc_board.sh
echo DONE
