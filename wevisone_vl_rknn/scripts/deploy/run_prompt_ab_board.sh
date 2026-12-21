#!/bin/bash
# 路线②prompt A/B：治 box->point 截断——把首 token 从 <point> 推向 <ref>…<box>。
# 6 张已知截断图 × 3 版 prompt，bench_models 收末行。跑完自动拉线上。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/prompt_ab.txt"
: > "$L"
pkill -x web_vllm_rknn || true
sleep 3
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"

P0="Detect all persons in the image and output their boxes."
P1="Detect all persons in the image. For each person output <ref>persons</ref><box><x1><y1><x2><y2></box> with four coordinate tokens."
P2="Locate every person with a bounding box. Format: <ref>persons</ref><box><x1><y1><x2><y2></box>. Never close a box before four coordinates."

for img in 04 05 06 10 12 16; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  for tag in P0 P1 P2; do
    case $tag in
      P0) PV="$P0";; P1) PV="$P1";; P2) PV="$P2";;
    esac
    OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
      VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
      VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
      VLM_DESCRIPTION_PROMPT="$PV" \
      ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
      | grep 末次输出)
    echo "[$img][$tag] $OUT" >> "$L"
  done
  echo "$(wc -l < "$L")/18"
done
flock -u 9 2>/dev/null || true
bash start_svc_board.sh
echo DONE