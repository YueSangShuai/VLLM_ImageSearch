#!/bin/bash
# referring 措辞迭代第二轮：R 版（Locate matching）板端 16/20 point 截断、bf16 也崩，
# 判定措辞主责。三变体锚定已验证的 detection 基础句式，6 代表图速测。
# 纪律同 run_referring_board.sh：停线上→抢锁→bench→放锁→拉回。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/refer_v2_board.txt"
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

# V1: detection 原句（12-21 板端金标准）+ 描述槽 + P2 保险丝
V1="Detect all persons matching the description 'a person' in the image and output their boxes as <ref>a person</ref><box><x1><y1><x2><y2></box>. If nobody matches, output <box>none</box>. Never close a box before four coordinates."
# V2: 不要求复述 ref 文本（少一个失败面）
V2="Detect all persons in the image that look like: a person. Output each box as <box><x1><y1><x2><y2></box> with four coordinate tokens. If nobody matches, output <box>none</box>. Never close a box before four coordinates."
# V3: Q0 协议顺着写（point 系），坐标数说死
V3="Locate every person matching 'a person' with a bounding box. Output each box as <box><x1><y1><x2><y2></box> with exactly four coordinate tokens. Never emit </box> until four coordinates are written. If nobody matches, output <box>none</box>."

n=0; TOTAL=18
for img in 00 02 04 12 14 18; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  for tag in V1 V2 V3; do
    case $tag in
      V1) PV="$V1";; V2) PV="$V2";; V3) PV="$V3";;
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
