#!/bin/bash
# 措辞第三轮 W：V1-V3 证「描述槽一加就翻 point 协议」。假设=金标准句被改写才是扳机。
# W 组保持 12-21 金标准句原样，匹配约束另起句（W1）/加 few-shot 协议示例（W2），4 代表图。
# 纪律同前：停线上→抢锁→bench→放锁→拉回。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/refer_w_board.txt"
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

# W1: 金标准句原样不动，匹配约束另起句
W1="Detect all persons in the image and output their boxes. Only report persons matching: a person. If nobody matches, output <box>none</box>."
# W2: 金标准句 + few-shot 协议示例 + 匹配约束
W2="Detect all persons in the image and output their boxes. Example output: <ref>persons</ref><box><120><30><480><260></box>. Only report persons matching: a person. If nobody matches, output <box>none</box>."

n=0; TOTAL=8
for img in 00 04 12 18; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  for tag in W1 W2; do
    case $tag in
      W1) PV="$W1";; W2) PV="$W2";;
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
