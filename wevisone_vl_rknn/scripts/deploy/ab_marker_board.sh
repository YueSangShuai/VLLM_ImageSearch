#!/bin/bash
# 一锤定音 A/B：bench_models 的 VLM_IMG_* env 到底起不起效。
# 同图 04 同 prompt × 三组标记：old=旧文本串 / tok=真特殊 token / junk=故意喂垃圾串。
# 若 old≈tok 且 junk 也差不多 → env 根本没进 runtime（板上二进制陈旧），需重编。
# 纪律：停线上→抢锁→bench→放锁→拉回。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/ab_marker.txt"
: > "$L"

pkill -x web_vllm_rknn || true
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
LT=$(printf '<%s')
P="Locate the instances that match the following description: a person."
F=$(ls "$T"/full_imgs/04_debug_*.jpg)

for tag in old tok junk; do
  case $tag in
    old) S=" vision_start"; E=" vision_end"; C=" vision";;
    tok) S="${LT}im_start>"; E="${LT}im_end>"; C="${LT}vision>";;
    junk) S="@@ZZ@@"; E="@@QQ@@"; C="@@VV@@";;
  esac
  OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
    VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
    VLM_IMG_START="$S" VLM_IMG_END="$E" VLM_IMG_CONTENT="$C" \
    VLM_DESCRIPTION_PROMPT="$P" \
    ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
    | grep 末次输出)
  echo "[04][$tag] ${OUT}" >> "$L"
done
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh
echo DONE
