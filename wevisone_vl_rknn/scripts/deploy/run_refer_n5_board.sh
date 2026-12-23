#!/bin/bash
# ：bench_models + 真·字面量 marker（从 run_fix_probe_board.sh 提取，勿手拼——
# 2026-12-22 曾把 marker 拼成 <im_start>（漏 |），全部 bench 实验因此崩，教训见 test.md）。
# 官方 X 模板 × 5 代表图。纪律同前。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/refer_n5.txt"
: > "$L"

pkill -x web_vllm_rknn || true
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }

cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"

# 从 run_fix_probe 的 spec 分支提真字面量（IMGS=spec 首行）
eval "$(grep -m1 "A_START='" "$T/run_fix_probe_board.sh")"
[ -n "${A_START:-}" ] || { echo "A_START 提取失败"; exit 1; }

X="Locate the instances that match the following description: a person. If no instance matches, output <box>none</box>."

n=0; TOTAL=5
for img in 00 02 04 12 18; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
    VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
    VLM_IMG_START="$A_START" VLM_IMG_END="$A_END" VLM_IMG_CONTENT="$A_CONTENT" \
    VLM_DESCRIPTION_PROMPT="$X" \
    ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
    | grep 末次输出)
  echo "[${img}][N1] ${OUT}" >> "$L"
  n=$((n+1)); echo "$n/$TOTAL"
done
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh
echo DONE
