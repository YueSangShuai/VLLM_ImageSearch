#!/bin/bash
# 阶段 0：行人布控 referring 逐张核验 + 描述能力验证（零代码改动，板端 w8a8）
# 两轮：R=referring（"a person" 宽泛文本，P2 四坐标协议措辞 + none 出口）
#       D=自然语言描述（复核管线前提）
# 骨架照抄 ab2 + smoke 纪律：先停线上→抢锁→行内 env bench_models→放锁→拉回线上。
# 镜像标记必须传 HF 真特殊 token（见 test.md 2026-12-21）。
# ⚠️ 本文件别直接写特殊 token 字面量（会打断部分工具链序列化），按 smoke 老惯例拼接构造。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/referring_board.txt"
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

# R 轮：Referring（RefCOCOg 形态）。TEXT="a person" 期望有人图出框、无人图 none。
R="Locate the person matching the description: a person. For each match output <ref>a person</ref><box><x1><y1><x2><y2></box> with four coordinate tokens. If nobody matches, output <box>none</box>. Never close a box before four coordinates."
# D 轮：描述能力（config.cpp 同款兜底措辞）
D="Describe the pedestrian in the image."

n=0
TOTAL=40
for round in R D; do
  case $round in
    R) PV="$R";; D) PV="$D";;
  esac
  for F in "$T"/full_imgs/*.jpg; do
    KEY=$(basename "$F" | grep -o '^[0-9]*')
    OUT=$(VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
      VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
      VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
      VLM_IMG_START="$IMG_S" VLM_IMG_END="$IMG_E" VLM_IMG_CONTENT="$IMG_C" \
      VLM_DESCRIPTION_PROMPT="$PV" \
      ./bench_models --skip yolo,bge --image "$F" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
      | grep 末次输出)
    echo "[${KEY}][${round}] ${OUT}" >> "$L"
    n=$((n+1))
    echo "$n/$TOTAL"
  done
done
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh
echo DONE
