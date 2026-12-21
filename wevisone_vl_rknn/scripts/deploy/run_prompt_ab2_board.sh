#!/bin/bash
# 路线②第二轮（P3 组）：P2 已证「never close before four coordinates」3/6 修复，
# 本轮直接轰闭合决策 + few-shot 示例 + 拒识规则。6 张截断图 × 3 版，跑完自动拉线上。
set -uo pipefail
T=/home/pi/wevisone_test
L="$T/prompt_ab2.txt"
: > "$L"
pkill -x web_vllm_rknn || true
sleep 3
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"

# Q0: P2 换 <point> 协议书写（协议不翻就顺着它），坐标数说死
Q0="Locate every person with a bounding box. Output each box as <point><x1><y1><x2><y2></point> with exactly four coordinate tokens. Never emit </point> until four coordinates are written."
# Q1: P2 + few-shot 示例（P1 证明裸 in-context 无效，但那次给的是 <ref> 协议，顺着 <point> 再试一次）
Q1="Locate every person with a bounding box. Example: <point><120><30><480><260></point>. Format: <point><x1><y1><x2><y2></point>. Never close a box before four coordinates."
# Q2: P2 + 拒识规则（治 12 号空场景幻觉框）
Q2="Locate every person with a bounding box. Format: <point><x1><y1><x2><y2></point>. Never close a box before four coordinates. If nobody is visible, output <box>none</box>."

for img in 04 05 06 10 12 16; do
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg)
  for tag in Q0 Q1 Q2; do
    case $tag in
      Q0) PV="$Q0";; Q1) PV="$Q1";; Q2) PV="$Q2";;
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
