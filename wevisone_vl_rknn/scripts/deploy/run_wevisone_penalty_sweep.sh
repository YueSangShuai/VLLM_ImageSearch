#!/bin/bash
# 截断元凶定位：w8a8 + 同图，扫 VLM_REPETITION_PENALTY ∈ {1.0,1.05,1.1,1.2}。
# 嫌疑：rkllm 的 repetition_penalty 实现把天然重复的坐标数字 token 压低 → 提前闭合（point 截断）。
# 图=full_imgs 里截断最重的 6 张 + 正常 2 张；bf16 同图全出 4 坐标框。
set -uo pipefail
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
L=/home/pi/wevisone_test/penalty_sweep.txt
: > "$L"
pkill -x web_vllm_rknn || true
sleep 3
IMGS="04 05 06 10 12 16 00 17"
for pen in 1.0 1.05 1.1 1.2; do
  for n in $IMGS; do
    img=$(ls /home/pi/wevisone_test/full_imgs/${n}_*.jpg)
    VLM_MODEL_NAME=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn \
    VLM_MMPROJ_PATH=/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 VLM_REPETITION_PENALTY=$pen \
    VLM_DESCRIPTION_PROMPT="Detect all persons in the image and output their boxes." \
    ./bench_models --skip yolo,bge --image "$img" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
    | grep 末次输出 | sed "s|^|[pen=$pen img=$n] |" >> "$L"
    echo "$(wc -l < "$L")/32"
  done
done
flock -u 9 2>/dev/null || true
bash start_svc_board.sh
echo DONE
