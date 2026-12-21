#!/bin/bash
# WeVisOne vs 线上基座 同图同 prompt A/B：20 图 × 2 模型，逐图 bench（只出末次输出行）。
# ⚠️ 独占 NPU 约 8-10 分钟，先停线上；跑完必须 start_svc_board.sh 拉起，禁 run_web_rk.sh。
set -uo pipefail
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
IMGPDIR=/home/pi/wevisone_test/ab_imgs
OUTD=/home/pi/wevisone_test/ab_$(date +%m%d_%H%M)
mkdir -p "$OUTD"
PROMPT="Detect all persons in the image and output their boxes."

# 注意：线上服务经 start_svc_board.sh 启动会继承 bench 锁 fd（bash+服务双持有），
# 必须先停服务再抢锁，顺序反了必 "another bench already running"。
pkill -x web_vllm_rknn || true
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }

run_one () {  # $1=tag $2=vision $3=rkllm $4=img
  VLM_MODEL_NAME="$2" VLM_MMPROJ_PATH="$3"   VLM_IMG_START="<|vision_start|>" VLM_IMG_END="<|vision_end|>" VLM_IMG_CONTENT="<|image_pad|>" \
VLM_ATTR_HEAD_PATH=off \
  VLM_DESCRIPTION_PROMPT="$PROMPT" RKLLM_NPU_CORE_NUM=3 \
  ./bench_models --skip yolo,bge --image "$4" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
  | grep -E "末次输出|单帧生成" | sed "s|^|[$1 $(basename "$4")] |"
}

WEVI_V=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn
WEVI_L=/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm
BASE_V=$PWD/models/zkteco-person-describe-ft-vl-2b-rk3588.rknn   # 线上现用组合
BASE_L=$PWD/models/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm

for img in "$IMGPDIR"/*.jpg; do
  run_one WEVISONE "$WEVI_V" "$WEVI_L" "$img" | tee -a "$OUTD/wevisone.txt"
  run_one BASE     "$BASE_V" "$BASE_L" "$img" | tee -a "$OUTD/base.txt"
done

flock -u 9   # 释放锁再拉起服务，否则新服务继承 fd9、下次 bench 又被自己挡
bash $PWD/start_svc_board.sh
echo "AB done rc=$? ; results in $OUTD"
