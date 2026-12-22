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
# #96 同型兜底：pkill 之后的任何退出路径都恢复服务；但若锁被占且 bench_models 仍在跑，
# 说明 NPU 正被别的 runner 独占，此时拉起服务反而 OOM，改为留显式提示。
NEED_SVC=0
restore_svc() {
  flock -u 9 2>/dev/null || true
  [ "$NEED_SVC" = 1 ] || return 0
  if pgrep -x bench_models >/dev/null; then
    echo "WARN: 锁被占且 bench 仍在跑，线上服务交由该 runner 结束后拉起" >&2
    return 0
  fi
  bash /home/web_vllm_rknn/start_svc_board.sh \
    || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
}
trap restore_svc EXIT
pkill -x web_vllm_rknn || true
NEED_SVC=1
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }

run_one () {  # $1=tag $2=vision $3=rkllm $4=img
  VLM_MODEL_NAME="$2" VLM_MMPROJ_PATH="$3"   VLM_IMG_START="<|vision_start|>" VLM_IMG_END="<|vision_end|>" VLM_IMG_CONTENT="<|image_pad|>" \
VLM_ATTR_HEAD_PATH=off \
  VLM_DESCRIPTION_PROMPT="$PROMPT" RKLLM_NPU_CORE_NUM=3 \
  # #91：stderr 转存 per-tag err 日志（require_file/初始化失败等全走 stderr，
  # 旧的 2>/dev/null 会静默丢样本）；pipefail 下 bench 失败或 grep 空 → run_one rc≠0
  ./bench_models --skip yolo,bge --image "$4" --iters 1 --warmup 0 --vlm-max-tokens 256 2>>"$OUTD/$1.err" \
  | grep -E "末次输出|单帧生成" | sed "s|^|[$1 $(basename "$4")] |"
}

WEVI_V=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn
WEVI_L=/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm
BASE_V=$PWD/models/zkteco-person-describe-ft-vl-2b-rk3588.rknn   # 线上现用组合
BASE_L=$PWD/models/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm

# #92：nullglob——目录缺失/无 jpg 时旧写法会把字面量 *.jpg 喂给 --image，整轮零记录
shopt -s nullglob
IMGS=("$IMGPDIR"/*.jpg)
if [ ${#IMGS[@]} -eq 0 ]; then
  echo "no jpg under $IMGPDIR，A/B 未跑（trap 将恢复线上服务）" >&2
  exit 1
fi

LOOPRC=0   # #90：主循环成败单独记账（旧 `AB done rc=$?` 取的是 start_svc 的退出码）
for img in "${IMGS[@]}"; do
  run_one WEVISONE "$WEVI_V" "$WEVI_L" "$img" | tee -a "$OUTD/wevisone.txt" || {
    echo "[$(basename "$img")] WEVISONE 无输出/bench 失败（见 $OUTD/WEVISONE.err）"; LOOPRC=1; }
  run_one BASE     "$BASE_V" "$BASE_L" "$img" | tee -a "$OUTD/base.txt" || {
    echo "[$(basename "$img")] BASE 无输出/bench 失败（见 $OUTD/BASE.err）"; LOOPRC=1; }
done

flock -u 9   # 释放锁再拉起服务，否则新服务继承 fd9、下次 bench 又被自己挡
NEED_SVC=0   # 下面显式拉起，避免 EXIT trap 重复启动
bash /home/web_vllm_rknn/start_svc_board.sh \
  || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo "AB done rc=$LOOPRC ; results in $OUTD"
