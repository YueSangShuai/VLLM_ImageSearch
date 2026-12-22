#!/bin/bash
# WeVisOne fp16 板上全帧对照：与 w8a8(full_board.txt)/bf16(full_native) 同图同 prompt。
# 唯一变量 = 语言塔 rkllm 换成 fp16。判定 w8a8 三类退化（point截断/词汤/拒识丢失）是否量化所致。
set -uo pipefail
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
L=/home/pi/wevisone_test/fp16_board.txt

# #93：此前只在结尾 `flock -u 9`（从未持锁）——20 图分钟级独占 NPU 却不受锁保护，
# 与 smoke/ab 的 bench 并发必互抢（历史上 OOM 假死）。补入口锁 + EXIT 兜底恢复服务。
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

: > "$L"
pkill -x web_vllm_rknn || true
NEED_SVC=1
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; exit 1; }
# #192：nullglob + 动态分母（旧 glob 字面量会喂给 --image，/20 写死）
shopt -s nullglob
IMGS=(/home/pi/wevisone_test/full_imgs/*.jpg)
[ ${#IMGS[@]} -gt 0 ] || { echo "full_imgs 下无 jpg，中止" >&2; exit 1; }
for img in "${IMGS[@]}"; do
  VLM_MODEL_NAME=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn \
  VLM_MMPROJ_PATH=/home/pi/wevisone_test/wevisone-vl-2b_fp16_rk3588.rkllm \
  VLM_IMG_START="<|vision_start|>" VLM_IMG_END="<|vision_end|>" VLM_IMG_CONTENT="<|image_pad|>" \
  VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 \
  VLM_DESCRIPTION_PROMPT="Detect all persons in the image and output their boxes." \
  ./bench_models --skip yolo,bge --image "$img" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
  | grep 末次输出 | sed "s|^|[$(basename "$img" .jpg)] |" >> "$L"
  echo "$(wc -l < "$L")/${#IMGS[@]}"
done
NEED_SVC=0   # 下面显式拉起，避免 EXIT trap 重复启动
bash /home/web_vllm_rknn/start_svc_board.sh \
  || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo DONE
