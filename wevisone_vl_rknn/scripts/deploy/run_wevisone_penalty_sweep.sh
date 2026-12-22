#!/bin/bash
# 截断元凶定位：w8a8 + 同图，扫 VLM_REPETITION_PENALTY ∈ {1.0,1.05,1.1,1.2}。
# 嫌疑：rkllm 的 repetition_penalty 实现把天然重复的坐标数字 token 压低 → 提前闭合（point 截断）。
# 图=full_imgs 里截断最重的 6 张 + 正常 2 张；bf16 同图全出 4 坐标框。
set -uo pipefail
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
L=/home/pi/wevisone_test/penalty_sweep.txt

# #93：同族脚本补入口锁 + EXIT 兜底恢复服务（旧结尾 flock -u 9 从未持锁）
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
IMGS="04 05 06 10 12 16 00 17"
N_IMGS=$(printf '%s\n' $IMGS | wc -l)   # #94：动态分母（旧写死 /32，IMGS 增减即失真）
for pen in 1.0 1.05 1.1 1.2; do
  for n in $IMGS; do
    # #94：缺图显式跳过——旧写法 --image "" 会用合成图跑满该档位、结果行看似正常
    img=$(ls /home/pi/wevisone_test/full_imgs/${n}_*.jpg 2>/dev/null | head -1)
    [ -n "$img" ] || { echo "[pen=$pen img=$n] 缺图，跳过（本行不计入对拍）" >> "$L"; continue; }
    VLM_MODEL_NAME=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn \
    VLM_MMPROJ_PATH=/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm \
    VLM_ATTR_HEAD_PATH=off RKLLM_NPU_CORE_NUM=3 VLM_REPETITION_PENALTY=$pen \
    VLM_DESCRIPTION_PROMPT="Detect all persons in the image and output their boxes." \
    ./bench_models --skip yolo,bge --image "$img" --iters 1 --warmup 0 --vlm-max-tokens 256 2>/dev/null \
    | grep 末次输出 | sed "s|^|[pen=$pen img=$n] |" >> "$L"
    echo "$(wc -l < "$L")/$(( 4 * N_IMGS ))"
  done
done
NEED_SVC=0   # 下面显式拉起，避免 EXIT trap 重复启动
bash /home/web_vllm_rknn/start_svc_board.sh \
  || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo DONE
