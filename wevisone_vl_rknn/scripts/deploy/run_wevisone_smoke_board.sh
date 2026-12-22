#!/bin/bash
# WeVisOne-VL-2B 板上裸测试：借 web_vllm_rknn 的 bench_models（--skip yolo,bge 只跑 VLM）
# ⚠️ 会独占 NPU 数分钟：先停线上服务，跑完用 start_svc_board.sh（env -i 纯净环境）拉起，
#    绝不直接 run_web_rk.sh 重启（会继承本脚本导出的 VLM_* 测试环境）。
set -uo pipefail
cd /home/web_vllm_rknn
export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"

export VLM_MODEL_NAME=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn
export VLM_MMPROJ_PATH=/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm
export VLM_ATTR_HEAD_PATH=off          # attr 头是 ft 模型专属，WeVisOne 必须关
# 图像标记必须传 HF 真特殊 token（151652/53/55），旧文本串会致 prefill 分叉/截断，见 test.md 2026-12-21
export VLM_IMG_START="<|vision_start|>"
export VLM_IMG_END="<|vision_end|>"
export VLM_IMG_CONTENT="<|image_pad|>"
export RKLLM_NPU_CORE_NUM=3
# WeVisOne 主场任务出框形态；坐标 token 是否原样落在文本里就看这条输出
export VLM_DESCRIPTION_PROMPT="Detect all persons in the image and output their boxes."

# 先停服务再抢锁：线上服务经 start_svc_board.sh 启动会继承 bench 的 fd9（bash+服务双持有），
# 顺序反了必 "another bench already running"（2026-12-15 A/B 首跑即栽在此）。
# #96：pkill 之后任何退出路径都恢复服务；锁被占且 bench_models 还在跑时不抢拉服务（防 OOM），
# 留显式提示交由持锁 runner 收尾。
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

# 结构化输出必须 repetition_penalty>=1.2（web_vllm_rknn 实测结论），默认值即 1.2，勿改
./bench_models --skip yolo,bge --image /home/pi/test_imgs --iters 2 --warmup 1 \
  --vlm-max-tokens 256 2>&1 | tee /home/pi/wevisone_test/smoke_$(date +%m%d_%H%M).log
RC=${PIPESTATUS[0]}   # #95：旧 RC=$? 取的是 tee 的退出码（恒 0），bench 崩溃也报 rc=0

flock -u 9   # 先释放锁，否则新启动的线上服务继承 fd9、下次 bench 被自己挡
NEED_SVC=0   # 下面显式拉起，避免 EXIT trap 重复启动
bash /home/web_vllm_rknn/start_svc_board.sh \
  || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo "bench rc=$RC; log in /home/pi/wevisone_test/"
[ "$RC" -eq 0 ] || exit "$RC"
