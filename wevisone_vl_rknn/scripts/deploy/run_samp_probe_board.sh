#!/bin/bash
# 二分「探针何时干净」：c_04cv 轮（run_fix_probe 包装，LOG_LEVEL=2/cwd=/home/web_vllm_rknn）
# 输出完美，而 run_samp 版全崩。三变体同参（OLD prompt, max-new 64, NULL struct, 04cv emb）：
#   a = 精确复刻 run_fix_probe（LOG_LEVEL=2, cd web_vllm_rknn）
#   b = a 但 LOG_LEVEL=0
#   c = a 但 cd $T
set -uo pipefail
T=/home/pi/wevisone_test
pkill -x web_vllm_rknn || true
sleep 2
export LD_LIBRARY_PATH="/home/web_vllm_rknn/lib:${LD_LIBRARY_PATH:-}"
LT=$(printf '<%s')
P_OLD="Detect all persons in the image and output their boxes."

run_one() {
  local tag=$1 loglevel=$2 workdir=$3
  mkdir -p "$T/probe_out/bs_$tag"
  ( cd "$workdir" && RKLLM_LOG_LEVEL=$loglevel python3 -u "$T/rkllm_logit_probe.py" \
      --model "$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
      --emb "$T/probe_emb/04cv.f32" \
      --outdir "$T/probe_out/bs_$tag" \
      --modes 0 --max-new 64 \
      --img-start "${LT}im_start>" --img-end "${LT}im_end>" --img-content "${LT}vision>" \
      --prompt "$P_OLD" --samp-struct 0 > "$T/probe_out/bs_$tag.log" 2>&1 )
  echo "bs_$tag rc=$?"
}

run_one a 2 /home/web_vllm_rknn
run_one b 0 /home/web_vllm_rknn
run_one c 2 "$T"

bash /home/web_vllm_rknn/start_svc_board.sh
echo BS_DONE
