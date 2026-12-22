#!/bin/bash
# 定锤实验：探针复刻 bench 的 per-run sampling struct（top_p=0 vs 1.0）。
# 若 samp=1 复现 bench 崩坏、samp=2 恢复 → vlm_describer.cpp:218 top_p 零初始化定罪，C++ 一行修。
set -uo pipefail
T=/home/pi/wevisone_test
cd "$T"
pkill -x web_vllm_rknn || true
sleep 2
export LD_LIBRARY_PATH="/home/web_vllm_rknn/lib:${LD_LIBRARY_PATH:-}"
LT=$(printf '<%s')
X="Locate the instances that match the following description: a person."

for n in 1 2; do
  mkdir -p "$T/probe_out/s04_$n"
  python3 -u rkllm_logit_probe.py \
    --model "$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
    --emb "$T/probe_emb/04cv.f32" \
    --outdir "$T/probe_out/s04_$n" \
    --modes 0 --max-new 64 \
    --img-start "${LT}im_start>" --img-end "${LT}im_end>" --img-content "${LT}vision>" \
    --prompt "$X" --samp-struct "$n" > "$T/probe_out/s04_$n.log" 2>&1
  echo "samp=$n rc=$? tail:"
  tail -1 "$T/probe_out/s04_$n.log"
done
bash /home/web_vllm_rknn/start_svc_board.sh
echo SAMP_DONE
