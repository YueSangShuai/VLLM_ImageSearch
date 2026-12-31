#!/bin/bash
# 拉起 WeVisOne referring 服务（fork 实例 /home/pi/wevisone_refer，端口 5010）。纪律：
#  - 与 bench 同一把 flock；锁 fd 经 exec 由服务进程继承（服务退出才释放）
#    → 服务运行期间 bench / 重复 start 一律被拒（8G 内存防双 rkllm，NPU 独占）。
#  - 起前 pkill 线上 web_vllm_rknn（同名二进制，bench/start_svc 的 pkill 也因此能清掉本实例）；
#    用完必须跑 stop_refer_board.sh 拉回线上。
#  - 镜像标记取 run_fix_probe_board.sh 真字面量，禁手拼（test.md 12-22 marker 事故）。
set -uo pipefail
R=/home/pi/wevisone_refer
T=/home/pi/wevisone_test

if pgrep -f '[w]evisone_refer/web_vllm_rknn' >/dev/null 2>&1; then
  echo "refer 服务已在跑：$(pgrep -f '[w]evisone_refer/web_vllm_rknn' | tr '\n' ' ')"
  exit 1
fi

pkill -x web_vllm_rknn || true
sleep 3
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench/instance already running" >&2; exit 1; }

eval "$(grep -m1 "A_START='" "$T/run_fix_probe_board.sh")"
[ -n "${A_START:-}" ] || { echo "A_START 提取失败（run_fix_probe_board.sh 缺失？）"; exit 1; }

mkdir -p "$R/data/refer_results"
ln -sfn "$T/full_imgs" "$R/data/full_imgs"
cd "$R"

setsid env -i HOME=/home/pi PATH=/usr/bin:/bin \
  LD_LIBRARY_PATH=/home/web_vllm_rknn/lib \
  WEB_VLLM_ROOT="$R" WEB_VLLM_DATA_DIR="$R/data" \
  WEB_VLLM_MODELS_DIR=/home/web_vllm_rknn/models \
  WEB_VLLM_DEVICES_FILE=/home/web_vllm_rknn/data/devices.json \
  EMBEDDING_VOCAB_PATH=/home/web_vllm_rknn/models/vocab.txt \
  WEB_VLLM_PORT=5010 \
  VLM_MODEL_NAME="$T/wevisone_vl_vision_rk3588.rknn" \
  VLM_MMPROJ_PATH="$T/wevisone-vl-2b_w8a8_rk3588.rkllm" \
  VLM_ATTR_HEAD_PATH=off \
  RERANKER_MODEL_PATH=/home/web_vllm_rknn/models/qwen3-reranker-0.6b_w8a8v2_rk3588.rkllm \
  VLM_IMG_START="$A_START" VLM_IMG_END="$A_END" VLM_IMG_CONTENT="$A_CONTENT" \
  SEARCH_ENABLED=false SURVEILLANCE_ENABLED=false GALLERY_DIRS=full_imgs \
  RKLLM_NPU_CORE_NUM=3 \
  nohup "$R/web_vllm_rknn" > "$R/refer.log" 2>&1 < /dev/null &

# 就绪等待：模型加载（YOLO+BGE+WeVisOne w8a8）约 30~60s
for i in $(seq 1 40); do
  sleep 5
  ok=$(python3 - <<'PY' 2>/dev/null || true
import json, urllib.request
j = json.load(urllib.request.urlopen("http://127.0.0.1:5010/api/refer/status", timeout=3))
print("UP" if j.get("ready") else "WAIT")
PY
)
  [ "$ok" = "UP" ] && { pgrep -f '[w]evisone_refer/web_vllm_rknn' > "$R/refer_svc.pid"; echo REFER_SVC_UP; exit 0; }
done
echo "refer 服务 120s 未就绪，最后 20 行日志："
tail -20 "$R/refer.log"
exit 1
