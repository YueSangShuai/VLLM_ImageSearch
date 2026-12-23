#!/bin/bash
# 停 referring 服务并拉回线上 web_vllm_rknn（5003）。pkill 的进程带着 flock fd 一起死，锁自然释放。
# 括号 trick 防 pkill -f 自匹配 ssh 命令行（test.md 板端备忘）。
set -uo pipefail
R=/home/pi/wevisone_refer

pkill -f '[w]evisone_refer/web_vllm_rknn' || true
sleep 2
rm -f "$R/refer_svc.pid"

bash /home/web_vllm_rknn/start_svc_board.sh
for i in $(seq 1 30); do
  code=$(python3 - <<'PY' 2>/dev/null || true
import urllib.request
try:
    print(urllib.request.urlopen("http://127.0.0.1:5003/api/monitoring/status", timeout=3).getcode())
except Exception:
    print(0)
PY
)
  [ "$code" = "200" ] && { echo SVC_UP; exit 0; }
  sleep 3
done
echo "线上服务未起来（code=$code），查 /home/web_vllm_rknn/web.log"
exit 1
