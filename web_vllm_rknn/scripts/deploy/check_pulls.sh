#!/bin/bash
# 板上拉流健康核对：常驻 ffmpeg 数/URL、日志尾部、设备在线状态
N=$(pgrep -c -f 'loglevel error')
echo "persistent_ffmpeg=$N"
for ip in 10.8.66.11 10.8.66.18 10.8.66.15 10.8.67.113 10.8.66.202 10.8.66.199; do
  c=$(pgrep -af 'loglevel error' | grep -c "$ip")
  echo "$ip pull_procs=$c"
done
echo ---LOG_TAIL---
tail -6 /home/web_vllm_rknn/web.log
echo ---WATCHDOG_HITS_SINCE_RESTART---
grep -c '无数据' /home/web_vllm_rknn/web.log || true
echo ---DEVICES---
curl -s --max-time 5 localhost:5003/api/devices | tr ',' '\n' | grep -E '"name"|"status"'
