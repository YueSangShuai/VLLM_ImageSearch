#!/bin/bash
# v2b：sudo 锁 performance（NPU/DDR/CPU）→ 停服务 → 3核裸速 → 重启服务 → 恢复 ondemand。
set -u
cd /home/pi/rrbench
export LD_LIBRARY_PATH=/home/web_vllm_rknn/lib
S() { echo pi | sudo -S sh -c "$1" 2>/dev/null; }
set_gov() {
  S 'for g in /sys/class/devfreq/*/governor /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do echo performance > "$g" 2>/dev/null; done'
}
restore() {
  cd /home/web_vllm_rknn && setsid nohup ./run_web_rk.sh > web.log 2>&1 < /dev/null &
  sleep 3
  S 'for g in /sys/class/devfreq/*/governor /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do echo ondemand > "$g" 2>/dev/null; done'
  pgrep -x web_vllm_rknn >/dev/null && echo SERVICE_RESTARTED || echo "!! SERVICE DOWN"
  echo GOVS_RESTORED
}
trap restore EXIT
set_gov
echo "npu gov: $(S 'cat /sys/class/devfreq/*npu*/governor' | tail -1) cpu0: $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor)"
pkill -x web_vllm_rknn; sleep 2
echo "== Qwen3-VL-2B ViT (zkteco ft, 448)"
taskset -c 4-7 ./vision_bench /home/web_vllm_rknn/models/zkteco-person-describe-ft-vl-2b-rk3588.rknn 10 16 | grep -E "AVG|iter [012] "
echo "== gecko InternViT-300M (448)"
taskset -c 4-7 ./vision_bench internvl3-1b_vision_rk3588.rknn 10 16 | grep -E "AVG|iter [012] "
