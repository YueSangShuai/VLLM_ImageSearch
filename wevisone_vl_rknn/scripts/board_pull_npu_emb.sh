#!/bin/bash
# 主机用法：对 data/full_imgs/*.jpg 做 PIL fixed448 resize→NHWC uint8 npy，
# 推板端逐个跑 board_vision_npu.py，拉回 data/npu_emb/<key>.npy。
# （本脚本在主机跑，非板上脚本）
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
mkdir -p /tmp/npu_px data/npu_emb

/home/yuesang/miniconda3/envs/rknn/bin/python - <<'PY'
import glob, os
import numpy as np
from PIL import Image
for f in sorted(glob.glob("data/full_imgs/*.jpg")):
    key = os.path.basename(f)[:2]
    img = Image.open(f).convert("RGB").resize((448, 448))
    np.save(f"/tmp/npu_px/{key}.npy", np.asarray(img, dtype=np.uint8))
    print(key, "prep")
PY

python scripts/deploy/scp_pi.py push /tmp/npu_px/04.npy /tmp/npu_px/05.npy /tmp/npu_px/06.npy \
  /tmp/npu_px/10.npy /tmp/npu_px/12.npy /tmp/npu_px/16.npy --dest /home/pi/wevisone_test/ 2>&1 | tail -1

# 板端 7.6G 内存：与线上服务（vm 8G）并存会 OOM，须先停服务跑完再拉回
# 板端预期总耗时 ≈ pkill + sleep 2 + 6×(模型加载~6s + 推理~1.5s) ≈ 55s；
# ssh_pi.py 的内层超时(第1参数)必须显式大于它(取 180)，外层 timeout 仅兜底 ssh 假死(取 240)。
# 板端 for 循环内已 `|| echo FAIL`，ssh rc 恒 0——成败只看回传的 "NN OK" 计数，不足 6 即中止，
# 绝不在超时/部分失败后继续 pull（会拉到半截或上一轮残留的 emb_*.npy 静默污染对拍数据）。
RES=$(timeout 240 python scripts/deploy/ssh_pi.py 180 'pkill -x web_vllm_rknn; sleep 2; cd /home/pi/wevisone_test && for n in 04 05 06 10 12 16; do python3 -u board_vision_npu.py wevisone_vl_vision_rk3588.rknn $n.npy emb_$n.npy /home/web_vllm_rknn/lib/librknnrt.so > emb_$n.log 2>&1 && echo "$n OK" || echo "$n FAIL"; done; ls -l emb_*.npy' 2>&1) \
  || { echo "FATAL: 板端执行超时或 ssh 失败，中止（不 pull，避免拉回半截/残留 emb）"; echo "$RES"; exit 1; }
echo "$RES"
ok=$(printf '%s\n' "$RES" | grep -c ' OK' || true)
if [ "${ok:-0}" -ne 6 ]; then
  echo "FATAL: 板端仅 ${ok:-0}/6 张 OK，中止（详见板端 emb_*.log）"; exit 1
fi

python scripts/deploy/scp_pi.py pull /home/pi/wevisone_test/emb_04.npy /home/pi/wevisone_test/emb_05.npy /home/pi/wevisone_test/emb_06.npy /home/pi/wevisone_test/emb_10.npy /home/pi/wevisone_test/emb_12.npy /home/pi/wevisone_test/emb_16.npy --dest data/npu_emb/ 2>&1 | tail -1
for n in 04 05 06 10 12 16; do mv -f "data/npu_emb/emb_$n.npy" "data/npu_emb/$n.npy" 2>/dev/null; done
ls -l data/npu_emb/
echo DONE
