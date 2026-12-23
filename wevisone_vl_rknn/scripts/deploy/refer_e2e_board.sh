#!/bin/bash
# E2E：POST 布控文本 → 轮询 → 拉全量结果落 JSON + verdict 汇总打印。
# 前置：start_refer_board.sh 已 REFER_SVC_UP。用法：refer_e2e_board.sh [文本]
set -uo pipefail
TEXT="${1:-a person}"
OUT=/home/pi/wevisone_refer/e2e_out.json

python3 - "$TEXT" "$OUT" <<'PY'
import json, sys, time, urllib.error, urllib.parse, urllib.request
text, out = sys.argv[1], sys.argv[2]
B = "http://127.0.0.1:5010"

def req(path, data=None):
    kw = {}
    if data is not None:
        kw = dict(data=json.dumps(data).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    return json.load(urllib.request.urlopen(urllib.request.Request(B + path, **kw),
                                            timeout=30))

try:
    print("POST /api/refer →", req("/api/refer", {"text": text}))
except urllib.error.HTTPError as e:
    print("POST 返回", e.code, e.read().decode()[:120], "（409=任务已在跑，直接轮询）")
for _ in range(720):                      # 最长 1h（万张库量级留量）
    time.sleep(5)
    st = req("/api/refer/status")
    print("  %s/%s running=%s counts=%s" % (st.get("done"), st.get("total"),
                                            st.get("running"), st.get("counts")))
    if not st.get("running"):
        break
res = req("/api/refer/results?text=" + urllib.parse.quote(text))
open(out, "w").write(json.dumps(res, ensure_ascii=False, indent=1))
from collections import Counter
print("verdicts:", dict(Counter(v.get("verdict") for v in res["files"].values())))
print("saved", out)
PY
echo DONE
