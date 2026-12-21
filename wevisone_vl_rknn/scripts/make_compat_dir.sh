#!/usr/bin/env bash
# 生成 transformers 4.57（rknn env）可用的兼容模型目录：软链权重 + 改写新版 schema
# 两处 schema 差（2026-12-15 实测）：
#   1) text_config.rope_parameters(5.x, rope_theta 内嵌) → rope_scaling + rope_theta(4.57)
#   2) tokenizer_config.extra_special_tokens: list(5.x) → dict(4.57)
# 原 models/WeVisOne-VL-2B/ 不动；rkllm env(5.8) 用原目录。
set -euo pipefail
cd "$(dirname "$0")/.."
M=models/WeVisOne-VL-2B; C=$M-compat457
[ -e "$C/config.json" ] && { echo "已存在 $C"; exit 0; }
mkdir -p "$C"
python3 - "$M" "$C" <<'EOF'
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
for f in os.listdir(src):
    if f in ('config.json', 'tokenizer_config.json'): continue
    os.symlink(os.path.join(src, f), os.path.join(dst, f))
c = json.load(open(f"{src}/config.json"))
rp = c["text_config"].pop("rope_parameters")
c["text_config"]["rope_scaling"] = {k: v for k, v in rp.items() if k != "rope_theta"}
c["text_config"]["rope_theta"] = rp["rope_theta"]
json.dump(c, open(f"{dst}/config.json", "w"), indent=2)
t = json.load(open(f"{src}/tokenizer_config.json"))
if isinstance(t.get("extra_special_tokens"), list):
    t["extra_special_tokens"] = {x: x for x in t["extra_special_tokens"]}
json.dump(t, open(f"{dst}/tokenizer_config.json", "w"), indent=2)
print(f"[OK] {dst} 就绪（config/tokenizer_config 已改写，其余软链）")
EOF
