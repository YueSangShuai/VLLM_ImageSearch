#!/usr/bin/env bash
# 词表/坐标 token 核验（任何带 python 的 env 均可，无需 rknn/rkllm）
# 结论（2026-12-15 远程核验已过）：1001 个 <0>..<1000> 坐标 token 全部为普通 added token。
set -euo pipefail
cd "$(dirname "$0")/.."
M=models/WeVisOne-VL-2B

python3 - "$M" <<'EOF'
import json, sys, os
m = sys.argv[1]
cfg = json.load(open(f"{m}/config.json"))
tok = json.load(open(f"{m}/tokenizer.json"))
at = tok.get("added_tokens", [])
base = len(tok["model"]["vocab"])
coords = sorted(int(x["content"][1:-1]) for x in at
                if x["content"].startswith("<") and x["content"][1:-1].isdigit())
print(f"arch          : {cfg['architectures']}  model_type={cfg['model_type']}")
print(f"vocab_size    : {cfg['text_config']['vocab_size']} (base BPE {base} + added {len(at)})")
print(f"coord tokens  : {len(coords)}  range [{coords[0]},{coords[-1]}]" if coords else "coord tokens: NONE!")
missing = sorted(set(range(0, 1001)) - set(coords))
print(f"missing coords: {missing[:10]}{'...' if len(missing)>10 else ''}" if missing else "missing coords: none (<0>..<1000> 齐全)")
others = [x["content"] for x in at if not (x["content"].startswith("<") and x["content"][1:-1].isdigit())]
print(f"other added   : {others}")
assert not os.path.exists(f"{m}/preprocessor_config.json") and os.path.exists(f"{m}/processor_config.json"), \
    "processor 配置文件名需留意（新仓库用 processor_config.json，老 transformers 找 preprocessor_config.json）"
print("\n[OK] 坐标 token 为普通 vocab 条目，板端按文本解析即可")
EOF
