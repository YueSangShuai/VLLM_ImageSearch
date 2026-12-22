#!/usr/bin/env bash
# 词表/坐标 token 核验（任何带 python 的 env 均可，无需 rknn/rkllm）
# 结论以本脚本实测为准（旧记录 2026-12-15 曾测得坐标 token 为普通 added token；
# tokenizer 若换代须重跑，本脚本已实测 special 标志、不再硬下结论）。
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
# 坐标 token 是否为 special=True 的原子 token 决定板端能否按文本解析——必须实测而非写死结论。
coord_set = {f"<{c}>" for c in coords}
coord_special = [x["content"] for x in at if x["content"] in coord_set and x.get("special")]
print(f"coord special : {len(coord_special)}/{len(coords)} special=True")
# id 越界（>= vocab_size）意味着板端按文本/词表解析拿不到这些 token，同样不能打 [OK]。
vs = cfg["text_config"]["vocab_size"]
coord_ids = [x["id"] for x in at if x["content"] in coord_set]
print(f"coord id range: [{min(coord_ids)},{max(coord_ids)}] (须 < vocab_size {vs})")
assert coord_ids and max(coord_ids) < vs, \
    f"坐标 token id 越界（max={max(coord_ids) if coord_ids else None} vs vocab_size={vs}），板端文本解析不可信"
assert not os.path.exists(f"{m}/preprocessor_config.json") and os.path.exists(f"{m}/processor_config.json"), \
    "processor 配置文件名需留意（新仓库用 processor_config.json，老 transformers 找 preprocessor_config.json）"
if coord_special:
    print(f"\n[注意] 坐标 token 含 {len(coord_special)} 个 special=True（原子 token）——"
          f"板端须按原子 token id 处理，不能纯文本拼接解析")
else:
    print("\n[OK] 坐标 token 均为非 special 的 added token，板端可按文本解析")
EOF
