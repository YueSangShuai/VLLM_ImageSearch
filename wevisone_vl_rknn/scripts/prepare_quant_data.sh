#!/usr/bin/env bash
# 生成 RKLLM w8a8 量化校准数据（data/llm_inputs.json + data/llm_inputs/）
# 用法：conda activate rkllm && bash scripts/prepare_quant_data.sh
# 复用 web_vllm_rknn 的 make_input_embeds_for_quantize.py（--model_type=qwen3vl 即走 Qwen3VL 类）；
# 校准 prompt 换为 WeVisOne 的 object-level 任务形态（输出 <box><x1>…</box>），保证与板端任务同分布。
# 注意：该脚本按 CWD 相对路径读写 data/，故必须在本目录根下运行（本脚本已处理）。
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONNOUSERSITE=1

# 1) 校准图（官方 demo 样例图，小文件直连 GitHub 即可）
IMGDIR="$HERE/data/datasets"
mkdir -p "$IMGDIR"
for im in livingroom.jpg seabreeze.jpg; do
  [ -s "$IMGDIR/$im" ] || curl -sL --retry 3 \
    "https://raw.githubusercontent.com/Tencent/WeVisOne-VL/main/demo/examples/images/$im" \
    -o "$IMGDIR/$im"
done

# 2) datasets.json：detection / pointing / ocr 三种 prompt 形态混合
python3 - "$IMGDIR" <<'EOF'
import json, sys, os
imgdir = sys.argv[1]
cases = [
    ("livingroom.jpg", "Detect all instances in the image: sofa, pillow, lamp, table."),
    ("livingroom.jpg", "Locate the objects in the image."),
    ("seabreeze.jpg",  "Detect all instances in the image: person."),
    ("seabreeze.jpg",  "Point to the main subject."),
    ("livingroom.jpg", "Recognize all the text in the image."),
]
data = [{"image_path": "data/datasets", "image": im, "input": p} for im, p in cases]
json.dump(data, open("data/datasets.json", "w"), indent=2, ensure_ascii=False)
print(f"datasets.json: {len(data)} 条")
EOF

# 3) 生成 embeds 校准集（输出即 data/llm_inputs.json，与 export_rkllm.sh 衔接）
cd "$HERE"
python ../web_vllm_rknn/rknn-llm/examples/multimodal_model_demo/data/make_input_embeds_for_quantize.py \
  --path="$HERE/models/WeVisOne-VL-2B" --model_type=qwen3vl

echo "OK: data/llm_inputs.json（$(python3 -c "import json;print(len(json.load(open('data/llm_inputs.json'))))" ) 条）"
