# lfm/ — LFM2.5-VL-1.6B vs gecko-guard-1b vs Qwen3-VL-2B 测试资产索引

结论全文见 ../NOTES.md（2026-11-24/25 三个条目：质量对比、LLM 塔测速、视觉塔测速）。

## 模型文件
- `../models/LFM2.5-VL-1.6B/`            原始 bf16（3.2GB，LiquidAI，hf-mirror 下载）
- `../models/LFM2.5-VL-1.6B-lm-lfm2/`    拆出的语言塔 Lfm2ForCausalLM（1.17B，供 rkllm）
- `lfm25vl-1.6b_w8a8_rk3588.rkllm`       LFM 语言塔 w8a8（1454MB；gecko 同法 788MB）

## 脚本
| 文件 | 用途 | 环境 |
|---|---|---|
| host_baseline_lfm.py | 5 图 desc/guard 基线 | llama |
| extract_language_model.py | VL 拆塔（含键名映射说明） | llama |
| export_rkllm.py | 语言塔 → RKLLM w8a8（CWD 须 /tmp/rkllm_run_lfm） | rkllm |
| test_board_images_lfm.py | 板端 ROI 图双 prompt 对比 | llama |
| bench_host.py gecko\|lfm | 宿主机 prefill/decode 测速 | llama/vllm |
| bench_vision_host.py | 宿主机视觉塔测速（gecko 段用 vllm env 单独跑） | llama |
| gen_bench.cpp | 板上 LLM 塔测速（PROMPT 预渲染+GENERATE） | 板上 g++ |
| vision_bench.cpp | 板上视觉塔测速（**必须 3 核 mask**，已内置） | 板上 g++ |
| excl_vision_bench.sh | 独占测速 v1（停服务→测→trap 重启） | 板上 |
| excl_vision_bench2.sh | 独占测速 v2（加 sudo 锁 performance） | 板上 |
| export_vision_onnx.py / export_vision_rknn.py | LFM 视觉塔定形导出（写好**未跑**） | llama / rknn |

## 板端资产（/home/pi/rrbench/）
gen_bench + 3 个 prompts、vision_bench、gecko/lfm rkllm、gecko 视觉 rknn(657MB)、
excl_vision_bench{,2}.sh。线上服务未受影响（trap 保障，三轮测完均自动重启）。

## 状态：已收尾（2026-11-25）
- 锁频独占终值已入 NOTES：Qwen3-VL ViT 1622ms / gecko InternViT 1980ms，调频与服务均已还原。
- 未跑：export_vision_onnx.py / export_vision_rknn.py（LFM 视觉塔定形导出，脚本就绪，
  仅当真要推 LFM 上板时再跑）。
