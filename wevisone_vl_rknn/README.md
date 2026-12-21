# wevisone_vl_rknn — WeVisOne-VL-2B 上板可行性测试

验证腾讯微信视觉的 [WeVisOne-VL-2B](https://github.com/Tencent/WeVisOne-VL)（2026-10 开源，检测/指代/计数/ pointing/OCR/分割/matting 一体）能否复用 [web_vllm_rknn/](../web_vllm_rknn/README.md) 已跑通的 RK3588 转换链（视觉塔 ONNX→RKNN + 语言塔 RKLLM）。本目录只做可行性验证，成功后再考虑并入 web_vllm_rknn 业务链路。

## 模型是什么

- HF：`tencent/WeVisOne-VL-2B`（另有 4B），Apache-2.0，单文件 `model.safetensors` 4.88 GB + `mask_decoder.pt` 40 MB。
- **架构就是 `Qwen3VLForConditionalGeneration`**（`model_type: qwen3_vl`），vision/text config 与已部署的 Qwen3-VL-2B-Instruct 同构（vision depth 24 / hidden 1024 / out 2048 / deepstack [5,11,17]；text 28 层 / hidden 2048）。
- 任务统一为结构化文本输出：坐标用词表 token `<0>`…`<1000>`，目标不存在输出 `None`；像素级任务（分割/matting）由 9.6M 的 mask decoder 在 LLM 之外二次解码。

## 可行性结论（静态分析，2026-12-15）

| 组件 | 判断 | 依据 |
|---|---|---|
| 语言塔 → .rkllm | ✅ 大概率直接可用 | rknn-llm `export_rkllm.py` 按 `--path` 用 transformers 加载，架构与 Qwen3-VL-2B 完全同名同构；w8a8/RKLLM 1.3.1 已在同尺寸基座上验证 |
| 视觉塔 → .rknn | ✅ 大概率直接可用 | `export_vision.py --model_name=qwen3-vl --path <wevisone>` 走的就是 `Qwen3VLForConditionalGeneration.visual`，vision_config 逐字段同基座（权重不同须重转，不能复用现成 .rknn） |
| 坐标 token | ⚠️ 需实测 | vocab 152680 vs 基座 151936（只 +744，而 `<0>`…`<1000>` 有 1001 个 → 基座词表可能本就含一部分，需 diff `tokenizer.json` 确认）；板端 C++/python 侧要能把坐标 token 正确 detokenize |
| mask decoder | ⚠️ 一期不做 | 需要 `<OBJ>` 位置的 hidden state + box + 多层 ViT 特征（deepstack 5/11/17），现有视觉 ONNX 是否导出这些中间特征未知；一期只验证 object-level 任务（纯文本输出，够用：detection/referring/counting/pointing/OCR） |
| transformers 版本 | ⚠️ 留意 | WeVisOne 官方 requirements transformers 5.12.1；本机 `rkllm` env 5.8.0 / `rknn` env 4.57.0 都支持 `qwen3_vl`，加载同名架构预计可行，报错再对 config 微调 |
| 板端资源 | ✅ | 与 Qwen3-VL-2B w8a8 同尺寸（.rkllm ≈2 GB 级），现网 3 核 NPU 方案可直接照搬 |

一句话：**主干转换预计零改动，风险集中在坐标 token 的 tokenize/detokenize 与像素 decoder 的外挂**——这两项都在一期用低成本实验判定。

### 词表实测（2026-12-15，tokenizer.json 已核验）

- base BPE 151643 + added_tokens 1036 = 152679（config vocab_size 152680）。
- `<0>`…`<1000>` 共 1001 个坐标 token **全部**是 added token；另有 `<ref> <box> <point> <polygon> <OBJ>` 等结构 token（多数与 Qwen 基座共用语义）。
- 坐标 token 是普通 vocab 条目、走 embedding，不是 control token → RKLLM 正常导出、板端按文本解析 `<123>` 形态即可，风险基本解除（仍留一条板上 detokenize 冒烟兜底）。

## 官方/社区调研（2026-12-15）

- **RKNN 官方**：rknn-llm **v1.3.1（2026-09-29，即最新 release，本仓 rknn-llm/ 就是它）**官方支持列表为 Qwen2-VL/Qwen3-VL、Qwen3.5、InternVL3、SmolVLM、MiniCPM-V、DeepSeekOCR、LFM2.5-VL 等，**无 WeVisOne，也没有针对非列表模型的通用教程**；官方路径就是 multimodal_model_demo 的 export 脚本（README「模型转换」+ examples README 第 41-56 行），我们已在 web_vllm_rknn 走通。结论：官方没有现成教程可抄，按 Qwen3-VL 路线自制转换即是正解。
- **社区**：GitHub 全网搜 `WeVisOne + rknn / rk3588` 的 issue/PR/仓库 **0 结果**——目前没人把 WeVisOne 上过瑞芯微 NPU（模型 2026-10 才开源），做成了就是社区首例。
- 相邻生态可参考：[yysu-888/WeVisOne.cpp](https://github.com/yysu-888/WeVisOne.cpp)（ggml/C++17 独立推理，CPU/Metal/CUDA，q4_k 量化跑通全部 7 个任务含 segment/matting）——它证明了 WeVisOne 可完全拆成「标准 Qwen3-VL 主干 + 外挂 decoder」的 C++ 实现，**若 NPU 路线受阻，aarch64 CPU ggml 是现成 Plan B**；另有 ComfyUI 集成 x2、MCP 插件等，均为 GPU/CPU 路线。

## 与 web_vllm_rknn 的关系（大量借用，不复制大文件）

| 需要的东西 | 位置 |
|---|---|
| 转换脚本（export_vision / export_rkllm / export_vision_rknn / make_input_embeds_for_quantize） | `../web_vllm_rknn/rknn-llm/examples/multimodal_model_demo/`（脚本支持 `--path`，直接指向本目录 `models/`） |
| 转换环境 | conda `rknn`（py3.10, rknn-toolkit2 2.5.0, transformers 4.57）/ `rkllm`（rkllm-toolkit 1.3.1, transformers 5.8），互斥；见 web_vllm_rknn/INSTALL.md |
| 板端 SSH/push 工具 | 本目录 `scripts/deploy/`（自 web_vllm_rknn 拷贝，板子 `pi@10.8.18.139`）；`scp_pi.py` 必须带 `push` 子命令 |
| 板端 runtime / C++ 部署参考 | `../web_vllm_rknn/rknn-llm/examples/multimodal_model_demo/deploy/`、`../web_vllm_rknn/cpp/` |
| 固件前提（kernel ≥6.1.141、rknpu ≥0.9.x） | 板上已就绪，无需重刷 |

## 使用顺序

```bash
bash scripts/download_model.sh          # 1) 拉 tencent/WeVisOne-VL-2B → models/
bash scripts/check_vocab.sh             # 2) 坐标 token / 词表 diff（纯文本分析，先于转换）
bash scripts/export_vision.sh           # 3) rknn env：视觉塔 ONNX → .rknn（CPU 仿真对拍）
bash scripts/prepare_quant_data.sh      # 4) 生成量化校准 llm_inputs.json
bash scripts/export_rkllm.sh            # 5) rkllm env：语言塔 → w8a8 .rkllm（CWD 须 ext4，如 /tmp）
bash scripts/deploy/push_test.sh        # 6) 推板上 + 板上 python/rkllm 冒烟（脚本待一期补）
```

逐条变更与实测数据记 [BUILD_CHANGES.md](BUILD_CHANGES.md)；分阶段计划与判定标准见 [PLAN.md](PLAN.md)。
