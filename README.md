# FG-CLIP — 细粒度图文对齐模型与行人布控检索系统

本仓库基于开源 [FG-CLIP（360CVGroup，ICML 2025，arXiv:2505.05071）](https://github.com/360CVGroup/FG-CLIP) 改造，包含四部分工作：

1. **FG-CLIP 细粒度图文模型**的训练与评测（上游能力：长文本、region 级 caption、正/负例硬样本）；
2. **行人属性分类扩展**：在 FG-CLIP 上加 54 个二分类属性头（性别/年龄/帽子/眼镜/上下装颜色款式等），在 PEDRA/PA-100K 风格数据上训练；另有 `qwen_classifer/`（Qwen3-VL 视觉塔 + 线性头属性分类，产出板端 attr_head.bin）与 `vit_align/`（冻结 Qwen3-VL 视觉塔 + 投影头对齐冻结 BGE 文本空间的图文向量化框架）；
3. **端侧部署管线**：把训练产物拆分为 image/text 双模型并导出 ONNX，供下游多个推理服务（`web*/` 各目录）消费；
4. **端侧推理服务群**：行人布控/图文实测平台（web → web_vllm → web_vllm_cpp → web_vllm_rknn 四代移植）、文搜图（web_text2img_rknn）、siglip2 reid（web_siglip_reid_rknn），以及 `structbert_npu/`（RKLLM 语言塔/视觉塔替换实验）。

整体定位：**FG-CLIP 训练/导出侧 + 多端行人布控推理服务** 的 monorepo。

> 📖 **深入阅读**：架构与实现细节（模型结构、Loss 设计、54 属性体系、导出管线、端侧服务谱系）见 **[技术文档 TECHNICAL.md](TECHNICAL.md)**；第三方依赖重建见 [DEPENDENCIES.md](DEPENDENCIES.md)。

---

## 目录结构

```
FG-CLIP/
├── fgclip/                  # 实际使用的 Python 包（模型、训练、评测）
│   ├── model/clip_strc/     #   FGCLIPModel、ClassificationHead（本地新增）、modeling_clip
│   ├── train/               #   train_fgclip.py（训练主入口）、clean_clip_trainer.py
│   └── eval/                #   COCO 检索 / IN1K / IN-V2 / FG-OVD / 行人属性分类评测
├── configs/                 # classifier_config.yaml（54 属性）、train_classification.yaml
├── scripts/                 # 训练/评测 shell 与 YAML 配置
├── tools/                   # export_fgclip_to_onnx.py（独立 ONNX 导出线）、fgclip_loader.py
├── models/                  # 部署配套权重：bge-small-zh-v1.5、qwen2.5-vl-3b-instruct、
│                            #   qwen3vl-ft GGUF+mmproj、onnx/（BGE/YOLO）
├── qwen_classifer/          # Qwen3-VL 视觉塔 + 线性头属性分类训练（产出板端 attr_head.bin）
├── vit_align/               # 冻结视觉塔+投影头 对齐冻结 BGE 的图文向量化框架（core/ + tools/）
├── structbert_npu/          # RKLLM 语言塔/视觉塔替换实验（lfm/、gecko/、rkllm/，见 NOTES.md）
├── web*/                    # 端侧推理服务群（见下表，各有独立 README）
├── web_config/              # 板端服务（web_vllm_rknn / web_siglip_reid_rknn）的部署配置
├── TECHNICAL.md             # 技术文档（架构与实现细节）
├── EXPERIMENT_REPORT.md     # web → cpp → rknn 三阶段端侧移植试验报告
└── DEPENDENCIES.md          # monorepo 全部第三方依赖与来源说明
```

> 权重与训练产物（`checkpoints/`、`split_models/`、`onnx_exports/` 等输出目录）均不入库（.gitignore 排除），需自行下载或从训练产物导出。

### 下游推理服务（各目录均有独立 README）

| 目录 | 说明 | 端口 |
|---|---|---|
| [`web/`](web/README.md) | Flask + FG-CLIP 匹配的 RTSP 行人布控原型 | 5001 |
| [`web_vllm/`](web_vllm/README.md) | Flask + Qwen-VL 描述 + BGE 匹配的布控平台 | 5003 |
| [`web_vllm_cpp/`](web_vllm_cpp/README.md) | web_vllm 的 C++17 CPU 移植（llama.cpp + ONNX Runtime） | 5003 |
| [`web_vllm_rknn/`](web_vllm_rknn/README.md) | 「图文实测平台」RK3588 NPU 版（RKNN + RKLLM）：BGE 初筛 → 可选 Reranker 核验 → 文搜图 | 5003(板) |
| [`web_siglip_reid_rknn/`](web_siglip_reid_rknn/README.md) | siglip2 行人描述 reid 版文搜图（RK3588） | 5004(板) |
| [`web_text2img_rknn/`](web_text2img_rknn/README.md) | MARS 双塔文搜图服务（RK3588，逐字节复刻对齐 x86） | 5005(板) |

服务间派生关系与各自推理链路详见 [TECHNICAL.md 第 7 节](TECHNICAL.md#7-端侧推理服务谱系web-目录群)。

---

## 安装

```bash
# 训练/评测环境（CUDA 12.4）
pip install -r requirements_fgclip2_minimind3v.txt
```

要点：

- 要求 `torch==2.6.0+cu124`、`transformers>=4.53,<5.0`。注意 `pyproject.toml` 中 pin 的 `transformers==4.41.0` 是上游遗留，**以 requirements 为准**。
- 基座模型 `qihoo360/fg-clip-base`（224px）或 `qihoo360/fg-clip-large`（https://huggingface.co/qihoo360/fg-clip-base ）；脚本中硬编码了本地副本路径，需按自己机器修改。

---

## 训练

### 行人属性分类（本地主训练线）

```bash
# 方式一：YAML 一键启动（配置见 scripts/train_classification.yaml）
bash scripts/train_classification.sh

# 方式二：直接看底层 deepspeed 命令
python scripts/run_train_classification.py --config scripts/train_classification.yaml
```

当前配置：冻结 vision/text 主干，只训 54 个分类头 + 投影层，bf16 + ZeRO-2，输出到 `./checkpoints/fgclip-classification`。训练数据为本地行人数据集（SYNTH-PEDES、MARS、PAB、PA-100K 等的 `json/*_new_*.json`，路径硬编码在 YAML 中，需按机器修改）。

属性定义在 `configs/classifier_config.yaml`：每个属性一对 yes/no 英文句子，同时用于文本侧对齐与分类头监督。

### FG-CLIP 二阶段微调（上游）

```bash
bash scripts/train.sh   # GRIT-12M + FineHARD，from_openai 时做位置嵌入插值扩展
```

---

## 评测

| 脚本 | 内容 |
|---|---|
| `scripts/eval_classification.sh` | 行人属性分类（PA-100K test） |
| `scripts/eval/eval_in1k.sh` / `eval_inv2.sh` | ImageNet-1K / V2 zero-shot |
| `scripts/eval/eval_coco_retrieval.sh` | COCO 图文检索 |
| `scripts/eval/eval_fgovd.sh` | FG-OVD 细粒度开放词汇检测 |
| `scripts/eval/eval_long.sh` | 长文本检索（ShareGPT4V-1K + DCI，max_length 248） |

```bash
# 例：属性分类评测
python -m fgclip.eval.eval_classification \
    --model_path ./checkpoints/fgclip-classification \
    --model_base qihoo360/fg-clip-base \
    --classifier_yaml ./configs/classifier_config.yaml --batch_size 64
```

---

## 模型拆分与 ONNX 导出（供部署侧使用）

```bash
# 1) 把带分类头的 checkpoint 拆成 image_model / text_model 两个独立模型
python split_fgclip_model.py --checkpoint ./checkpoints/fgclip-classification --output ./split_models

# 2) 拆分模型 → ONNX（image 侧输出 image_features[B,512] + classification_output[B,108]）
python export_to_onnx.py

# 另一条独立导出线（不依赖 fgclip 包，直接读 HF 权重，自带数值校验）
python tools/export_fgclip_to_onnx.py --model_path <fg-clip 本地目录> \
    --output_dir ./onnx_exports --opset 14 --verify
```

产物被下游 web 服务消费：`onnx_exports/`（web/ 的属性分类）、`models/onnx/*`（BGE/YOLO，web_vllm*）、`models/qwen3vl-ft-*/…gguf`（web_vllm_cpp）。

---

## 已知坑

- `fg_clip` 是指向不存在目录的坏符号链接（上游包名残留），新代码一律 `import fgclip`；根目录 `export_onnx.py` 因依赖 `fg_clip` 已失效。
- `scripts/eval/eval_coco_boxcls.sh` 中模块名 `myclip.` 是旧包名残留，应为 `fgclip.`。
- `fgclip/eval/shareg4v_retrieval.py` 顶部 `import torch_npu`，GPU 环境需注释掉才能跑长文本评测。
- 大量配置硬编码本地绝对路径，迁移机器时全局搜索替换。

## 许可

[Apache-2.0](LICENSE)（随上游 FG-CLIP）。
