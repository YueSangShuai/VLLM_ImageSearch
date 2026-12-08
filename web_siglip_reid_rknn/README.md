# web_siglip_reid_rknn：SigLIP2 行人图文直接匹配（RK3588 NPU）

框架复刻自 `../web_vllm_rknn`（YOLOv8n 检测 → 裁剪 → 嵌入 → 规则匹配 → web 告警/调试捕获），
推理核心把「Qwen3-VL-2B 生成中文描述 + BGE-small-zh 文本匹配」两级结构替换为
**MarketaJu/siglip2-person-description-reid 图文同空间直接匹配**：

```
RTSP 帧 → YOLOv8n(NPU) 行人检测 → ROI 裁剪(224x224)
        → SigLIP 视觉塔(NPU, RKNN fp16) → 768-d 归一化图像向量
规则(英文属性短句) → SigLIP 文本塔(CPU, ONNX Runtime + Gemma sentencepiece) → 768-d 文本向量
        → cosine × 阈值/冷却 → 告警（web 展示 ROI/原图/逐规则分数）
```

与旧框架的关键差异：

| | web_vllm_rknn | 本项目 |
|---|---|---|
| 行人理解 | VLM 生成中文描述（秒级/人） | 视觉塔直接出向量（几十 ms/人） |
| 规则匹配 | BGE 描述×规则（中文） | SigLIP 图像×规则（**英文**，同空间） |
| 分值尺度 | 0.35–0.6 | **0.10–0.22**（PETA 实测：正 ~0.15-0.22，无关 ≈0）|
| 符号/属性支线 | attr_head（绑定 Qwen 嵌入） | 已移除 |
| 分词 | WordPiece（手写 C++） | Gemma sentencepiece（官方库交叉编译）|

规则写法（`data/tasks.json`，`positive` 优先，回退 `text`；`negative` 可选，同空间编码，
`pos ≥ threshold 且 pos > max(neg)+score_diff` 才告警——web 规则页负样本框一行一条；
板端现行写法为英文完整句 caption，规则 name/设备名保留中文仅作 UI 显示）：
```json
{"name": "黑色上装", "text": "a person wearing black upper clothing",
 "positive": ["a young man wearing black upper clothing"],
 "negative": ["a young man wearing white upper clothing"],
 "threshold": 0.2, "interval": 60, "enabled": true}
```
改规则阈值走 `PUT /api/tasks/<id>` 热生效（server.cpp 会调 refreshRules）；直接改
tasks.json 不会刷新已加载规则。

## 目录

- `export/` — x86 主机：`onnx_export.py`（拆塔 ONNX + golden）、`rknn_convert.py`（视觉塔 RKNN + 模拟器对拍）
- `onnx/`、`rknn/`、`golden/` — 模型产物与 x86 golden（板端文本塔用 int8 动态量化版
  `siglip_text_int8.onnx`，269MB，fp32 的 1077MB 板上放不下；golden cos≥0.992）
- `cpp/` — C++ 工程（`build_scripts/build_sentencepiece_aarch64.sh` → `build_aarch64.sh`）
- `scripts/golden/` — 板端对拍（`export_golden.py` + `rknn_check.cpp`）
- `scripts/deploy|e2e` — 推板 / 端到端验证（沿用 web_vllm_rknn 通道，板端地址见 scripts/deploy/ssh_pi.py）
- `output/` — 部署包（`run_web_rk.sh` / `run_bench_rk.sh`，scp 上板即用）

## 快速开始

```bash
# x86：产出模型（已完成可跳过）
/home/yuesang/miniconda3/envs/rknn/bin/python export/onnx_export.py
/home/yuesang/miniconda3/envs/rknn/bin/python export/rknn_convert.py
/home/yuesang/miniconda3/envs/rknn/bin/python scripts/golden/export_golden.py

# x86：交叉编译（sp 只需一次；sp 源 = third_party/sentencepiece-src v0.2.0 GitHub 克隆，
#        其 src/CMakeLists.txt 已本地修补 CMAKE_INSTALL_INCDIR→INCLUDEDIR）
bash cpp/build_scripts/build_sentencepiece_aarch64.sh
bash cpp/build_scripts/build_aarch64.sh

# 上板 + 验证
bash scripts/deploy/push_full.sh                 # 推 output/ → 板端（地址见 scripts/deploy/ssh_pi.py）
# 板上：cd ~/output && bash run_web_rk.sh
#      ./rknn_check models/siglip_vision_fp16.rknn scripts/golden/raw   # NPU golden
#      bash scripts/e2e/e2e_add_rule.sh   # 注入近必中英文规则看全链路
#      bash scripts/e2e/e2e_finalize.sh   # 清理并恢复
```

阈值环境变量：`SIGLIP_DEFAULT_THRESHOLD`（规则未写 threshold 时生效；run_web_rk.sh 默认
0.20，11-17 起从 0.15 上调——0.15 时误报为主，0.20 更保守）。web 端口默认 5004
（`WEB_VLLM_PORT` 可覆盖）。调试捕获 `DEBUG_CAPTURE=1` → web `/debug` 页看每个行人的
逐规则 cosine 明细。

## 已知边界

- 规则必须英文（模型训练分布 = PEDES 风格英文描述句；逗号短句与完整句 caption 均在分布内，
  整句风格得分分布略移，阈值需随之重调）；中文输入走 byte-fallback 产生乱码 token，
  分数自然塌缩（不漏报变误报，但会漏报）。
- SigLIP 绝对分值低，规则文本写错时几乎必然不告警（漏报友好、误报不友好，与 BGE 相反）。
- 视觉塔 w8a8 量化未做（fp16 golden cos≥0.9998 已够）；文本塔在 CPU 仅规则编辑时触发，无需转 NPU。
- 低分辨率行人（bbox 宽 <60px 量级）属性基本不可判——子码流(704x576)下 bbox 仅 25–40px
  是板端误判主因；设备务必用主码流（`stream_type: main`，且改 devices.json 后需重启进程，
  设备列表只在 Monitor 构造时读一次）。

## 板端调优记录（2026-11-17）

68min/501 捕获/37 命中的 debug 拉取核验：阈值 0.15 时以误判为主（确认正确仅 2/45 图×规则对）。
全部 17 条规则 threshold 0.15→0.20（PUT /api/tasks 热生效）后几乎静音（历史 45 命中只剩 1，
且是确认误判）。主因是子码流低分辨率，三台设备已切 main 流（bbox 宽中位 33→94 / 51→213px）。
遗留：电梯厅 4K 取帧常在 5s 超时线上（online/offline 抖动）。全程见 `BUILD_CHANGES.md`。

进展与踩坑记录见 `PLAN.md` 末尾「进展记录」与 `BUILD_CHANGES.md`。
