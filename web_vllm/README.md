# web_vllm — Qwen-VL + BGE 行人布控平台（端口 5003）

RTSP 取帧 → YOLOv8 行人检测 → Qwen-VL 生成描述/判断 → BGE 文本向量与布控规则匹配 → 告警落盘 + Web 展示。VLM 为进程内加载（transformers 或 llama-cpp-python GGUF 二选一），不依赖 vLLM 服务。

## 所需模型与下载

| 模型 | 用途 | 下载地址 |
|---|---|---|
| Qwen3-VL-2B-Instruct | VLM 基座 | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct |
| LoRA 合并模型（默认） | VLM 微调权重 | 本地微调（LLaMA-Factory 导出），无公开下载；脚本默认指向本地微调模型目录，用 `VLM_MODEL_NAME` 覆盖即可 |
| Qwen3-VL GGUF + mmproj | VLM 备选 GGUF 后端 | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF （需同时下 `.gguf` 与 `mmproj*.gguf`） |
| bge-small-zh-v1.5 | 文本向量 | https://huggingface.co/BAAI/bge-small-zh-v1.5 |
| YOLOv8n | 行人检测 | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt |

```bash
export HF_ENDPOINT=https://hf-mirror.com   # 国内镜像
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --local-dir <本地目录>
huggingface-cli download BAAI/bge-small-zh-v1.5 --local-dir ../models/bge-small-zh-v1.5
wget -O yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
```

> LoRA 合并模型目录必须带完整 base metadata（config/processor/chat_template），否则 HF 后端加载失败；换用基座只需把 `VLM_MODEL_NAME` 指向上面下载的基座目录。

## 安装

```bash
conda activate FGCLIP2     # 或等价环境（GPU + 系统 ffmpeg）
pip install -r requirements.txt
```

## 运行

```bash
bash use_vllm_web.sh       # 杀旧进程 → conda FGCLIP2 → 设环境变量 → python app.py
# 访问 http://localhost:5003
```

覆盖默认配置（`use_vllm_web.sh` 内变量均可用环境变量替换）：

```bash
# 用未微调基座（不设置则用脚本默认指向的本地微调模型）
VLM_MODEL_NAME=<Qwen3-VL-2B-Instruct 本地目录> bash use_vllm_web.sh

# 用 GGUF 后端（免 transformers，必须带 mmproj 才能处理图片）
VLM_MODEL_FORMAT=gguf \
VLM_MODEL_NAME=/path/to/Qwen3VL-2B-Instruct-Q8_0.gguf \
VLM_MMPROJ_PATH=/path/to/mmproj-F16.gguf \
bash use_vllm_web.sh

# 切匹配模式：rule_direct（默认，VLM 直判规则）| description（+BGE）| structured（54 属性符号）| combined
VLM_MATCH_MODE=description bash use_vllm_web.sh

# 开调试捕获：所有检出行人（无论是否命中规则）落 ROI/原图 + 描述快照，/debug 页浏览
VLM_DEBUG_CAPTURE=1 bash use_vllm_web.sh
```

关键默认值：`EMBEDDING_MODEL_NAME=../models/bge-small-zh-v1.5`、`VLM_DEVICE=cuda:0`、`CUDA_VISIBLE_DEVICES=0`。

## 使用流程

1. `/devices` 添加 RTSP 设备（每 5s 自动心跳探测在线；心跳写回只合并 status 字段，不会覆盖并发编辑中的过滤等配置）；
2. `/rules` 创建规则：中文 positive/negative 文本、threshold、score_diff、interval（默认 60s）；保存写 `data/tasks.json` 并热刷新（规则统一走 `/api/tasks`，独立 `/api/rules` 已删除）；
3. `/filters` 按设备配置过滤：ROI 矩形/多边形（多边形按脚点判定）、朝向过滤（Front/Side/Back 子集）、低质量框阈值（min_box_w/h）；保存走 `PUT /api/devices/<id>`，服务端白名单清洗后热刷新免重启；
4. 启动即自动加载模型并开始监控；
5. `/alerts` 查看告警（按天浏览）；`/debug` 查看调试捕获（需 `VLM_DEBUG_CAPTURE=1`，可一键清空防磁盘堆积）。

触发条件（向量路径）：`best_pos ≥ threshold 且 > max_neg + score_diff`。

## 数据文件（data/，纯 JSON）

```
devices.json                             设备与在线状态（含 roi_regions/roi_polygons/orientation_filter/min_box_* 过滤配置）
tasks.json                               任务 = 设备 + 规则（规则持久化于此）
detection_log.json                       检测日志（≤1000 条）
alerts_history/alerts_YYYY-MM-DD.json    按天告警
alerts_images/<日期>/<设备>/<规则>/{roi,original}/alert_<ms>_<n>.jpg
debug_log.json                           调试捕获日志（VLM_DEBUG_CAPTURE=1 时写入）
debug_images/<日期>/<设备>/{roi,original}/  调试捕获图片
```

## API

页面：`/`、`/devices`、`/rules`、`/alerts`、`/debug`、`/filters`。

JSON API：`/api/devices`（CRUD；PUT 额外收 `roi_regions`/`roi_polygons`/`orientation_filter`/`min_box_w`/`min_box_h`）、`/api/tasks`（CRUD，规则即任务）、`/api/alerts`（GET/DELETE/clear 均支持 `?date=YYYY-MM-DD`，缺省今天，非法日期 400）、`/api/alerts/dates`（有告警的日期列表，今天恒首位）、`/api/debug`（`?limit=N`）与 `/api/debug/clear`、`/api/video/frame/<device_id>`、`/api/monitoring/status|start|stop`；静态图：`/data/alerts_images/<path>`、`/data/debug_images/<path>`。

> 注：独立的 `/api/rules` 与 `/api/logs` 端点已移除（规则统一走 `/api/tasks`；`detection_log.json` 仍由后台写入但不再提供查询 API）。

## 注意

- 与 web_vllm_cpp（默认同端口 5003，其可用 `WEB_VLLM_PORT` 改端口）不要同时运行。
- 代码内模型路径 fallback 指向仓库根的 `../models/`（如 `../models/bge-small-zh-v1.5`），本目录下无 `models/` 子目录。
