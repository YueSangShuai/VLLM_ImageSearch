# web_vllm_cpp — 行人布控平台 C++17 CPU 版（端口 5003）

[web_vllm/](../web_vllm/README.md) 的 C++ 移植：前端页面与 REST 契约不变，全链路进程内推理（llama.cpp + ONNX Runtime），纯 CPU 运行，无 vLLM 等外部服务。

## 所需模型与下载（models/）

| 模型 | 用途 | 获取方式 |
|---|---|---|
| qwen3vl-ft-f16.gguf + mmproj | VLM | 本地由微调模型转 GGUF（基座 https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct ）；**未微调可直接用官方 GGUF 替代**：https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF （下 model + mmproj 两个文件，改 `run_web.sh` 路径即可） |
| bge-small-zh-v1.5 | 文本向量 | https://huggingface.co/BAAI/bge-small-zh-v1.5 （`vocab.txt` 取自此仓库；`onnx/bge-small-zh.onnx` 由 `torch.onnx.export` 从该仓库导出） |
| yolov8n-dyn.onnx | 行人检测 | 由 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt 以动态 H/W 导出：`YOLO('yolov8n.pt').export(format='onnx', dynamic=True, imgsz=640)` |

## 构建（x86 CPU，全源码编译）

```bash
# 前置：cmake、g++、Python>=3.10（ORT 构建用，ORT_PYTHON 可指定）、系统 ffmpeg
# 代理：PROXY=http://<代理地址:端口> 指定、PROXY= 关闭；增量编译加 SKIP_CLEAN=1

bash build_scripts/cpu/build_thirdparty.sh   # ① ONNX Runtime 1.18.1 源码编译（首次 15~30 分钟）
                                             # ② llama_buildsrc CPU 共享库
bash build_scripts/cpu/build_app.sh          # 编译应用 + 组装 output/cpu/ + ldd 自检
```

注意：本项目只能宿主机构建（无 Docker 路线）；构建体系权威说明见 BUILD_CHANGES.md，PLAN/PROGRESS 中 `build_host.sh` 等均为旧脚本名。

## 运行

```bash
./output/cpu/run_web.sh                              # 默认端口 5003（WEB_VLLM_PORT 可改），模型指仓库内 models/
VLM_MATCH_MODE=rule_direct ./output/cpu/run_web.sh   # 默认 combined；追求吞吐用 rule_direct 或 Q4 GGUF
VLM_DEBUG_CAPTURE=1 ./output/cpu/run_web.sh          # 全量检出落盘，/debug 页浏览（VLM_DEBUG_LOG_MAX 封顶、逐出连带删图）
pkill -f "web_vllm_cpp/output/cpu/web_vllm_cpp"      # 停止
./output/cpu/run_bench.sh                            # 模型耗时基准（--help 看参数）
```

页面 `/ /devices /rules /alerts /debug /filters`，添加设备 → 配规则 →（可选 `/filters` 配按设备 ROI 矩形/多边形（脚点判定）、朝向子集、min_box_w/h 低质量框过滤）→ 自动监控告警，操作与 web_vllm 一致。

API 要点：`PUT /api/devices/<id>` 收 `roi_regions`/`roi_polygons`/`orientation_filter`/`min_box_w`/`min_box_h`（白名单清洗后热刷新免重启）；告警 GET/DELETE/clear 支持 `?date=YYYY-MM-DD`（缺省今天、非法 400），`/api/alerts/dates` 列出有告警日期（今天恒首位）；独立 `/api/rules`、`/api/logs` 已删除（规则统一走 `/api/tasks`）。其余 env（描述/判题 prompt、温度、repetition penalty、ctx/GPU layers 等）以 `src/config.cpp` 为准。

## 交叉编译（aarch64）与离线构建

```bash
# x86 主机交叉编译（免 root，官方 jammy 交叉 deb 解包到 third_party/aarch64-cross/）
bash build_scripts/aarch64/setup_cross_toolchain.sh    # 仅首次
bash build_scripts/aarch64/build_thirdparty.sh
bash build_scripts/aarch64/build_app.sh
# rsync output/aarch64/（保持 仓库根/output/aarch64 布局）到目标机，跑其 run_web.sh

# 无外网目标机原生编译：有网机拉物料（~300MB），目标机 apply 后免联网
bash build_scripts/offline/fetch_offline.sh
# 目标机：bash build_scripts/offline/apply_offline.sh && cpu/ 两脚本
```

## 数值对齐 / 契约回归

```bash
# golden/ 为 Python 版基准：BGE 以 bge_golden.json 的 vectors 为准（tokenized 记录不可信）
bash scripts/rest_ab_test.sh    # 起 Python 版(5004) vs C++ 版(5005) 逐端点 diff，需 Python 版环境
```

## 目录速查

`src/` 源码；`llama_buildsrc/` vendored llama.cpp；`third_party/` 依赖与工具链；`build_scripts/{cpu,aarch64,common,offline}/`；`data/` JSON 持久化与告警落盘（与 Python 版解耦）；`output/{cpu,aarch64}/` 产物。

## 注意

- 与 web_vllm（默认同端口 5003，可用 `WEB_VLLM_PORT` 改）不要同时运行。
- [web_vllm_rknn/](../web_vllm_rknn/README.md) 以本项目为基座移植 RK3588，页面与匹配逻辑已分叉（rknn 侧删了符号规则/负样本、加了 Reranker 核验与文搜图）；`templates/` 仍是 rknn 构建时的共享真源，但 rules/alerts/debug/filters 的 rknn 改动只进 rknn 仓库侧 `cpp/static/`。
- `scripts/package_deploy.sh` 是已删除的 GPU 线遗留，勿用。
