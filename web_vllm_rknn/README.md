# web_vllm_rknn — 多模态大模型图文实测平台 RK3588 NPU 版（板端端口 5003，前缀 /x-search）

[web_vllm_cpp/](../web_vllm_cpp/README.md) 向 RK3588（NanoPi R6S）的移植：VLM 走 RKNN（视觉塔）+ RKLLM（语言塔），YOLO 走 RKNN，BGE 走 ORT-CPU；在其之上已叠加二次核验、文搜图、常驻拉流等能力，页面/匹配逻辑已与 C++ 版分叉。当前链路：

**YOLO 检出 → VLM 中文描述 → BGE 语义初筛 →（可选）Qwen3-Reranker 二次核验 → 告警**；旁路能力：调试捕获页 `/debug`、文搜图 `/search`（vit_align 双塔，查询零 NPU）。逐条变更（含板端验收数据）见 `BUILD_CHANGES.md`，方案与实验记录见 `PLAN.md` / `TECH_REPORT.md`。

## 所需模型与下载

| 模型 | 用途 | 获取方式 |
|---|---|---|
| Qwen3-VL-2B-Instruct | VLM 基座（转换输入；板端 LLM 即用未微调基座） | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct |
| qwen3vl-ft-merged | LoRA 合并 HF 权重（视觉塔转换输入） | 无公开下载：LLaMA-Factory `llamafactory-cli export` 产出 → `models/qwen3vl-ft-merged/` |
| zkteco-person-describe-ft-vl-2b-rk3588.rknn | 板端 VLM 视觉塔（ft 版改名，全链路统一） | 本地转换产物（流程见下「模型转换」）；`models/rk3588/`，`npu_models/` 为软链合集 |
| qwen3-vl-2b-instruct_w8a8_rk3588.rkllm | 板端 VLM 语言塔 | 本地转换产物，同上 |
| qwen3-reranker-0.6b_w8a8_rk3588.rkllm | 二次核验（RKLLM 第二实例） | RKLLM 转换产物；仅存在于板上 models/（不在本仓库包内），丢失需重转 |
| vproj_head.bin | 文搜图 VPROJ1 头（ProjMLP+text_proj） | `vit_align/tools/export_head.py` 自 runs/mars_zh300/best.pt 导出 |
| attr_head.bin | 属性线性头（combined 模式随视觉前向产出，现已纯展示） | `qwen_classifer` 训练导出 |
| yolov8n_640_rk3588.rknn | 板端行人检测 | 由 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt 导出 ONNX 后转换：`python cpp/tools/convert_yolo_rknn.py yolov8n.onnx yolov8n_640_rk3588.rknn` |
| bge-small-zh-v1.5（→ bge-small-zh.onnx） | 文本向量（ORT-CPU），兼作文搜图文侧编码 | https://huggingface.co/BAAI/bge-small-zh-v1.5 |
| rknn-llm v1.3.1 | 转换工具链 + 板端 runtime | `git clone https://github.com/airockchip/rknn-llm.git` → `rknn-llm/` |

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --local-dir <本地目录>
huggingface-cli download BAAI/bge-small-zh-v1.5 --local-dir ../models/bge-small-zh-v1.5
```

## 一、x86 主机模型转换（两个互斥 conda 环境）

| 环境 | 关键包 | 用途 |
|---|---|---|
| `rknn`（py3.10） | rknn-toolkit2==2.5.0、torch 2.4.0+**cpu**、transformers==4.57.0 | 视觉塔 ONNX→.rknn、YOLO |
| `rkllm`（py3.10） | rkllm-toolkit 1.3.1 wheel、torch 2.6.0+cpu、transformers==5.8.0 | LLM→.rkllm（含 Reranker） |

安装细节见 `INSTALL.md`、`requirements_rknn.txt` / `requirements_rkllm.txt`（互斥勿同装；全程 `PYTHONNOUSERSITE=1`）。

```bash
# 1) LoRA 合并（rkllm-toolkit 无 --lora，必须喂合并后模型）
llamafactory-cli export ...   # → models/qwen3vl-ft-merged/
# 2) 视觉塔（rknn 环境，在 rknn-llm/examples/multimodal_model_demo/ 下）
python export/export_vision.py --model_name=qwen3-vl --height=448 --width=448   # → ONNX
python export/export_vision_rknn.py                                             # → .rknn
# 3) LLM（rkllm 环境）⚠️ CWD 必须在 ext4（如 /tmp），xfs 上会误报空间不足
python export/export_rkllm.py --target-platform rk3588 --num_npu_core 3 --quantized_dtype w8a8 --device cpu
# 4) 量化校准：make_input_embeds_for_quantize.py 生成 llm_inputs.json，另需 ln -s 成 inputs.json
# 5) YOLO：python cpp/tools/convert_yolo_rknn.py yolov8n.onnx out.rknn（默认 fp16，不要 trim）
# 6) 文搜图头（vit_align 目录下）：python tools/export_head.py --ckpt runs/mars_zh300/best.pt --out vproj_head.bin
#    （须含 text_proj：bin 尾 has_text_proj=1；导出后 --verify 校验）
```

## 二、板端固件前提（kernel ≥6.1.141 / rknpu ≥0.9.x）

原 kernel 5.10 的 builtin rknpu 0.8.2 跑不了 RKLLM w8a8。换 boot-chain 4 分区（不动 rootfs），刷机脚本 `scripts/firmware/board_backup.sh` / `board_flash.sh`（推至板上 `/home/pi/` 执行）；实验记录见 `TECH_REPORT.md`：

```bash
ssh pi@<板IP> 'sudo bash /home/pi/board_backup.sh'   # 先备份分区 + sha256
ssh pi@<板IP> 'sudo bash /home/pi/board_flash.sh'    # 写新 dtbo/resource/kernel/boot，失败自动回滚
ssh pi@<板IP> 'sudo reboot'
# 验证：uname -r = 6.1.141；dmesg | grep rknpu 显示 ≥0.9.x
# 救砖：USB-C maskrom + rkdeveloptool 全量刷系统镜像（不依赖 SD）
```

## 三、交叉编译与部署

```bash
bash cpp/build_scripts/build_aarch64.sh      # x86 上唯一构建入口，组装 output_cpp/
# ⚠️ 组装会用 web_vllm_cpp/data 覆盖 output_cpp/data，整包 push 前先备份板上数据

bash scripts/deploy/push_cpp_full.sh         # tar -h 解引用软链推整包（默认目标板端 ~/，地址见 scripts/deploy/ssh_pi.py）
bash scripts/deploy/push_cpp.sh              # 小更新：web_vllm_rknn/bench_models/YOLO/vproj_head.bin，带 md5 核对

# 线上目录 2026-11 起为 /home/web_vllm_rknn（旧 ~/output_cpp 已废弃）；板上重启：
python scripts/deploy/start_svc_board.sh     # 推上去跑：pkill + env -i 纯净环境拉起（防测试 env 泄漏）
```

运维注意：`scp_pi.py` 必须带 `push` 子命令（否则静默变 pull）；推二进制前先 pkill（覆盖运行中文件会 Text file busy 静默失败，md5 双核是唯一防线）；带 `pkill -f` 的命令写成脚本推上去跑，勿走 ssh_pi.py 内联；板子失联用 `scripts/deploy/find_board.py` 扫网段找回。

## 运行配置（output_cpp/run_web_rk.sh 环境变量）

- `VLM_MODEL_NAME` = 视觉 `.rknn`；`VLM_MMPROJ_PATH` = `.rkllm`（变量名沿用，实指 LLM 权重）
- `RERANKER_MODEL_PATH`（run_web_rk.sh 默认指 reranker `.rkllm`，`off`=整体禁用）、`RERANKER_DEFAULT_THRESHOLD`（0.5，仅展示兜底）
- `VLM_PULL_MODE=persistent`（run_web_rk.sh 默认；代码默认 oneshot 可回退）+ `VLM_MIN_INTERVAL_MS`（处理后限流，默认 10ms≈不限）、`VLM_PULL_STALE_MS`（10s 看门狗）、`VLM_FRAME_MAX_AGE_MS`（5s 旧帧丢弃）
- `SEARCH_ENABLED=1` + `VPROJ_HEAD_PATH`（`off`=禁用文搜图）、`GALLERY_DIRS`（默认 debug_images）、`SEARCH_TOPK=10`、`SEARCH_QUERY_PREFIX`（**必须留空**，加前缀中文 t2i R@1 从 0.38 掉 0.22）、建库节流 `SEARCH_BUILD_BATCH=32`/`SEARCH_BUILD_SLEEP_MS=500`/`SEARCH_SCAN_INTERVAL_SEC=120`
- `VLM_DEBUG_CAPTURE=1`（全量检测入 debug_log.jsonl，`VLM_DEBUG_LOG_MAX=5000` 封顶、逐出连带删图）、`URL_PREFIX=/x-search`（裸路径 302 到前缀；`off` 关闭）
- `DETECTOR_ONNX_PATH`（rknn/onnx 兼容）、`EMBEDDING_ONNX_PATH` / `EMBEDDING_VOCAB_PATH`、`WEB_VLLM_PORT=5003`、`RKLLM_NPU_CORE_NUM=3`
- **描述 prompt 必须中文**（英文 prompt 会导致 BGE 分数 0.3x 永不报警；问答式/条件化 prompt 会使 W8A8 基座坍缩成二元输出，已证伪），现为「一句中文详细描述该行人外观与动作」；`VLM_REPETITION_PENALTY=1.2` 压 hedge 句
- `VLM_MATCH_MODE` 对匹配逻辑已不生效（符号规则路径已删，env 仅保留展示）

## 使用流程与匹配链路

添加设备 → 配规则（`/rules`）→ 自动监控；页面：`/devices`（含设备信息卡，`/api/system_info` 实时 NPU/内存负载）、`/rules`、`/alerts`、`/filters`（按设备 ROI/朝向过滤）、`/debug`、`/search`。告警落盘 `data/alerts_images/<日期>/<设备>/<规则>/{roi,original}/`、`alerts_history/alerts_YYYY-MM-DD.json`、`detection_log.json`。

触发条件（负样本与 score_diff 机制已删除）：`positive ≥ threshold`；设了 `rerank_threshold>0`（0=关闭）的语义规则再经 Reranker 判 P(描述符合规则)，`P ≥ rerank_threshold` 才告警——核验 P<0（rkllm 故障）放行不阻断、核验未过不进冷却；最后过 interval 冷却。线上规则统一 threshold 0.55 / rerank 0.7。属性线性头保留为纯展示；纯属性写法规则也走 BGE→核验，绕不过模型门。

## 文搜图（/search + POST /api/search）

中文查询行人裁剪图库（vit_align 双塔，见 `../vit_align/`）：图侧复用 describer 视觉塔 context（`VlmDescriber::visionPool()`）→ VPROJ1 ProjMLP → L2 512；文侧复用生产 BGE TextEmbedder（不加前缀）→ text_proj → L2，**查询路径零 NPU**。gallery append-only（`data/gallery_search/`，重启不重建），后台增量建库+节流；`POST /api/search`（`min_score` 阈值过滤先于 topk，search 页默认 0.19，当前分数带真命中≈0.21、带内密集 0.14~0.21）、`POST /api/search/rebuild`、`GET /api/search/status`。已知失真：roi 为 224² 拉伸裁剪，与训练保比例 pad 有宽高比差，分数带被压扁。

## NPU 并发铁律

11-28 曾发生 Reranker 与文搜图建库并发提交把 rknpu 驱动整挂（线程 D 死在 submit_ioctl、无超时兜底）。修复后**所有 NPU 提交（VLM 生成 / visionPool / Reranker）必须过 `VlmDescriber::npuGate()` 单锁串行**——新增任何 NPU 直提代码都要走 gate，违者只能重启进程恢复。

## 其他

- `scripts/bench/` 板端基准（flock 单实例，先停服务独占 NPU；demo 是交互 REPL，须 `printf '<image>提示词\nexit\n' | ./demo ...`）；`scripts/e2e/` 告警链路冒烟；`scripts/bench/stop_all_board.sh` 清残留；`cpp/tools/test_pull.cpp` 常驻拉流宿主自测（假 ffmpeg 注入，不进 CMake）。
- 告警准确率核验：`scripts/deploy/alerts_verify{,_result}/`（185 张/9 规则人工核验，总体属实 37.8%，分规则误报模式见 SUMMARY.md）。
- 静态页真源：共享模板在 web_vllm_cpp/templates（不动）；rules/alerts/debug/filters 已是 rknn 自有分叉、search 为 rknn 新增页，均在 `cpp/static/`，构建组装时覆盖共享版——改页面直接改 `cpp/static/` 下的文件。
- 告警图含真实行人 PII，勿外传。
