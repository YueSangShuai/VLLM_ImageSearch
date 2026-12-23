# PLAN — 阶段 1（修订版）：WeVisOne 布控 referring C++ 服务，fork 自 web_vllm_rknn、独立部署上板

## 用户裁决（2026-12-22）

1. **一期只做 referring 基础功能**（布控文本→逐张核验→出框=命中/none=剔除）；
   复核管线（描述→BGE→rerank）缓行——EN 描述×中文布控文本跨语种击穿，见 test.md 12-22。
2. **用 C++ 部署到开发板**；结构与相关功能直接抄 `web_vllm_rknn/cpp/`。
3. **只允许修改 `wevisone_vl_rknn/`**；`web_vllm_rknn/`（含板上 `/home/web_vllm_rknn/`）只读可参考。
   前次会话在 web_vllm_rknn/cpp 内的 refer 半成品（5 文件改动+2 新文件，未编译未上板）已回滚干净，
   参考实现挪至 `cpp_ref/`（refer_service.{h,cpp} + search_page_ui.patch）。

## 方案：整树拷贝 + 最小差分（fork）

`wevisone_vl_rknn/cpp/` = `web_vllm_rknn/cpp/` 全量拷贝（src/CMakeLists/static/build_scripts/tools/models），
在其上叠以下差分。选择全量拷贝而非精简版：Server 对 Monitor 仅 6 处轻调用，代码零漂移最稳，
且结构/前端/路由与线上同构，后续两线维护成本最低。

### 差分清单

| 文件 | 改动 |
|---|---|
| `src/refer_service.{h,cpp}` | 从 `cpp_ref/` 放入（解析口径=parse_referring.py，已过 20/20 真相轮；roots 遍历、mtime 增量、JSON 原子落盘） |
| `src/config.{h,cpp}` | +`VLM_REFER_PROMPT`（缺省=定稿句 `Locate the instances that match the following description: %s. If no instance matches, output <box>none</box>.`）、+`REFER_MAX_NEW_TOKENS`(256)、+`REFER_SCAN_SLEEP_MS`(0)、+`SURVEILLANCE_ENABLED`(fork 缺省 **false**) |
| `src/main.cpp` | ① `monitor->start()` 仅在 SURVEILLANCE_ENABLED=true 时执行（防 WeVisOne 实例误拉 RTSP 告警链抢 NPU）；② 构造 `ReferService(monitor->describer(), cfg)` 接进 Server |
| `src/server.{h,cpp}` | +路由：`POST /api/refer {text}`（忙=409、review=true=501）、`GET /api/refer/status`、`GET /api/refer/results?text=`、`GET /api/refer/texts`、`POST /api/refer/stop`（照抄 /api/search 路由写法与 url 拼接口径） |
| `static/search.html` | 应用 `cpp_ref/search_page_ui.patch`（布控扫描卡片、文本 chips、命中网格叠框） |
| `CMakeLists.txt` | +`src/refer_service.cpp` |
| `build_scripts/build_aarch64.sh` | 路径改指：工具链/ORT/static 模板←`web_vllm_cpp/`（只读引用），rknn/rkllm 头与库←`web_vllm_rknn/rknn-llm/`（只读），产物落 `wevisone_vl_rknn/output_cpp/` |

不改动：vlm_describer.cpp（镜像标记走 env `VLM_IMG_START/END/CONTENT` 传真 token，12-21 定案，不动线上默认值）、
gallery/matcher/reranker/stream 等全部原样保留（fork 实例用 env 关闭，代码不删）。

### 板端部署形态

- 目录 `/home/pi/wevisone_refer/`（binary + lib/ + static/ + data/），与 `/home/web_vllm_rknn`（线上）及
  `/home/pi/wevisone_test/`（模型产物）互不覆盖；VLM 产物 env 直指 wevisone_test 的 w8a8 双件。
- **端口 5010**（线上 5003、q35 5004 不互踩）；`WEB_VLLM_PORT=5010`、`WEB_VLLM_ROOT=/home/pi/wevisone_refer`。
- 关键 env（start 脚本内联，`env -i` 纯净环境惯例）：
  `VLM_MODEL_NAME=/home/pi/wevisone_test/wevisone_vl_vision_rk3588.rknn`、
  `VLM_MMPROJ_PATH=/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm`、
  `VLM_ATTR_HEAD_PATH=off`、三镜像标记真 token、`SEARCH_ENABLED=false`（vproj 头是 ft 专属）、
  `RERANKER_MODEL_PATH=`（空=不构造）、YOLO/BGE 模型路径指线上 models 目录（只读）。
- 图库：`GALLERY_DIRS=full_imgs`，`data/full_imgs → /home/pi/wevisone_test/full_imgs` 软链（20 张验收集）；
  结果落 `data/refer_results/<slug>-<hash>.json`，增量=mtime（同 Gallery 手法）。
- **互斥纪律**（8G 内存放不下两份 rkllm）：
  - `scripts/deploy/start_refer_board.sh`：flock 与 bench 同一把锁 → `pkill -x web_vllm_rknn` → 拉 fork 服务；
  - `scripts/deploy/stop_refer_board.sh`：停 fork 服务 → `start_svc_board.sh` 拉回线上（SVC_UP 确认）。
  - 本服务运行期间线上告警链停机——分时使用是板子物理约束，非缺陷（12-21 实测 w8a8+服务 ~4G 可行）。

## 执行步骤

1. **拷贝**：cpp 全树 → `wevisone_vl_rknn/cpp/`（排除 build/ 缓存）；refer 参考件入 src/。
2. **差分**：按上表落 7 处改动。
3. **交叉编译**：`bash build_scripts/build_aarch64.sh`（qemu 依赖自检）。
4. **推板**：`scp_pi.py push`（必带 `--dest`）→ `/home/pi/wevisone_refer/`；df 先查盘（现余 4.7G）。
5. **板上 E2E**：起服务→`POST /api/refer {"text":"a person"}`→轮询 status→results 与 **x20true 基线对账：19 命中 / 1 none / 0 截断**；前端页人眼过一遍叠框；停服务→线上拉回。
6. **文档**：test.md 逐条记录；本 PLAN 勾选进度。

## 验收标准

1. 三指标对齐 x20true 基线（19/1/0），逐图 verdict 与 bench 真相轮一致；
2. 增量复扫：同文本第二次 POST 只扫新图（done 秒回、total 不变）；
3. 前端 /search 页扫描→进度→叠框全通；
4. 线上服务与 `/home/web_vllm_rknn` 板端目录零写入，web_vllm_rknn 仓 git status 保持干净；
5. stop 脚本后线上服务自动恢复（HTTP 200 + 正常出帧）。

## 风险与边界

- Monitor 构造 eager 加载 YOLO+BGE（monitor.cpp:14-24）：多 ~数百 MB 内存与数秒启动，可接受；不动构造函数以保代码零漂移。
- 两服务分时：referring 扫描期间线上告警停——使用时段由 start/stop 脚本切换，纪律同 bench。
- 大库时延 ~2.5-5s/图：万张库单文本 ~7-14h，任务化+增量已缓解；更大规模需预筛时再议（当前按逐张实现）。
- 复核按钮一期不做（路线 C）：`review=true` 回 501，接口位已留。

## 进度

- [x] 1 拷贝 + refer_service 入位
- [x] 2 差分 7 处
- [x] 3 交叉编译（修复 th_ joinable 崩溃后重编）
- [x] 4 推板（/home/pi/wevisone_refer，精简 tar）
- [x] 5 E2E 对账（19/1/0，逐图 20/20 一致，双 POST 修复验证）
- [x] 6 文档收尾
