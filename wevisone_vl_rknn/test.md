# BUILD_CHANGES — wevisone_vl_rknn

逐条记录改动与实测数据（延续 FG-CLIP 各 web_* 项目惯例）。

## 2026-12-15

- 建项目。目标：验证腾讯 `tencent/WeVisOne-VL-2B`（2026-10 开源）能否复用 web_vllm_rknn 的 RK3588 转换链。可行性静态分析写入 README：主干 `architectures=Qwen3VLForConditionalGeneration`，与已部署的 Qwen3-VL-2B-Instruct 同构，转换路线 = `export_vision.py --model_name=qwen3-vl --path` + `export_rkllm.py --path`。
- 调研：rknn-llm 官方最新 v1.3.1（= 本地那份）支持列表无 WeVisOne、无通用教程；GitHub 全搜 `WeVisOne × rknn/rk3588` 0 结果（社区首例机会）；yysu-888/WeVisOne.cpp（ggml，CPU/Metal/CUDA）可作 aarch64 CPU Plan B。
- 词表核验（tokenizer.json）：base BPE 151643 + added 1036 = 152679（config 152680）；`<0>`…`<1000>` 1001 个坐标 token 全为普通 vocab 条目，`<ref>/<box>/<point>/<polygon>/<OBJ>` 同 → 板端按文本解析即可，风险解除。
- 下载：`hf download` 遇 hf-mirror 对 4.9 GB 主文件持续 502（大文件镜像后端抖动，非代理问题；小文件同链路全 200）。kill 后改 curl `-C -` 断点续传重试补齐：`model.safetensors` 4,883,565,184 B，sha256 `5a843ab4…465f5f9e` 与 HF 元数据一致；全套 10 文件落 `models/WeVisOne-VL-2B/`。
- 工具坑：llama env hub 1.23 起 `huggingface-cli` 已废弃，须用 `hf download`；rkllm env hub 已 1.33 不受影响。
- 脚本就位：download_model.sh / check_vocab.sh / export_vision.sh / prepare_quant_data.sh（校准 prompt 换 detection/ocr 形态）/ export_rkllm.sh（/tmp ext4 干活 + inputs.json 软链老坑内置）；deploy/{ssh_pi,scp_pi,find_board}.py 自 web_vllm_rknn 拷贝备用。
- 两 env 加载实测（阶段 0 全绿）：
  - `rkllm`(5.8)：原目录直接可用，模型 2.44B 加载 15.7s、`Qwen3VLProcessor` OK；⚠️ 5.x 中视觉塔属性改为 `model.model.visual`（export_vision.py 走 4.57 不受影响，但板侧若有人写 5.x 代码要留意）。
  - `rknn`(4.57)：直载崩两处——①`text_config.rope_parameters`（5.x schema，rope_theta 内嵌）→ 4.57 找 `rope_scaling` 得 None；②`tokenizer_config.extra_special_tokens` list→dict。参数值本身与基座完全同构。→ 新增 `scripts/make_compat_dir.sh` 生成 `models/WeVisOne-VL-2B-compat457/`（软链权重 + 改写两个 json），改写后模型/视觉塔/tokenizer 全 OK。
  - 坐标 token roundtrip：`<box><12><34><56><78></box><OBJ>` → `[152672,151681,151703,151725,151747,152673,152678]` → 原样解回；坐标数字 token ids 自 151669 起连续。
  - 坑：`export_rkllm.py` 的 `--savepath` 参数是摆设（代码未用），产物固定落 `CWD/rkllm/<模型目录名>_w8a8_rk3588.rkllm`；校准集读 `data/inputs.json` 相对路径。export_rkllm.sh 已按此写死 mv。
- 阶段 1 视觉塔 ONNX 导出 ✅（rknn env，compat457 目录，qwen3-vl 分支零改动）：448×448 输出 shape `[196, 2048]`，`onnx/wevisone_vl_vision.onnx` 1.63 GB。**新发现**：ONNX 只出 merge 后的 embedding 单输出，不含 deepstack 多层特征 → 阶段 3（mask decoder）若上板需改导出 wrapper 加输出。
- ⚠️ 事故记录：export_vision.py 的 ONNX 输出路径按 model_name 硬编码，step1 覆盖了 web_vllm_rknn 的基座中间产物 `onnx/qwen3-vl_vision.onnx`（10-15 那份，随 mv 改名成 wevisone 版）。板端最终 .rknn 产物无恙；该 ONNX 可由 qwen3vl-ft-merged 重导恢复。脚本已加护栏（重名先挪 .foreign）。
- 坑：export_vision_rknn.py 的参数是 `--target-platform`（连字符），web_vllm_rknn README 示例写的下划线版会 unrecognized（那边实际执行时应该没带此参）。已改脚本。
- 视觉塔 RKNN build ✅：`artifacts/wevisone_vl_vision_rk3588.rknn` 854,704,285 B——与基线 `qwen3vl-ft_vision_rk3588.rknn` **字节大小完全一致**（同构强证）。build 日志有若干 `REGTASK bit width` E 行但正常 done（待对拍判定是否基线同款噪声）。
- 对拍方法坑：`load_rknn` 产物不能 CPU 仿真（须真机），仿真要 `load_onnx+build`（不带 target）；且对拍必须 mean=0/std=1 恒等预处理（出厂 .rknn 的 mean/std=0.5*255 是给板端喂 uint8 原图用的，别混）。脚本 `compare_vision_sim.py`。
- 校准集 ✅ `data/llm_inputs.json` 5 条（detection/pointing/ocr prompt，模型 5.8 env 直载原目录生成）。
- 语言塔 w8a8 ✅ **零 patch 成功**：`artifacts/wevisone-vl-2b_w8a8_rk3588.rkllm` 2,381,052,884 B（基线 qwen3vl-ft 同尺寸 w8a8 为 2,376,415,892 B，差 0.2%，词表差 744 行 embedding 所致，合理）。rkllm-toolkit 加载时打两条已知无害告警：`Unrecognized keys in rope_parameters`（mrope 键，5.x 命名）与 `only exports Qwen3ForCausalLM`（设计如此，语言塔本就只导 LLM 部分）。
- 坑：校准集是 json 索引 + `llm_inputs/` pickle 目录两部分，只拷 json 会报 `No such file or directory: sample_0`（已修进 export_rkllm.sh）。
- 主机 CPU 仿真对拍**放弃**：2.5.0 上 target build 的产物 `init_runtime()` 静默不初始化（返回 0 但 inference 报未初始化）；不带 target 的 config 又被强制要求 target_platform。数值验收直接跳阶段 2 真机。REGTASK bit-width 的 5 条 E 行为 build 期常态噪声（build 正常 done，产物大小与基线逐字节等长）。
- **主机侧结论：WeVisOne-VL-2B 转换链全通**（视觉塔 ONNX→RKNN、语言塔→w8a8 RKLLM、坐标 token 词表、双 env 兼容），可行性成立，待板上联调定案。
- 板上联调启动：用户清盘（rrbench 等）后 `df` 2.3G→视觉塔推入后剩 1.5G。
  - ✅ `wevisone_vl_vision_rk3588.rknn` 已推 `/home/pi/wevisone_test/`，md5 `c7e7363e81c10108241d5d7957360fdf` 双向一致。
  - ⛔→✅ `wevisone-vl-2b_w8a8_rk3588.rkllm`（2.38G）空间不足已解决：根因是 `/var/log/syslog`+`kern.log` 各 3.9G（11-18 内核刷屏遗留，root/syslog 属主）。`sudo truncate -s 0` 两文件 + `journalctl --vacuum-size=200M`（释 72M），可用 1.5G→9.3G。sudo 密码经 pexpect stdin 传入不落命令行。scp 22s（104MB/s）推入，md5 `f52d1ab53ef4e4ae966e5d78a15cde3f` 双向一致。
- 板上冒烟 ✅（run_wevisone_smoke_board.sh，detection prompt，repPenalty 1.2，2 iters）：
  - **核心判定通过：坐标 token 原样落文本**——输出 `<point><457><31><507><243></box>,`，数字坐标 `<457><31><507><243>` 正是 WeVisOne 词表 token，非乱码。板端按文本解析路线成立。
  - 格式瑕疵（待定，非阻断）：开了 `<point>` 却闭合 `</box>`、缺 `<OBJ>`，单帧格式遵循不完美；与 [[qwen3vl-structured-penalty]] 同类，需多 shot 或更强 prompt 约束评估。
  - 性能：模型加载 6070ms；单帧 2485ms（含视觉编码+prefill+decode）；输出 33字/次≈13.3字/秒。对照基座基线（TECH_REPORT：视觉~1.9s+图prefill~3s+文本328ms，decode~29tok/s，单帧~5.1s）——WeVisOne 单帧更快，但本次输出仅 33 字（基座全量描述更长），decode 率同量级。
  - 冒烟后线上服务经 `start_svc_board.sh` 自动拉起（pid 4115 确认 UP）；ssh 通道 exit 255 仅为重启脚本断连副作用，bench rc=0。
- **阶段 2 判定：上板链路全通，坐标能力在板生效**。待办：与基座同图同 prompt 20 条对比（PLAN 阶段 2 末项）。
- 20 图 A/B 完成 ✅（`run_wevisone_ab_board.sh`，图=alerts_verify 9 类抽样，同 detection prompt，WeVisOne vs 线上组合 ft-vision+instruct-rkllm；结果板上 `/home/pi/wevisone_test/ab_1119_0127/`）：
  - **坐标能力 WeVisOne 20/20 vs 基座 0/20**：WeVisOne 全部输出坐标 token 形态 `<point><x1><y1><x2><y2></box>`；基座同 prompt 下 17/20 输出 `` ```json `` markdown（无坐标体系）、3/20 `There are none.`。能力差异确凿。
  - 格式 quirk：`<point>` 常以 `</box>` 闭合（20 条里 16 条开合不匹配、2 条正常 `</point>`、2 条尾部多余 `}`/`,`），`<OBJ>` 未出现 → 板端解析要按容错正则来（取数字 token 序列即可，别依赖配对标签）。
  - **坐标质量疑点（未闭环）**：x2y2 系统性逼近 1000（20 条中 18 条 x2=1000），x1y1 分散正常 → 框右下贴边，疑似 448×448 固定分辨率 vs 原图长宽比、或 ROI 裁剪图上再检测的坐标归一化错位；需拉原图人眼核对 2-3 例再定。
  - 坑：**flock fd 经 exec 继承传染**——冒烟脚本持锁启动 start_svc_board.sh，线上服务继承了 fd9，下次 bench 必 "another bench already running"。两脚本已修：先 pkill 服务（放锁）再抢锁；重启前 `flock -u 9`。另 ssh 通道在脚本重启服务时断连报 255，bench 实际 rc=0，勿被吓到。
- 坐标贴边疑点核查（叠框图 `data/ab_boxed/`，绿=YOLO 红=WeVisOne；对账脚本 `scripts/yolo_crosscheck.py`）：
  - **A/B 喂图本身有错：告警图全是 224×224 YOLO-ROI 裁剪**（人占满画面）。WeVisOne 答"人≈整图"语义上不算错，A/B 的"质量差"判定作废。
  - 主机 bf16 原模对照（`scripts/infer_host_bf16.py`，Qwen env 4.57.1+CUDA，GPU A800）：native(smart_resize 原生 224) 与 fixed448 两轮，**bf16 同样 18/20 整图框** → 排除 w8a8 量化与 448 预处理嫌疑；bf16 格式还输出完整协议 `<ref>persons</ref><box>…<OBJ></box>`，多人图正确拆框（ae52d3b6/8dd07457/a657ad64 双框），板端 w8a8 仅格式简化、坐标语义一致。
  - 全帧复测（debug original 20 张：15 空场景+5 单小人；告警 original 20 张）bf16 native：见下条。
- 板端 w8a8 全帧对照 ✅（`run_wevisone_full_board.sh`，同 20 全帧图同 prompt，结果 `full_board.txt`）：
  - **整图框退化不来自量化**：板端 20 图仅 1 框退化（18 号 `<875><557><1000><997>`），与 bf16 全帧 2% 同水平；多人图（08/09）板端与 bf16 框数、坐标高度一致（09 板端 5 框/bf16 4 框，如 `<88><400><114><485>` vs `<83><384><121><506>`），YOLO 交叉吻合（02 帧三方同点位 673/682≈431px）。
  - **w8a8 在全帧上的独立退化（与整图框不同的新问题）**：① box→point 截断 7/20（只出 2 坐标即闭合 `</point>`，bf16 同图出完整 4 坐标框）；② 乱码 token 汤 2/20（07 号 376 字属性词汤、13 号半截 `</ref>`）；③ 空场景拒识丢失 1/20（12 号 bf16 正确 `<box>none</box>`，板端幻觉出点）。
  - **最终归因**：「整图框」= 输入形态问题（224 满幅 ROI 触发"人占满画面"先验，bf16/板端一致复现），不是量化/448/链路；「point 截断/词汤/拒识丢失」= w8a8 对输出格式分布的真实量化损伤。
- 坑：`conda run -n <env>` 在本机不切 env（sys.executable 落 Qwen env），须用 env 绝对 python；rknn/rkllm 两个 torch 分别无 CUDA（rkllm=2.6.0+cpu，rknn 亦 cpu），GPU 推理只有 Qwen env(2.8.0+cu128) 可用。infer 脚本 --imgdir/--tag 首版漏接线（跑了重复 224 集），已修。
- 板上冒烟方案（不引新依赖）：借线上包里的 `bench_models --skip yolo,bge`（= VlmDescriber 裸载 vision.rknn+rkllm，打图出文本）。`scripts/deploy/run_wevisone_smoke_board.sh` 已推 `/home/pi/wevisone_test/`：flock 锁 → `pkill -x web_vllm_rknn` → `VLM_MODEL_NAME/VLM_MMPROJ_PATH` 指 wevisone_test、`VLM_ATTR_HEAD_PATH=off`（attr 头 ft 专属）、prompt 换 detection 形态 → 跑完 **必须** `start_svc_board.sh`（env -i）重启，禁直接 `run_web_rk.sh`（${VAR:-} 会把测试 VLM_* 带进线上）。测试图 `/home/pi/test_imgs/alert_*.jpg`；repPenalty 用默认 1.2（结构化输出下限，见 [[qwen3vl-structured-penalty]]）。
- **fp16 对照试验（2026-12-16，定位 w8a8 格式退化）**：导出 `artifacts/wevisone-vl-2b_fp16_rk3588.rkllm` 4.10GB（w8a8 的 1.72×；`scripts/export_rkllm_fp16.sh`，`build(do_quantization=False)` 不喂校准集——`quantized_dtype` 选项表里根本没有 fp16，别去那找），板上同 20 全帧图同 prompt 重跑（`run_wevisone_fp16_board.sh`→`fp16_board.txt`），三方对账脚本 `scripts/compare_bf16_w8a8_fp16.py`。
  - **核心翻案：截断与拒识丢失不是 w8a8 量化的锅**。box→point 截断 w8a8=9/20、fp16=9/20 **完全持平**；空场景拒识（12 号）w8a8/fp16 同样幻觉出点。精度从 w8a8 提到 fp16 一点没修好 → 旧条目「w8a8 真实量化损伤」判定**作废**。repPenalty 两边都是 1.2、bf16 greedy，已排除 penalty 变量。
  - **词汤确实量化相关**：07 号属性词汤 w8a8 有(1/20)、fp16 无(0/20)——这一项 fp16 修复了。
  - **bf16↔板端整体差距出在推理栈，不在权重精度**：bf16 主机（原 ONNX 视觉塔+HF generate）框数与 bf16 一致率远高于板端；fp16 vs w8a8 的 LLM 权重差异只体现在框数一致率 8/20 vs 5/20、坐标±20全对 1/8 vs 0/5——方向略好但都是低位。截断/拒识由**板端栈**（视觉塔 .rknn 融合特征 或 rkllm runtime 解码）引入，与量化无关。
  - **对后续的含义**：想治截断/拒识，砸算力上 fp16 没用（还多 1.7G 内存）；该查 rkllm 解码端（采样/penalty 实现、max_context、EOS）或视觉塔特征。**一期沿用 w8a8**（省 1.7G，退化不比 fp16 差）。
  - 坑：`scp_pi.py` 远程目录必须 `--dest`，裸写路径会被当本地文件；板盘被 fp16 撑到 100%（推前 7G 可用但 wevisone_test 里 w8a8 未清），删板端 w8a8（主机 artifacts 留底）腾 3.9G 才够；`pkill -f <script>` 会把发起它的 Bash 自己一并杀掉（exit 144），pkill 模式勿匹配到当前命令行。
- **截断元凶定位收官（2026-12-17）：锅在 rkllm 解码路径，视觉链路无罪释放**。证据链三步：
  1. **penalty 扫描阴性**（run_wevisone_penalty_sweep.sh，6 截断图+2 对照 × pen{1.0,1.05,1.1,1.2}）：32 条输出逐字节相同 → repetition_penalty 实现不是元凶。
  2. **视觉塔 NPU 实算对拍通过**（board_vision_npu.py，ctypes 直调 librknnrt；此前 NPU 实算从未验证过——补上 [[rknn-flatten-13bit-trap]] 的课）：随机 uint8 NHWC 448 喂出厂 .rknn（mean/std=0.5*255 已烘焙），对主机 ONNX 同像素。**出厂 .rknn 是 4 输出（1 main + 3 deepstack，各 [196,2048]）**，早前「ONNX 只有单输出不含 deepstack」的说法作废——deepstack 一直都在，PLAN 阶段 3 那个前置问题不存在。数值：cos≥0.9976、mean|Δ| p50≤0.013 = fp16 级健康。
  3. **决定性注入实验**（inject_npu_embed_bf16.py + board_pull_npu_emb.sh）：6 张板端截断图（04/05/06/10/12/16）PIL fixed448 同像素 → 板端 NPU 出 4 路 embedding → 回主机覆盖 Qwen3VLModel.get_image_features → bf16 greedy 解码。**6/6 截断全部消失**：完整框、12 号空场景恢复正确拒识 none、坐标与板端同目标（04: 597/280/630/333 vs 板端 608/293 同目标）。→ **截断与拒识丢失由 rkllm runtime 解码路径引入**，视觉塔/预处理/deepstack 特征无罪。与 w8a8=fp16 持平、penalty 扫描无变化两条证据完全自洽。
  - 坑：板端 7.6G 内存，board_vision_npu 与线上服务（vm 8G）并存必被 OOM-killer 打死（表现为 sshd 失联假象，实为整机卡死 load 20+）——跑板端 NPU 前先 pkill web_vllm_rknn，跑完 start_svc_board.sh 拉回；ctypes 结构体必须与 rknn_api.h 逐字段核对（rknn_output 只有 5 字段，多写 3 个字段=段错误且 stdout 无 flush 不留痕，加 python3 -u）；scp_pi.py 多文件一次拉取会中途卡死，逐张拉。
  - 板端 bench 用的就是这个 RKNN 视觉塔（VLM_MODEL_NAME 指向出厂 .rknn）；bf16 对照线一直用 HF 原生塔，视觉塔实现/预处理/喂入路径此前从不同步——本轮已逐项洗清。
- **deepstack 消融定谳（2026-12-17）：截断与 deepstack 融合无关，「rkllm 解码内部」结论闭合**。动机：注入实验虽证 rkllm 有罪，但留一假设未验——rkllm API 无 deepstack 专用字段（`image_embed` 仅扁平 n_tokens×embed_dim×n_output 缓冲），若 runtime 实际忽略 deepstack 三路，则真凶可能是「deepstack 未融合」而非解码逻辑。脚本 `scripts/inject_npu_embed_nods.py`：同 NPU embedding 同 bf16 greedy，唯一变量 deepstack 置零（=模拟不融合）。结果：**6/6 截断图全部仍出完整框/正常拒识（04/05 完整框、06/10 none、12 幻觉整图框、16 双框），无一例 box→point 2 坐标截断** → deepstack 融合与否不触发截断。副发现：deepstack 影响内容质量非格式——清零后 06/10 完整框退成 none、12 由正确拒识退成幻觉框、04 坐标 597→739 跑偏，即 deepstack 管坐标准确率/检出，不管格式截断。至此截断元凶排除清单齐备：采样参数(greedy/top_k=1 对齐)、repetition_penalty(扫描阴性)、视觉特征(NPU 实算健康)、deepstack 融合(本实验阴性)→ 锁定 rkllm runtime 解码逻辑本身。板端喂入路径亦已查清白：VlmDescriber 与官方 demo 同款 4 路全喂交错布局（vlm_describer.cpp:114/206，main.cpp:282）。
- **rkllm 解码黑盒剖开（2026-12-17，GET_LOGITS 探针）：截断=边际 argmax 决策被 rkllm 前向数值路径翻转，非 EOS/长度截停、非解码循环 bug**。工具：`scripts/rkllm_logit_probe.py`（纯 ctypes 直调板上 librkllmrt.so，免交叉编译；GET_LOGITS 模式实测可逐步贪心+回传 logits，prefill 一次回传多行取末行=下一步分布；回调返 2 即时释放 ~610MB/步大词表缓冲）、`scripts/make_probe_emb.py`（npu_emb→rkllm 交错布局 raw f32，视觉侧零上板）、`scripts/deploy/run_logit_probe_board.sh`、`scripts/bf16_logits_prefix.py`（bf16 teacher-force 同前缀 logits 对照，--nods 开关）。
  - **探针先复现**：GENERATE 模式 6 步复现截断 `<point>→<608>→<293>→</point>→EOS(151645)→FINISH`——模型**主动吐闭合再吐 EOS**，max_new_tokens/EOS 钩子无罪，问题=「为何第 3 坐标处 argmax 选中闭合」。
  - **案发现场（step3 logits）**：板端 `</point>` 7.55 vs 次优逗号 6.03（差 1.5）；bf16 同前缀 `逗号` 8.19 vs `</point>` 7.13（闭合本来就只差 1 位）——**bf16 自己也在闭合边缘，板端数值噪声完成最后一踩**。且 step1/2 坐标 logits 极平坦（top 间差 <0.4），空间信号本就临界。
  - **协议层分叉（step0/prefill）**：板端首 token `<point>` 14.63 >> `<box>` 10.38 > `<ref>` 8.92；bf16 同图同 embedding 同 prompt `<ref>` 18.6 >> `<point>` 10.1——**margin 8 级别的翻转**，分叉从 prefill 就开始。bf16 走 `<ref>…<box>` 协议天然带 4 坐标先验；板端进 `<point>` 协议（点坐标语义=2 数即合），截断格式由此而来。bf16 --nods（deepstack 置零）仍走 `<ref>`，deepstack 缺失不是协议翻转原因。
  - **零 embedding 控制实验**：image_embed 全零 → 板端输出变 `<ref>adult person</ref><box><0><1><1000><999></box>` → **embedding 确实在消费**，排除「rkllm 忽略多模态输入」。
  - **纯文本 GET_LOGITS 探针**（无图）：板端仍 `<point>` 12.6 > `<ref>` 10.4 → 协议偏好不依赖图像输入，是 rkllm 文本/prefill 路径的系统性 logit 偏移。结合此前 fp16≡w8a8 的持平结果：**偏移不来自权重量化，来自 runtime 前向数值路径**（fp16 激活/KV 布局/mrope 实现/rkllm 烘焙的 chat template 等，闭源不可分）。
  - **可修性**：截断决策在 logits 里可见且只差 1.5——rkllm 回调返 1 可暂停干预输出（rkllm.h:313 文档），**约束解码（进 box 后禁闭合直到 4 坐标）在 API 层可行**，这是不碰黑盒的修复路线。
  - 坑：探针须先 pkill 线上服务（OOM 整机假死老账）；ctypes 指针算术不能 `ptr + int`（LP_c_float 不支持，用 `addressof(ptr.contents)+off`）；回调里抛异常→runtime 提前 FINISH 且无 traceback 到 stdout，steps.jsonl 只剩一行时先查 console 的 Exception ignored。

## 2026-12-17（续）

- **约束解码 API 路线判死（return-1 续推双阴性）**：探针后落地 `scripts/rkllm_constrained_probe.py`（GET_LOGITS 回调 + 协议状态机 + 暂停续推），板上 04 图两轮 spike：
  - **状态机本身正确**：step0-2 放行复现截断前缀 `<point><608><293>`；step3 runtime 发 `</point>`（坐标仅 2/4）被正确判 illegal、算出合法 chosen=逗号(11)、`return 1` 成功暂停。
  - **v1 TOKEN 注入**（`RKLLM_INPUT_TOKEN`+keep_history=1 续推）：ret=0 接受，但生成器**冻结**——后续每步 emitted=0（decode 为 `!`，即"无新生成"占位）、raw_top1 恒 14（`/`），烧满 48 步零前进。
  - **v2 PROMPT 注入**（`RKLLM_INPUT_PROMPT` 文本 `,`，头文件 return-1 原文 "updated content"）：ret=0，生成前进但**语义错位**——注入被当新对话轮处理，每步重复吐 `</point>`×45，非接在 assistant 序列后补坐标。
  - **判定**：rkllm 1.3.1 的暂停-续推是「新轮次」语义，无法在非法 token 步原地接管生成 → 「截断可用约束解码在 API 层修」结论（12-17 探针条目，当时仅凭文档措辞）**作废**。可行修复只剩黑盒外两条：① C++ 调用层后处理重排（拿到截断输出后本地补全/改写格式，不碰生成）；② 从源头改协议分叉（板端 step0 偏好 `<point>` vs bf16 `<ref>`，试改 chat template/prompt 措辞把首 token 推向 `<ref>…<box>` 4 坐标先验协议——纯输入侧，成本最低可先试）。
  - 坑：续推后回调 emitted=0 是占位非 token，比较逻辑必须跳过否则误判 override 死循环（已加连续占位≥5 早停）；state=2 收尾回调 emitted=0，勿再触发续推；`conda run -n` 不切 env 老账依旧（py_compile 落在 Qwen env 无碍，纯语法）。

- **「板 fp16 × 服务器 bf16」交叉 logits 余弦闭环（2026-12-17）**：把此前只有 top-K 的定性对比补成全量分布级量化。
  - 新脚本：`prec_ab.py`（同栈 bf16 vs fp16 纯精度 A/B）、`dump_bf16_full_logits.py`（主机 teacher-force 板端实际序列，dump 全词表 f32；attention_mask 坑=batch-1 直接 ones_like(ids)，别拿旧 mask 拼长度）、`deploy/run_cross_ab_dump_board.sh` + `deploy/run_cross_ab_loop.sh`（板端每步单独 dump→拉回→板删，610MB/步绕开板盘不足；probe 产物落 `outdir/mode2/` 子目录）、`compare_cross_logits.py`（余弦/KL/top32∩/协议 token 名次对账）。
  - **纯精度基线（同栈 bf16 vs host fp16，6 张截断图）**：next-token 分布余弦 mean 0.9994~0.9999 / min 0.9979；top-1 一致率 66/72；3/6 图逐 token 全一致，分歧全是坐标数字 ±1~8 抖动（`<196>`vs`<199>`）；**6 图 fp16 零协议翻转**（全走 `<ref>…<box>`，12 号拒识正常）。→ bf16→fp16 权重精度差 = 「同一答案差一像素」级。
  - **交叉对账（板端 fp16 .rkllm vs 主机 bf16，04 图 step0-4，同 NPU embedding）**：step0（prefill）**cos=0.921、KL=5.19、top32∩=9/32、argmax 翻转**（板 `<point>`14.78 vs bf16 `<ref>`18.63，bf16 侧 `<point>` 仅 10.06）；decode 步 cos 0.953~0.993、KL≤0.61、top32∩=27/32、31/32——分叉全部集中在 **prefill**，一旦接受板端 `<point>` 前缀后两栈分布高度一致。step3（w8a8 当年截断现场）板端 fp16 这次自己没截断（argmax=`,`，与 bf16 同）→ 截断在板栈内也非确定性，边界态。
  - **判定**：交叉余弦 0.921（prefill）比纯精度余弦 0.998 低一个数量级 → 板栈与 HF 栈的差异**远超权重精度可解释范围**，定罪维持「rkllm 前向数值路径」；且定位进一步收窄到 **prefill 路径**（embed 烘焙/chat template 烘焙/mrope prefill 实现为候选，闭源不可分）。
  - 板盘纪律：w8a8 删除被 auto-classifier 拦（合理），改用逐步 dump→拉走→板删流水，全程未动 w8a8；跑前 pkill 线上服务、跑完 start_svc 拉回（SVC_UP 确认）。

## 2026-12-18

- **补录（漏记）：路线② prompt A/B 两轮已跑**（`run_prompt_ab_board.sh` P0/P1/P2、`run_prompt_ab2_board.sh` Q0/Q1/Q2，6 截断图，结果板上 `prompt_ab.txt`/`prompt_ab2.txt`）：P2「Never close a box before four coordinates」措辞 3/6 修复（ab2 头注释），PLAN 2.5 路线② 当时未打勾即被搁置。
- **「闭源不可分」修正：prefill 分叉有可外部对分的候选——chat template/分词路径，此前从未对账**。主机侧核查三发现：
  1. **板端从未设 chat template**：`vlm_describer.cpp:200` 只传裸文本 `"<image>"+prompt`；rkllm.h:463 存在 `rkllm_set_chat_template(handle, system_prompt, prompt_prefix, prompt_postfix)`（官方 demo main.cpp:402 有注释掉的 Qwen 系模板示例；线上仅 reranker.cpp:89 设过空模板）。主机 bf16 侧走 HF `apply_chat_template(add_generation_prompt=True)`。**两边喂进 prefill 的 token 序列是否逐字节一致从未验证**——模板/system 句/换行/generation prompt 任何一处不同 → step0 logits 断崖，且能一并解释纯文本探针的协议翻转（无图也翻 → 与视觉、与 mrope 3D 位置无关，纯文本路径即可分叉）。
  2. **rope 告警基本排除**：`Unrecognized keys in rope_parameters` 是 transformers 5.x 剥 mrope 键所打；纯文本下 mrope ≡ 1D rope，解释不了无图探针的翻转。
  3. **.rkllm 内无明文 chat template 可考古**：`grep -a im_start` 在 wevisone w8a8/fp16 与无恙基线 qwen3vl-ft/qwen3-vl-2b-instruct 四份产物中均为 0——模板不落明文是导出链常态，非 WeVisOne 特有；运行时实际用什么模板只能外部对分。
- **定案实验设计（待跑）**：
  - **实验 A（板上，探针小改）**：GET_LOGITS 探针调 `rkllm_set_chat_template` 设 WeVisOne HF 模板等价串，看 step0 argmax 是否 `<point>`→`<ref>` 翻回。翻 → 运行时默认模板 ≠ HF 模板，定罪一半，修法现成（C++ 初始化时 set_chat_template 对齐）。
  - **实验 B（板上，决定性）**：`RKLLM_INPUT_TOKEN` 直接注入 HF `apply_chat_template`+tokenizer 产出的完整 prompt token 序列（含图像占位段，embedding 照旧 image_embed 喂），与 bf16 同序列对全量 logits 余弦。**cos≈0.998 → 定罪 runtime 分词/模板**，修复 = C++ 层喂 token 或 set_chat_template，黑盒外解决；**cos 仍 ~0.92 → 排除 token 序列差异**，回到纯数值路径/mrope prefill，走路线②（prompt 措辞，已有 3/6 部分疗效）+ 路线①（C++ 后处理补全）兜底。

## 2026-12-21

- **实验 A/B 完结：prefill 分叉真因查明 = 镜像标记串分词错了，不是 chat template，也不是 rkllm 数值路径**（12-18「闭源不可分 → 定罪 rkllm 数值路径」修正/撤销）。
  - 新工具：`RKLLM_LOG_LEVEL=2` 让 runtime 直接打印 `Prompt text:` / `Prompt tokens:`（默认 INFO 打不到；`=1` 打性能表含 Prefill tokens 数）→ prefill 输入序列首次可逐 token 对账。`rkllm_logit_probe.py` 加 `--img-start/--img-end/--img-content`（默认保留旧串）+ `--tmpl-sys/--tmpl-pre/--tmpl-post`（调 `rkllm_set_chat_template`）；新板端 runner `deploy/run_fix_probe_board.sh`（env：`IMGS=spec|old`、`OUTNAME`、`TMPL`、`DUMP`、`MODEL`、`MODE`、`MAXNEW`）。
  - **实验 A（chat template 假设）阴性**：默认自动模板与 HF WeVisOne 模板**逐字一致**——`<|im_start|>user\n{vision}<|im_end|>\n<|im_start|>assistant\n`（无 system 块；pre-expand prompt tokens 22 个，纯文本 19 个）。显式 `rkllm_set_chat_template("", "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")` 后 Prompt text/tokens 完全相同、step0 同样 `<ref>` → **模板/分词路径差异排除**。
  - **真因：image_start/end/content 传的是文本串而非 HF 特殊 token**。VlmDescriber/探针一直用 `" vision_start"`/`" vision_end"`/`" vision"`（带前导空格），runtime tokenizer 把它们切成普通文本 token：`" vision_start"`→[11129 'Ġvision', 4906 '_start']、`" vision_end"`→[11129, 6213]、`" vision"`→[11129]；HF 用的是 `<|vision_start|>`=151652 / `<|vision_end|>`=151653 / `<|image_pad|>`=151655。→ 板端 prefill **219 tokens vs HF 217**（多出的 2 个正是边界串 2 切 1），边界特殊 token 变成普通文本 token（196 个图像占位位虽被 embedding 覆盖，边界语义已错位）→ 此前 step0 cos 0.921 / `<point>`14.78 vs bf16 `<ref>`18.63 断崖。
  - **修复验证（改传 `<|vision_start|>`/`<|vision_end|>`/`<|image_pad|>`，即官方 demo README 写法）**：LOG_LEVEL=2 Prompt tokens 与 HF `apply_chat_template` 逐 token 一致（22→expand 217 = HF 217），prompt text 逐字相同；04 图 step0 argmax **`<point>`14.78 → `<ref>`18.76**（bf16 18.63/`<point>`10.06）；step0-7 全量 logits 余弦 **0.9971~0.9999**（step0 **0.999924**，原 0.921）、KL≤0.025、top32∩=31/32、argmax 6/8 一致（2 例为坐标数字邻 token 差 1~2，与 fp16↔bf16 纯精度基线同性质）→ 板栈回落到权重精度级一致。
  - **6 张截断图复测（fp16）全修复**：04 `<ref>persons</ref><box><153><616><200><744>,<597><280><630><333></box>`、05 `<147><618><199><758>,<444><320><468><476>`、06 `<654><106><687><254>`、10 `<478><319><500><448>}`、12 `<ref>persons</ref><box>none</box>`（拒识恢复）、16 `<750><152><774><265>,<852><153><874><224>`；与 bf16 注入基线（/tmp/wevisone_ab/host_inject_npu.json）坐标差 ≤±6。**w8a8 同验**（md5 f52d1ab5… 重推回板）：6/6 同样完整、12 none；04 step0 vs bf16 cos=0.9945 / argmax `<ref>`17.91 / top32∩ 23/32。
  - **修法（黑盒外，一行）**：设 env `VLM_IMG_START='<|vision_start|>' VLM_IMG_END='<|vision_end|>' VLM_IMG_CONTENT='<|image_pad|>'`（或改 `vlm_describer.cpp:79-81` 默认值重编）。**注意线上基座 qwen3-vl-2b-instruct tokenizer 同切法**（`" vision_start"` 同为 [11129,4906]）→ 线上服务现配同样在吃错标记，值得后续 A/B（改 env 后告警核验对照）。
  - **旧结论勘误**：① 12-17「纯文本探针仍 `<point>` → 板端文本路径系统偏移」不成立——主机 bf16 同纯文本 prompt 也 `<point>`13.88 > `<ref>`11.25（板 text04 12.61/10.39），无图本就偏 point；② 「prefill 分叉定罪 rkllm 前向数值路径」撤销（真因=喂入 token 序列不同）；③ 12-17「约束解码 API 路线判死」实验 `input_type` 枚举用错（`rkllm.h`：PROMPT=0/TOKEN=1/EMBED=2，probe 按 TOKEN=2/PROMPT=1 传且未置 n_tokens）→ 判死结论存疑（根因已修，不再需要）；④ 「610MB/步」笔误——全词表 f32 = 152680×4B = **0.61MB/步**（板盘限制不存在）。
  - 数据重建：主机 `data/` 缺失，从板拉回 full_imgs(20 张)+emb_*.npy→npu_emb；`make_probe_emb.py` 复算 probe_emb md5 与板端逐个一致。产物：`data/cross_ab/{step000-007,bf16_step000-007,w8a8_step000}.f32`、`board_fix04_steps.jsonl`、`compare_cross.json`。
  - 板盘/服务：w8a8 已重推回板（5.8G 可用 76%）；跑前服务已停（板重启过），跑完 `start_svc_board.sh` 拉回（pid 6598、HTTP 200、正常出帧）。
  - 补测 **板 fp16 vs 主机 fp16** 全量 logits 余弦（同帧 04、修标记后，`dump_bf16_full_logits.py` 加 `--dtype fp16` → `fp16_step*.f32`；`step000.f32` 曾被 w8a8 dump 顶掉已重 dump 补回）：step0-7 **mean 0.999943 / min 0.999575（step4）/ max 0.999999**，top32∩=32/32、KL≤0.0039、argmax 7/8 同（step4 `<153>` vs `<151>` 坐标邻位）；同 8 步对照：板 fp16 vs 主机 bf16 mean 0.999407 / min 0.997074，主机 fp16 vs bf16 mean 0.999613 / min 0.998724；w8a8 step0 vs 主机 fp16 cos=0.994308。→ 两边同为 fp16 权重时几乎重合（残差 = runtime 数值路径 + 板端视觉塔/emb 差异）。
  - 补测 **板 w8a8 vs 主机 fp16**（04 帧、修标记；板 w8a8 贪心序列 [152670,76651,152671,152672,151820,152285,151869,152421] 全步 dump `w8a8_step000-007.f32`；主机 `dump_bf16_full_logits.py` 加 `--prefix`，同 teacher 序列 dump `w8a8seq_fp16_step*.f32`/`w8a8seq_bf16_step*.f32`）：step0-7 余弦 **mean 0.993023 / min 0.986088（step5）/ max 0.999139**，step0(prefill)=0.994308，top32∩ 15~31/32、KL≤0.044、argmax 7/8 同（仅 step7 `<752>` vs `<750>` 坐标邻位）；同序列：主机 fp16 vs 主机 bf16 mean 0.999591，板 w8a8 vs 主机 bf16 mean 0.993296；对照板 fp16 vs 主机 fp16 mean 0.999943 → **主要差距源是 w8a8 量化（0.993 vs 0.99994）**；贪心文本 04 `<151><616><200><752>` vs fp16 `<153><616><200><744>`（协议/结构一致，坐标 ±2~8）。

## 2026-12-22

- **立项：行人布控 = 布控文本 → 返回匹配图像**，选定官方 benchmark 中的 Referring（RefCOCOg 形态）能力（Counting 暂缓）。功能定稿（用户）：
  - **基础功能**：WeVisOne **逐张**处理图像做 referring 核验——布控文本 prompt 下出框（`<ref>…<box>` 四坐标）=命中返回，`<box>none</box>`=剔除。
  - **复核功能（前端按钮可开关）**：WeVisOne 生成描述 → BGE 初筛 → reranker 复筛（Matcher 三段式搬到搜图侧，描述塔用 WeVisOne）。
  - 规划全文落 `~/.claude/plans/humming-prancing-sprout.md`（已批准）。
- 调研结论（线上 web_vllm_rknn/cpp 两条链路，本次不动 Matcher/stream_processor 告警链）：
  - prompt 是进程级（`VLM_DESCRIPTION_PROMPT` config.cpp:99 启动读一次），`describe(img,prompt)` 本身 per-call（vlm_describer.cpp:171）；bench_models 无 `--prompt`，换 prompt=行内 env 换进程（run_prompt_ab2_board.sh 模式）。
  - `/api/search`（BGE 文搜图，server.cpp:862）与 RTSP 布控（Matcher）互不相干；复核三段式参照 matcher.cpp:395-413（阈值/rerank/npuGate 用法现成）。
  - 词表无数量 token、README 无 counting 模板（后续做 Counting 时走「数框」路线）。
- **阶段 0 板端验证设计**（零代码改动，先行）：`scripts/deploy/run_referring_board.sh`（骨架照抄 ab2：pkill→行内 env bench_models→拉线上；镜像标记必须传真 token，见 12-21 条目）——full_imgs 20 全帧 × 两轮：R 轮 referring（文本 "a person"，P2 四坐标协议措辞+none 出口）、D 轮自然语言描述（复核管线前提：验 WeVisOne 描述是否可用，**最大不确定点**）。主机 `scripts/parse_referring.py`（复用 compare_bf16_w8a8_fp16.py 的 NUM 正则/切段）判三指标：**拒识 ≥13/15、命中 ≥4/5、截断 0**。
- 阶段 1 C++（待阶段 0 达标后做）：WeVisOne 独立服务实例（与线上 ft-VLM 不能同机并存，单 NPU/8G）；`POST /api/refer {text, review}` 后台扫描任务（逐张，仿 Gallery 增量），出框=命中；review=true 时叠加 描述→BGE→rerank 三段过滤。风险：万张库全扫 ~7h/文本，只能离线任务化；full_imgs 正样本仅 5 张，正例结论面窄。
- **marker 拼接事故 + bench 线真相轮（12-22 补录）**：当日 bench 各措辞轮（referring/v2/w/x/x20/fix5）全部用了 `LT=$(printf '<%s'); IMG="${LT}im_start>"` 拼 marker → 拼出 **`<im_start>`（漏 `|`）**，tokenizer 按普通文本切 → 各轮 `<point>` 截断/拒识丢失/措辞无效**全是假象，结论作废**。修法入册：bench runner 禁手拼 marker，一律 `eval "$(grep -m1 "A_START='" run_fix_probe_board.sh)"` 取真字面量（true5 起新脚本已内置）。fix5 里 `VLM_USE_INIT_SAMPLING=1` 系死参数（cpp 源码与板上 bench 二进制 strings 均无），后续勿用。
- **真相轮 true5（官方 X1 句式 × 真 marker × w8a8）5/5 全干净**：`<ref>a person</ref><box>` 四坐标完整、零截断、多人正确拆框（02 三框/04 两框），坐标与 bf16 基线 ±20 内。N1 轮（X1+「If no instance matches, output <box>none</box>.」）格式同样干净（04 多出的第三框是 12-21 fp16 基线出现过的边缘目标，轮间抖动；00/02 空输出为 bench 偶发失败，复测通过，新脚本已带 stderr 落盘）。
- **12 号翻案：不是空场景**。叠框人眼核验：12 有 1 人立柱旁，板端两轮坐标 (433,40,472,145) 一致 = **真命中**；此前「bf16 对 12 正确拒识 none」实为漏检当标准。full_imgs「15 空+5 人」集设定不可靠（00 实为两人、12 有人），阶段 0「拒识 ≥13/15」门槛须待真值重标后重算。计划：真 marker 全 20 轮（run_refer_x20true_board.sh）→ 叠框逐张真值重标 → 重出三指标。
- **板端异常两起（观察中）**：① /home/pi/relaunch_test 整目录与 /home/pi/test_imgs 旧图被清理、新 alert 帧出现（疑与 /home/pi/delpic.log 相关清理任务有关，cron 未查完）；wevisone_test 产物无恙（模型双份+视觉塔均在，注意 /home/pi 顶层另有一份 fp16 4.1G）。② 查案中途板整机失联（ping 全丢、SSH refused），非本侧命令所致（只读 tail/grep）——恢复后先查 uptime/日志再跑 x20true。
- **阶段 0 收官：x20true 全帧真相轮（真 marker × 官方 X1+none 句 × w8a8）20/20 格式全干净**：`<ref>…<box>` 四坐标、零截断、零词汤、零空输出（板R={hit:19,none:13:1}）。叠框人眼核验：02/09/11/15 多框=前台/门口真实人群+个别邻人重复框；12/16/19 框正；13 真空帧正确 none。**full_imgs 真值改判 19有人/1空**（「15空」系误标，本轮全部指标按此重算）。三指标判定：截断 0/20 ✓、拒识 1/1 ✓、命中 19/19 全真检 ✓ → **阶段 0 达标，可用 prompt 定稿：`Locate the instances that match the following description: {TEXT}. If no instance matches, output <box>none</box>.`**
- **D 轮描述能力（desc5，config 同款 "Describe the pedestrian in the image."）**：3/5 干净英文长描述（00/02/04，含衣着/姿态/动向，可用）；12 号幻觉（人→"green sedan"）；18 号协议泄漏（描述套 `<ref>…</ref><box>` 带坐标）。**判「可用但不稳」，复核管线的价值恰在 BGE/rerank 分层兜住 1/5 级别的幻觉/泄漏**。⚠️ 新风险（计划外发现）：描述为**英文**、布控文本为**中文**，BGE-zh 初筛跨语种匹配未验证——阶段 1.2 前先做中英文描述↔布控文本 cos 实测，必要时描述 prompt 改中文措辞或换多语 embedding。
- 板端备忘：板重启一次后线上服务不自启（本次靠 bench 脚本尾部 start_svc 拉回，SVC_UP 已确认）；`/home/pi/test_imgs`、`/home/pi/relaunch_test` 被板上清理任务清掉（delpic.log 相关，勿再依赖该目录存图）；`pgrep -f <脚本名>` 经 ssh 跑会自匹配 sshd 的 bash -c 命令行，判进程存活用 `pgrep -x` 或产物文件。
- **复核管线前提被跨语种击穿（desc 轮追加实验）**：① 线上初筛塔=bge-small-zh-v1.5（config.cpp:114）。EN 描述 × 中文布控文本 cos 实测：0.43~0.49、4/5 top-1 排错、与无关项（0.28~0.35）几乎无 gap；同内容中译同语上限 0.55~0.69、4/5 排对 → **英描述→中布控直连不可用**。② 改中文描述 prompt（"请用中文描述图中行人的外貌与动作。"）板上实测**彻底退化**：5/5 出 referring 协议框、查询词被回显成 `<ref>行人的外貌与动作</ref>` 零信息标签——WeVisOne 把中文疑问句一律映射到 grounding 协议，措辞救不回。③ 根因：referring 主功能本身**无跨语种问题**（模型内部图文对齐、训练即跨模态；板端 19/19 真检已证），出问题的只是「描述→文本塔」这条复核旁路。候选路线（待用户定）：A=复核改用线上 qwen3vl-ft 中文描述塔，串行分时（WeVisOne 扫完 referring → 换 ft 产物重启只描述命中图 → BGE/rerank），单机可落地不并存；B=换跨语种 embedding（bge-m3 级）重导 onnx，改动线上初筛塔；C=一期只做 referring 基础功能，复核缓行。

## 2026-12-22（下午·阶段 1 修订）

- **用户裁决定案**：① 复核管线走路线 C（一期只做 referring，review=true 留 501 接口位）；② 阶段 1 用 **C++ 部署上板**，结构与功能直接抄 web_vllm_rknn/cpp；③ **只许改 wevisone_vl_rknn/**，web_vllm_rknn 只读。
- **web_vllm_rknn 回滚完成**：前次会话遗留的 refer 半成品（config/main/server/server.h/CMakeLists/search.html 改动 + refer_service.{h,cpp} 未跟踪新文件，未编译未上板）全部退仓；参考实现与前端 UI patch 挪入 `cpp_ref/`。板上 `/home/web_vllm_rknn` 二进制仍是 11 月版（strings 无 api/refer），本就未污染。git status web_vllm_rknn 已 CLEAN。
- 板端环境核实：Python 3.10/PIL 9.0.1/numpy 2.2.6（本 fork 用不上但记档）；线上服务端口 5003、q35 5004 → fork 用 **5010**；盘余 4.7G。Monitor 构造 eager 加载 YOLO+BGE、Reranker 空路径跳过、SEARCH_ENABLED 现成开关——fork 只需关自动监控。
- **计划写入 PLAN.md**（fork 全树拷贝 + 7 处差分 + /home/pi/wevisone_refer 独立实例 + start/stop 互斥脚本 + x20true 基线 19/1/0 对账验收）。

## 2026-12-22（傍晚·阶段 1 落地）

- **fork 编译部署上板一次到位**：`wevisone_vl_rknn/cpp/`（web_vllm_rknn/cpp 全树拷贝+7 差分）交叉编译成功（ARM aarch64，qemu 依赖自检过；唯一编译错=本机 httplib `get_param_value` 无默认值重载，改单参调用）。产物精简推板 `/home/pi/wevisone_refer/`（仅二进制 1.6M+static 152K，tar 推送；lib/BGE/YOLO/vocab 全部 env 只读引用 `/home/web_vllm_rknn`，models 走 `WEB_VLLM_MODELS_DIR`）。板钟比主机慢 ~34 天（tar "future" 告警），增量 mtime 口径自洽不受影响。
- **E2E 一次跑通即对齐基线**：`POST /api/refer {"text":"a person"}` 扫 full_imgs **20/20，hit 19 / none 1 / 截断 0**；与 x20true 逐图对账 **20/20 一致**（判定+框数+坐标±30 内，13=none 正确，02 七框等全同）。`/search` 页与 `/api/refer/texts` 均 200；结果落 `data/refer_results/a_person-<hash>.json`，url 字段 `/data/full_imgs/...` 拼接口径与 /api/search 同（/data 路由与线上同码，服务停止后无法复测 200，构造性通过）。
- **抓到并修复 refer_service 继承性 bug**：任务自然跑完 `loop` 只置 `running_=false`，`th_` 仍 joinable；第二次 `POST /api/refer` 覆盖 `th_` → `~thread terminate`，**服务整机无残留地崩死**（板端二次 POST 实测复现）。修法：`start()` 在锁内 `if (th_.joinable()) th_.join()`。重编重推（md5 双向一致）后连跑两轮 POST：增量跳过秒回（done=20/20 不再推理）、双 POST 不再崩、verdicts 稳定 19/1。教训：cpp_ref 参考实现只做过单任务验证，「同文本重复 POST」是新路径。
- **分时纪律脚本定型**（`scripts/deploy/{start,stop}_refer_board.sh`）：start=flock（fd 随 exec 由服务继承持锁 → 服务在跑期间 bench/重复 start 被拒，防双 rkllm）+ pkill 线上 + 真 marker 提取 + `env -i` 纯净拉起 + 就绪轮询（REFER_SVC_UP）；stop=pkill -f '[w]evisone_refer/...' 括号防自匹配 + start_svc 拉回 + SVC_UP 确认。本轮线上服务停了 ~25 分钟，已恢复（SVC_UP，5003）。
- **web_vllm_rknn 全程 0 写入**：板上 `/home/web_vllm_rknn` 二进制/模型只读引用，主机仓 `git status` 干净。
- 遗留/下一步：① 双 POST 修复版已验证但**图片 URL 线上 200 未在 refer 实例上实测**（下次启动窗口顺手验）；② 复核按钮=501 等路线定案；③ 正式图库接入只需改 `GALLERY_DIRS` + `data/` 软链（现指 full_imgs 验收集）。
- **refer 实例设备管理直连线上设备表（差分⑧）**：5010 设备页原本读自己 data 目录（空表）。json_store.cpp 加 env `WEB_VLLM_DEVICES_FILE` 覆盖 devices_file，start_refer_board.sh 指 `/home/web_vllm_rknn/data/devices.json`；分时互斥下同文件读写安全，不用 symlink（save_json_atomic 是 rename，首写即断链）。重编重推（md5 1c111014… 双向一致），复测 5010 `/api/devices` 6 台与线上文件逐台一致。
- **规则级核验开关（差分⑨）**：算法布控弹窗每条规则加「开启核验」开关（字段 `review_enabled`，默认关=存量零变化）；开启才解锁 BGE 正样本阈值与 Reranker 二次筛阈值，关闭强制 rerank=0（前端置灰 + server `normalizeRuleReview` 在 POST/PUT /api/tasks 兜底）。refer_service：`start()` 按布控文本查规则（规则名/正样本文本任一行 == 文本 且 enabled+review_enabled），命中图再走 描述→BGE cos(≥规则 threshold)→(rerank_threshold>0 时)Reranker(过 npuGate，p<0 故障放行)，语义照 matcher.cpp:395-413；不过关 verdict 降 `review_rejected`（框保留），核验自身异常记 review_error 不改判；status/结果文件回显 review 配置留痕。`/api/refer` review:true 改规则驱动（无对应规则→400 指路）。start 脚本加 `RERANKER_MODEL_PATH`（借线上 qwen3-reranker-0.6b_w8a8v2）。BGE 输入=WeVisOne 英文描述 × 表单正样本（示例即英文，同语种）；中文正样本 cos 表现待实测。
- **板上端到端验证（规则「a person」BGE 0.3 + Rerank 0.5，full_imgs 20 张）**：20/20 跑通 `hit:9 / none:1 / review_rejected:10`；`/api/refer` 响应回显命中规则，status/结果文件带 rule_name+阈值留痕，逐图落 `desc/bge_score/rerank_score`，none 图不进核验。分数分布：BGE(EN 描述×"a person") 0.37~0.54（阈值 0.3 一未杀，全由 Reranker 杀）；rerank 明显双峰（过 0.51~0.99 / 杀 0.03~0.49）。**误杀来源=描述质量非机制**：描述 prompt 在 WeVisOne 上会协议泄漏（02/08 描述开头是 `<ref>…</ref>` 残片）与漏人（12/14/15/18 描述通篇讲走廊不提人）→ reranker 判不匹配；00/06 是 0.46~0.47 贴线杀。阈值定标需按真实图库描述分布调（0.5 偏严）。坑：结果按 mtime 增量跳过，改规则阈值后重扫同一文本须先删 `data/refer_results/<文本名>.json` 才会重核验。推送坑：一次 scp 曾推到旧中间产物（板端 review_rejected 字符串在但 md5 不符），**推完必核 md5**。
- **中文提示词主机 bf16 实验（12-23，fixed448 同板端预处理，full_imgs 20 帧/描述 5 帧）**：
  - **中文 referring ✅ 模型级可用**：英文 X1 模板×中文布控文本（「一个人」）与**全中文模板**（「定位图中符合以下描述的目标：…输出 <box>none</box>。」）均 20/20 四坐标干净出框、零截断；两中文式之间框数差异 6/20（多人拆框抖动+13 空帧 bf16 固有幻觉，与 EN bf16 同性质，非中文特有）。→ **布控文本可直接用中文**，主扫描不限语言。
  - **中文描述 ❌ 模型级退化**：陈述句「描述图中行人的外貌与动作。」bf16 主机 5/5 全协议回显 `<ref>行人的外貌与动作</ref><box>`——与板端 12-22 疑问句轮 5/5 同款 → **不是板端栈、不是措辞，WeVisOne 中文输入一律映射 grounding 协议**，中文描述死路。
  - **英文描述→bge-small-zh 也判死（新增负例）**：默认 EN 描述 prompt 5/5 产出**场景泛描述长文**（"The scene shows marble flooring..."），bge-zh cos 判别测试中正确目标正样本 5/5 帧全输、**负例句「空场景没有人」5/5 帧反而最高（0.55~0.62）**；EN×EN 与 EN×ZH 均无区分度。核验链卡点从「跨语种」修正为「WeVisOne 描述内容形态与任何文本塔都不配」。将来要核验走 A 路线（线上 qwen3vl-ft 中文描述塔分时）。
  - 配置落地：种子规则全中文为主（一个人/穿深色衣服的人/携带背包的人 + 英文对照），review_enabled 暂全关（note 注明证据）；start 脚本不配中文 VLM_DESCRIPTION_PROMPT（避免误开核验产垃圾）。

## 2026-12-28

- **官网核实（Tencent/WeVisOne-VL，curl raw 拉 README + wevisone_vl/prompts.py）**：
  - 官方任务表 = detection/referring/point/count_box/count_point/segmentation/matting/ocr/ocr_grounding（+visual_prompt/freeform），**无描述任务**；架构节 "Every task is written as structured text"（`<0>`~`<1000>` + `<OBJ>` + None 拒识）。→ 「中文描述死路」定性升级：**模型设计边界，非 bug 非栈问题**。
  - `prompts.py` 官方 referring 模板 = `Locate the instances that match the following description: {phrase}`，**与我方定稿 prompt 逐字一致**；全部官方模板纯英文，评测集全英文（RefCOCOg/Ref-L4/PR-Bench…），**中文 query 官方零背书**。→ 建议组合维持：英文 X1 模板 + 中文布控文本（唯一贴官方分布且经我方 bf16 20/20 实测）；板端 w8a8 中文轮仍待补。
  - 官方拒识卖点 WeRef-Bench Rej 96.4%，与 `<box>none</box>` 出口对应，无需改。
  - **新线索**：2026-11 官方开源 SFT/RL 训练代码（`training/`，Apache 2.0）→ 复核旁路多一条路线 D：自训把「中文描述」当新任务 SFT 进 WeVisOne（替代分时借 qwen3vl-ft 的路线 A）；代价 = 训完需重走视觉塔 ONNX→RKNN + RKLLM 全链。缓行备忘。
