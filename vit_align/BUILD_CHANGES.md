# vit_align 变更日志（新条目追加在底部）

- 2026-11-24 框架初建：双塔并联（Qwen3-VL-2B 视觉塔冻结 + ProjMLP 可训，BGE-small-zh-v1.5
  冻结），对称 InfoNCE（可选同 id 多正例），两阶段离线缓存训练；CUHK-PEDES 数据管道；
  eval R@K/mAP（无前缀 + 加前缀双口径）；export_head.py 导出 vproj_head.bin
  （magic VPROJ1，仿 attr_head.bin，带 --verify numpy 复刻零差校验）。
- 2026-11-24 端到端跑通并出首轮结果：BGE HF vs 生产 ONNX selfcheck cos=1.0；提取
  train15070/test8335；仅 MLP i2t R@1 0.105；扫参发现文侧恒等初始化轻投影是大头
  （text_proj 开：R@1 0.2169 / R@5 0.446 / mAP 0.171，configs/tp600.yaml），MARS 锚点 0.25。
  加前缀英文查询掉到 0.115（需中文查询实测/中文描述重训）。verify --ckpt 缺省误用踩坑已在
  注释标明；eval.sh 支持 CFG= 透传。bin 零差 max|Δ|≈2e-7。
- 2026-11-26 convert_qwen_cache.py 支持同 image_path 多条目（MARS 等 50 万重复路径，
  特征复制到全部条目位）；核对 mars_zh 清单与 qwen_classifer 缓存：train 6,625,567 条
  逐一对上、test 127,532 条零重复且口径同 qwen val，可直接复用旧视觉特征。
- 2026-11-26 文本侧支持现场推理：text.py 新增 live_encode()（去重编码+scatter 回原
  顺序，与缓存口径最大差 2e-7）；train.py/eval.py 读 text.live 开关（true 时免
  extract_text_feats 落盘，前缀 query 也现场推）；mars_zh.yaml live:true；
  run_mars_zh.sh 按 live 自动跳过文本提取/前缀缓存。数据 json 无需任何修改。
- 2026-11-26 mars_zh.yaml text.live 拨回 false（决定提前提取文本向量）；全链路仍由
  run_mars_zh.sh 一键驱动（图像转换→文本提取×3→训练→评测，全部幂等可断跑）。
- 2026-11-26 目录按功能重组：core/（model/text/vision/loss/metrics 库）、tools/
  （extract_*/convert_qwen_cache/export_head 入口，带 sys.path shim 可直接运行）、
  data/ 增放 make_*_json.py 原位；根目录只剩 common.py + train.py + eval.py。
  stack_cache 从 train.py 移入 common.py；scripts/README 引用同步更新；llama env
  缺 onnxruntime，text 自检改用 `python -m core.text --selfcheck`（需带 ort 的 env，
  如 Qwen）。compileall/入口 --help/根导入/shim 跨目录运行 全部通过。
- 2026-11-26 修 convert_qwen_cache 顺序 bug：cache/ 建目录晚于 memmap 开文件，首跑
  FileNotFoundError；建目录前移。test 侧转换已跑通（127532 张零重复 -> mtest_i.done）。
- 2026-11-26 流水线拆为两段脚本：extract_mars_zh.sh（image=转换/text=BGE 提取/all，
  幂等）与 train_mars_zh.sh（缓存完整性检查→训练→双口径评测，缺缓存直接提示先跑）；
  run_mars_zh.sh 退化为两段顺序调用的总入口。日志分家 logs/{extract,train}_mars_zh.log。
- 2026-11-26 修 mars eval CUDA OOM：evaluate/eval.py 原先整块物化 [127532²] sim
  （65GB）；metrics.py 新增 recall_ap_from_emb（行分块 matmul，与小 chunk 路径均
  与整块版逐位等价），train/eval 全部改用；顺带 logit_scale 记录加 .detach() 消警。
  训练本体很快（6.6M 对/epoch 仅 ~18s），瓶颈在每 2 epoch 的 eval。
