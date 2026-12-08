# qwen_classifer — Qwen3-VL-2B 视觉塔 + 线性头 行人属性分类（方案 A）

冻结 Qwen3-VL-2B-Instruct 的视觉塔（ViT + patch merger，输出 2048 维），
后接线性/MLP 头做 PA-100K 54 属性多标签分类。分三阶段：

1. **extract_features.py**：视觉塔冻结、只前向，把全量图片提成特征缓存到 `cache/*.pt`
2. **train_head.py**：在缓存特征上训头（秒级一个 epoch，可反复调参不重过视觉塔）
3. **export_head.py**：把训好的线性头（W/b + 逐属性最优 F1 阈值 + 属性名）导出成
   板端 C++ 可加载的 `attr_head.bin`，并已集成进 `web_vllm_rknn` 板端服务（见「部署」节）

## 环境

用 `llama` conda 环境（transformers 5.8 + torch cu130，已支持 Qwen3VL）：

```bash
conda activate llama
cd /data/yuesang/LLM/FG-CLIP/qwen_classifer
# 本机 8 卡常年高负载，先 nvidia-smi 挑空卡：
export CUDA_VISIBLE_DEVICES=6
```

## 数据

- 格式实例：`/data/yuesang/LLM/MARS/train_sample_128.json`（list of dict，54 属性 + `image_path`）
- 标签取值 `-1/0/1`，**-1 = 未知**，训练损失与 mAP/Acc 评测均自动 mask，不计入
- `--json` 支持多个文件自动拼接，已核对与 MARS 配置
  （`configs/PS_cuhk_pedes.yaml`）完全兼容；额外字段（`hair_length`、
  `attributes_path`）自动忽略。各文件规模：

| 用途 | 文件 | 张数 |
|---|---|---|
| train | SYNTH-PEDES train_new_processed | 2,130,673 |
| train | MARS train/val_new_processed | 1,247,104 + 58,531 |
| train | PAB train/val_new_processed | 1,000,083 + 25,100 |
| train | pa100k train_new_processed | 79,918 |
| train | 19w train_new_relabel | 243,216 |
| train | T4/V1 train_new_relabel | 725,216 |
| train | T4/V2 train_new_relabel | 1,115,726 |
| val/test | pa100k test/val_new_processed | 9,975 + 9,998 |
| val | 19w val_new_relabel | 27,025 |
| val | T4/V1 val_new_relabel | 80,534 |

> 注意 train 全套约 **635 万张**，单卡提特征要 2~3 天。建议先用 pa100k 子集验证
> （79,918 张约 1~2 小时），多卡并行用 `--num-shards K --shard-id k` 分片，
> train_head 直接把 `cache/train_s*.pt` 一起传入即可。

## 训练流程

```bash
# ① 提特征（分片断点续跑，已完成的分片自动跳过）
./run_extract.sh baseline                  # 基线：pa100k train + MARS val，两卡 ~17 分钟

# 队列模式：shards 数可以多于 gpus 数，同一张卡上自动串行排队。
# 例：一张 0 号卡包揽所有剩余分片（约 8h）：
./run_extract.sh full "0" "2 3 4 5 6"
# 两卡分工：卡0 排队跑 2/4/6，卡6 排队跑 3/5：
./run_extract.sh full "0 6" "2 4 6 3 5"

# 多卡并行（每卡一片）：
NUM_SHARDS=8 ./run_extract.sh full "0 6" "0 6"     # shard0->卡0，shard6->卡6
NUM_SHARDS=8 ./run_extract.sh full "2" "2"         # 卡 2 空出来后补跑，以此类推

# 前台跑进度条直接显示在终端（同时 tee 进 logs/）；
# NUM_SHARDS 不指定时自动按已有缓存推断，与历史切法保持一致；
# 定了 8 就别中途改，分片内容随总数变化、缓存不可混用

# 特征按块写盘（默认 30 万张/块 ≈1.2GB）：cache/train_s0_c0000_n300000.pt ...
# - 每块写完即原子落盘，进程挂掉重跑同一命令自动从断点续提（不必重头）
# - 整个 shard 完成才写 cache/train_s0.done；run_extract.sh 以 .done 判断跳过
# - --chunk-size 0 可退回单文件模式（不推荐，中断即全丢）

# ② 训头（默认纯线性头；--hidden 2048 变两层 MLP；分块缓存全部传入）
python train_head.py --train-cache "cache/train_s*_c*.pt" --val-cache "cache/val_s*_c*.pt" \
    --run-name linear448

# ③ 评测：逐属性 AP / Acc@0.5 / 最优阈值 F1 / mAP / 平均准确率
python eval_head.py --ckpt runs/linear448/best.pt --cache "cache/val_s*_c*.pt"

# ④ 导出板端产物：头 W/b + 逐属性最优 F1 阈值（prob>=thr 判 1，与 eval_head 语义一致）
#    + 属性名 → attr_head.bin；同时落一份阈值表 attr_head_report.json
python export_head.py --ckpt runs/full_448px/best.pt --cache "cache/val_s*_c*.pt" \
    --out ../web_vllm_rknn/output_cpp/models/attr_head.bin
# 重载 bin 全 val 重打分复现指标（mAP / Acc@0.5 / Acc@bin_thr）
python export_head.py --verify --bin ../web_vllm_rknn/output_cpp/models/attr_head.bin \
    --cache "cache/val_s*_c*.pt"
```

当前基线 `runs/full_448px`（全量 8 分片特征、纯线性头、50 epoch）：
val **mAP 0.7006 / Acc@0.5 0.9385**，导出后 `--verify` 复现一致；
`--ckpt`/`--out` 的默认值即指向这套产物。

数据集清单集中在 `data_files.sh`（与 MARS PS_cuhk_pedes.yaml 一一对应），
增删数据源改那里即可。手动分片跑法（不走脚本）：

```bash
CUDA_VISIBLE_DEVICES=$k python extract_features.py --name train \
    --num-shards 3 --shard-id $k --json <...>   # k = 0..2
```

## 指标输出

- 训练时每个 epoch 打印 val **mAP** 与 val **平均准确率**（54 类 Acc@0.5 求平均），
  逐轮记录在 `runs/<name>/history.csv`
- best epoch 的**每类准确率**自动存 `runs/<name>/per_class_acc.csv`
- `eval_head.py` 输出逐属性表（AP / Acc@0.5 / F1@最优阈值 / 最优阈值 / 正样本数），
  按 AP 升序排列（最差类在最上面），末尾给出 mAP、平均准确率、macro F1

冒烟测试（不占卡太久，先用 sample 验证链路）：

```bash
python extract_features.py --json /data/yuesang/LLM/MARS/train_sample_128.json \
    --name sample --batch-size 16      # 默认分块模式，产物是 cache/sample_c0000_n*.pt
python train_head.py --train-cache "cache/sample_c*.pt" --val-cache "cache/sample_c*.pt" \
    --epochs 5 --run-name smoke
```

## 选项与说明

- `--use-deepstack`：提特征时额外拼接 3 个 deepstack 分支的 mean pooling，
  特征变 8192 维。多尺度信息对细粒度属性（条纹/拼色）可能有帮助，但头更大。
- `--size 448`：输入边长，必须为 32 的倍数。448 与板端 RKNN 部署的固定输入一致，
  预处理的 `expand2square(bg=127.5) → resize` 也和 `web_vllm_rknn` 部署端对齐；
  板端头启用时预处理按训练端 `data.py` 复刻（含 floor 偏移），板端精度可直接对齐训练结果。
- 指标：PA-100K 惯例的逐属性 AP（无正样本的属性跳过）取均值 = mAP。
- 头很小（线性 4096×54 ≈ 11 万参数），过拟合靠 wd=0.01 + OneCycle 控制；
  加颜色扰动等在线增广时不要用水平翻转（`Front/Side` 等朝向属性会失真）。

## 部署（已上线 web_vllm_rknn 板端服务）

最终没有走「把头并进视觉 ONNX 重导 rknn」的路线：板端 C++
（`web_vllm_rknn/cpp/src/attr_head.{h,cpp}`）直接对 `run_imgenc` 已产出的
float embedding 段 0（196 token × 2048，merger 主输出）做 mean-pool +
线性头（<1ms CPU），一次推理同时出描述/向量与 54 维属性。要点：

- 开关：config `VLM_ATTR_HEAD_PATH`，默认 `models/attr_head.bin`，`=off` 显式禁用；
  加载失败（magic/in_dim/属性名与 `attributes.h` 逐字比对不符）仅日志禁用、不拖垮服务
- 属性随描述一次生成同步产出（vlm_describer `setAttrHead`/describe 出参 attrs），
  不再需要额外的 VLM 结构化生成；当前 matcher 中头属性仅写告警 attributes
  展示，不参与向量匹配（matcher.cpp「属性头仅展示」注释）
- 板端预处理在头启用时按训练端 `data.py` 对齐（见上节 `--size 448`）
- 头阈值在 bf16 特征上标定，板端 fp16 塔存在分布差，`VLM_ATTR_HEAD_DUMP`
  已留 dump-cosine 对齐钩子（待做）

「视觉塔部分微调的结构化网络」一侧的产物在 `web_vllm_rknn`（ft 双件套
`models/rk3588/qwen3vl-ft_vision_rk3588.rknn` + `qwen3vl-ft-merged_w8a8_rk3588.rkllm`），
其精度排查与 A/B 结论见 `web_vllm_rknn/BUILD_CHANGES.md`（2026-10-27~10-30 条目）。
同批提交（8ff5d9f）引入的独立重排序框架 `web_vllm_rknn_reranker/`
已在后续提交（5010cc5，11-09）中删除；当前重排序能力是
`web_vllm_rknn` 服务里的 Qwen3-Reranker-0.6B 二次核验
（`web_vllm_rknn/cpp/src/reranker.{h,cpp}`），与本目录的属性头无关。

## 文件

| 文件 | 作用 |
|---|---|
| common.py | 54 属性定义、数据加载、-1 mask、AP/mAP |
| data.py | expand2square+resize 预处理、DataLoader collate（过 Qwen3VLProcessor） |
| vision.py | 视觉塔加载（释放 LLM 权重省显存）与特征提取 |
| data_files.sh | 数据集清单（baseline/full 数据源列表） |
| run_extract.sh | 阶段一分片脚本：baseline/full、队列/分片并行、断点续跑 |
| extract_features.py | 阶段一：特征缓存 |
| train_head.py | 阶段二：masked BCE 训头 + 按 mAP 存 best |
| eval_head.py | 逐属性 AP / F1 阈值表 |
| export_head.py | 阶段三：导出板端 `attr_head.bin` + 阈值表 `attr_head_report.json`，`--verify` 复现 |
