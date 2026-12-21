
## SigLIP2-reid 文本塔做「文本×文本」判定：不可行（2026-11-13，服务器 ORT）
用 web_siglip_reid_rknn/onnx/siglip_text(_int8).onnx（Gemma 分词、pad64、mask=ids≠0，
线上同款口径）对同一 6 案做 规则×描述 向量 cosine，中英文双口径：
- 中文：正 {0.736,0.791,0.817} vs 负 {0.717,0.764,**0.825**}，全重叠；
  最错的「白色连衣裙」(0.825) 反而全场最高。
- 英文（线上规则格式）：正 {0.803,0.875,1.000} vs 负 {0.781,**0.980**,0.870}，同样重叠
  （「蓝色上衣」0.980 > 稀释正样本 0.875）。
- int8 与 fp32 漂移 ≤0.039，量化不是原因。
原因：SigLIP 文本塔只被训练为「投影到图像空间」的编码器，文本↔文本几何未校准：
所有文本挤在一个窄锥里（cos 全 >0.7），既无蕴含方向也无属性绑定。
**结论：文本塔只能干它线上干的事（图像×规则）；文本×文本匹配请走 Qwen3-Reranker 路线。**
脚本 scripts/siglip_text_score.py。至此对照系齐：StructBERT(稀释崩) / bge-base(4/6) /
Qwen3-R-0.6B(6/6) / SigLIP文本塔(无判别力)。

## Qwen3-Reranker-0.6B 转 RKLLM w8a8 上板实测（2026-11-18）
转换：rkllm-toolkit 1.3.1（rkllm env），rk3588/3核/w8a8/optimization_level=1，
校准集=线上真实规则+6案中文（structbert_npu/rkllm/export_reranker.py），max_context=512，
产物 930MB，CWD 须放 /tmp（ext4，PLAN.md 老坑）。全程约 3 分钟。
板端 bench：rkllm/rerank_bench.cpp（RKLLM_INPUT_TOKEN 直灌主机预渲染 token，绕开
runtime 模板；GET_LOGITS 取末位 logits softmax(yes/no)；perf 直报 prefill_ms）。
运行文件 /home/pi/rrbench/，librkllmrt 1.3.1 复用板上服务目录的。
速度（RK3588，注意：web_vllm_rknn 服务全程在跑，CPU 限核 4-7，NPU 共享——偏保守）：
- 加载 3.2s（一次性）；首对 prefill 1012ms（冷），稳态 **146~276ms/对（均值 231ms）**，
  每对 ≈110 token，mem 909MB。
- 对照 SigLIP 文本塔（板 CPU 实测 bench_models --skip yolo,vision）：
  fp32 73.0ms/条、int8 68.6ms/条（64 token；ORT int8 对 transformer 几乎无收益）。
  → **Qwen3-R w8a8 ≈ SigLIP 文本塔的 3.2~3.4 倍耗时，仍在百毫秒级**。
- 服务器 CPU 参考：bf16 ~2s/对，w8a8 NPU 提速 ~9x。
**量化保真：6/6 判定不变**，P(yes)={0.046,0.9947,0.9989,0.5762,0.0255,0.0009}
vs 主机 bf16 {0.090,0.9979,0.9995,0.7058,0.0059,0.0007}；正最低 0.576 略降但仍 >0.5，
负最高 0.046，阈值 0.5 依旧干净（最脆的「短袖」案余量从 0.71 收窄到 0.58，留意）。
板端服务未受影响（NPU 可多上下文共存，无需 pkill 生产服务）。

## Qwen3-Embedding-0.6B 边界案例（2026-11-18，同 6 案）
口径：官方 query 指令式 last-token pooling + L2 归一化，cos(query带指令, doc)。
正 {0.706(短袖), 0.762(稀释案), 0.884(裸句)} vs 负 {0.363, 0.639(红), 0.644(蓝)}
→ **6/6 可分，阈值 ∈ (0.644, 0.706)，取 0.675**。
但 margin 只有 0.062（对比 Reranker 的 P=0.576 vs 0.046 近乎两个数量级）：
红/蓝颜色冲突案（0.639/0.644）只比阈值低 0.03~0.04，比最弱正样本「短袖」0.706
低 0.06 —— 新案例一翻车就整片翻。且 0.644 是这批负样本的 max，样本一多必重叠。
工程优势：规则向量可预计算缓存（每帧只需编码描述 1 次，NPU 上 ≈231ms/人，
是 Reranker 每对都要过一遍的 1/2），还免费带检索。
结论：检索粗筛可用 Embedding（阈值 0.675 起步、随告警数据校准），
**终判仍应上 Reranker**；单模型二选一的话选 Reranker（margin 决定泛化）。
脚本 scripts/qwen3_embed_score.py。至此五方对照闭环。

## BGE 初筛 + Reranker 复筛级联成本（2026-11-18）
bge-small-zh 同 6 案（scripts/bge_prefilter_check.py）：正 {0.606,0.626,0.774}
负 {0.376,0.609,0.632}，正负重叠（当终判不可），但**作召回筛合格**：
阈值压到 0.576 以下即 6/6 不漏，本批边界负样本只杀 1/3——
它的价值在砍掉「与描述无关」的规则长尾（白裙级 cos≈0.37），边界案照放。
成本模型（板端实测值）：BGE 编码 1 条描述 7.2ms/人（CPU，规则向量缓存）
+ Reranker 231ms×候选数 K（NPU）。R 条规则纯 Reranker 需 231×R；
6 规则场景 BGE 一般放 K≈2~3 → 470~700ms/人，比纯 Reranker（≈1.4s）省 50~65%。
BGE 在 CPU、Reranker 在 NPU，天然并行，BGE 那 7ms 完全被 NPU 排队遮蔽。
阈值定法：取「校准集 TP 最低分 − 安全边距」，宁可放错不可漏（漏检不可逆，误放行只多一次复筛）。

## LFM2.5-VL-1.6B vs gecko-guard-1b 三方对比（2026-11-24，宿主 A800）
同源 5 张 A/B 行人图、desc/guard 双 prompt、greedy、max_new_tokens=128（lfm/ 目录）：
- **质量-desc（线上口径）**：LFM 胜出。输出简洁无复读，还能多抓属性（002 眼镜、001 靴子）；
  gecko 在 desc prompt 下退化成 `<|TAG|>` 复读循环（老问题，见结构化罚分条目）。
  LFM 唯一硬伤：004 把浅紫短裙说成"白衬衫+深色裤子"（gecko 对）。
- **质量-guard**：gecko 胜。严格 `<|TAG|>` 格式 + 风险分层（低/中）；LFM 无 `<|TAG|>` token、
  输出"行为描述/穿着描述/风险等级"自然格式，且 5/5 全判"中等"——风险无区分度，不能直接替。
  共同亮点：都发现 003 打电话。
- **RKLLM w8a8 大小**（rk3588/3核/normal/max_context=1024，LM 塔拆塔直转）：
  gecko（Qwen2.5-0.5B）788MB vs LFM（Lfm2ForCausalLM 1.17B）**1454MB（1.35GB），1.84×**。
  意外收获：rkllm-toolkit 1.3.1 loader.so 支持列表含 **Lfm2ForCausalLM**（strings 实锤），
  拆塔（safetensors 键 model.language_model.*→model.*，lm_head 绑定 embedding）后直转成功，
  全程 ~12 分钟，产物 lfm/lfm25vl-1.6b_w8a8_rk3588.rkllm。校准集同款配方。
- **宿主机速度**（同图 001+desc，warmup 后 greedy 64tok，bf16）：
  prefill LFM 33ms vs gecko 48ms；**decode LFM 7.0ms/tok(142 tok/s) vs gecko 23.6ms/tok(42 tok/s)，3.4×**；
  e2e 0.48s vs 1.53s（LFM 的 LFM2 混合 conv 架构红利）。
  ⚠ 宿主机 GPU 数≠板端 NPU：LFM2 conv 层在 NPU 效率未知；且视觉塔是 SigLIP2 **NaFlex 变分辨率**
  （tile 切图+缩略图，动态 shape 转 RKNN 是大坑），gecko 的 InternVL 448 固定分辨率已板端验证。
  板端实测待做。脚本：lfm/host_baseline_lfm.py、lfm/bench_host.py、lfm/export_rkllm.py。

## 板端真实 ROI 7 图 gecko vs LFM2.5-VL 对照（2026-11-25，宿主 bf16）
按规则去重各取最新 roi（1F Inside East Door/货梯口/一楼电梯厅共 7 条规则），
desc/guard 双 prompt，产物 gecko/baseline_gecko_board.jsonl、lfm/baseline_lfm_board.jsonl。
肉眼对照结论（拉取时按 日期__规则__文件 命名，规则名即人肉标注）：
- **desc**：LFM 7/7 无复读、20~40 字短句；多抓包/手推车/衣服图案等细节，但「戴眼镜的女生」
  漏了眼镜。gecko 2/7 复读退化（Reranker验证、黑衣服男生），不退化时对且颜色更准（酒红 vs 泛称红）。
- **guard**：gecko 依旧占优：格式稳、风险有低/中分层；LFM 7/7 全「中等」且理由牵强
  （"穿着不太正式→中风险"），行为描述空泛"似乎正在移动"，128 token 常被打满截断。
- gecko guard 也有一处幻觉（戴眼镜女生"疑似携带宠物"，实际手里是食物盒+包）。
- 板上 alerts_history 未拉到（scp 目录失败），用文件夹名代替人肉标注，够用。
- 板端图拉取坑：fetch_board_images.sh 的远端 find|awk 会被二次展开炸掉，
  改成远端纯 find + 本地 awk 去重；含空格路径 scp 拉不动，先板上 cp 到 /tmp/roipull 再拉。

## 板端 LLM 塔三模型测速：gecko-LM vs LFM-LM vs Qwen3-VL-2B（2026-11-25，RK3588 3核 w8a8）
lfm/gen_bench.cpp（PROMPT 模式+主机预渲染 ChatML、greedy、64 token 上限、GENERATE 模式读 perf）。
三塔同款 desc 文本 prompt（token 数不同：76/57/39），在线服务全程在跑（NPU 共享，偏保守口径，
同 Qwen3-Reranker 基准做法）。板上文件 /home/pi/rrbench/。
| 模型 | 参数量 | 模型文件 | prefill | decode | mem |
|---|---|---|---|---|---|
| gecko-LM (Qwen2.5-0.5B) | 0.5B | 788MB | 453ms/76tok | **101ms/tok (9.9 tok/s)** | 657MB |
| LFM-LM (Lfm2 1.17B) | 1.2B | 1454MB | 271ms/57tok | **95ms/tok (10.4~10.9)** | 1222MB |
| Qwen3-VL-2B | 2B | 2376MB | 202ms/39tok | **92ms/tok (10.9)** | 2056MB |
结论：
- **decode 三者几乎一样（9.9~10.9 tok/s）**。宿主机 A800 上 LFM 快 gecko 3.4× 的红利在 NPU 上
  完全消失——LFM2 的 conv 线性注意力靠带宽/融合取胜，NPU 上按算力摊，反而没吃到；
  2B 也只比 0.5B 慢 10%（说明共享 NPU 下瓶颈是排队不是模型本身）。
- prefill 按 prompt token 数近似线性，参数量影响很小（在线场景加 256 视觉 token 后差距会拉开）。
- 与官方空闲 NPU 表（benchmark.md，opt_level=0：Qwen2-0.5B 41.6 tok/s、Qwen3-VL-2B 15 tok/s、
  LFM2.5-VL-450M 62 tok/s）差 3~4×，主要是服务共抢；若独占测速需先停 web_vllm_rknn。
- 三模型可共存加载无需停服务（mem 峰值 2GB/8GB 总），2B 权重走 mmap。
- ⚠ 本测速只测语言塔；端到端还要各加视觉塔（gecko=InternViT RKNN 未上板、LFM=NaFlex 未解决、
  Qwen3-VL=已上线同款）。

## 视觉塔耗时对比（2026-11-25）
宿主机 A800 bf16（同图 001，vision+projector，10 次中位）：
LFM SigLIP2-NaFlex 12.5ms < gecko InternViT-300M+mlp1@448 15.1ms < Qwen3-VL-2B ViT 17.0ms
——三者同数量级，LFM 无代际优势。脚本 lfm/bench_vision_host.py（gecko 段用 vllm env）。
板端 RK3588（在线服务共抢、保守口径，lfm/vision_bench.cpp，板上 /home/pi/rrbench）：
Qwen3-VL 线上 ft 塔(448+deepstack) 2346ms、gecko InternViT RKNN(657MB,首测) 2630ms。
⚠ 被 NPU 排队污染，非裸速；gecko 视觉 ONNX→RKNN 已就绪（export_work/rknn/，448 定形）。
LFM NaFlex 未转 RKNN。独占裸速（用户授权停服务 1 分钟，excl_vision_bench*.sh 三轮，vision_bench 需显式
rknn_set_core_mask(0_1_2)，AUTO 会掉单核慢 15%+）：
| 条件 | Qwen3-VL ViT(448+deepstack) | gecko InternViT(448+mlp1) |
|---|---|---|
| 与服务共抢 | 2346 ms | 2630 ms |
| 独占·AUTO 核 | 2328 ms | 2393 ms |
| 独占·3核 | **1946 ms** | **2099 ms** |
| 独占·3核·锁performance（终值，2026-11-25） | **1622 ms** | **1980 ms** |
- **独占对共抢几乎无损**（服务 NPU 是突发式，均值占用低）；两塔板端都在 2s 级、互差 <8%。
- 锁频后再收 15~17%（上表终值），ondemand 是最后一档；剩余与官方 zoo ~0.8s 的差距
  来自模型本身（qwen3-vl deepstack×3、gecko ONNX 含完整 mlp1）而非环境。已闭环。
  即便再快 2×，"视觉塔相对语言塔 decode(64tok≈6s) 占比小"的结论不变。
- 结论：板端 VLM 端到端瓶颈 = 语言塔 decode（占 ~70%），换视觉塔救不了 E2E。

## Qwen3-Reranker-0.6B w8a8 vs bf16 大样本量化损失（2026-12-16，1202 对）
管线 rkllm/gen_rr_ab.py（评测集生成+host bf16 打分，同一 token ids 双端同喂，彻底排除分词差）
+ 板端 rerank_bench（复用 11-18 那个，tokens 直灌）+ rkllm/cmp_rr_ab.py 对账。
口径=线上 reranker.cpp buildChatML；query=13 条去重规则 positive[0]；doc=137 条真实
VLM 描述（告警 80 + debug 抽样 57）+6 案边界；bf16 权重=modelscope 重下（.ms_cache
已丢），GPU batch bf16。板端与服务共抢 NPU 跑完，mean 133ms/对，服务无恙。

**结论：w8a8 有实质精度损失，比 VLM 描述路径那次大得多，且集中在正例侧。**
- |ΔP| mean 0.041 / median 0.013 / p90 0.116 / max 0.547；Spearman 0.923。
- **阈值 0.5 双向翻转 55/1202=4.6%：漏（正→负）35、误放（负→正）20；
  漏检占 bf16 正例（182 对）的 19.2%** —— 对告警链路是实打实的召回损失。
- 分带：负例带 <0.1（n=877）几乎无损（Δ+0.012）；**正例带系统性向下漂移**
  （0.6-0.9 带 Δ-0.077、>0.9 带 Δ-0.115）→ w8a8 把分数往中间压，边界正例最受伤。
- 6 案复现：w8a8 侧与 11-18 记录基本吻合（短袖案 0.530 vs 当时 0.576）；但
  **bf16 侧短袖案 0.349 vs 11-18 记的 0.706 差一大截**（其余 5 案 0.01~0.13 量级吻合）。
  疑 11-18 bf16 参照用了不同 transformers/模板细节，该案的「量化翻转」判定存疑，
  以本次同 token 双端口径为准。
- 校准集教训延续：export_reranker.py 校准集只有 ~20 条短文本（规则短句+6案中文），
  而线上 doc 是 100+ 字长描述 → 校准分布外。**若要吃掉这 4.6% 翻转，第一杠杆是
  把校准集换成真实「规则×长描述」对（几十条即可），重导 w8a8 约 3 分钟**。
- 速度：稳态 133ms/对（NPU 共抢态；独占参照 231ms 系当年 CPU 限核 4-7 保守值）。

**工程含义**：reranker 阈值若从 0.5 统一下调（如 0.4）可挽回大部分漏检（w8a8 漏的
35 对里多数掉到 0.33~0.48），代价是误放略增——比重导模型便宜。规则页 rerank_threshold
本就是逐条可调的，建议按规则校准而非全局动。

## Reranker w8a8 v2（真实口径校准集）复测结果（2026-12-17，同 1202 对）
v2 = 12-16 建议的落地：`rkllm/export_reranker_v2.py` 只换校准集（从 rr_ab_host.json 分层
采样 规则×分数带×长短，拼成与 reranker.cpp buildChatML 逐字节同款的完整 ChatML prompt，
~64 条），其余参数与 v1 全同。产物 qwen3-reranker-0.6b_w8a8v2_rk3588.rkllm（12-16 导出），
板端复用 /home/pi/rrbench 同一 rerank_bench + 同一 rr_ab_tokens.txt 跑完（mean 131ms/对，
共抢态），结果 rr_ab_w8a8v2.txt。

**结论：换校准集有效，但只修一半——漏检大降，负例侧反而略抬分。**
- |ΔP| mean 0.041→0.033、p90 0.116→0.093、max 0.547→0.307；Spearman 0.923→0.958。
- **阈值 0.5 翻转 4.6%→2.1%；漏检占正例 19.2%→7.1%（35→13 对），误放 20→12。**
  正例召回 @0.5 = 92.9%（v1 仅 80.8%）；@0.45 达 97.3% 而误放才 1.8%。
- 但分带形态变了：v1 是「正例带向下压」，v2 变成**负例带向上抬**（<0.1 带 Δ+0.020、
  0.1-0.4 带 Δ+0.061，max|Δ| 0.25~0.28），即 v2 把分数整体略往高推。绝对分数不再可信，
  **只能用相对序/阈值比，且阈值建议按新基线重标**：v2 @0.45 已接近 v1 的召回上限而误放更低。
- 残留误差集中在全是边界案（bf16 0.37~0.65 段，Δ±0.15~0.30），这是 w8a8 的固有分辨率
  下限，再堆校准条数收益有限；要吃掉它只能 w4a16→bf16 或换更大 reranker。

**工程动作**：板端已存 v2（/home/pi/rrbench/）。线上若切 v2，rerank_threshold 全局 0.5 即可
（召回 92.9%>v1@0.5 的 80.8%）；要更激进取 0.45。**不要拿 v1 时代标的逐规则阈值直接套 v2**
（分数整体偏移方向相反）。切线上前建议先在规则页按 3~5 条高频规则做小样本确认。

## 解码 vs 量化 归因交叉实验：w16a16 走板端解码路径（2026-12-17，同 1202 对）
用户怀疑 v2 w8a8 残留 |ΔP|0.033 是「板端解码问题」而非量化。reranker 无中间向量可搬
（它是 causal LM，输出标量 P(yes)），故正确交叉 = 导 w16a16（do_quantization=False→原生
16 位，量化误差≈0，dataset=None 顺带排除校准混淆），用同一板端 rerank_bench + 同一
rr_ab_tokens.txt + 同 GET_LOGITS→softmax 解码链跑，对 host bf16。脚本 export_reranker_v3_w16a16.py。

**结论：解码路径清白，残留就是 w8a8 量化本身。用户「解码问题」假设不成立。**
- w16a16 vs bf16：|ΔP| mean **0.0028** / max 0.053 / Spearman **0.9993**；阈值0.5 翻转 0.33%
  （4 案全是 bf16 自身卡 0.5/0.5156 的贴边舍入，非解码误差）。
- 对比 w8a8 v2 的 0.033/0.307/0.958/2.1% → 同一条解码链，换 16 位就几乎归零 ⇒ 误差全在量化。
- 即 chat template/末位取 logits/softmax 等环节双端一致（本就是同一 token ids 双喂）。

**取舍**：w16a16 近零损失但 887MB→1.5G、131→185ms/对（+41%）、板上盘已 97% 满。
要无损只能上 w16a16（已就绪）；接受 8-bit 就用 v2（召回 93%@0.5）。w8a8 残留集中
bf16 0.37~0.65 边界案，是 8-bit 分辨率硬下限，校准/重导救不了。

## 混合量化 hybrid_rate=0.5 失败 + 四档横向定案（2026-12-17，同 1202 对）
尝试 RKLLM build(hybrid_rate=0.5)（一半层保16位、w8a8+W8A8_G512 混合），export_reranker_v2_hyb.py，
校准集同 v2，build 含「逐层量化敏感度计算」耗时 ~28min（每层~60s），产物 899M（仅 +55M）。

**结论：hybrid 失败，比纯 w8a8 v2 更差，排除。**
- 四档 @0.5漏检 / @0.45召回 / 保召回最优th：
  v1 w8a8 19.2%/86.8%/0.18｜**v2 w8a8 7.1%/97.3%/0.37**｜hyb50 **24.2%**/86.3%/0.27｜w16a16 2.2%/100%/0.48
- hyb50 |ΔP| 均值反而最低(0.028)、Spearman 0.962 微升，**但正例带塌陷**(0.4-0.6 Δ-0.093、
  0.6-0.9 Δ-0.083、max -0.34)，漏检恶化到 24%。
- 机理：RKLLM hybrid 按「该层对整体 loss(平均MSE/困惑度)的影响」选保留层，优化目标是平均误差，
  **不是阈值判别**；于是把 16 位补在对平均误差敏感的层、把 reranker 判 yes/no 依赖的层留 8bit，
  平均好看判别崩。与 [[rknn-bert-recipe]]「w8a8 pair 必崩用 fp16」同类教训：
  **判别器/阈值任务，任何以平均 loss 为目标的量化或混合策略都不可信。**

**四档定案**：告警链路(要阈值召回非平均MSE)→ **v2 w8a8 是性价比最优**(7.1%漏检、@0.45召回97.3%、
131ms、887M，比 v1 白赚)。要近零损失只能 w16a16(+70%延迟+70%体积)。per-rule 调阈值能把全规则
召回拉满但代价全压在「黑色上衣」族(boy black 需 th0.4 误放22%、young man black th0.46 误放11%)
——这些 w8a8 在黑色上衣属性上本就分不开，阈值救不了。hybrid 排除。

## 四档完整阈值-召回表（2026-12-17 补算，同 1202 对，cmp_rr_ab.py 口径零重跑）
正例=bf16≥0.5 共 182 对，负例 1020 对；漏检=正例中板端分<th，召回=1-漏检。

| 变体 | @0.5漏检 | @0.5召回 | @0.45漏检 | @0.45召回 | 误放@0.5 | 误放@0.45 |
|---|---|---|---|---|---|---|
| v1 w8a8 | 19.2% | 80.8% | 13.2% | 86.8% | 2.0% | 2.3% |
| **v2 w8a8** | **7.1%** | **92.9%** | **2.7%** | **97.3%** | 1.2% | 1.8% |
| w16a16 | 2.2% | 97.8% | **0.0%** | **100%** | 0.0% | 1.3% |
| hybrid 50% | 24.2% | 75.8% | 13.7% | 86.3% | 0.3% | 0.5% |

- 补算与已记录数字全部吻合（v2 92.9/97.3、w16a16 100、v1 86.8），交叉验证无误。
- v2 @0.45 只剩 5/182 漏检且误放仅 +0.6pp，降阈值换召回性价比高；v1/hybrid 降到 0.45
  仍漏 13~14%，正例带塌陷阈值救不了（与上文结论一致）；w16a16 是唯一 @0.45 零漏检档。

## BGE 初筛 + reranker 复筛级联端到端漏检（2026-12-17，同 1202 对，scripts/bge_cascade_check.py）
补四档表没覆盖的一环：级联总漏检是否 > reranker 单模型漏检。BGE 口径 = 线上 web_vllm_rknn/cpp
（bge-small-zh-v1.5 CLS pooling+L2、query 侧加官方前缀、doc 侧不加）。级联召回 = BGE≥th 且 reranker≥th。
线上 BGE 规则 threshold 实为 0.15（故意放宽），故重点看低档：

| BGE th | 复筛 th | 级联漏检(v2 w8a8) | 级联召回 | BGE 单独漏 | 进 reranker 的负例% |
|---|---|---|---|---|---|
| 0.15~0.20 | 0.5 | 7.1% | 92.9% | 0.0% | 99~100% |
| 0.15~0.20 | 0.45 | 2.7% | 97.3% | 0.0% | 99~100% |
| 0.30 | 0.5 | 9.9% | 90.1% | 3.3% | 76.3% |
| 0.35 | 0.5 | 29.1% | 70.9% | 24.7% | 38.5% |

**结论：线上现行 BGE 阈值（≤0.20）下级联增量漏检 = 0，级联召回完全等于 reranker 单模型召回。**
- BGE 正例 cos 分布 p0=0.225 / p5=0.307（182 正例最低分），负例 max=0.683（重叠区大 → BGE 当终判不可，
  印证 11-18 结论）。th≤0.20 时 BGE 一个正例都不杀，纯当长尾裁剪器，级联零额外损失。
- BGE th 一旦抬到 0.30 就开始吃正例（漏 3.3%）、0.35 漏 24.7% 崩盘 —— **BGE 初筛阈值绝不能往高调**，
  它的职责是砍无关长尾白裙级（cos≈0.15 以下），不是判边界。
- 代价：th≤0.20 只砍掉 0~0.7% 负例（几乎全放行给 reranker，省算力有限）。这是「不漏」换来的必然后果；
  要省 reranker 调用量只能提 BGE th，但每提一档都在吃召回，二者直接对冲。
- w16a16 复筛侧同理：th≤0.20 级联 @0.45 = 0.0% 漏检 / 100% 召回。
脚本产物 bge_rr_scores.npy（idx, bge_cos）。

### 级联误检侧补算（同日，负例 n=1020，分母=bf16 负例）
级联放行 = BGE≥th 且 reranker≥th（AND），故级联误检 ≤ reranker 单独误检，BGE 只会减不会增。
关键发现：**BGE th≤0.30 时省掉的误检 = 0**——reranker w8a8 放行的负例(12 对@0.5 / 18 对@0.45)
的 BGE cos 全部 ≥0.30，BGE 一个都拦不住。

| 复筛 | 级联误检（th_BGE≤0.30，@0.5 / @0.45） | BGE th=0.35 时 @0.5 / @0.45 |
|---|---|---|
| v2 w8a8 | 1.2% / 1.8%（=reranker 单独） | 0.8% / 1.1%（省 4~7 对） |
| w16a16 | 0.0% / 1.3%（=reranker 单独） | 0.0% / 0.8%（省 5 对） |

**结论：误检完全是 reranker 侧的事，BGE 在保召回阈值区间对误检零贡献。**
- 想靠 BGE 压误检 = 必须抬 BGE th → 直接踩上一条「0.30 起吃正例」的红线，误检省 0.4pp 换召回丢 2pp，不划算。
- 误检治理只能走 reranker 侧：抬 rerank_threshold（v2 @0.5 已比 @0.45 误检低 0.6pp）、或 per-rule 校准
  （「黑色上衣」族老问题，见四档定案节）。
- 双目标合看：v2 @0.5 级联漏检 7.1%/误检 1.2%；取 0.45 则 2.7%/1.8%。按对数算兑换比：
  0.5→0.45 救回 8 对正例、多付 6 对误放（≈1.3:1，非百分点直觉的 8:1——负例池 1020 是正例池 182 的 5.6 倍）。
  告警链路「漏检不可逆、误放只多一次复筛」→ 1.3:1 仍取 0.45 划算；若误检人力成本升高则退 0.5。
