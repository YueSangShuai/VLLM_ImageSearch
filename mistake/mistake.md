这是对代码库 yuesang/vllm_imagesearch 的提交 f2b1eb6b52763990253d94297bef635950aafd2a 的专家评审意见，评审报告编号为 858，请仔细检查，对核实的问题进行修复。修复完成后，请进行提交。请在修复后的提交信息里记录：解决评审报告 858 列出的提交 f2b1eb6b52763990253d94297bef635950aafd2a 的以下问题……

结论需修改
问题严重 22 · 警告 120 · 提示 69
范围100 个文件（已截断）
维度正确性、安全性、可读性/规范、测试覆盖、性能隐患
执行open-code-review · 900.5s
结论说明

Review complete: 211 finding(s) across 62 selected item(s). 文件 62 · 发现 211 条 · tokens 34368385

问题清单211 条
1
严重
.gitignore:133
**[安全/隐私 critical] `rr_ab_*` 规则漏掉了 txt 产物，隐私数据有入库风险**
代码
第 123–133 行
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
**[安全/隐私 critical] `rr_ab_*` 规则漏掉了 txt 产物，隐私数据有入库风险**
`gen_rr_ab.py` 会落两个产物（第 147/150 行）：`rr_ab_host.json` 与 **`rr_ab_tokens.txt`**（注释第 7 行也明确写了「产物：rr_ab_tokens.txt（label\tids...）」）。而本仓库 `.gitignore` **没有任何全局 `*.txt` 规则**（只有 `compile_commands.json`、`detection_log.json` 这类精确名），所以 `/structbert_npu/rkllm/rr_ab_*` 这条规则实际只匹配到了 `.json`（顺带 `.txt.foreign` 之类），`rr_ab_tokens.txt` 依然是 untracked 可提交状态。
该 txt 是告警历史 + debug 日志里真实行人描述（`description` 字段）的 token 序列，本注释头部也标注为「reranker A/B 隐私数据」，属于本轮想屏蔽的目标内容，且 NOTES.md 里记为「1202 对」的同一份数据被 `export_reranker_v2.py` / `cmp_rr_ab.py` / `bge_cascade_check.py` 反复复用，一旦误提交会长期留在历史里。
建议在提交前用 `git status --short structbert_npu/rkllm/` 复核，并把非隐私的对比结果显式加白，避免后续 `rr_ab_*` 反手把要留档的汇总也吞掉：
```gitignore
/structbert_npu/rkllm/rr_ab_*
!/structbert_npu/rkllm/rr_ab_summary*.md
```
（勿改成 `rr_ab_*.json` 之类的窄规则——那会连最敏感的 host json 一起漏掉。）
建议
/structbert_npu/rkllm/rr_ab_*
# 注：txt/json 产物同属隐私，勿放宽成单后缀规则；需留档的汇总在此加白
2
严重
vit_align/common.py:75
`stack_cache` 的 dtype 参数达不到注释宣称的省内存效果：`read_chunk` 内部无条件执行 `d["feats"] = d["feats"].float()`（common.py:62），所以 fp16 缓存会先被整块升成 fp32（CPU 驻留峰值 ~54GB），再 `to(fp16)` 降回来。真正要落 fp16 只在 GPU 驻留矩阵时才有意义，但 CPU 侧的 fp32 峰值依旧存在，且新注释「保持磁盘原生 fp16」与实现不符，容易误导后续维护。
代码
第 65–81 行
65
66def stack_cache(patterns, want_dim=None, dtype=None):
67    """按文件名序拼接分块 -> feats [N,D], ids [N]。
68
69    dtype=None 保持历史行为（read_chunk 升 float32）；给 torch.float16 时缓存
70    保持磁盘原生 fp16（训练矩阵 6.6M+ 行 fp32 上卡会超 80G，取 batch 时再升
71    fp32，与「读盘即升」逐位等价）。
72    """
73    feats, ids = [], []
74    for p in expand_cache_paths([patterns] if isinstance(patterns, str) else patterns):
75        d = read_chunk(p)
76        feats.append(d["feats"] if dtype is None else d["feats"].to(dtype))
77        ids.append(d["ids"])
78    x = torch.cat(feats)
79    if want_dim and x.shape[1] != want_dim:
80        raise SystemExit(f"缓存维度 {x.shape[1]} != 期望 {want_dim}（{p}）")
81    return x, torch.cat(ids)

说明
`stack_cache` 的 dtype 参数达不到注释宣称的省内存效果：`read_chunk` 内部无条件执行 `d["feats"] = d["feats"].float()`（common.py:62），所以 fp16 缓存会先被整块升成 fp32（CPU 驻留峰值 ~54GB），再 `to(fp16)` 降回来。真正要落 fp16 只在 GPU 驻留矩阵时才有意义，但 CPU 侧的 fp32 峰值依旧存在，且新注释「保持磁盘原生 fp16」与实现不符，容易误导后续维护。
建议把 dtype 下推到 `read_chunk`，让它按目标精度直接落类型：
```
def read_chunk(path, dtype=torch.float32):
d = torch.load(path, map_location="cpu")
d["feats"] = d["feats"].to(dtype)
return d
```
并让 `stack_cache` 传 `dtype or torch.float32`。
建议
        d = read_chunk(p, dtype=dtype or torch.float32)
        feats.append(d["feats"])
3
严重
vit_align/data/attr_query.py:156
这里判断「正属性≥2」时遍历的是条目的**全部列**（仅排除 `NON_ATTR_KEYS` 与 `hair_length`），而后续能否生成 query 用的是 `pos_attrs()` —— 只统计**词表内且非性别/年龄**的列。两者口径不一致，导致降采样的准入条件偏松：一个条目若正属性落在词表外（如 `Front`/`Side`/`Back`，或历史上未收进词表的列），会被计入 ≥2 而进入 `keep`，但 `variant_queries` 因 `len(pa) < 2` 返回空列表。docstring 声称「不可生成（正属性<2）的条目自然不在其中」并不成立，结果是这些条目以完
代码
第 146–166 行
146    """随机取 k 个子句作训练变体（去重；候选<k 时全取，0 候选返回空）。"""
147    cands = list(dict.fromkeys(span_candidates(cap)))
148    if not cands:
149        return []
150    return rng.sample(cands, min(k, len(cands)))
151
152
153def downsample_by_attrs(entries, cap_per_combo=100):
154    """MARS 等高歧义库：同属性组合最多保留 cap 条，防止同串异 id 冲突噪声淹没 loss。
155    -> 允许生成的条目下标集合（set）；不可生成（正属性<2）的条目自然不在其中。"""
156    seen, keep = {}, set()
157    for i, e in enumerate(entries):
158        if sum(1 for k in e
159               if k not in NON_ATTR_KEYS and k != "hair_length"
160               and str(e.get(k, "-1")) == "1") < 2:
161            continue
162        key = attr_combo_key(e)
163        c = seen.get(key, 0)
164        if c < cap_per_combo:
165            keep.add(i)
166            seen[key] = c + 1

说明
这里判断「正属性≥2」时遍历的是条目的**全部列**（仅排除 `NON_ATTR_KEYS` 与 `hair_length`），而后续能否生成 query 用的是 `pos_attrs()` —— 只统计**词表内且非性别/年龄**的列。两者口径不一致，导致降采样的准入条件偏松：一个条目若正属性落在词表外（如 `Front`/`Side`/`Back`，或历史上未收进词表的列），会被计入 ≥2 而进入 `keep`，但 `variant_queries` 因 `len(pa) < 2` 返回空列表。docstring 声称「不可生成（正属性<2）的条目自然不在其中」并不成立，结果是这些条目以完整属性组合参与 `cap_per_combo` 配额计数，把真正可生成变体的条目挤出配额（MARS 每组合最多 100 条的名额被不可生成条目占用），静默减少训练短 query 数量。
建议
    seen, keep = {}, set()
    lex = load_lexicon()
    for i, e in enumerate(entries):
        if len(pos_attrs(e, lex)) < 2:
            continue
4
严重
vit_align/data/dataset.py:19
`entry_captions` 是 `build_index` 抽取出来的共用函数，但 `make_attr_json.py` 在源 json 已带 `captions`/`text` 列时会直接返回该值，**不会读取 `text_path`**；而原 `build_index` 内联逻辑对「同时存在 `captions` 和 `text_path`」的条目同样优先取 `captions`——这一点两端口径一致。真正的问题在这里：当条目既无 `captions` 也无 `text`（走 `text_path` 分支）时，若描述文件为空/只有空白行，会得到 `caps = [""]`，即一条空
代码
第 9–29 行
 9
10import torch
11
12sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
13from common import load_entries  # noqa: E402
14
15
16def entry_captions(e):
17    """单条目 -> caption 列表（内联 captions / text，或从 text_path 文件读，规范形：
18    逐行 strip + 行间空格 join）。build_index 与 make_attr_json 共用保证同口径。"""
19    caps = e.get("captions") or ([e["text"]] if "text" in e else None)
20    if caps is None:  # 未内联：从 text_path 文件读取（MARS 中文 json 格式），整文件为一条描述
21        with open(e["text_path"], "r", encoding="utf-8") as f:
22            cap = " ".join(ln.strip() for ln in f if ln.strip())
23        caps = [cap]
24    return caps
25
26
27def build_index(json_paths):
28    """-> images (json 条目列表，顺序即图像缓存顺序),
29        captions (list[str]), cap_ids (tensor long),

说明
`entry_captions` 是 `build_index` 抽取出来的共用函数，但 `make_attr_json.py` 在源 json 已带 `captions`/`text` 列时会直接返回该值，**不会读取 `text_path`**；而原 `build_index` 内联逻辑对「同时存在 `captions` 和 `text_path`」的条目同样优先取 `captions`——这一点两端口径一致。真正的问题在这里：当条目既无 `captions` 也无 `text`（走 `text_path` 分支）时，若描述文件为空/只有空白行，会得到 `caps = [""]`，即一条空 caption。原先只有 `build_index` 会碰到它（extract_text_feats 提一个空串向量，被 caption 数校验拦住）；现在 `make_attr_json.py` 也调用此函数并把 `caps` 内联写回 attr json，空串会经 `e2["captions"] = caps` 变成非空列表被保留（`[]` 会被 `or` 判定为假而重读 text_path，`[""]` 不会），于是每条空 caption 都会展开成一个 image↔空串的 InfoNCE pair，静默污染训练且行数校验依旧通过。
建议
    caps = e.get("captions") or ([e["text"]] if "text" in e else None)
    if caps is None:  # 未内联：从 text_path 文件读取（MARS 中文 json 格式），整文件为一条描述
        with open(e["text_path"], "r", encoding="utf-8") as f:
            cap = " ".join(ln.strip() for ln in f if ln.strip())
        if not cap:
            raise SystemExit(f"{e.get('image_path', e.get('id'))} 描述为空，无法构造 caption")
        caps = [cap]
    if not [c for c in caps if c.strip()]:
        raise SystemExit(f"{e.get('image_path', e.get('id'))} captions 全为空白: {caps}")
    return caps
5
严重
wevisone_vl_rknn/export_onnx.py,wevisone_vl_rknn/scripts/download_model.sh,wevisone_vl_rknn/scripts/export_rkllm.sh,wevisone_vl_rknn/scripts/export_rkllm_fp16.sh,wevisone_vl_rknn/scripts/export_vision.sh,wevisone_vl_rknn/scripts/make_compat_dir.sh,wevisone_vl_rknn/scripts/prepare_quant_data.sh,wevisone_vl_rknn/scripts/rkllm.h,wevisone_vl_rknn/scripts/rkllm_logit_probe.py,wevisone_vl_rknn/scripts/yolo_crosscheck.py:0
`mkdir -p "$WORK" && cd "$WORK"` 同样存在 `[ -e ] && ...` 之外的第二条短路语句问题：若 `cd` 失败则 `cp -r "$HERE/data/llm_inputs" data/llm_inputs` 会把校准样本目录拷到错误的当前目录下（且仍返回 0 继续往下跑），产出一份错位的校准集却毫无提示。
说明
`mkdir -p "$WORK" && cd "$WORK"` 同样存在 `[ -e ] && ...` 之外的第二条短路语句问题：若 `cd` 失败则 `cp -r "$HERE/data/llm_inputs" data/llm_inputs` 会把校准样本目录拷到错误的当前目录下（且仍返回 0 继续往下跑），产出一份错位的校准集却毫无提示。
建议拆开写并对 `cd` 单独判错，或者干脆复用 export_rkllm.sh 的写法并紧跟一次 `pwd` 断言。
6
严重
wevisone_vl_rknn/scripts/analyze_constrained_spike.py:8
协议 token id 仍是硬编码字面值，而本脚本的定位就是消费 `dump_protocol_ids.py` 产出的 `protocol_ids.json`（`rkllm_constrained_probe.py::load_ids` 也只接受 `len(v)==1` 的条目）。一旦 tokenizer 变动，`OPENS`/`CLOSES`/`COORD` 会与日志里的真实 id 错位，而输出仍然会自洽地报 `FIXED`（只是统计了一个不存在的 token），结论完全不可信。建议支持 `--ids protocol_ids.json` 参数加载，并在日志里没有任何 OPENS token
代码
第 1–18 行
 1#!/usr/bin/env python3
 2# -*- coding: utf-8 -*-
 3# 分析 rkllm_constrained_probe 的 steps.jsonl：截断是否被治 + 续推/KV 语义判定。
 4# 用法：python scripts/analyze_constrained_spike.py constraint_out/04 [more_dirs...]
 5import json
 6import sys
 7
 8COORD = (151669, 152669)
 9OPENS = {152672: "box", 152674: "point", 152670: "ref"}
10CLOSES = {152673: "box", 152675: "point", 152671: "ref"}
11EOS = 151645
12
13
14def analyze(path):
15    import os
16    sp = os.path.join(path, "steps.jsonl")
17    recs = [json.loads(l) for l in open(sp) if l.strip()]
18    emitted = []       # runtime 逐步发（含被覆盖的非法步）

说明
协议 token id 仍是硬编码字面值，而本脚本的定位就是消费 `dump_protocol_ids.py` 产出的 `protocol_ids.json`（`rkllm_constrained_probe.py::load_ids` 也只接受 `len(v)==1` 的条目）。一旦 tokenizer 变动，`OPENS`/`CLOSES`/`COORD` 会与日志里的真实 id 错位，而输出仍然会自洽地报 `FIXED`（只是统计了一个不存在的 token），结论完全不可信。建议支持 `--ids protocol_ids.json` 参数加载，并在日志里没有任何 OPENS token 时给出明确提示而不是报 `STILL-TRUNC`。
建议
import json
import os
import sys

COORD = (151669, 152669)
OPENS = {152672: "box", 152674: "point", 152670: "ref"}
CLOSES = {152673: "box", 152675: "point", 152671: "ref"}


def load_ids(path):
    """从 dump_protocol_ids.py 产物覆盖硬编码默认，只接受单 token 条目。"""
    global OPENS, CLOSES
    raw = json.load(open(path, encoding="utf-8"))
    def one(k):
        v = raw.get(k)
        return v[0] if isinstance(v, list) and len(v) == 1 else None
    opens = {k: one(f"<{k}>") for k in ("box", "point", "ref")}
    closes = {k: one(f"</{k}>") for k in ("box", "point", "ref")}
    if None in opens.values() or None in closes.values():
        print(f"[warn] {path} 协议 token 不全，保留硬编码默认", file=sys.stderr)
        return
    OPENS = {v: k for k, v in opens.items()}
    CLOSES = {v: k for k, v in closes.items()}
7
严重
wevisone_vl_rknn/scripts/analyze_constrained_spike.py:32
`seq` 重建逻辑把 `injected` 逐个分配给 `r.get("overridden")` 为真的 step，但 `rkllm_constrained_probe.py` 中 `n_override` 只在 `want_logits` 且 `chosen != tok` 时递增并写 `resume` 事件；而收尾回调（`state != 0`）不带 `overridden` 字段，占位步（`tok == 0`）也不带。一旦 `resume` 事件因 `ret != 0` 而 `break`，已写入的 `resume` 事件数就与已消费次数不等，`next(inj)` 会把注入 tok
代码
第 22–42 行
22    for r in steps:
23        emitted.append(r["emitted"])
24    for e in events:
25        if e.get("event") == "resume":
26            injected.append(e["injected"])
27
28    # 最终序列 = emitted 去掉每步被覆盖的、补注入（近似；真实序列语义靠板跑判定）
29    n_override = sum(1 for r in steps if r.get("overridden"))
30    # 框完整性：以最终「有效序列」统计每段开标签到闭合的坐标数
31    # 有效序列：emitted 中 overridden 的步用注入值替换（按序对齐注入事件）
32    seq, inj = [], iter(injected)
33    for r in steps:
34        seq.append(next(inj) if r.get("overridden") else r["emitted"])
35    boxes = []   # 每个开标签的坐标计数
36    cur = None
37    for t in seq:
38        if t in OPENS:
39            cur = [OPENS[t], 0]
40            boxes.append(cur)
41        elif COORD[0] <= t <= COORD[1] and cur is not None:
42            cur[1] += 1

说明
`seq` 重建逻辑把 `injected` 逐个分配给 `r.get("overridden")` 为真的 step，但 `rkllm_constrained_probe.py` 中 `n_override` 只在 `want_logits` 且 `chosen != tok` 时递增并写 `resume` 事件；而收尾回调（`state != 0`）不带 `overridden` 字段，占位步（`tok == 0`）也不带。一旦 `resume` 事件因 `ret != 0` 而 `break`，已写入的 `resume` 事件数就与已消费次数不等，`next(inj)` 会把注入 token 填到错误的 step 上，导致后续所有框计数错位。代码自己打印了 `override!=inject 计数不等` 告警，但仍继续用错位序列算出 `FIXED`/`truncated`——建议不等时直接跳过框完整性统计。
建议
    seq, inj = [], iter(injected)
    aligned = True
    for r in steps:
        if r.get("overridden"):
            nxt = next(inj, None)
            if nxt is None:
                aligned = False
                break
            seq.append(nxt)
        else:
            seq.append(r["emitted"])
8
严重
wevisone_vl_rknn/scripts/board_pull_npu_emb.sh:25
`timeout 40` 包在主机侧 `ssh_pi.py` 外层、而内层 `ssh_pi.py` 自身默认/传入超时是 30s（`ssh_pi.py:19` 会吞掉第一个数字参数当作 timeout），40-30 的窗口不足以覆盖「pkill + sleep 2 + 6 次 NPU 模型加载/推理」，极可能在外层被 SIGTERM 打断。由于 `ssh_pi.py` 只是把命令丢到板端 shell 执行，超时后板端 for 循环仍在后台跑，但脚本已按 `set -e` 视为失败退出（或后续 pull 到的是半截/上一轮残留的 emb_*.npy），造成对拍数据被静默污染。建议：把超时改成显式
代码
第 15–30 行
15    key = os.path.basename(f)[:2]
16    img = Image.open(f).convert("RGB").resize((448, 448))
17    np.save(f"/tmp/npu_px/{key}.npy", np.asarray(img, dtype=np.uint8))
18    print(key, "prep")
19PY
20
21python scripts/deploy/scp_pi.py push /tmp/npu_px/04.npy /tmp/npu_px/05.npy /tmp/npu_px/06.npy \
22  /tmp/npu_px/10.npy /tmp/npu_px/12.npy /tmp/npu_px/16.npy --dest /home/pi/wevisone_test/ 2>&1 | tail -1
23
24# 板端 7.6G 内存：与线上服务（vm 8G）并存会 OOM，须先停服务跑完再拉回
25timeout 40 python scripts/deploy/ssh_pi.py 30 'pkill -x web_vllm_rknn; sleep 2; cd /home/pi/wevisone_test && for n in 04 05 06 10 12 16; do python3 -u board_vision_npu.py wevisone_vl_vision_rk3588.rknn $n.npy emb_$n.npy /home/web_vllm_rknn/lib/librknnrt.so > emb_$n.log 2>&1 && echo "$n OK" || echo "$n FAIL"; done; ls -l emb_*.npy'
26
27python scripts/deploy/scp_pi.py pull /home/pi/wevisone_test/emb_04.npy /home/pi/wevisone_test/emb_05.npy /home/pi/wevisone_test/emb_06.npy /home/pi/wevisone_test/emb_10.npy /home/pi/wevisone_test/emb_12.npy /home/pi/wevisone_test/emb_16.npy --dest data/npu_emb/ 2>&1 | tail -1
28for n in 04 05 06 10 12 16; do mv -f "data/npu_emb/emb_$n.npy" "data/npu_emb/$n.npy" 2>/dev/null; done
29ls -l data/npu_emb/
30echo DONE

说明
`timeout 40` 包在主机侧 `ssh_pi.py` 外层、而内层 `ssh_pi.py` 自身默认/传入超时是 30s（`ssh_pi.py:19` 会吞掉第一个数字参数当作 timeout），40-30 的窗口不足以覆盖「pkill + sleep 2 + 6 次 NPU 模型加载/推理」，极可能在外层被 SIGTERM 打断。由于 `ssh_pi.py` 只是把命令丢到板端 shell 执行，超时后板端 for 循环仍在后台跑，但脚本已按 `set -e` 视为失败退出（或后续 pull 到的是半截/上一轮残留的 emb_*.npy），造成对拍数据被静默污染。建议：把超时改成显式大于板端预期总耗时，并在 pull 前后校验每个 `emb_$n.npy` 的大小/mtime（或依据回传的 "$n OK" 计数），失败即中止而不是继续拉回。
9
严重
wevisone_vl_rknn/scripts/compare_bf16_w8a8.py:15
`parse(txt)` 中 `n_coord = [int(v) for v in n_coord if int(v) <= 1000]` 先过滤掉 >1000 的坐标，然后 `boxes` 按过滤后的列表 4 个一组切分——一旦模型输出一个越界坐标（如 `<1024>`）而被丢弃，后面所有框的坐标都会整体错位（把上一个框的第 4 个坐标和下一个框的第 1 个拼成同一框），但仍会被归为 `format_ok`，直接把坐标一致性统计带假。建议保留完整序列并标记越界，或改用标签分割（参考 `compare_bf16_w8a8_fp16.py` 的 `segs` 写法）而不是丢弃后重新分组。
代码
第 5–25 行
 5  trunc_2pt   : 框被截断成 2 坐标即闭合（坐标信息丢失）
 6  refuse      : 正确拒识（空场景）
 7  token_soup  : 词汤/结构崩坏（非坐标词元乱码）
 8  other       : 其余
 9坐标一致性：对 bf16 与 w8a8 都能完整解析出的框，按序做贪心 IoU 配对，报 |Δ坐标|/1000。
10"""
11import json, re, sys
12
13def parse(txt):
14    """返回 (boxes, 分类)。boxes=[(x1,y1,x2,y2)] 完整 4 元组。"""
15    n_coord = re.findall(r"<(\d+)>", txt)
16    n_coord = [int(v) for v in n_coord if int(v) <= 1000]
17    # 词汤判定：去掉标签与合法词(persons/person/none)后，仍残留 >=3 个英文单词才算汤
18    bare = re.sub(r"</?\w+>", " ", txt)
19    bare = re.sub(r"\b(persons?|none)\b", " ", bare, flags=re.I)
20    words = re.findall(r"[a-zA-Z]{3,}", bare)
21    soup = len(words) >= 3
22    refuse = "none" in txt.lower() or "<box>none" in txt
23    if soup and not refuse:
24        return [], "token_soup"
25    if refuse:

说明
`parse(txt)` 中 `n_coord = [int(v) for v in n_coord if int(v) <= 1000]` 先过滤掉 >1000 的坐标，然后 `boxes` 按过滤后的列表 4 个一组切分——一旦模型输出一个越界坐标（如 `<1024>`）而被丢弃，后面所有框的坐标都会整体错位（把上一个框的第 4 个坐标和下一个框的第 1 个拼成同一框），但仍会被归为 `format_ok`，直接把坐标一致性统计带假。建议保留完整序列并标记越界，或改用标签分割（参考 `compare_bf16_w8a8_fp16.py` 的 `segs` 写法）而不是丢弃后重新分组。
建议
    n_coord = re.findall(r"<(\d+)>", txt)
    n_dropped = sum(1 for v in n_coord if int(v) > 1000)
    n_coord = [int(v) for v in n_coord if int(v) <= 1000]  # 丢弃后分组会错位，见下
10
严重
wevisone_vl_rknn/scripts/compare_bf16_w8a8.py:58
`main(bf16_path, board_path)` 直接 `line.strip().split("|", 1)` 解析板端文件，但生成 `full_board.txt` 的 `run_wevisone_full_board.sh` 写入的是 `sed "s|^|[basename] |"` + `grep 末次输出` 的行，分隔符是 `]` 加空格而非 `|`（`|` 分割只适用于 `run_wevisone_ab_board.sh` 那类带 `|` 列的 A/B 日志）。这里默认路径写的就是 `/tmp/wevisone_ab/full_board.txt`，一旦无参运行就会在不含
代码
第 48–68 行
48            if j in used2: continue
49            v = iou(a, b)
50            if v > best: best, bj = v, j
51        if bj is not None:
52            pairs.append((i, bj, best)); used2.add(bj)
53    return pairs
54
55def main(bf16_path, board_path):
56    bf = json.load(open(bf16_path))
57    bd = {}
58    for line in open(board_path):
59        k, v = line.strip().split("|", 1)
60        bd[k[:8]] = v
61    rows, deltas, n_both = [], [], 0
62    for k, v in bf.items():
63        b1, c1 = parse(v["out"])
64        b2, c2 = parse(bd.get(k, ""))
65        # 拒识口径：bf16 拒识 + w8a8 只出一个点且无意义 → 算丢失拒识
66        rows.append((k, c1, c2, len(b1), len(b2)))
67        if c1 == "format_ok" and c2 == "format_ok" and b1 and b2:
68            n_both += 1

说明
`main(bf16_path, board_path)` 直接 `line.strip().split("|", 1)` 解析板端文件，但生成 `full_board.txt` 的 `run_wevisone_full_board.sh` 写入的是 `sed "s|^|[basename] |"` + `grep 末次输出` 的行，分隔符是 `]` 加空格而非 `|`（`|` 分割只适用于 `run_wevisone_ab_board.sh` 那类带 `|` 列的 A/B 日志）。这里默认路径写的就是 `/tmp/wevisone_ab/full_board.txt`，一旦无参运行就会在不含 `|` 的行上抛 `ValueError: not enough values to unpack`。请改用正则提取（与 `compare_bf16_w8a8_fp16.py::parse_board` 共用一份），并对担心分隔符不符的行显式计数告警。
建议
    n_skipped = 0
    for line in open(board_path, encoding="utf-8"):
        m = re.search(r"^\[([^\]]+)\].*?末次输出\(\d+字\):\s*(.*)", line.strip())
        if not m:
            n_skipped += 1
            continue
        bd[m.group(1).split("_")[0].split(".")[0]] = m.group(2)
    if n_skipped:
        print(f"[warn] parse_board 跳过 {n_skipped} 行（格式不符）", file=sys.stderr)
11
严重
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:0
`parse_board` 只匹配 `[<id>_debug...] 末次输出(N字): ...`，但生成 `full_board.txt` / `fp16_board.txt` 的 `run_wevisone_*_board.sh` 用的是 `sed "s|^|[$(basename "$img" .jpg)] |"`，前缀是完整文件名（形如 `[04_debug_xxx.jpg] ... 末次输出(N字): ...`）。正则里 `\[(\d+)_debug[^\]]*\]\s+` 要求前缀紧贴「末次输出」，而 sed 后行首到「末次输出」之间还有 ` 末次输出` 前的 `[图1 448x
说明
`parse_board` 只匹配 `[<id>_debug...] 末次输出(N字): ...`，但生成 `full_board.txt` / `fp16_board.txt` 的 `run_wevisone_*_board.sh` 用的是 `sed "s|^|[$(basename "$img" .jpg)] |"`，前缀是完整文件名（形如 `[04_debug_xxx.jpg] ... 末次输出(N字): ...`）。正则里 `\[(\d+)_debug[^\]]*\]\s+` 要求前缀紧贴「末次输出」，而 sed 后行首到「末次输出」之间还有 ` 末次输出` 前的 `[图1 448x448] (xxxxms)` 之类的行以及 sed 前缀+多余空格，任何一处不符就整行被 `if m:` 静默丢弃，最终 `w8`/`fp` 为空。
建议
        m = re.search(r"^\[(\d+)[^\]]*\].*?末次输出\(\d+字\):\s*(.*)", line.strip())
12
严重
wevisone_vl_rknn/scripts/deploy/find_board.py:20
`find_board.py` 把板子密码 `pi` 硬编码在源码里（第 21 行 `sp.sendline("pi")`），配合上面拼出的 `pi@{ip}` 登录串，属于明文凭证入库；且脚本会对整个 /24 网段主动发起密码登录（第 9 行 `seq 1 254` + 第 14-17 行关闭 `StrictHostKeyChecking`/`UserKnownHostsFile=/dev/null`），扫描行为与弱口令爆破特征一致，一旦仓库外发（含开源/交接）就是凭证泄露 + 内网横向风险提示。
代码
第 10–30 行
10        shell=True, capture_output=True, text=True, timeout=120)
11    CAND = r.stdout.split()
12
13def probe(ip):
14    cmd = (f"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
15           f"-o ConnectTimeout=5 -o PreferredAuthentications=password "
16           f"-o PubkeyAuthentication=no pi@{ip} "
17           f"'uname -m; hostname; ls -d /home/web_vllm_rknn 2>/dev/null'")
18    sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)
19    i = sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT])
20    if i == 0:
21        sp.sendline("pi")
22        sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
23    out = (sp.before or "").strip()
24    sp.close()
25    return out
26
27hits = []
28for ip in CAND:
29    out = probe(ip)
30    low = out.lower()

说明
`find_board.py` 把板子密码 `pi` 硬编码在源码里（第 21 行 `sp.sendline("pi")`），配合上面拼出的 `pi@{ip}` 登录串，属于明文凭证入库；且脚本会对整个 /24 网段主动发起密码登录（第 9 行 `seq 1 254` + 第 14-17 行关闭 `StrictHostKeyChecking`/`UserKnownHostsFile=/dev/null`），扫描行为与弱口令爆破特征一致，一旦仓库外发（含开源/交接）就是凭证泄露 + 内网横向风险提示。
同批 `deploy/scp_pi.py`、`ssh_pi.py` 也是从 `web_vllm_rknn` 拷贝过来的，同理。建议：
```python
import getpass, os
PASS = os.environ.get("BOARD_PASS") or getpass.getpass("board password: ")
...
sp.sendline(PASS)
```
即从环境变量/交互输入取密码，并把已提交历史里的明文密码在板端改掉。
13
严重
wevisone_vl_rknn/scripts/deploy/run_cross_ab_dump_board.sh:31
`run_mode()` 里 `lib.rkllm_run` 若返回非 0（NPU 忙/内存不足/模型被上一轮占用），回调一次都不会执行，`steps.jsonl` 就是空文件、也不会产出 `step{NNN}.f32`；但本脚本只用 `RC=$?` 打印 `probe rc=$RC`，而 `rc` 是 python 进程的退出码（probe 内部并不把 rkllm_run 的返回值转成非 0 退出码），因此“dump 失败”与“dump 成功”两种情况最终都打印 `DONE rc=0`。更糟的是结尾无条件 `rm -f .../step00${S}.f32`：若本轮没落盘，会把**上一轮残留
代码
第 21–34 行
21cd /home/web_vllm_rknn
22export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
23python3 -u "$T/rkllm_logit_probe.py" \
24  --model "$MODEL" \
25  --emb "$T/probe_emb/${KEY}.f32" \
26  --outdir "$OUT" \
27  --modes 2 \
28  --max-new 8 \
29  --dump-steps "$DUMP" \
30  --watch 152670,152672,152674,152675,152678,11 > "$LOG" 2>&1
31RC=$?
32echo "probe rc=$RC"
33ls -la "$OUT/step"*".f32" 2>/dev/null || echo "(no dump file)"
34echo "DONE rc=$RC"

说明
`run_mode()` 里 `lib.rkllm_run` 若返回非 0（NPU 忙/内存不足/模型被上一轮占用），回调一次都不会执行，`steps.jsonl` 就是空文件、也不会产出 `step{NNN}.f32`；但本脚本只用 `RC=$?` 打印 `probe rc=$RC`，而 `rc` 是 python 进程的退出码（probe 内部并不把 rkllm_run 的返回值转成非 0 退出码），因此“dump 失败”与“dump 成功”两种情况最终都打印 `DONE rc=0`。更糟的是结尾无条件 `rm -f .../step00${S}.f32`：若本轮没落盘，会把**上一轮残留的同名文件**当成刚产出的产物留给下一步/下次运行，交叉余弦对拍会静默拿到陈旧 logits。建议：拉取前先探测本地文件大小/存在性，并在缺失时显式 FAIL 退出而非继续循环。
14
严重
wevisone_vl_rknn/scripts/deploy/run_cross_ab_loop.sh:26
`pull` 到 `$OUT/board_steps` 这一行存在两个问题：1) `scp_pi.py` 是把远端文件放进 `dest` 目录（`args += [remote..., dest]`），而 `board_steps` 此前从未 `mkdir -p`，scp 会把它当成目标**文件名**，与前面已落地的 `steps.jsonl` 内容互相覆盖/交错；2) `OUT` 在 pull 之前也没有 `mkdir -p`（脚本只在循环内 `ls`，没有创建目录），首次运行时 `$OUT` 不存在，前 5 次 dump 的 `step00S.f32` 也会被 scp 写成名为 `cros
代码
第 16–29 行
16
17for S in $STEPS; do
18  echo "== board dump step $S =="
19  python3 "$HERE/ssh_pi.py" "SKIP_SVC=1 bash /home/pi/wevisone_test/run_cross_ab_dump_board.sh $KEY $S" 2>&1 | tail -4
20  python3 "$HERE/scp_pi.py" pull "/home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/step00${S}.f32" --dest "$OUT" || { echo "pull step$S 失败"; exit 1; }
21  python3 "$HERE/ssh_pi.py" "rm -f /home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/step00${S}.f32" >/dev/null 2>&1
22  ls -la "$OUT/step00${S}.f32"
23done
24
25echo "== 拉 steps.jsonl =="
26python3 "$HERE/scp_pi.py" pull "/home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/steps.jsonl" --dest "$OUT/board_steps" || true
27echo "== 重启线上服务 =="
28python3 "$HERE/ssh_pi.py" "bash /home/web_vllm_rknn/start_svc_board.sh" 2>&1 | tail -1 || true
29echo LOOP_DONE

说明
`pull` 到 `$OUT/board_steps` 这一行存在两个问题：1) `scp_pi.py` 是把远端文件放进 `dest` 目录（`args += [remote..., dest]`），而 `board_steps` 此前从未 `mkdir -p`，scp 会把它当成目标**文件名**，与前面已落地的 `steps.jsonl` 内容互相覆盖/交错；2) `OUT` 在 pull 之前也没有 `mkdir -p`（脚本只在循环内 `ls`，没有创建目录），首次运行时 `$OUT` 不存在，前 5 次 dump 的 `step00S.f32` 也会被 scp 写成名为 `cross_ab` 的单文件，随后一步覆盖上一步，最终只剩最后一步的 logits 且文件名错误。建议 `mkdir -p "$OUT/board_steps"`，并把 `--dest` 指向该目录。
15
严重
wevisone_vl_rknn/scripts/deploy/run_fix_probe_board.sh:44
脚本末尾直接展开两个可能为空的数组，但只开了 `set -uo pipefail`（未开 `set -u` 的除外）：bash 在 `set -u`（即 `-o nounset`，`set -u` 已启用）下展开空数组 `"${TARGS[@]}"`/`"${DARGS[@]}"` 会报 `unbound variable` 并直接终止脚本。默认调用（不设 `TMPL`、不设 `DUMP`）时两个数组都是空的，意味着最常用的“IMGS=spec 对账”路径会在 `python3` 启动前就挂掉，而 `$LOG` 已被重定向创建为空文件，运维看到的只是一份空 console.log。建议改为 `
代码
第 34–49 行
34cd /home/web_vllm_rknn
35export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
36export RKLLM_LOG_LEVEL="${RKLLM_LOG_LEVEL:-2}"
37python3 -u "$T/rkllm_logit_probe.py" \
38  --model "${MODEL:-$T/wevisone-vl-2b_fp16_rk3588.rkllm}" \
39  --emb "$T/probe_emb/${KEY}.f32" \
40  --outdir "$OUT" \
41  --modes "${MODE:-2}" \
42  --max-new "${MAXNEW:-8}" \
43  --img-start "$A_START" --img-end "$A_END" --img-content "$A_CONTENT" \
44  "${TARGS[@]}" "${DARGS[@]}" > "$LOG" 2>&1
45RC=$?
46echo "probe rc=$RC"
47grep -a "Prompt text\|Prompt tokens\|Prefill\|chat_template\|chat template" "$LOG" | head -8
48ls -la "$OUT"/*.f32 2>/dev/null || true
49echo DONE

说明
脚本末尾直接展开两个可能为空的数组，但只开了 `set -uo pipefail`（未开 `set -u` 的除外）：bash 在 `set -u`（即 `-o nounset`，`set -u` 已启用）下展开空数组 `"${TARGS[@]}"`/`"${DARGS[@]}"` 会报 `unbound variable` 并直接终止脚本。默认调用（不设 `TMPL`、不设 `DUMP`）时两个数组都是空的，意味着最常用的“IMGS=spec 对账”路径会在 `python3` 启动前就挂掉，而 `$LOG` 已被重定向创建为空文件，运维看到的只是一份空 console.log。建议改为 `"${TARGS[@]+"${TARGS[@]}"}"` 形式，或预先 `TARGS=(); TARGS+=(...)` 并保底一个占位（如改用 `TARGS=()` 后在调用处写 `${TARGS[@]:-}`）。
建议
  ${TARGS[@]+"${TARGS[@]}"} ${DARGS[@]+"${DARGS[@]}"} > "$LOG" 2>&1
16
严重
wevisone_vl_rknn/scripts/dump_protocol_ids.py:35
`tk.encode(t, add_special_tokens=False)` 对 `' '`、`','`、`'none'` 以及未注册为 special/added token 的协议串会被切成多个 subword，写出的 JSON 值就是多元素 list；而下游 `rkllm_constrained_probe.py::load_ids` 只接受 `len(v) == 1`，其余静默回退到 `DEF_IDS` 硬编码默认值——即 “dump 出的 id 实际没生效”，但控制台仍会打印一整套数字看起来正常。请对 `len(v) != 1` 的条目显式告警（或直接报错），否则协议 id 错位
代码
第 25–45 行
25    ap.add_argument('--path',
26                    default=os.path.join(ROOT, 'models',
27                                         'WeVisOne-VL-2B-compat457'))
28    ap.add_argument('--out',
29                    default=os.path.join(ROOT, 'data', 'protocol_ids.json'))
30    a = ap.parse_args()
31
32    tk = AutoTokenizer.from_pretrained(a.path, trust_remote_code=True)
33    out = {'_vocab_size': tk.vocab_size, '_eos': tk.eos_token_id,
34           '_im_end': tk.convert_tokens_to_ids(IM_END)}
35    for t in NAMES:
36        out[t] = tk.encode(t, add_special_tokens=False)
37
38    for k, v in out.items():
39        print(k, v)
40    with open(a.out, 'w') as f:
41        json.dump(out, f, ensure_ascii=False, indent=1)
42    print('wrote', a.out)
43
44
45if __name__ == '__main__':

说明
`tk.encode(t, add_special_tokens=False)` 对 `' '`、`','`、`'none'` 以及未注册为 special/added token 的协议串会被切成多个 subword，写出的 JSON 值就是多元素 list；而下游 `rkllm_constrained_probe.py::load_ids` 只接受 `len(v) == 1`，其余静默回退到 `DEF_IDS` 硬编码默认值——即 “dump 出的 id 实际没生效”，但控制台仍会打印一整套数字看起来正常。请对 `len(v) != 1` 的条目显式告警（或直接报错），否则协议 id 错位会直接体现在板端约束解码误 masks。
建议
    for t in NAMES:
        ids = tk.encode(t, add_special_tokens=False)
        if len(ids) != 1:
            print(f'[warn] {t!r} 不是单 token -> {ids}，下游 load_ids 会回退到硬编码默认值')
        out[t] = ids
17
严重
wevisone_vl_rknn/scripts/export_vision.sh:20
`[ -e ... ] && mv ...` 在 `set -euo pipefail` 下会击穿脚本：当 `onnx/qwen3-vl_vision.onnx` 不存在（首次运行、或上一轮已成功改名隔离）时，`&&` 列表整体返回 1，作为一条独立语句会被 `-e` 判定为失败，脚本在此处直接退出，根本走不到导出步骤。
代码
第 10–30 行
10
11[ -d "$MODEL" ] || { echo "先跑 scripts/download_model.sh"; exit 1; }
12
13# transformers 4.57 读不了 5.x schema 的 rope/extra_special_tokens，用兼容目录（实测 2026-12-15）
14bash "$HERE/scripts/make_compat_dir.sh"
15MODEL="$HERE/models/WeVisOne-VL-2B-compat457"
16
17cd "$DEMO"
18# ⚠️ ONNX 输出路径由 model_name 硬编码（onnx/qwen3-vl_vision.onnx），与基座重名：
19#    先把别人的旧产物挪走保护，再导出（2026-12-15 曾因此覆盖过基座 ONNX 中间产物）
20[ -e onnx/qwen3-vl_vision.onnx ] && mv onnx/qwen3-vl_vision.onnx onnx/qwen3-vl_vision.onnx.foreign
21# 1) ONNX（fp32, opset15; 架构同名，直接走 qwen3-vl 分支）
22python export/export_vision.py \
23  --path="$MODEL" --model_name=qwen3-vl --height=448 --width=448
24# 改名隔离
25mv onnx/qwen3-vl_vision.onnx onnx/wevisone_vl_vision.onnx
26
27# 2) ONNX → RKNN（注意是连字符 --target-platform，脚本作者没收下划线版）
28python export/export_vision_rknn.py \
29  --path=onnx/wevisone_vl_vision.onnx --model_name=qwen3-vl \
30  --target-platform rk3588 --height=448 --width=448

说明
`[ -e ... ] && mv ...` 在 `set -euo pipefail` 下会击穿脚本：当 `onnx/qwen3-vl_vision.onnx` 不存在（首次运行、或上一轮已成功改名隔离）时，`&&` 列表整体返回 1，作为一条独立语句会被 `-e` 判定为失败，脚本在此处直接退出，根本走不到导出步骤。
应改成显式 `if`，条件为假时不会污染退出码。
建议
if [ -e onnx/qwen3-vl_vision.onnx ]; then
  mv onnx/qwen3-vl_vision.onnx onnx/qwen3-vl_vision.onnx.foreign
fi
18
严重
wevisone_vl_rknn/scripts/inject_npu_embed_bf16.py:43
`out` 的 key 是 `os.path.basename(f)[:2]`，只能正确覆盖两位编号（`04`、`12`）；而 `board_pull_npu_emb.sh` 拉回的 npy 也以两位 key 命名，一旦图片集换成告警集那种 8 位 hash 名（`ae52d3b6_...jpg`），key 就变成 `ae`，多张图会相互覆盖 `out[key]`（字典静默丢数据），同时 `data/npu_emb/ae.npy` 也不存在，图会全部被「缺 embedding」跳过，最后得到一个几乎空的 json 却仍打印 `saved`。请用与上游一致的截断规则并在 `out[key]` 已
代码
第 33–53 行
33            main, ds = state["emb"]
34            image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
35                                       (image_grid_thw.prod(-1) // 4).tolist())
36            deepstack = [d.to(pixel_values.dtype).cuda() for d in ds]
37        return image_embeds, deepstack
38    model.model.get_image_features = patched
39
40    from PIL import Image
41    out = {}
42    for f in sorted(glob.glob(os.path.join(IMGDIR, "*.jpg"))):
43        key = os.path.basename(f)[:2]
44        ep = os.path.join(EMBDIR, f"{key}.npy")
45        if not os.path.exists(ep):
46            print(f"[{key}] 缺 embedding {ep}，跳过"); continue
47        arr = np.load(ep, allow_pickle=True)
48        main = arr[0].reshape(196, 2048)
49        ds = [arr[i].reshape(196, 2048) for i in range(1, 4)]
50        state["emb"] = (torch.from_numpy(main), [torch.from_numpy(d) for d in ds])
51
52        img = Image.open(f).convert("RGB").resize((448, 448))
53        msgs = [{"role": "user", "content": [

说明
`out` 的 key 是 `os.path.basename(f)[:2]`，只能正确覆盖两位编号（`04`、`12`）；而 `board_pull_npu_emb.sh` 拉回的 npy 也以两位 key 命名，一旦图片集换成告警集那种 8 位 hash 名（`ae52d3b6_...jpg`），key 就变成 `ae`，多张图会相互覆盖 `out[key]`（字典静默丢数据），同时 `data/npu_emb/ae.npy` 也不存在，图会全部被「缺 embedding」跳过，最后得到一个几乎空的 json 却仍打印 `saved`。请用与上游一致的截断规则并在 `out[key]` 已存在时告警。
建议
        key = os.path.basename(f).split("_")[0]
        if key in out:
            print(f"[warn] key 重复，丢弃 {f}"); continue
19
严重
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:320
`input_type` 枚举值与 `rkllm.h` 定义不一致：`RKLLM_INPUT_PROMPT=0 / RKLLM_INPUT_TOKEN=1 / RKLLM_INPUT_EMBED=2 / RKLLM_INPUT_MULTIMODAL=3`。这里 TOKEN 传 2（=EMBED）、下面 PROMPT 传 1（=TOKEN），恰好写反。
代码
第 310–330 行
310
311    def _resume(self, chosen):
312        # 数组/字符串必须比 rkllm_run 调用存活——由调用方 drive() 持有返回值。
313        # v1 语义探测（04 板跑）：TOKEN 注入 ret=0 但生成器冻结
314        # （回调 emitted=0、raw_top1 恒 14），续推不前进。v2 试 PROMPT 注入
315        # （头文件 return-1 原文 "call rkllm_run with updated content"）。
316        inp = RKLLMInput()
317        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(RKLLMInput))
318        inp.role = b"user"
319        keep = None
320        if self.resume == "token":
321            tok_arr = (ctypes.c_int32 * 1)(chosen)
322            inp.input_type = 2  # RKLLM_INPUT_TOKEN
323            inp.token_input.input_ids = tok_arr
324            keep = tok_arr
325        else:
326            txt = ctypes.c_char_p(self.id2text.get(chosen, "").encode())
327            inp.input_type = 1  # RKLLM_INPUT_PROMPT
328            inp.prompt_input = txt
329            keep = txt
330        ip = RKLLMInferParam()

说明
`input_type` 枚举值与 `rkllm.h` 定义不一致：`RKLLM_INPUT_PROMPT=0 / RKLLM_INPUT_TOKEN=1 / RKLLM_INPUT_EMBED=2 / RKLLM_INPUT_MULTIMODAL=3`。这里 TOKEN 传 2（=EMBED）、下面 PROMPT 传 1（=TOKEN），恰好写反。
后果：`--resume token` 实际走 EMBED 分支（读的是 `embed_input.embed`，指向的是 c_int32 数组，n_tokens 为 0），`--resume prompt` 实际走 TOKEN 分支（`prompt_input` 的 char* 被当作 int32*、n_tokens=0）——两条续推路径都在给 runtime 喂错误字段/0 长度。test.md 中「TOKEN 注入 ret=0 但生成器冻结」「PROMPT 注入被当新对话轮」的结论很可能就是这个枚举错位造成的假阴性（test.md 12-21 勘误条目也已点名此问题），建议修正后重测再判定 return-1 续推路线是否可行。另外 TOKEN 分支未显式设置 `token_input.n_tokens = 1`（memset 后为 0）。
建议
        if self.resume == "token":
            tok_arr = (ctypes.c_int32 * 1)(chosen)
            inp.input_type = 1  # RKLLM_INPUT_TOKEN
            inp.token_input.input_ids = tok_arr
            inp.token_input.n_tokens = 1
            keep = tok_arr
        else:
            txt = ctypes.c_char_p(self.id2text.get(chosen, "").encode())
            inp.input_type = 0  # RKLLM_INPUT_PROMPT
20
严重
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:273
`r.logits.logits` 是 `POINTER(c_float)`，当 runtime 回传 NULL 指针时（收尾步、或 GET_LOGITS 缓冲已释放的异常场景），`r.logits.logits.contents` 会抛 `ValueError: NULL pointer access`。回调里抛异常不会被 runtime 捕获，只会以 "Exception ignored" 形式打到 stderr 并让推理提前 FINISH（steps.jsonl 只剩一行的老坑，见 test.md 12-17 坑记录）。
代码
第 263–283 行
263        if state != 0:  # 收尾回调（2=FINISH）：记账放行，勿再暂停（v1 误续推）
264            self.n_steps += 1
265            self.write(rec)
266            return 2
267        if r.text:
268            rec["text"] = r.text.decode("utf-8", "replace")
269        want_logits = (r.logits.vocab_size > 0 and r.logits.num_tokens > 0)
270        if want_logits:
271            import array
272            n = r.logits.vocab_size
273            base = ctypes.addressof(r.logits.logits.contents)
274            row = r.logits.num_tokens - 1
275            arr = array.array("f")
276            arr.frombytes(ctypes.string_at(base + row * n * 4, n * 4))
277            arr = list(arr)
278            chosen, overridden, raw1 = masked_argmax(arr, self.proto)
279            rec.update(logits_nt=r.logits.num_tokens, raw_top1=raw1,
280                       chosen=chosen, overridden=overridden,
281                       illegal=self.proto.mask_illegal(tok))
282        self.n_steps += 1
283        # v1 教训：续推后回调带 emitted=0 占位（text='!'）。占位=无真实 token，

说明
`r.logits.logits` 是 `POINTER(c_float)`，当 runtime 回传 NULL 指针时（收尾步、或 GET_LOGITS 缓冲已释放的异常场景），`r.logits.logits.contents` 会抛 `ValueError: NULL pointer access`。回调里抛异常不会被 runtime 捕获，只会以 "Exception ignored" 形式打到 stderr 并让推理提前 FINISH（steps.jsonl 只剩一行的老坑，见 test.md 12-17 坑记录）。
此外 `row * n * 4` 硬编码 f32 元素宽度，一旦 runtime 改回传 bf16/fp16 logits 就会静默读错偏移。建议同时校验指针非空并用 `ctypes.sizeof(ctypes.c_float)`。
建议
            if not r.logits.logits:
                want_logits = False
            else:
                base = ctypes.addressof(r.logits.logits.contents)
                row = r.logits.num_tokens - 1
                wsz = ctypes.sizeof(ctypes.c_float)
                arr = array.array("f")
                arr.frombytes(ctypes.string_at(base + row * n * wsz, n * wsz))
21
严重
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:321
`n_tokens` 未赋值：`RKLLMTokenInput` 是 `{int32_t* input_ids; size_t n_tokens;}`，而上面 `memset` 已把整个 `RKLLMInput` 清零，所以即使把 `input_type` 修对成 `1`（RKLLM_INPUT_TOKEN），runtime 读到的 `n_tokens` 仍是 0 —— 注入 0 个 token，等价于「空输入续推」。这正是 v1 板跑「ret=0 但生成器冻结、emitted 恒 0、raw_top1 恒 14」的直接成因之一（test.md 12-21 勘误③ 已点名 probe 的枚举错
代码
第 311–331 行
311    def _resume(self, chosen):
312        # 数组/字符串必须比 rkllm_run 调用存活——由调用方 drive() 持有返回值。
313        # v1 语义探测（04 板跑）：TOKEN 注入 ret=0 但生成器冻结
314        # （回调 emitted=0、raw_top1 恒 14），续推不前进。v2 试 PROMPT 注入
315        # （头文件 return-1 原文 "call rkllm_run with updated content"）。
316        inp = RKLLMInput()
317        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(RKLLMInput))
318        inp.role = b"user"
319        keep = None
320        if self.resume == "token":
321            tok_arr = (ctypes.c_int32 * 1)(chosen)
322            inp.input_type = 2  # RKLLM_INPUT_TOKEN
323            inp.token_input.input_ids = tok_arr
324            keep = tok_arr
325        else:
326            txt = ctypes.c_char_p(self.id2text.get(chosen, "").encode())
327            inp.input_type = 1  # RKLLM_INPUT_PROMPT
328            inp.prompt_input = txt
329            keep = txt
330        ip = RKLLMInferParam()
331        ctypes.memset(ctypes.byref(ip), 0, ctypes.sizeof(RKLLMInferParam))

说明
`n_tokens` 未赋值：`RKLLMTokenInput` 是 `{int32_t* input_ids; size_t n_tokens;}`，而上面 `memset` 已把整个 `RKLLMInput` 清零，所以即使把 `input_type` 修对成 `1`（RKLLM_INPUT_TOKEN），runtime 读到的 `n_tokens` 仍是 0 —— 注入 0 个 token，等价于「空输入续推」。这正是 v1 板跑「ret=0 但生成器冻结、emitted 恒 0、raw_top1 恒 14」的直接成因之一（test.md 12-21 勘误③ 已点名 probe 的枚举错误与「未置 n_tokens」）。同理 PROMPT 分支走对枚举后无需置长度，但 TOKEN 分支必须显式置。
建议
            tok_arr = (ctypes.c_int32 * 1)(chosen)
            inp.input_type = 1  # RKLLM_INPUT_TOKEN
            inp.token_input.input_ids = tok_arr
            inp.token_input.n_tokens = 1
            keep = tok_arr
22
严重
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:191
`feed()` 与 `mask_illegal()` 的约束集不一致：`mask_illegal` 只在「坐标不足 4」时屏蔽闭合/EOS，对**新开标签（`<box>`/`<point>`/`<ref>`）不屏蔽**——与模块头注释「coord<4 时禁 闭合/EOS/其他标签」不符。而 `feed()` 里 `_opens(tok)` 排在 `_closes` 之前且会把 `coords` 直接重置为 0，于是只要模型在 4 坐标写满前吐出任意开标签，坐标计数就被清零，随后 `coords<min_coords` 又重新合法化闭合/EOS，state machine 被彻底打穿，`for
代码
第 181–201 行
181
182    def mask_illegal(self, tok):
183        """返回 True = 该 token 在当前状态下非法（应被屏蔽）。"""
184        if self.policy != "force_box4":
185            return False
186        if self.open_tag is None:
187            return self._is_coord(tok)      # 坐标必须在开标签内
188        # 标签内：
189        if self._is_coord(tok):
190            return self.coords >= self.min_coords   # 出满 4 个后禁第 5 个
191        if self._closes(tok) or tok == self.id["eos"]:
192            return self.coords < self.min_coords    # 没满 4 个禁闭合/EOS
193        return False                               # 逗号、换行等自由
194
195    def feed(self, tok):
196        """提交实际发出的 token，更新状态。"""
197        if self._opens(tok):
198            self.open_tag = next(k for k in ("box", "point", "ref")
199                                 if self.id[k] == tok)
200            self.coords = 0
201        elif self._is_coord(tok) and self.open_tag:

说明
`feed()` 与 `mask_illegal()` 的约束集不一致：`mask_illegal` 只在「坐标不足 4」时屏蔽闭合/EOS，对**新开标签（`<box>`/`<point>`/`<ref>`）不屏蔽**——与模块头注释「coord<4 时禁 闭合/EOS/其他标签」不符。而 `feed()` 里 `_opens(tok)` 排在 `_closes` 之前且会把 `coords` 直接重置为 0，于是只要模型在 4 坐标写满前吐出任意开标签，坐标计数就被清零，随后 `coords<min_coords` 又重新合法化闭合/EOS，state machine 被彻底打穿，`force_box4` 失效。实测场景（runtime 在 `</point>` 与逗号之间翻转）很容易连带吐出新的 `<point>`，此时约束静默失效但 steps.jsonl 仍记为「已约束」。建议 `mask_illegal` 在 `open_tag is not None and self.coords < self.min_coords` 时把 `self._opens(tok)` 一并判为非法（`<ref>` 若属合法内联标签则显式白名单）。
建议
        if self._closes(tok) or tok == self.id["eos"]:
            return self.coords < self.min_coords    # 没满 4 个禁闭合/EOS
        if self._opens(tok):
            return self.coords < self.min_coords    # 没满 4 个禁新标签（对齐头注释）
        return False                               # 逗号、换行等自由
23
警告
.gitignore:128
**[正确性/可维护性 medium] 三条目录级忽略会把脚本产物一并吞掉，且 `_compat457` 落在规则覆盖之外**
代码
第 118–133 行
118
119# ============================================================
120# 追加（2026-12-08）：板端数据备份 / w8a8 真实行人图（隐私）
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
**[正确性/可维护性 medium] 三条目录级忽略会把脚本产物一并吞掉，且 `_compat457` 落在规则覆盖之外**
对照本轮新增脚本的实际落盘位置：
• `scripts/make_compat_dir.sh` 生成 `models/WeVisOne-VL-2B-compat457/`（第 9 行 `C=$M-compat457`），**不在** `/wevisone_vl_rknn/models/` 的匹配范围内（前缀规则只匹配 `models/` 目录本身），改写完的 `config.json`/`tokenizer_config.json` 是普通文本文件，会进入 untracked 列表；
• `scripts/export_vision.sh` 第 21/23 行会把 ONNX 中间产物挪成 `onnx/qwen3-vl_vision.onnx(.foreign)`，该路径在 `$DEMO`（`web_vllm_rknn/rknn-llm/` 已忽略）里，但脚本给出的「下一步 CPU 仿真对拍」同样在该目录产出，`/wevisone_vl_rknn/onnx/` 帮不上忙；
• `scripts/prepare_quant_data.sh` 下载的 `data/datasets/*.jpg` 与生成的 `data/datasets.json` 是公开样例，和真正需要屏蔽的 `data/full_imgs`（板端真实图）、`data/npu_emb` 混在 `/wevisone_vl_rknn/data/` 一条规则里——好处是不会误提交，代价是复现链路（`datasets.json`）只能靠脚本重建，一旦 `raw.githubusercontent.com` 的 demo 图路径变更就没法复现。
建议至少补齐 `-compat457`：
```gitignore
/wevisone_vl_rknn/models/
/wevisone_vl_rknn/models/*-compat457/
```
并在注释里点明「data/ 下公开样例也一并忽略，复现走 prepare_quant_data.sh」，避免后人以为 datasets.json 丢失。
建议
/wevisone_vl_rknn/models/
/wevisone_vl_rknn/models/*-compat457/
/wevisone_vl_rknn/artifacts/
/wevisone_vl_rknn/onnx/
/wevisone_vl_rknn/data/
24
警告
.gitignore:131
`run_cross_ab_loop.sh` 把板端产物拉回 `$HERE/../../data/cross_ab`（即 `wevisone_vl_rknn/data/cross_ab`），而这个目录里的单步 logits `step00X.f32` 每步约 610MB（脚本头注释已写明）。
代码
第 121–133 行
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
`run_cross_ab_loop.sh` 把板端产物拉回 `$HERE/../../data/cross_ab`（即 `wevisone_vl_rknn/data/cross_ab`），而这个目录里的单步 logits `step00X.f32` 每步约 610MB（脚本头注释已写明）。
目前能兜住它的只有本次新加的 `/wevisone_vl_rknn/data/`，而仓库里已有的全局兜底 `*.bin`（第 28 行）并盖不到 `.f32`／`.jsonl`（`steps.jsonl` 也拉回 `$OUT/board_steps`）。也就是说：**这批 GB 级产物的唯一防线就是这条刚加的目录规则**，一旦它被调整/失效（比如日后想给 `data/` 加 `!` 白名单把脚本放回仓库），几 GB logits 会直接进暂存区。
建议：在新增块里显式补上产物类型兼保险，例如：
```
*.f32
*.jsonl
```
（或至少 `/wevisone_vl_rknn/data/cross_ab/`）——目录规则 + 后缀规则双保险，不要只靠一层。
25
警告
.gitignore:128
与已确认的 `make_compat_dir.sh` 产出 `models/WeVisOne-VL-2B-compat457/` 不在 `/wevisone_vl_rknn/models/` 规则覆盖范围内同一问题，这里是**目录名多一个下划线**造成的另一个分叉：`infer_host_bf16.py:17`、`inject_npu_embed_bf16.py:16`、`inject_npu_embed_nods.py:15` 硬编码 `WeVisOne-VL-2B_compat457`（下划线），而 `make_compat_dir.sh` 产出的是 `WeVisOne-VL-2B-com
代码
第 118–133 行
118
119# ============================================================
120# 追加（2026-12-08）：板端数据备份 / w8a8 真实行人图（隐私）
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
与已确认的 `make_compat_dir.sh` 产出 `models/WeVisOne-VL-2B-compat457/` 不在 `/wevisone_vl_rknn/models/` 规则覆盖范围内同一问题，这里是**目录名多一个下划线**造成的另一个分叉：`infer_host_bf16.py:17`、`inject_npu_embed_bf16.py:16`、`inject_npu_embed_nods.py:15` 硬编码 `WeVisOne-VL-2B_compat457`（下划线），而 `make_compat_dir.sh` 产出的是 `WeVisOne-VL-2B-compat457`（连字符）。
因为这两个名字都不在 `.gitignore` 里（前缀规则只匹配 `models/` 本身），无论哪一个被创建出来，里面的 `config.json` / `tokenizer_config.json`（改写后的普通文本）都会进 untracked 列表，容目被误提交；而更麻烦的是：一旦某次手工建了 `_compat457`（下划线）目录，三个注入脚本就读到一份与脚本链无关的旧配置，bf16 对照结论就不可信。
建议：.gitignore 里一并盖住，并统一命名：
```
/wevisone_vl_rknn/models*/
```
或显式 `/wevisone_vl_rknn/models*/` + `/wevisone_vl_rknn/*compat457/`，同时把三个脚本的路径改成与 `make_compat_dir.sh` 一致的 `-compat457`。
26
警告
.gitignore:126
本批忽略规则只挡住了 `.npy`（第 19 行全局）一类产物，**图/文本类实验数据仍会入库**：
代码
第 116–133 行
116/web_vllm_rknn/scripts/deploy/alerts_verify/
117/web_vllm_rknn/scripts/deploy/alerts_verify_result/**/*.jpg
118
119# ============================================================
120# 追加（2026-12-08）：板端数据备份 / w8a8 真实行人图（隐私）
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
本批忽略规则只挡住了 `.npy`（第 19 行全局）一类产物，**图/文本类实验数据仍会入库**：
`wevisone_vl_rknn/data/full_imgs/*.jpg` 是板上拉回的真实告警帧（`test.md:111`：“从板拉回 full_imgs(20 张)”），目前仅因整目录 `/wevisone_vl_rknn/data/` 被忽而逗好；一旦按前面建议给 `data/` 加 `!` 白名单，这些真实行人/场景图会直接可提交。同理 `structbert_npu/rkllm/` 下的 `rerank_prompts.txt`、`rerank_tokens.txt`（`make_prompts.py:29`、`make_tokens.py:6`）存的是线上真实监控规则文本，既不在 `rr_ab_*` 规则里，也不在任何全局规则里。
参照仓库已有的隐私块写法（第 80-81 行、第 120-123 行都显式写了 `*.jpg`），建议本块补齐图/文本类兜底：
```
/wevisone_vl_rknn/data/full_imgs/
/structbert_npu/rkllm/rerank_prompts.txt
/structbert_npu/rkllm/rerank_tokens.txt
```
27
警告
structbert_npu/rkllm/cmp_rr_ab.py:42
`va` 是两个 rank 数组标准差的乘积。当 `host` 或 `w` 中某一侧所有值完全相同时（例如板端量化输出全为同一个分数、或 paired 样本仅 1 条），`va` 为 0，`cov/va` 触发 `ZeroDivisionError`。建议加保护：
代码
第 32–52 行
32    for k, i in enumerate(s):
33        r[i] = k
34    return r
35
36a = [host[i]["P_bf16"] for i in idx]
37b = [w[i] for i in idx]
38ra, rb = rank(a), rank(b)
39m = len(idx)
40ma, mb = sum(ra) / m, sum(rb) / m
41cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
42va = sum((x - ma) ** 2 for x in ra) ** 0.5 * sum((y - mb) ** 2 for y in rb) ** 0.5
43print(f"Spearman={cov/va:.4f}")
44# 近阈值翻转率：两侧判 0.5 是否一致
45flip = [(i, host[i]["P_bf16"], w[i]) for i in idx if (host[i]["P_bf16"] >= .5) != (w[i] >= .5)]
46print(f"threshold-0.5 flips: {len(flip)}/{n} = {len(flip)/n*100:.2f}%")
47for i, p1, p2 in sorted(flip, key=lambda x: -abs(x[1] - x[2]))[:10]:
48    print(f"  Δ={p2-p1:+.3f} bf16={p1:.4f} w8a8={p2:.4f}  q=«{host[i]['query'][:30]}» d=«{host[i]['doc'][:40]}»")
49
50# 分带统计：按 bf16 分数分带看漂移（量化最伤的是哪一段）
51bands = defaultdict(list)
52for i in idx:

说明
`va` 是两个 rank 数组标准差的乘积。当 `host` 或 `w` 中某一侧所有值完全相同时（例如板端量化输出全为同一个分数、或 paired 样本仅 1 条），`va` 为 0，`cov/va` 触发 `ZeroDivisionError`。建议加保护：
```python
if va == 0:
print("Spearman=undefined (all ranks identical)")
else:
print(f"Spearman={cov/va:.4f}")
```
28
警告
structbert_npu/rkllm/export_reranker_v2.py:69
`json.dump(calib, open(ds, "w"), ...)` 未用 with，calib.json 是本变体激活量化的唯一校准输入；若写入未完成就进入 `llm.build(dataset=ds)`（CPython 之外的实现、或后续改动提前持有句柄），RKLLM 可能读到截断的 JSON，导出的模型校准集静默不完整，而 `assert ... == 0` 无法发现。顺带：`qi` 累加后从未被读取，是死代码。
说明
`json.dump(calib, open(ds, "w"), ...)` 未用 with，calib.json 是本变体激活量化的唯一校准输入；若写入未完成就进入 `llm.build(dataset=ds)`（CPython 之外的实现、或后续改动提前持有句柄），RKLLM 可能读到截断的 JSON，导出的模型校准集静默不完整，而 `assert ... == 0` 无法发现。顺带：`qi` 累加后从未被读取，是死代码。
建议
    with open(ds, "w") as f:
        json.dump(calib, f, ensure_ascii=False, indent=1)
29
警告
structbert_npu/rkllm/export_reranker_v2.py:54
`seen_docs` 跨 query 累积，未在每个 query 迭代时重置。当 sorted(by_q) 遍历到后面的 query 时，其 band 0/1 的候选 doc 极可能已被前面的 query 加入 `seen_docs`，导致整条 query 在该 band 被完全跳过（`continue`），最终校准集缺失部分规则的分布。这与脚本注释「每条规则 × 各分数带都要有」相矛盾。
说明
`seen_docs` 跨 query 累积，未在每个 query 迭代时重置。当 sorted(by_q) 遍历到后面的 query 时，其 band 0/1 的候选 doc 极可能已被前面的 query 加入 `seen_docs`，导致整条 query 在该 band 被完全跳过（`continue`），最终校准集缺失部分规则的分布。这与脚本注释「每条规则 × 各分数带都要有」相矛盾。
如果本意是避免同一条 doc 在同一 query 内重复采样，应把 `seen_docs` 放在 `for key in sorted(by_q):` 循环内部初始化，或改为 per-(query,band) 范围的去重。
30
警告
structbert_npu/rkllm/export_reranker_v2_hyb.py:69
与 export_reranker_v2.py 同样的两处问题：写 calib.json 未用 with（校准集写入不完整会被静默带入 build，产出“看着成功”的劣化模型）；`qi` 赋值累加但从未使用。
说明
与 export_reranker_v2.py 同样的两处问题：写 calib.json 未用 with（校准集写入不完整会被静默带入 build，产出“看着成功”的劣化模型）；`qi` 赋值累加但从未使用。
建议
    with open(ds, "w") as f:
        json.dump(calib, f, ensure_ascii=False, indent=1)
31
警告
structbert_npu/rkllm/export_reranker_v2_hyb.py:54
与 export_reranker_v2.py 相同：`seen_docs` 跨所有 query 累积，band 0/1 中后续 query 的候选 doc 若已被先前 query 使用则被跳过，可能导致部分规则完全没有校准样本。应将 doc 去重范围缩小到单个 (query, band) 内。
说明
与 export_reranker_v2.py 相同：`seen_docs` 跨所有 query 累积，band 0/1 中后续 query 的候选 doc 若已被先前 query 使用则被跳过，可能导致部分规则完全没有校准样本。应将 doc 去重范围缩小到单个 (query, band) 内。
32
警告
structbert_npu/rkllm/gen_rr_ab.py:150
作为下游三处脚本（cmp_rr_ab.py / export_reranker_v2*.py / bge_cascade_check.py）的唯一基准产物，这里的 `json.dump(out, open(...))` 没有 with / 显式 close：写完的文件句柄靠引用计数回收。脚本末尾还要跑 1200 对的板端对账，一旦进程被中断或异常退出，rr_ab_host.json 可能留下截断的 JSON，下游 `json.load` 直接崩溃且难以定位原因（同函数上一行的 rr_ab_tokens.txt 反而正确使用了 with）。建议统一用 with。
代码
第 140–155 行
140            p = torch.softmax(logits[torch.arange(len(batch)), last][:, [NO_ID, YES_ID]].float(), -1)[:, 1].cpu().tolist()
141            for i, pv in enumerate(p):
142                out.append({"idx": s + i, "P_bf16": round(pv, 4),
143                            "query": pairs[s + i][0], "doc": pairs[s + i][1]})
144            if s % 64 == 0:
145                print(f"  {s + len(batch)}/{len(enc)}")
146
147    with open(os.path.join(HERE, "rr_ab_tokens.txt"), "w") as f:
148        for r, ids in zip(out, enc):
149            f.write(f"t{r['idx']}\t" + " ".join(map(str, ids)) + "\n")
150    json.dump(out, open(os.path.join(HERE, "rr_ab_host.json"), "w"), ensure_ascii=False, indent=1)
151    print("DONE", len(out), "→ rr_ab_tokens.txt / rr_ab_host.json")
152
153
154if __name__ == "__main__":
155    main()

说明
作为下游三处脚本（cmp_rr_ab.py / export_reranker_v2*.py / bge_cascade_check.py）的唯一基准产物，这里的 `json.dump(out, open(...))` 没有 with / 显式 close：写完的文件句柄靠引用计数回收。脚本末尾还要跑 1200 对的板端对账，一旦进程被中断或异常退出，rr_ab_host.json 可能留下截断的 JSON，下游 `json.load` 直接崩溃且难以定位原因（同函数上一行的 rr_ab_tokens.txt 反而正确使用了 with）。建议统一用 with。
建议
    with open(os.path.join(HERE, "rr_ab_host.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
33
警告
structbert_npu/rkllm/gen_rr_ab.py:117
`maxlen` 已计算并打印，但未与下游 `max_context=512`（rerank_bench.cpp:47、export 脚本）做校验。若某条 prompt tokenization 后超过 512 token，板端 `rerank_bench` 会静默截断，使 A/B 对账结果无效且很难从最终指标反推原因。建议加一行 warning/assert：
代码
第 107–127 行
107    for q, _ in rules:
108        for d in dbg_every:
109            pairs.append((q, d))
110    pairs += EDGE
111    pairs = list(dict.fromkeys(pairs))
112    print(f"rules={len(rules)} descs={len(descs)} pairs={len(pairs)}")
113
114    tok = AutoTokenizer.from_pretrained(MODEL)
115    texts = [build_chatml(q, d) for q, d in pairs]
116    enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
117    maxlen = max(len(x) for x in enc)
118    print("max tokens:", maxlen)
119
120    # 主机 bf16：padding 右侧、取每行自己末位位置 logits
121    device = "cuda" if torch.cuda.is_available() else "cpu"
122    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
123    import torch.nn.functional as F
124    pad_id = tok.pad_token_id or 0
125    out = []
126    B = 8
127    with torch.no_grad():

说明
`maxlen` 已计算并打印，但未与下游 `max_context=512`（rerank_bench.cpp:47、export 脚本）做校验。若某条 prompt tokenization 后超过 512 token，板端 `rerank_bench` 会静默截断，使 A/B 对账结果无效且很难从最终指标反推原因。建议加一行 warning/assert：
```python
print("max tokens:", maxlen)
if maxlen > 512:
print(f"WARNING: {sum(1 for x in enc if len(x) > 512)} samples exceed max_context=512, board will truncate!")
```
34
警告
structbert_npu/scripts/bge_cascade_check.py:54
脚本注释声明“口径 = 线上 web_vllm_rknn/cpp”，但线上 text_embedder.cpp 的 tokenize() 在切词前对文本做了 `lower_cp`（sentence_bert_config.json 的 do_lower_case=true 生效，见该文件 94~101 行注释）。这里直接用 HF tokenizer 编码原文、没有 lower()，与线上并不等价：含拉丁字母/全角拉丁的规则或描述会产生不同 token id，余弦分与本脚本要复现的线上分存在偏差。
说明
脚本注释声明“口径 = 线上 web_vllm_rknn/cpp”，但线上 text_embedder.cpp 的 tokenize() 在切词前对文本做了 `lower_cp`（sentence_bert_config.json 的 do_lower_case=true 生效，见该文件 94~101 行注释）。这里直接用 HF tokenizer 编码原文、没有 lower()，与线上并不等价：含拉丁字母/全角拉丁的规则或描述会产生不同 token id，余弦分与本脚本要复现的线上分存在偏差。
仓库内 `vit_align/core/text.py` 已给出正确做法（从 sentence_bert_config.json 读 do_lower_case 后 lower）。建议显式对齐，避免后续按本表调线上阈值时口径错位；若确实不打算对齐 lower，请把注释里的“线上同款/同口径”改掉。
建议
    # 线上 text_embedder.cpp 切词前做 lower_cp（sentence_bert_config do_lower_case=true），此处须同口径
    low = lambda t: t.lower()
    qs = sorted({host[i]["query"] for i in idx})
    ds = sorted({host[i]["doc"] for i in idx})
    Q = {q: v for q, v in zip(qs, enc([low(QPRE + q) for q in qs]))}
    D = {d: v for d, v in zip(ds, enc([low(d) for d in ds]))}
35
警告
structbert_npu/scripts/bge_cascade_check.py:40
`idx` 只与 "v2 w8a8" 取交集，但内层循环遍历整个 `board`。若 rr_ab_w16a16.txt 缺失某条 label（板端中断、格式不符被跳过），该样本在这张表里会被静默剔除：w16a16 那一档的样本数与结论都不可比，且不会有任何提示（同理，`w[i]` 直接下标取值，缺 key 会抛 KeyError）。
说明
`idx` 只与 "v2 w8a8" 取交集，但内层循环遍历整个 `board`。若 rr_ab_w16a16.txt 缺失某条 label（板端中断、格式不符被跳过），该样本在这张表里会被静默剔除：w16a16 那一档的样本数与结论都不可比，且不会有任何提示（同理，`w[i]` 直接下标取值，缺 key 会抛 KeyError）。
另外 `open(f)` 未用 with，解析出的 label 假定严格形如 `t<数字>`（rerank_bench.cpp 用 `%-4s` 打印，rerank_bench2.cpp 则打印 `token`/`prompt`），一旦喂错文件会直接 ValueError。建议加一次显式的配对数校验/告警。
建议
    idx = sorted(set(host) & set(board["v2 w8a8"]))
    for name, w in board.items():
        print(f"# {name}: 板端解析 {len(w)} 条，可配对 {len(set(idx) & set(w))}/{len(idx)}")
36
警告
structbert_npu/scripts/bge_cascade_check.py:60
`spos`（正例 BGE 分数数组）和 `len(pos)` 在 `pos` 为空时会分别触发 numpy `IndexError` 和 Python `ZeroDivisionError`。虽然当前数据集有正例，但如果 `rr_ab_host.json` 被重新生成且所有 P_bf16 < 0.5（例如模型换代或阈值调高），脚本会在第 65 行的 `np.percentile(spos, ...)` 直接崩溃且错误信息不直观。建议在此处加一个显式 early exit：
说明
`spos`（正例 BGE 分数数组）和 `len(pos)` 在 `pos` 为空时会分别触发 numpy `IndexError` 和 Python `ZeroDivisionError`。虽然当前数据集有正例，但如果 `rr_ab_host.json` 被重新生成且所有 P_bf16 < 0.5（例如模型换代或阈值调高），脚本会在第 65 行的 `np.percentile(spos, ...)` 直接崩溃且错误信息不直观。建议在此处加一个显式 early exit：
```python
if not pos:
sys.exit("no positive samples (P_bf16>=0.5) — nothing to cascade-evaluate")
```
（顺带：`import sys` 在本文件中从未被使用，如果加上面的 `sys.exit` 就能派上用场。）
37
警告
vit_align/data/attr_query.py:153
`attr_query.py` 是本次新增的、直接决定训练样本与评测口径的“造数据”模块，但整个仓库没有任何单测（无 `tests/`、无 `*_test.py`），仅靠 12-18 的人工抽样结论背书。其中几处逻辑很容易在不被察觉的情况下静默劣化数据：
代码
第 143–163 行
143
144
145def span_queries(cap, rng, k=2):
146    """随机取 k 个子句作训练变体（去重；候选<k 时全取，0 候选返回空）。"""
147    cands = list(dict.fromkeys(span_candidates(cap)))
148    if not cands:
149        return []
150    return rng.sample(cands, min(k, len(cands)))
151
152
153def downsample_by_attrs(entries, cap_per_combo=100):
154    """MARS 等高歧义库：同属性组合最多保留 cap 条，防止同串异 id 冲突噪声淹没 loss。
155    -> 允许生成的条目下标集合（set）；不可生成（正属性<2）的条目自然不在其中。"""
156    seen, keep = {}, set()
157    for i, e in enumerate(entries):
158        if sum(1 for k in e
159               if k not in NON_ATTR_KEYS and k != "hair_length"
160               and str(e.get(k, "-1")) == "1") < 2:
161            continue
162        key = attr_combo_key(e)
163        c = seen.get(key, 0)

说明
`attr_query.py` 是本次新增的、直接决定训练样本与评测口径的“造数据”模块，但整个仓库没有任何单测（无 `tests/`、无 `*_test.py`），仅靠 12-18 的人工抽样结论背书。其中几处逻辑很容易在不被察觉的情况下静默劣化数据：
• `downsample_by_attrs`（第 153-167 行）：`if sum(...) < 2: continue` 用的是**全属性列**的正属性计数，而 `variant_queries`/`canon_query` 用的是**词表内且排除 `GENDER_AGE_KEYS`** 的 `pos_attrs`。两个口径不一致：一个只有 `Female`+`Age18-60` 的条目会被 `downsample_by_attrs` 放行（正属性 2），但 `variant_queries` 里 `pos_attrs` 为空 → 返回 `[]` → 该条目最终仍只有长描述。结果是“降采样配额”被这些无效条目白白占掉（`seen[key]` 已 +1），真正能生成变体的同组合条目反而被 cap 掉，且 `_meta.json` 里的 `attr_variants` 数字看不出异常。建议统一走 `pos_attrs(entry, lexicon)` 计数。
• `gender_age_of`（第 50-65 行）：`female == "0"` 才能推出“男性”，若源 json 里性别列是 `0/1` 以外的表示（例如字符串 `"male"` 或 `"-1"` 缺失），会退化成“一名行人”，canon query 直接丢掉性别信号 —— 这属于口径静默漂移。
• `attr_combo_key`（第 93-96 行）：遍历 `entry` 自身的键序，而各库 json 的键序不保证一致（`make_mars_zh_json.py` 生成的是 id/image_path/text_path/captions 固定序，但 19w/T4V 多 `attributes_path`）。键序不同 → 同属性向量得到不同 key → 降采样失效、同串异 id 冲突噪声重新进 loss。建议 key 用 `tuple(sorted(...))`。
这类“数据口径”回归用几百行的 pytest 就能钉住（给定一个合成 entry 断言 canon/variant/gender_age/combo_key 输出），性价比远高于事后跑 13.5M pair 训练再发现指标不对。
38
警告
vit_align/data/attr_query.py:76
docstring 承诺「随机保留 >=keep_ratio 的正属性 + 子句乱序」，但实现里 `n = max(min_keep, round(len(pa)*keep_ratio), randint(min_keep, len(pa)))` 取三者最大值，由于 `randint` 的上界就是 `len(pa)`，只要 `len(pa) > min_keep`，第三次取值就能取到 `len(pa)`，于是 `n` 极大概率等于全量长度（约 1/(len(pa)-min_keep+1) 概率），随机降属性几平失效；同时 `rng.sample` 仅在前 6 项上打乱顺序，超过 6 项的部分保
代码
第 66–86 行
66
67
68def canon_query(entry, lexicon):
69    """评测口径：全属性、词表序，不做任何随机化。正属性<2 -> None。"""
70    pa = pos_attrs(entry, lexicon)
71    if len(pa) < 2:
72        return None
73    return render(pa, gender_age_of(entry))
74
75
76def variant_queries(entry, lexicon, rng, k=2, keep_ratio=0.6, min_keep=2):
77    """训练变体 x k：随机保留 >=keep_ratio 的正属性（至少 min_keep 个）+ 子句乱序。
78    正属性 < max(min_keep, 2) 时返回空列表。"""
79    pa = pos_attrs(entry, lexicon)
80    need = max(min_keep, 2)
81    if len(pa) < need:
82        return []
83    out = []
84    for _ in range(k):
85        n = max(min_keep, int(round(len(pa) * keep_ratio)),
86                rng.randint(min_keep, len(pa)) if len(pa) > min_keep else min_keep)

说明
docstring 承诺「随机保留 >=keep_ratio 的正属性 + 子句乱序」，但实现里 `n = max(min_keep, round(len(pa)*keep_ratio), randint(min_keep, len(pa)))` 取三者最大值，由于 `randint` 的上界就是 `len(pa)`，只要 `len(pa) > min_keep`，第三次取值就能取到 `len(pa)`，于是 `n` 极大概率等于全量长度（约 1/(len(pa)-min_keep+1) 概率），随机降属性几平失效；同时 `rng.sample` 仅在前 6 项上打乱顺序，超过 6 项的部分保持词表原序（sample 无重复，不会重排尾部）。结果：所谓“变体”与 canon 句式高度重复，长尾属性子集增强基本没产出，而且随机消费次数与 docstring 描述的语义不符。
建议
    for _ in range(k):
        lo = max(min_keep, int(math.ceil(len(pa) * keep_ratio)))
        lo = min(lo, len(pa))
        n = rng.randint(lo, len(pa)) if len(pa) > lo else lo
        keep = rng.sample(pa, n)
39
警告
vit_align/eval.py:31
`entry_pos` 只是被收集并做了上界断言，从未参与任何对齐/重排：`recall_ap_from_emb(q, img, ids, img_ids)` 完全依赖缓存行序与 test 图像缓存行序一致。而 `extract_attr_query.py` 会跳过「正属性<2」的条目，行序是否等于图像行序，取决于 test json 的读取顺序与 `mtest_i` 缓存的生成顺序（由 `mars_zh.yaml` 的 test_jsons 决定）是否一致；一旦上游 json 清单顺序调整或某个 split 变动，这里的断言仍会通过（`pos.max()` 通常小于 gallery 行数），
代码
第 21–41 行
21
22def eval_attr(model, img, img_ids, pattern, device="cuda"):
23    """属性短 query 口径：query 检索整个 test gallery，按 id 判相关（真实检索语义）。
24    缓存自带 ids，不依赖 test caption 行序；entry_pos 仅作溯源校验。"""
25    feats, ids, pos = [], [], []
26    for p in expand_cache_paths([pattern] if isinstance(pattern, str) else pattern):
27        d = read_chunk(p)
28        feats.append(d["feats"])
29        ids.append(d["ids"])
30        pos.append(d["entry_pos"].long())
31    pos = torch.cat(pos)
32    assert int(pos.max()) < img.shape[0], f"{pattern} entry_pos 越界，缓存与图像不匹配"
33    q = model.encode_text(torch.cat(feats).to(device))
34    return recall_ap_from_emb(q, img, torch.cat(ids).to(device), img_ids)
35
36
37def main():
38    ap = argparse.ArgumentParser()
39    ap.add_argument("--config", default=None)
40    ap.add_argument("--ckpt", default="runs/full/best.pt")
41    ap.add_argument("--prefix-cache", default=None,

说明
`entry_pos` 只是被收集并做了上界断言，从未参与任何对齐/重排：`recall_ap_from_emb(q, img, ids, img_ids)` 完全依赖缓存行序与 test 图像缓存行序一致。而 `extract_attr_query.py` 会跳过「正属性<2」的条目，行序是否等于图像行序，取决于 test json 的读取顺序与 `mtest_i` 缓存的生成顺序（由 `mars_zh.yaml` 的 test_jsons 决定）是否一致；一旦上游 json 清单顺序调整或某个 split 变动，这里的断言仍会通过（`pos.max()` 通常小于 gallery 行数），指标会静默错位而毫无告警。
建议把 `pos` 真正用起来（例如用 `img[pos]` 取 gallery 行，或至少断言 `pos` 单调不减且长度与 `img` 行数的关系符合预期），否则就应删除这个「伪校验」，避免给人已校验的错觉。
40
警告
vit_align/eval.py:31
`entry_pos` 由 `extract_attr_query.py` 以 int32 存盘（可生成 query 的条目会被跳过，缓存行数可能为 0），此时 `torch.cat(pos)` 为空张量，`pos.max()` 直接抛 `RuntimeError: max(): Expected reduction dim to be specified for input.numel() == 0`，报错信息对使用者毫无指引。同时用 `assert` 做外部缓存文件的一致性校验，在 `python -O` 下会被整体剥离（train.py/convert_qwen_cache.py 等由
代码
第 21–41 行
21
22def eval_attr(model, img, img_ids, pattern, device="cuda"):
23    """属性短 query 口径：query 检索整个 test gallery，按 id 判相关（真实检索语义）。
24    缓存自带 ids，不依赖 test caption 行序；entry_pos 仅作溯源校验。"""
25    feats, ids, pos = [], [], []
26    for p in expand_cache_paths([pattern] if isinstance(pattern, str) else pattern):
27        d = read_chunk(p)
28        feats.append(d["feats"])
29        ids.append(d["ids"])
30        pos.append(d["entry_pos"].long())
31    pos = torch.cat(pos)
32    assert int(pos.max()) < img.shape[0], f"{pattern} entry_pos 越界，缓存与图像不匹配"
33    q = model.encode_text(torch.cat(feats).to(device))
34    return recall_ap_from_emb(q, img, torch.cat(ids).to(device), img_ids)
35
36
37def main():
38    ap = argparse.ArgumentParser()
39    ap.add_argument("--config", default=None)
40    ap.add_argument("--ckpt", default="runs/full/best.pt")
41    ap.add_argument("--prefix-cache", default=None,

说明
`entry_pos` 由 `extract_attr_query.py` 以 int32 存盘（可生成 query 的条目会被跳过，缓存行数可能为 0），此时 `torch.cat(pos)` 为空张量，`pos.max()` 直接抛 `RuntimeError: max(): Expected reduction dim to be specified for input.numel() == 0`，报错信息对使用者毫无指引。同时用 `assert` 做外部缓存文件的一致性校验，在 `python -O` 下会被整体剥离（train.py/convert_qwen_cache.py 等由 shell 直接调用，无法保证不带上优化标志）。
建议显式处理空集并改用 `raise SystemExit`（与仓库里其他缓存校验风格一致）。
建议
    pos = torch.cat(pos)
    if pos.numel() == 0:
        raise SystemExit(f"{pattern} 缓存为空，无可评测 query")
    if int(pos.max()) >= img.shape[0]:
        raise SystemExit(f"{pattern} entry_pos 越界，缓存与图像不匹配")
41
警告
vit_align/eval.py:31
两处小问题：①`assert` 做运行时越界校验会被 `python -O` 直接剔除（本仓其他缓存校验用的是 `raise SystemExit`，如 train.py:77/93），一旦漏跑校验就会拿错配缓存算出一假指标；②这里只校验了 `pos.max()`，没有用 `pos` 把 query 行重排到 `img` 的行序（注释里也只说“仅作溯源校验”），但 `extract_attr_query.py` 是逐 test json 分块写盘的，多 glob 拼接后的行序与 `mtest_i_*` 的行序并不保证一致，一旦不一致 `q_ids`/`g_ids` 就对不上，而 max() 校
代码
第 21–41 行
21
22def eval_attr(model, img, img_ids, pattern, device="cuda"):
23    """属性短 query 口径：query 检索整个 test gallery，按 id 判相关（真实检索语义）。
24    缓存自带 ids，不依赖 test caption 行序；entry_pos 仅作溯源校验。"""
25    feats, ids, pos = [], [], []
26    for p in expand_cache_paths([pattern] if isinstance(pattern, str) else pattern):
27        d = read_chunk(p)
28        feats.append(d["feats"])
29        ids.append(d["ids"])
30        pos.append(d["entry_pos"].long())
31    pos = torch.cat(pos)
32    assert int(pos.max()) < img.shape[0], f"{pattern} entry_pos 越界，缓存与图像不匹配"
33    q = model.encode_text(torch.cat(feats).to(device))
34    return recall_ap_from_emb(q, img, torch.cat(ids).to(device), img_ids)
35
36
37def main():
38    ap = argparse.ArgumentParser()
39    ap.add_argument("--config", default=None)
40    ap.add_argument("--ckpt", default="runs/full/best.pt")
41    ap.add_argument("--prefix-cache", default=None,

说明
两处小问题：①`assert` 做运行时越界校验会被 `python -O` 直接剔除（本仓其他缓存校验用的是 `raise SystemExit`，如 train.py:77/93），一旦漏跑校验就会拿错配缓存算出一假指标；②这里只校验了 `pos.max()`，没有用 `pos` 把 query 行重排到 `img` 的行序（注释里也只说“仅作溯源校验”），但 `extract_attr_query.py` 是逐 test json 分块写盘的，多 glob 拼接后的行序与 `mtest_i_*` 的行序并不保证一致，一旦不一致 `q_ids`/`g_ids` 就对不上，而 max() 校验无法发现。建议改用 `raise SystemExit`，并把 `pos` 真正用于对齐（例如 `img_rows = pos` 后按 `pos` 取 gallery 行，或直接断言 `torch.equal(pos.sort().values, torch.arange(pos.numel()))`）。
建议
    pos = torch.cat(pos)
    if pos.numel() and int(pos.max()) >= img.shape[0]:
        raise SystemExit(f"{pattern} entry_pos 越界，缓存与图像不匹配")
    if not torch.equal(pos.sort().values, torch.arange(pos.numel(), device=pos.device)):
        raise SystemExit(f"{pattern} entry_pos 与图像缓存行序不一致，id 会错位")
42
警告
vit_align/scripts/extract_mars_zh.sh:38
`run "$PY" tools/extract_text_feats.py ...` 之前没有任何 json 存在性检查，而 `make_attr_json.py` 的产物目录 `data/json_mars_zh_attr/` 被 .gitignore 忽略（全新环境必然不存在）。一旦上一步 `make_attr_json.py` 失败（`run()` 里 exit 1 会让脚本中止，但若 `$JA/_meta.json` 是上次中断残留的不完整产物，这里会直接跳过重建），文本提取会读到缺失/截断的 json，产出与 caption 数不符的缓存，只能等 train.py 的 `txt_x
说明
`run "$PY" tools/extract_text_feats.py ...` 之前没有任何 json 存在性检查，而 `make_attr_json.py` 的产物目录 `data/json_mars_zh_attr/` 被 .gitignore 忽略（全新环境必然不存在）。一旦上一步 `make_attr_json.py` 失败（`run()` 里 exit 1 会让脚本中止，但若 `$JA/_meta.json` 是上次中断残留的不完整产物，这里会直接跳过重建），文本提取会读到缺失/截断的 json，产出与 caption 数不符的缓存，只能等 train.py 的 `txt_x.shape[0] != len(captions)` 才报错，排查成本高。建议在提取前先断言 9 个 json 均存在，并且以 `$JA` 下 json 文件数（而非仅 `_meta.json` 存在）作为重建判据。
43
警告
vit_align/scripts/extract_mars_zh.sh:38
`attr` 模式里 `touch cache/mtrain_at.done` / `touch cache/mtest_a.done` 走的是 shell 重定向块 `{ ...; }`，但 `run()` 失败时会 `exit 1`，所以 .done 不会误写——这部分正确。真正需要注意的是 `cache/mtest_a.done` 这个标记名与 `mtest_aq` 产物共享受：若两条 `extract_attr_query.py` 中第一条成功、第二条失败，脚本 `exit 1` 不写 .done（OK）；但若中途 `Ctrl-C` 掉第一条，`mtest_a_c*.pt` 可能只有
说明
`attr` 模式里 `touch cache/mtrain_at.done` / `touch cache/mtest_a.done` 走的是 shell 重定向块 `{ ...; }`，但 `run()` 失败时会 `exit 1`，所以 .done 不会误写——这部分正确。真正需要注意的是 `cache/mtest_a.done` 这个标记名与 `mtest_aq` 产物共享受：若两条 `extract_attr_query.py` 中第一条成功、第二条失败，脚本 `exit 1` 不写 .done（OK）；但若中途 `Ctrl-C` 掉第一条，`mtest_a_c*.pt` 可能只有 `.tmp` 残留（`os.replace` 保证不会写半文件，OK）。真正缺的检查是：`attr` 模式没有像 `text` 模式那样先校验 `cache/mtrain_i.done`，而 `make_attr_json.py` 会逐条读 `text_path`，若图像/描述未就位则中途失败，前面已写的 json 会部分落盘（`dst` 逐文件写、不是原子写），下一次 `[ -f "$JA/_meta.json" ]` 不存在 → 会重跑，但若 `_meta.json` 写了、部分 json 是旧版，就会口径混乱。建议 `make_attr_json.py` 产物也走 tmp+os.replace，并以 `$JA` 下 json 个数作为完成判据。
建议
  # 完成判据用产物 json 个数，不依赖 _meta.json（_meta 可能在部分失败后仍存在）
  [ "$(ls $JA/*_train_zh.json $JA/*_val_zh.json 2>/dev/null | wc -l)" = "9" ] \
    || run "$PY" tools/make_attr_json.py --config $CFG_ATTR
44
警告
vit_align/tools/extract_attr_query.py:70
`img_rows` 累加的是「当前 json」的条目数，即 entry_pos 的基准假设是 test 图像缓存 `mtest_i` 的行序 = 各 test json 按 `test_jsons` 顺序拼接。但 `mtest_i` 由 `tools/convert_qwen_cache.py` 生成，该脚本内部 `--config` 默认写死 `configs/mars_zh.yaml`（其 test_jsons 顺序本文件并未读取或校验）。本工具用的是 `configs/mars_zh_attr.yaml`，两个配置的 test_jsons 一旦不同步（或将来新增 split），entr
代码
第 60–80 行
60                # 每条目确定性取 1 句（seed+文件序+条目序，跨实验可复现）
61                cap = " ".join(entry_captions(e))
62                got = span_queries(cap, random.Random(args.seed * 1000 + fi * 10**7 + i), k=1)
63                q = got[0] if got else None
64            else:
65                q = canon_query(e, lex)
66            if q is None:
67                continue
68            texts.append(pfx + q)        # 前缀必须在去重/编码之前加（否则 feats 无前缀）
69            ids.append(int(e["id"]))
70            entry_pos.append(img_rows + i)
71        img_rows += len(entries)
72        print(f"{name}: 条目 {len(entries)}  累计 query {len(texts)}")
73
74    # 去重编码再 scatter（127k 条 distinct 串约 1/4，省 BGE 时间；缓存仍逐条存）
75    uniq, rows = {}, []
76    for t in texts:
77        r = uniq.get(t)
78        if r is None:
79            r = uniq[t] = len(uniq)
80        rows.append(r)

说明
`img_rows` 累加的是「当前 json」的条目数，即 entry_pos 的基准假设是 test 图像缓存 `mtest_i` 的行序 = 各 test json 按 `test_jsons` 顺序拼接。但 `mtest_i` 由 `tools/convert_qwen_cache.py` 生成，该脚本内部 `--config` 默认写死 `configs/mars_zh.yaml`（其 test_jsons 顺序本文件并未读取或校验）。本工具用的是 `configs/mars_zh_attr.yaml`，两个配置的 test_jsons 一旦不同步（或将来新增 split），entry_pos 会整体偏移，而 eval 侧只对上界做断言，检测不到这种静默错位。
建议把入口 json 名/顺序写进缓存 meta（与 `texts`、`prefix` 一起存），eval 侧比对后再使用。
45
警告
vit_align/tools/extract_attr_query.py:91
新增 `--mode span` 与默认 `canon` 共用同一个输出文件名 `{name}_c0_nN.pt`，落盘 dict 里也没有记录 `mode` 字段。span 模式按 seed 取子句、canon 模式按属性罗列，两者行数与内容都不同，但文件名完全一致：先跑 canon 再跑 span（或反之）会直接覆盖前一口径缓存，而 `train_mars_zh.sh` 只按 `cache/mtest_a_c*.pt` 是否存在来决定是否传 `--attr-cache`，无法感知目录里实际是哪一种口径。同理 `mtest_a` 与 `mtest_s` 虽前缀不同，但一旦有人用 `--nam
代码
第 81–101 行
 81    print(f"query {len(texts)} -> 去重 {len(uniq)}  prefix={args.prefix}")
 82
 83    tower = BGETextTower(model_path=tcfg["model_path"],
 84                         max_length=int(tcfg["max_length"]))
 85    emb = tower.encode(list(uniq), batch_size=args.batch_size)[
 86        torch.tensor(rows, dtype=torch.long)]
 87
 88    full = texts
 89    cache_dir = abspath(args.cache_dir)
 90    os.makedirs(cache_dir, exist_ok=True)
 91    out = os.path.join(cache_dir, f"{args.name}_c0_n{len(full)}.pt")
 92    tmp = out + ".tmp"
 93    torch.save({"feats": emb.half(), "ids": torch.tensor(ids, dtype=torch.long),
 94                "texts": full, "entry_pos": torch.tensor(entry_pos, dtype=torch.int32),
 95                "model": tcfg["model_path"], "prefix": bool(args.prefix),
 96                "max_length": int(tcfg["max_length"])}, tmp)
 97    os.replace(tmp, out)
 98    print(f"wrote {out}  shape={tuple(emb.shape)}")
 99
100
101if __name__ == "__main__":

说明
新增 `--mode span` 与默认 `canon` 共用同一个输出文件名 `{name}_c0_nN.pt`，落盘 dict 里也没有记录 `mode` 字段。span 模式按 seed 取子句、canon 模式按属性罗列，两者行数与内容都不同，但文件名完全一致：先跑 canon 再跑 span（或反之）会直接覆盖前一口径缓存，而 `train_mars_zh.sh` 只按 `cache/mtest_a_c*.pt` 是否存在来决定是否传 `--attr-cache`，无法感知目录里实际是哪一种口径。同理 `mtest_a` 与 `mtest_s` 虽前缀不同，但一旦有人用 `--name mtest_a --mode span` 就会静默串味，导致「短query」指标口径被悄悄换掉。
建议
    suffix = "" if args.mode == "canon" else f"_{args.mode}"
    out = os.path.join(cache_dir, f"{args.name}{suffix}_c0_n{len(full)}.pt")
46
警告
vit_align/tools/extract_attr_query.py:91
`extract_attr_query.py` 的缓存命名/幂等与 `train_mars_zh.sh` 的 glob 不一致，会意外把旧口径缓存当新口径使用：
代码
第 81–101 行
 81    print(f"query {len(texts)} -> 去重 {len(uniq)}  prefix={args.prefix}")
 82
 83    tower = BGETextTower(model_path=tcfg["model_path"],
 84                         max_length=int(tcfg["max_length"]))
 85    emb = tower.encode(list(uniq), batch_size=args.batch_size)[
 86        torch.tensor(rows, dtype=torch.long)]
 87
 88    full = texts
 89    cache_dir = abspath(args.cache_dir)
 90    os.makedirs(cache_dir, exist_ok=True)
 91    out = os.path.join(cache_dir, f"{args.name}_c0_n{len(full)}.pt")
 92    tmp = out + ".tmp"
 93    torch.save({"feats": emb.half(), "ids": torch.tensor(ids, dtype=torch.long),
 94                "texts": full, "entry_pos": torch.tensor(entry_pos, dtype=torch.int32),
 95                "model": tcfg["model_path"], "prefix": bool(args.prefix),
 96                "max_length": int(tcfg["max_length"])}, tmp)
 97    os.replace(tmp, out)
 98    print(f"wrote {out}  shape={tuple(emb.shape)}")
 99
100
101if __name__ == "__main__":

说明
`extract_attr_query.py` 的缓存命名/幂等与 `train_mars_zh.sh` 的 glob 不一致，会意外把旧口径缓存当新口径使用：
• 本脚本写 `cache/{name}_c0_n{len(full)}.pt`，`len(full)` = **生成成功**的 query 数（第 66-67 行对 `q is None` 直接 `continue`）；
• `extract_mars_zh.sh:42-45` 的幂等锁是 `cache/mtest_a.done`，而 `train_mars_zh.sh:31-32` 用 `cache/mtest_a_c*.pt` / `mtest_aq_c*.pt` 通配探测。
问题在于：换 `--config`、改 `attr_lexicon.yaml`、改 `--seed`/`--mode span` 重跑后，新分片的 `_n{N}` 后缀与旧不同，旧 `mtest_a_c0_nXXXX.pt` 仍会留在 `cache/` 里，`ls cache/mtest_a_c*.pt` 两个分片都命中 → `eval_attr` 里 `stack` 出两份不同口径的 query 拼接结果，`recall_ap_from_emb` 直接算出一个“看起来正常但完全错”的指标（而且不会触发第 32 行的 `entry_pos` 越界断言）。
同目录的 `extract_image_feats.py` 已有清理旧分片的正则（`CHUNK_NAME`），本脚本没有。建议：写入前先删除同 `{name}_c*.pt` 旧分片，或把 config/seed/mode 写进文件名（如 `mtest_a_span_s20261127_c0_nN.pt`）。
47
警告
vit_align/tools/extract_attr_query.py:54
`--prefix` 与 `--mode` 两个会改变缓存内容的开关都没有进入输出文件名（仅靠调用方手改 `--name`），而且 `cache_dir` 用的是 `abspath(args.cache_dir)` 相对 `vit_align/` 解析，与 `extract_text_feats.py` 一致，但写盘前完全不检测同名文件：同一 `--name` 重跑会静默 `os.replace` 掉旧口径。叠加 `train_mars_zh.sh` 只按 `cache/mtest_a_c*.pt` 是否存在就拼 `--attr-cache`，一旦误用 `--name mtest_a --mo
代码
第 44–64 行
44    args = ap.parse_args()
45
46    cfg = load_config(args.config)
47    tcfg = cfg["text"]
48    json_dir = abspath(cfg["data"]["json_dir"])
49    names = cfg["data"]["test_jsons"]
50    names = names if isinstance(names, list) else [names]
51    lex = load_lexicon()
52
53    pfx = tcfg["query_prefix"] if args.prefix else ""
54    texts, ids, entry_pos = [], [], []
55    img_rows = 0
56    for fi, name in enumerate(names):
57        entries = load_entries([os.path.join(json_dir, name)])   # canon 只用属性列，免读 txt
58        for i, e in enumerate(entries):
59            if args.mode == "span":
60                # 每条目确定性取 1 句（seed+文件序+条目序，跨实验可复现）
61                cap = " ".join(entry_captions(e))
62                got = span_queries(cap, random.Random(args.seed * 1000 + fi * 10**7 + i), k=1)
63                q = got[0] if got else None
64            else:

说明
`--prefix` 与 `--mode` 两个会改变缓存内容的开关都没有进入输出文件名（仅靠调用方手改 `--name`），而且 `cache_dir` 用的是 `abspath(args.cache_dir)` 相对 `vit_align/` 解析，与 `extract_text_feats.py` 一致，但写盘前完全不检测同名文件：同一 `--name` 重跑会静默 `os.replace` 掉旧口径。叠加 `train_mars_zh.sh` 只按 `cache/mtest_a_c*.pt` 是否存在就拼 `--attr-cache`，一旦误用 `--name mtest_a --mode span` 重跑，「短query」指标会在无提示的情况下换口径，而历史实验日志里的数字仍写着 canon。建议至少在文件名里编码 mode/prefix，并在目标已存在时拒绝覆写（或打印旧文件 meta）。
建议
    texts, ids, entry_pos = [], [], []
    img_rows = 0
    for fi, name in enumerate(names):  # noqa: F401 (fi 用于 span 种子)
48
警告
vit_align/tools/extract_attr_query.py:56
span 分支里 `cap = " ".join(entry_captions(e))` 会逐条目 `open(e["text_path"])` 读文件（MARS 中文 json 正是这种未内联格式，test 12.7 万条即 12.7 万次顺序打开），而 canon 分支只需要属性列、不读文本。这个开销在每个 span 实验中重复发生，而且与 `extract_text_feats.py` 保持“单文件一次性读”的风格不一致。更值得关注的是：`entry_captions` 在描述文件不存在时会直接抛 `FileNotFoundError` 且不带条目上下文（此处是在循环内，无法从堆栈看出是
代码
第 46–66 行
46    cfg = load_config(args.config)
47    tcfg = cfg["text"]
48    json_dir = abspath(cfg["data"]["json_dir"])
49    names = cfg["data"]["test_jsons"]
50    names = names if isinstance(names, list) else [names]
51    lex = load_lexicon()
52
53    pfx = tcfg["query_prefix"] if args.prefix else ""
54    texts, ids, entry_pos = [], [], []
55    img_rows = 0
56    for fi, name in enumerate(names):
57        entries = load_entries([os.path.join(json_dir, name)])   # canon 只用属性列，免读 txt
58        for i, e in enumerate(entries):
59            if args.mode == "span":
60                # 每条目确定性取 1 句（seed+文件序+条目序，跨实验可复现）
61                cap = " ".join(entry_captions(e))
62                got = span_queries(cap, random.Random(args.seed * 1000 + fi * 10**7 + i), k=1)
63                q = got[0] if got else None
64            else:
65                q = canon_query(e, lex)
66            if q is None:

说明
span 分支里 `cap = " ".join(entry_captions(e))` 会逐条目 `open(e["text_path"])` 读文件（MARS 中文 json 正是这种未内联格式，test 12.7 万条即 12.7 万次顺序打开），而 canon 分支只需要属性列、不读文本。这个开销在每个 span 实验中重复发生，而且与 `extract_text_feats.py` 保持“单文件一次性读”的风格不一致。更值得关注的是：`entry_captions` 在描述文件不存在时会直接抛 `FileNotFoundError` 且不带条目上下文（此处是在循环内，无法从堆栈看出是哪个 json/哪一条），建议先在循环外收集缺失路径并一错报错，或至少用 try/except 补上 `name`/`i` 上下文。
建议
    for fi, name in enumerate(names):
        entries = load_entries([os.path.join(json_dir, name)])   # canon 只用属性列，免读 txt
        print(f"{name}: 条目 {len(entries)}")
        for i, e in enumerate(entries):
            if args.mode == "span":
                try:
                    cap = " ".join(entry_captions(e))
                except OSError as err:
                    raise SystemExit(f"{name} 第 {i} 条描述读取失败 {e.get('text_path')}: {err}")
49
警告
vit_align/tools/make_attr_json.py:60
这里用 `open(...)` 读取词表文件计算哈希，但从未关闭，也未经 `with` 管理（异常路径下句柄不会释放）。另外词表路径是从 `abspath(__file__)` 再向上两级拼出来的，与 `data.attr_query.LEXICON_PATH` 构成两份互相独立的路径推导——一旦 `attr_query.py` 挪目录，此处会静默读到不存在的文件或直接抛 `FileNotFoundError`。
代码
第 50–70 行
50    dcfg = cfg["data"]
51    json_dir = abspath(dcfg["json_dir"])
52    out_dir = abspath(args.out_dir or dcfg["json_dir_attr"])
53    os.makedirs(out_dir, exist_ok=True)
54    lex = load_lexicon()
55    rng = random.Random(args.seed)
56
57    names = dcfg["train_jsons"]
58    names = names if isinstance(names, list) else [names]
59    meta = {"seed": args.seed, "k": args.k, "span_k": args.span_k, "mars_cap": args.mars_cap,
60            "lexicon_sha": hashlib.sha1(
61                open(os.path.join(os.path.dirname(os.path.dirname(abspath(__file__))),
62                                  "configs", "attr_lexicon.yaml"), "rb").read()
63            ).hexdigest()[:12],
64            "files": {}}
65
66    for name in names:
67        src = os.path.join(json_dir, name)
68        entries = load_entries([src])
69        if args.limit:
70            entries = entries[:args.limit]

说明
这里用 `open(...)` 读取词表文件计算哈希，但从未关闭，也未经 `with` 管理（异常路径下句柄不会释放）。另外词表路径是从 `abspath(__file__)` 再向上两级拼出来的，与 `data.attr_query.LEXICON_PATH` 构成两份互相独立的路径推导——一旦 `attr_query.py` 挪目录，此处会静默读到不存在的文件或直接抛 `FileNotFoundError`。
建议直接复用 `LEXICON_PATH` 并用 `with` 读取。
建议
            "lexicon_sha": hashlib.sha1(Path(LEXICON_PATH).read_bytes()).hexdigest()[:12],
50
警告
vit_align/train.py:80
与已确认问题同源但需补充一点：即使在有 CUDA 的机器上，这个调用也丢掉了外层 `device`，而 `live_encode` 内部 `BGETextTower(device="cuda")` 会把整个 BGE 塔上卡；而本行新增的 `.half()` 只是把输出降精度，并不会缓解显存。另外 `device` 透传后还能保证 `torch.cuda.empty_cache()`（core/text.py:90）在无 CUDA 环境下不会直接报错。建议一并修正：`live_encode(captions, cfg["text"], device=device).half()`（line 96
代码
第 70–90 行
70    # text.live: true 时文本侧不落盘缓存，启动时用 BGE 现场推理（BGE 冻结，全程等价）
71    live_txt = str(cfg["text"].get("live", False)).lower() == "true"
72    entries, captions, cap_ids, pairs = build_index(train_json)
73    # 训练矩阵原生 fp16 上卡（batch 时升 fp32，与历史 fp32 逐位等价）；eval 矩阵不动
74    img_x, img_ids = stack_cache(tcfg["img_cache"], cfg["vision"]["feat_dim"],
75                                 dtype=torch.float16)
76    if img_x.shape[0] != len(entries):
77        raise SystemExit(f"图像缓存 {img_x.shape[0]} != json 条目 {len(entries)}，请先重新提取")
78    if live_txt:
79        from core.text import live_encode
80        txt_x = live_encode(captions, cfg["text"]).half()
81    else:
82        txt_x, _ = stack_cache(tcfg["txt_cache"], cfg["text"]["feat_dim"],
83                               dtype=torch.float16)
84        if txt_x.shape[0] != len(captions):
85            raise SystemExit(f"文本缓存 {txt_x.shape[0]} != caption 数 {len(captions)}")
86    ds = PairDataset(img_x.to(device), txt_x.to(device), pairs)
87    print(f"train pairs: {len(ds)}  imgs {img_x.shape}  caps {txt_x.shape}")
88
89    # ---- 评估缓存（test，doc 无前缀空间） ----
90    t_entries, t_caps, t_cap_ids, _ = build_index(test_json)

说明
与已确认问题同源但需补充一点：即使在有 CUDA 的机器上，这个调用也丢掉了外层 `device`，而 `live_encode` 内部 `BGETextTower(device="cuda")` 会把整个 BGE 塔上卡；而本行新增的 `.half()` 只是把输出降精度，并不会缓解显存。另外 `device` 透传后还能保证 `torch.cuda.empty_cache()`（core/text.py:90）在无 CUDA 环境下不会直接报错。建议一并修正：`live_encode(captions, cfg["text"], device=device).half()`（line 96 的 `t_txt` 同理）。
51
警告
web_vllm_rknn/cpp/src/server.cpp:891
server.cpp:891-893 把 `file` 直接拼进 JSON 的 `url` 字段，而 `search.html:142/145` 用 `img.src = item.url` 直接消费，等于把 gallery 文件名（来自磁盘扫描/追加建库，含 tag 前缀与相对路径）无约束地注入到页面资源 URL。新加的 `cfg_.url_prefix` 只解决代理 404，没有约束路径内容：若 gallery 里出现 `../../` 或 `http://evil/x` 这类文件名，浏览器就会打到板外地址（外部图片引用/信息探测）。建议在此处对 `file` 做与 `safe_relpa
说明
server.cpp:891-893 把 `file` 直接拼进 JSON 的 `url` 字段，而 `search.html:142/145` 用 `img.src = item.url` 直接消费，等于把 gallery 文件名（来自磁盘扫描/追加建库，含 tag 前缀与相对路径）无约束地注入到页面资源 URL。新加的 `cfg_.url_prefix` 只解决代理 404，没有约束路径内容：若 gallery 里出现 `../../` 或 `http://evil/x` 这类文件名，浏览器就会打到板外地址（外部图片引用/信息探测）。建议在此处对 `file` 做与 `safe_relpath()` 同等的校验（拒绝前导 `/`、`..`、`:`/协议头），非安全项直接丢弃或退回 `/data/` 根下安全拼接，避免 JSON 侧成为 `applyPrefix` 未覆盖的旁路。
建议
        for (auto &[file, score] : hits) {
            if (file.empty() || file[0] == '/' || file.find("..") != std::string::npos
                || file.find("://") != std::string::npos) continue;  // 与 safe_relpath 同口径
            results.push_back({{"file", file}, {"url", cfg_.url_prefix + "/data/" + file},
                               {"score", score}});
        }
52
警告
web_vllm_rknn/cpp/src/server.cpp:891
这里给 `url` 加前缀只解决了代理 404，但 `file` 仍未做与 `safe_relpath()` 同样的约束（`!s.empty() && s.find("..")==npos && s[0]!='/'`）：`file` 来自 `Gallery::search()` 直接透出的 `entries_[i].file`，而 `entries_` 又是由 `load_cache()` 从磁盘 `manifest.json` 无校验读入的（gallery.cpp:46-53）。若 gallery 缓存目录被投放/篏改（板上共享目录、或 `GALLERY_DIRS` 可经 env 指向任意目
说明
这里给 `url` 加前缀只解决了代理 404，但 `file` 仍未做与 `safe_relpath()` 同样的约束（`!s.empty() && s.find("..")==npos && s[0]!='/'`）：`file` 来自 `Gallery::search()` 直接透出的 `entries_[i].file`，而 `entries_` 又是由 `load_cache()` 从磁盘 `manifest.json` 无校验读入的（gallery.cpp:46-53）。若 gallery 缓存目录被投放/篏改（板上共享目录、或 `GALLERY_DIRS` 可经 env 指向任意目录），`file` 可以是 `../../etc/passwd%00.jpg` 或 `http://evil/x`，再经 `search.html:142 img.src = item.url` 直接变成浏览器请求，变成服务端不可见的对外引用/内网探测（与已确认的“拼接未校验”不同：此处新发现的兵分路径是 manifest 反序列化未过滤，仅修 `sync()` 也防不住）。建议在此处兼带过滤：`if (!safe_relpath(file)) continue;` 或至少拼前对 `file` 跑一次 `safe_relpath`，不合法则只返回 `file`/`score`、不下发 `url`。
建议
        for (auto &[file, score] : hits) {
            json item = {{"file", file}, {"score", score}};
            if (safe_relpath(file))   // manifest 可被外部书写，url 必须限定在 data_dir 内
                item["url"] = cfg_.url_prefix + "/data/" + file;
            results.push_back(std::move(item));
        }
53
警告
wevisone_vl_rknn/scripts/analyze_constrained_spike.py:62
`analyze()` 里 `for t in seq` 直接当 token id 使用，但日志中占位步的 `emitted` 为 `0`，会被归入“非坐标、非标签”而不影响统计；真正的隐患是 `while` 末尾 `if a["n_override"] != a["n_inject"]` 只在 stdout 提醒，不影响下面已经打印的 `flag`（FIXED/PARTIAL/STILL-TRUNC）——结论会先于告警输出，从日志上只看到 `FIXED`。建议把 `flag` 计算放到一致性校验之后，并在不一致时降级为 `UNRELIABLE`。
代码
第 52–72 行
52                               if e.get("event") == "resume_abort"))
53
54
55def main():
56    dirs = sys.argv[1:] or ["constraint_out/04"]
57    for d in dirs:
58        try:
59            a = analyze(d)
60        except FileNotFoundError:
61            print(d, "MISSING steps.jsonl"); continue
62        flag = "FIXED" if a["truncated"] == 0 and a["box4"] >= 1 else \
63               ("PARTIAL" if a["box4"] >= 1 else "STILL-TRUNC")
64        print(f"{a['dir']}: {flag}  steps={a['n_steps']} overrides={a['n_override']} "
65              f"boxes={a['n_boxes']} (4coord={a['box4']} trunc={a['truncated']} "
66              f"over4={a['over4']}) injects={a['n_inject']} aborts={a['res_aborts']}")
67        if a["res_aborts"]:
68            print("   ⚠ 有 resume_abort：注入续推被 runtime 拒（ret!=0）→ "
69                  "return1 续推路线不通，转 C++ 后处理")
70        if a["n_override"] != a["n_inject"]:
71            print("   ⚠ override!=inject 计数不等，序列重建可能错位")

说明
`analyze()` 里 `for t in seq` 直接当 token id 使用，但日志中占位步的 `emitted` 为 `0`，会被归入“非坐标、非标签”而不影响统计；真正的隐患是 `while` 末尾 `if a["n_override"] != a["n_inject"]` 只在 stdout 提醒，不影响下面已经打印的 `flag`（FIXED/PARTIAL/STILL-TRUNC）——结论会先于告警输出，从日志上只看到 `FIXED`。建议把 `flag` 计算放到一致性校验之后，并在不一致时降级为 `UNRELIABLE`。
建议
        if a["n_override"] != a["n_inject"]:
            flag = "UNRELIABLE(序列错位)"
        else:
            flag = "FIXED" if a["truncated"] == 0 and a["box4"] >= 1 else \
                   ("PARTIAL" if a["box4"] >= 1 else "STILL-TRUNC")
54
警告
wevisone_vl_rknn/scripts/analyze_constrained_spike.py:60
`except FileNotFoundError` 只护住了 `open(sp)`，但 `analyze()` 内还有 `json.loads(l)` 可能抛 `json.JSONDecodeError`（板跑中途被 `timeout 600` 杀掉时 `steps.jsonl` 末行会被截断，这在本目录的使用场景里很常见），届时整个脚本直接崩溃而不处理后面的目录。建议单独护住逐行解析并记录跳过的行数。
代码
第 50–70 行
50                truncated=trunc, over4=over, seq_len=len(seq),
51                res_aborts=sum(1 for e in events
52                               if e.get("event") == "resume_abort"))
53
54
55def main():
56    dirs = sys.argv[1:] or ["constraint_out/04"]
57    for d in dirs:
58        try:
59            a = analyze(d)
60        except FileNotFoundError:
61            print(d, "MISSING steps.jsonl"); continue
62        flag = "FIXED" if a["truncated"] == 0 and a["box4"] >= 1 else \
63               ("PARTIAL" if a["box4"] >= 1 else "STILL-TRUNC")
64        print(f"{a['dir']}: {flag}  steps={a['n_steps']} overrides={a['n_override']} "
65              f"boxes={a['n_boxes']} (4coord={a['box4']} trunc={a['truncated']} "
66              f"over4={a['over4']}) injects={a['n_inject']} aborts={a['res_aborts']}")
67        if a["res_aborts"]:
68            print("   ⚠ 有 resume_abort：注入续推被 runtime 拒（ret!=0）→ "
69                  "return1 续推路线不通，转 C++ 后处理")
70        if a["n_override"] != a["n_inject"]:

说明
`except FileNotFoundError` 只护住了 `open(sp)`，但 `analyze()` 内还有 `json.loads(l)` 可能抛 `json.JSONDecodeError`（板跑中途被 `timeout 600` 杀掉时 `steps.jsonl` 末行会被截断，这在本目录的使用场景里很常见），届时整个脚本直接崩溃而不处理后面的目录。建议单独护住逐行解析并记录跳过的行数。
建议
        except FileNotFoundError:
            print(d, "MISSING steps.jsonl"); continue
        except json.JSONDecodeError as e:
            print(f"{d}: steps.jsonl 解析失败（可能被 timeout 截断）{e}"); continue
55
警告
wevisone_vl_rknn/scripts/bf16_logits_prefix.py:32
`arr = np.load(...)` 后直接 `arr[0]`/`arr[1..3]` 假设 npy 里恰好有 4 段，但 `board_vision_npu.py` 只有在 `n_output > 1` 时才以 object 数组存 4 路，否则存单一数组——那时 `arr[0]` 就是一个标量，`reshape(196, 2048)` 会抛 `ValueError` 或静默reshape 到错误布局（`make_probe_emb.py` 有 `assert len(arr) == 4` 前置校验，这里没有）。建议同样先校验段数与单段元素数再 reshape。
代码
第 22–42 行
22ap.add_argument("--key", default="04")
23ap.add_argument("--prefix", required=True)
24ap.add_argument("--nods", action="store_true", help="deepstack 置零（模拟 rkllm 不融合）")
25a = ap.parse_args()
26
27proc = Qwen3VLProcessor.from_pretrained(MODEL)
28model = Qwen3VLForConditionalGeneration.from_pretrained(
29    MODEL, dtype=torch.bfloat16, device_map="cuda")
30model.eval()
31
32arr = np.load(os.path.join(EMBDIR, f"{a.key}.npy"), allow_pickle=True)
33main = torch.from_numpy(np.asarray(arr[0], np.float32).reshape(196, 2048))
34ds = [torch.from_numpy(np.asarray(arr[i], np.float32).reshape(196, 2048)) for i in range(1, 4)]
35
36orig = model.model.get_image_features
37def patched(pixel_values, image_grid_thw=None):
38    image_embeds, deepstack = orig(pixel_values, image_grid_thw)
39    image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
40                               (image_grid_thw.prod(-1) // 4).tolist())
41    if a.nods:
42        deepstack = [torch.zeros_like(d) for d in deepstack]

说明
`arr = np.load(...)` 后直接 `arr[0]`/`arr[1..3]` 假设 npy 里恰好有 4 段，但 `board_vision_npu.py` 只有在 `n_output > 1` 时才以 object 数组存 4 路，否则存单一数组——那时 `arr[0]` 就是一个标量，`reshape(196, 2048)` 会抛 `ValueError` 或静默reshape 到错误布局（`make_probe_emb.py` 有 `assert len(arr) == 4` 前置校验，这里没有）。建议同样先校验段数与单段元素数再 reshape。
建议
arr = np.load(os.path.join(EMBDIR, f"{a.key}.npy"), allow_pickle=True)
assert len(arr) == 4, f"{a.key}: expect 4 outputs, got {len(arr)}"  # 与 make_probe_emb.py 一致
main = torch.from_numpy(np.asarray(arr[0], np.float32).reshape(196, 2048))
ds = [torch.from_numpy(np.asarray(arr[i], np.float32).reshape(196, 2048)) for i in range(1, 4)]
56
警告
wevisone_vl_rknn/scripts/bf16_logits_prefix.py:48
图片定位用 `next(f for f in os.listdir(IMGDIR) if f.startswith(a.key))`：若目录不存在会先抛 `FileNotFoundError`（而非可读提示），目录里没有以前缀开头的文件时 `next()` 抛 `StopIteration`（而不是「找不到图」），目录里多张同前缀图时又静默拿不定项。另外 `os.listdir` 会把非图片文件（如 `.npy`/`.json`）一并纳入匹配。建议改用 `glob` 并显式处理空结果。
代码
第 38–58 行
38    image_embeds, deepstack = orig(pixel_values, image_grid_thw)
39    image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
40                               (image_grid_thw.prod(-1) // 4).tolist())
41    if a.nods:
42        deepstack = [torch.zeros_like(d) for d in deepstack]
43    else:
44        deepstack = [d.to(pixel_values.dtype).cuda() for d in ds]
45    return image_embeds, deepstack
46model.model.get_image_features = patched
47
48img = Image.open(os.path.join(IMGDIR, next(
49    f for f in os.listdir(IMGDIR) if f.startswith(a.key)))).convert("RGB").resize((448, 448))
50msgs = [{"role": "user", "content": [
51    {"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
52text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + a.prefix
53inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
54with torch.no_grad():
55    logits = model(**inputs).logits[0, -1].float()
56topv, topi = logits.topk(32)
57out = {"key": a.key, "prefix": a.prefix,
58       "top": [[int(i), float(v)] for i, v in zip(topi.tolist(), topv.tolist())]}

说明
图片定位用 `next(f for f in os.listdir(IMGDIR) if f.startswith(a.key))`：若目录不存在会先抛 `FileNotFoundError`（而非可读提示），目录里没有以前缀开头的文件时 `next()` 抛 `StopIteration`（而不是「找不到图」），目录里多张同前缀图时又静默拿不定项。另外 `os.listdir` 会把非图片文件（如 `.npy`/`.json`）一并纳入匹配。建议改用 `glob` 并显式处理空结果。
建议
import glob
_cands = sorted(glob.glob(os.path.join(IMGDIR, f"{a.key}*.jpg")))
if not _cands:
    raise SystemExit(f"{IMGDIR} 下找不到以 {a.key} 开头的图片")
img = Image.open(_cands[0]).convert("RGB").resize((448, 448))
57
警告
wevisone_vl_rknn/scripts/board_pull_npu_emb.sh:28
`mv -f ... 2>/dev/null` 把「板端跑失败 / pull 未落地」与「重命名成功」两种情况一并静默：一旦某张图的 emb 缺失，`data/npu_emb/$n.npy` 会保留上一轮旧文件，而脚本照样输出 `DONE`。下游 `inject_npu_embed_bf16.py` / `make_probe_emb.py` 直接按 `<key>.npy` 读取，会拿陈旧 embedding 做结论而毫无告警（本仓 test.md 里就发生过 `data/` 缺失后从板回灌的事故，说明该目录确实会跨轮次残留）。建议改成显式判定：`[ -f "data/npu_emb/emb_
代码
第 18–30 行
18    print(key, "prep")
19PY
20
21python scripts/deploy/scp_pi.py push /tmp/npu_px/04.npy /tmp/npu_px/05.npy /tmp/npu_px/06.npy \
22  /tmp/npu_px/10.npy /tmp/npu_px/12.npy /tmp/npu_px/16.npy --dest /home/pi/wevisone_test/ 2>&1 | tail -1
23
24# 板端 7.6G 内存：与线上服务（vm 8G）并存会 OOM，须先停服务跑完再拉回
25timeout 40 python scripts/deploy/ssh_pi.py 30 'pkill -x web_vllm_rknn; sleep 2; cd /home/pi/wevisone_test && for n in 04 05 06 10 12 16; do python3 -u board_vision_npu.py wevisone_vl_vision_rk3588.rknn $n.npy emb_$n.npy /home/web_vllm_rknn/lib/librknnrt.so > emb_$n.log 2>&1 && echo "$n OK" || echo "$n FAIL"; done; ls -l emb_*.npy'
26
27python scripts/deploy/scp_pi.py pull /home/pi/wevisone_test/emb_04.npy /home/pi/wevisone_test/emb_05.npy /home/pi/wevisone_test/emb_06.npy /home/pi/wevisone_test/emb_10.npy /home/pi/wevisone_test/emb_12.npy /home/pi/wevisone_test/emb_16.npy --dest data/npu_emb/ 2>&1 | tail -1
28for n in 04 05 06 10 12 16; do mv -f "data/npu_emb/emb_$n.npy" "data/npu_emb/$n.npy" 2>/dev/null; done
29ls -l data/npu_emb/
30echo DONE

说明
`mv -f ... 2>/dev/null` 把「板端跑失败 / pull 未落地」与「重命名成功」两种情况一并静默：一旦某张图的 emb 缺失，`data/npu_emb/$n.npy` 会保留上一轮旧文件，而脚本照样输出 `DONE`。下游 `inject_npu_embed_bf16.py` / `make_probe_emb.py` 直接按 `<key>.npy` 读取，会拿陈旧 embedding 做结论而毫无告警（本仓 test.md 里就发生过 `data/` 缺失后从板回灌的事故，说明该目录确实会跨轮次残留）。建议改成显式判定：`[ -f "data/npu_emb/emb_$n.npy" ] && mv -f ... || { echo "MISSING $n" >&2; exit 1; }`。
58
警告
wevisone_vl_rknn/scripts/board_pull_npu_emb.sh:27
一次 `scp` 传 6 个远端文件：test.md 2026-12-17 已明确记录「scp_pi.py 多文件一次拉取会中途卡死，逐张拉」，本脚本（以及上面的 push）又退回多文件单次传输，容易在 pull 中途挂住；而 `2>&1 | tail -1` 的管道只看 `tail` 的退出码（pipefail 虽开，但 `scp_pi.py` 的失败是以 `sys.exit(f"...")` 抛错，非 0 即挂），挂住后脚本整体失败但板端文件仍在，下次重跑就会与旧文件混淆。建议按 test.md 结论逐文件 pull，并在 pull 后立刻校验文件大小。
代码
第 17–30 行
17    np.save(f"/tmp/npu_px/{key}.npy", np.asarray(img, dtype=np.uint8))
18    print(key, "prep")
19PY
20
21python scripts/deploy/scp_pi.py push /tmp/npu_px/04.npy /tmp/npu_px/05.npy /tmp/npu_px/06.npy \
22  /tmp/npu_px/10.npy /tmp/npu_px/12.npy /tmp/npu_px/16.npy --dest /home/pi/wevisone_test/ 2>&1 | tail -1
23
24# 板端 7.6G 内存：与线上服务（vm 8G）并存会 OOM，须先停服务跑完再拉回
25timeout 40 python scripts/deploy/ssh_pi.py 30 'pkill -x web_vllm_rknn; sleep 2; cd /home/pi/wevisone_test && for n in 04 05 06 10 12 16; do python3 -u board_vision_npu.py wevisone_vl_vision_rk3588.rknn $n.npy emb_$n.npy /home/web_vllm_rknn/lib/librknnrt.so > emb_$n.log 2>&1 && echo "$n OK" || echo "$n FAIL"; done; ls -l emb_*.npy'
26
27python scripts/deploy/scp_pi.py pull /home/pi/wevisone_test/emb_04.npy /home/pi/wevisone_test/emb_05.npy /home/pi/wevisone_test/emb_06.npy /home/pi/wevisone_test/emb_10.npy /home/pi/wevisone_test/emb_12.npy /home/pi/wevisone_test/emb_16.npy --dest data/npu_emb/ 2>&1 | tail -1
28for n in 04 05 06 10 12 16; do mv -f "data/npu_emb/emb_$n.npy" "data/npu_emb/$n.npy" 2>/dev/null; done
29ls -l data/npu_emb/
30echo DONE

说明
一次 `scp` 传 6 个远端文件：test.md 2026-12-17 已明确记录「scp_pi.py 多文件一次拉取会中途卡死，逐张拉」，本脚本（以及上面的 push）又退回多文件单次传输，容易在 pull 中途挂住；而 `2>&1 | tail -1` 的管道只看 `tail` 的退出码（pipefail 虽开，但 `scp_pi.py` 的失败是以 `sys.exit(f"...")` 抛错，非 0 即挂），挂住后脚本整体失败但板端文件仍在，下次重跑就会与旧文件混淆。建议按 test.md 结论逐文件 pull，并在 pull 后立刻校验文件大小。
59
警告
wevisone_vl_rknn/scripts/board_pull_npu_emb.sh:28
第 25 行把**线上服务直接 pkill**，但全脚本没有任何重启路径：同批 `deploy/run_cross_ab_loop.sh:15/28` 的做法是“先 `pkill -x web_vllm_rknn`……最后 `ssh_pi.py "bash /home/web_vllm_rknn/start_svc_board.sh"`”，而本脚本停服务后直接 `echo DONE` 就退了。
代码
第 18–30 行
18    print(key, "prep")
19PY
20
21python scripts/deploy/scp_pi.py push /tmp/npu_px/04.npy /tmp/npu_px/05.npy /tmp/npu_px/06.npy \
22  /tmp/npu_px/10.npy /tmp/npu_px/12.npy /tmp/npu_px/16.npy --dest /home/pi/wevisone_test/ 2>&1 | tail -1
23
24# 板端 7.6G 内存：与线上服务（vm 8G）并存会 OOM，须先停服务跑完再拉回
25timeout 40 python scripts/deploy/ssh_pi.py 30 'pkill -x web_vllm_rknn; sleep 2; cd /home/pi/wevisone_test && for n in 04 05 06 10 12 16; do python3 -u board_vision_npu.py wevisone_vl_vision_rk3588.rknn $n.npy emb_$n.npy /home/web_vllm_rknn/lib/librknnrt.so > emb_$n.log 2>&1 && echo "$n OK" || echo "$n FAIL"; done; ls -l emb_*.npy'
26
27python scripts/deploy/scp_pi.py pull /home/pi/wevisone_test/emb_04.npy /home/pi/wevisone_test/emb_05.npy /home/pi/wevisone_test/emb_06.npy /home/pi/wevisone_test/emb_10.npy /home/pi/wevisone_test/emb_12.npy /home/pi/wevisone_test/emb_16.npy --dest data/npu_emb/ 2>&1 | tail -1
28for n in 04 05 06 10 12 16; do mv -f "data/npu_emb/emb_$n.npy" "data/npu_emb/$n.npy" 2>/dev/null; done
29ls -l data/npu_emb/
30echo DONE

说明
第 25 行把**线上服务直接 pkill**，但全脚本没有任何重启路径：同批 `deploy/run_cross_ab_loop.sh:15/28` 的做法是“先 `pkill -x web_vllm_rknn`……最后 `ssh_pi.py "bash /home/web_vllm_rknn/start_svc_board.sh"`”，而本脚本停服务后直接 `echo DONE` 就退了。
后果：跑一次特征拉回，板端线上检索服务就一直停在 offline 状态，直到人工发现；而 `test.md:51` 自己已写过“跑完**必须** `start_svc_board.sh` 重启，禁直接 `run_web_r.sh`”。本脚本恰好遗漏了这一步。
另外：`timeout 40` 与内层 `ssh_pi.py 30` 几乎贴在一起，6 张图逐个 NPU 推理很可能超 30s，一旦超时 `&&` 后的 `ls -l emb_*.npy` 不执行，第 27 行仍会照样 pull（拉到旧/残缺 npy 却无报错）；而 `set -e` 下 `timeout` 杀进程返 124 会直接中断脚本，导致服务已停但连 pull 都没做。建议末尾补上 `trap`/显式重启，并把图片列表/超时参数参数化（目前 `04 05 06 10 12 16` 在 21/25/27/28 四处重复硬编码）。
60
警告
wevisone_vl_rknn/scripts/board_vision_npu.py:49
`h, w, c = px.shape` 只在三通道（NHWC）时成立：文档虽写了接受 (1,H,W,3)/(H,W,3)，但没有校验，若喂入 NCHW（4 维取 `px[0]` 后为 (3,H,W)）会把通道数当成 h 静默继续跑，`ins[0].size=px.nbytes` 仍能通过 `rknn_inputs_set`，最终得到全错 embedding 而无任何报错——对拍场景下这是最危险的静默错误。建议加显式断言/报错。
代码
第 39–59 行
39                ("h_stride", u32)]
40
41
42def main():
43    model, px_path, out_npy = sys.argv[1:4]
44    lib = sys.argv[4] if len(sys.argv) > 4 else "/home/web_vllm_rknn/lib/librknnrt.so"
45
46    px = np.load(px_path)
47    if px.ndim == 4:
48        px = px[0]
49    px = np.ascontiguousarray(px, dtype=np.uint8)
50    h, w, c = px.shape
51
52    L = ctypes.CDLL(lib)
53    ctx = ctypes.c_void_p()
54    blob = open(model, "rb").read()
55    buf = ctypes.create_string_buffer(blob, len(blob))
56    rc = L.rknn_init(ctypes.byref(ctx), buf, u32(len(blob)), u32(0), None)
57    assert rc == 0, f"rknn_init {rc}"
58
59    io = InOutNum()

说明
`h, w, c = px.shape` 只在三通道（NHWC）时成立：文档虽写了接受 (1,H,W,3)/(H,W,3)，但没有校验，若喂入 NCHW（4 维取 `px[0]` 后为 (3,H,W)）会把通道数当成 h 静默继续跑，`ins[0].size=px.nbytes` 仍能通过 `rknn_inputs_set`，最终得到全错 embedding 而无任何报错——对拍场景下这是最危险的静默错误。建议加显式断言/报错。
建议
    px = np.ascontiguousarray(px, dtype=np.uint8)
    assert px.ndim == 3 and px.shape[2] in (1, 3), f"expect NHWC (H,W,3), got {px.shape}"
    h, w, c = px.shape
61
警告
wevisone_vl_rknn/scripts/board_vision_npu.py:98
多输出时用 `allow_pickle=True` 的对象数组存盘，而仓库内下游消费者是按 `len(arr)==4` / `arr[0..3]` 解析的（如 make_probe_emb.py:21、inject_npu_embed_bf16.py:47）。若模型输出数变化（如只出 1 个或 >4），这里会静默落成 1 元素对象数组或形状不符的数组，下游 assert 才炸且信息误导。建议在落盘前显式校验输出数/元素数（出厂塔应为 4×[196,2048]），不符合就报错退出，避免把不合格产物写进 data/npu_emb。
代码
第 88–103 行
 88
 89    results = []
 90    for j in range(io.n_output):
 91        arr = np.ctypeslib.as_array(
 92            (ctypes.c_float * (outs[j].size // 4)).from_address(outs[j].buf)).copy()
 93        results.append(arr)
 94        print(f"  out[{j}] size={outs[j].size}B elems={arr.shape}")
 95    L.rknn_outputs_release(ctx, io.n_output, outs)
 96    L.rknn_destroy(ctx)
 97
 98    np.save(out_npy, results[0] if len(results) == 1 else results, allow_pickle=(len(results) > 1))
 99    print("saved", out_npy)
100
101
102if __name__ == "__main__":
103    main()

说明
多输出时用 `allow_pickle=True` 的对象数组存盘，而仓库内下游消费者是按 `len(arr)==4` / `arr[0..3]` 解析的（如 make_probe_emb.py:21、inject_npu_embed_bf16.py:47）。若模型输出数变化（如只出 1 个或 >4），这里会静默落成 1 元素对象数组或形状不符的数组，下游 assert 才炸且信息误导。建议在落盘前显式校验输出数/元素数（出厂塔应为 4×[196,2048]），不符合就报错退出，避免把不合格产物写进 data/npu_emb。
建议
    assert len(results) == 4, f"expect 4 outputs (main+3 deepstack), got {len(results)}"
    np.save(out_npy, results[0] if len(results) == 1 else results,
            allow_pickle=(len(results) > 1))
62
警告
wevisone_vl_rknn/scripts/board_vision_npu.py:43
此处按位置 `sys.argv[1:4]` 取参数，但脚本自己的调用示例把 `[lib]` 写成第 4 个可选位置参数；而部署用的 `board_pull_npu_emb.sh` 是这样调的：`board_vision_npu.py <rknn> $n.npy emb_$n.npy /home/web_vllm_rknn/lib/librknnrt.so > emb_$n.log 2>&1` —— 顺序一致没问题，但脚本内 `print(...)` 全部走 stdout 重定向到 log，一旦调用方漏写 lib 参数（`len(sys.argv)==4`）就会静默回落到默认 `librknnr
代码
第 33–53 行
33                ("dims", u32 * 16), ("name", ctypes.c_char * 256),
34                ("n_elems", u32), ("size", u32), ("fmt", ctypes.c_int),
35                ("type", ctypes.c_int), ("qnt_type", ctypes.c_int),
36                ("fl", ctypes.c_int8), ("zp", ctypes.c_int32),
37                ("scale", ctypes.c_float), ("w_stride", u32),
38                ("size_with_stride", u32), ("pass_through", ctypes.c_uint8),
39                ("h_stride", u32)]
40
41
42def main():
43    model, px_path, out_npy = sys.argv[1:4]
44    lib = sys.argv[4] if len(sys.argv) > 4 else "/home/web_vllm_rknn/lib/librknnrt.so"
45
46    px = np.load(px_path)
47    if px.ndim == 4:
48        px = px[0]
49    px = np.ascontiguousarray(px, dtype=np.uint8)
50    h, w, c = px.shape
51
52    L = ctypes.CDLL(lib)
53    ctx = ctypes.c_void_p()

说明
此处按位置 `sys.argv[1:4]` 取参数，但脚本自己的调用示例把 `[lib]` 写成第 4 个可选位置参数；而部署用的 `board_pull_npu_emb.sh` 是这样调的：`board_vision_npu.py <rknn> $n.npy emb_$n.npy /home/web_vllm_rknn/lib/librknnrt.so > emb_$n.log 2>&1` —— 顺序一致没问题，但脚本内 `print(...)` 全部走 stdout 重定向到 log，一旦调用方漏写 lib 参数（`len(sys.argv)==4`）就会静默回落到默认 `librknnrt.so` 路径，加载到与线上不同版本的 runtime，产出的 embedding 会被当作“板端 NPU 真值”参与对拍而毫无提示。建议用 argparse 并把 lib 设为必填或校验 `os.path.exists(lib)` 后再 `CDLL`。
63
警告
wevisone_vl_rknn/scripts/check_vocab.sh:19
脚本内注释宣称“1001 个 <0>..<1000> 坐标 token 全部为普通 added token”“坐标 token 为普通 vocab 条目，板端按文本解析即可”，这是后续板端按文本解析坐标的依据。但脚本实际只做了两件事：统计 added_tokens 里形如 `<数字>` 的条目、以及检查 processor 配置文件名。它没有校验这些 token 的 id 是否落在 `cfg['text_config']['vocab_size']` 之内、也没有校验它们是否被登记为 special token / 是否在 `tokenizer.ggml.tokens` 之类板端实际使用的表里
代码
第 9–27 行
 9import json, sys, os
10m = sys.argv[1]
11cfg = json.load(open(f"{m}/config.json"))
12tok = json.load(open(f"{m}/tokenizer.json"))
13at = tok.get("added_tokens", [])
14base = len(tok["model"]["vocab"])
15coords = sorted(int(x["content"][1:-1]) for x in at
16                if x["content"].startswith("<") and x["content"][1:-1].isdigit())
17print(f"arch          : {cfg['architectures']}  model_type={cfg['model_type']}")
18print(f"vocab_size    : {cfg['text_config']['vocab_size']} (base BPE {base} + added {len(at)})")
19print(f"coord tokens  : {len(coords)}  range [{coords[0]},{coords[-1]}]" if coords else "coord tokens: NONE!")
20missing = sorted(set(range(0, 1001)) - set(coords))
21print(f"missing coords: {missing[:10]}{'...' if len(missing)>10 else ''}" if missing else "missing coords: none (<0>..<1000> 齐全)")
22others = [x["content"] for x in at if not (x["content"].startswith("<") and x["content"][1:-1].isdigit())]
23print(f"other added   : {others}")
24assert not os.path.exists(f"{m}/preprocessor_config.json") and os.path.exists(f"{m}/processor_config.json"), \
25    "processor 配置文件名需留意（新仓库用 processor_config.json，老 transformers 找 preprocessor_config.json）"
26print("\n[OK] 坐标 token 为普通 vocab 条目，板端按文本解析即可")
27EOF

说明
脚本内注释宣称“1001 个 <0>..<1000> 坐标 token 全部为普通 added token”“坐标 token 为普通 vocab 条目，板端按文本解析即可”，这是后续板端按文本解析坐标的依据。但脚本实际只做了两件事：统计 added_tokens 里形如 `<数字>` 的条目、以及检查 processor 配置文件名。它没有校验这些 token 的 id 是否落在 `cfg['text_config']['vocab_size']` 之内、也没有校验它们是否被登记为 special token / 是否在 `tokenizer.ggml.tokens` 之类板端实际使用的表里。一旦坐标 token id 越界或是 `special` 标记，本脚本仍会打印 `[OK]`，板端按文本解析就会静默错切。建议在 `[OK]` 前补一条 `assert max(id) < vocab_size` 之类的可判定校验，或在注释里明确“仅校验存在性，不校验 id 合法性”。
64
警告
wevisone_vl_rknn/scripts/compare_bf16_w8a8.py:22
`parse(txt)` 中 `refuse = "none" in txt.lower()` 会把任何含 "none" 子串的输出都判成拒识，而词汤分支 `if soup and not refuse` 又把拒识优先级置于词汤之上——一旦模型输出乱码里恰好带 `none` 子串（词汤常见），就会被记为「正确拒识」，直接污染 `refuse` 与 `token_soup` 两项分类计数。建议用词边界匹配：`re.search(r"\bnone\b", txt, re.I)`。
代码
第 12–32 行
12
13def parse(txt):
14    """返回 (boxes, 分类)。boxes=[(x1,y1,x2,y2)] 完整 4 元组。"""
15    n_coord = re.findall(r"<(\d+)>", txt)
16    n_coord = [int(v) for v in n_coord if int(v) <= 1000]
17    # 词汤判定：去掉标签与合法词(persons/person/none)后，仍残留 >=3 个英文单词才算汤
18    bare = re.sub(r"</?\w+>", " ", txt)
19    bare = re.sub(r"\b(persons?|none)\b", " ", bare, flags=re.I)
20    words = re.findall(r"[a-zA-Z]{3,}", bare)
21    soup = len(words) >= 3
22    refuse = "none" in txt.lower() or "<box>none" in txt
23    if soup and not refuse:
24        return [], "token_soup"
25    if refuse:
26        return [], "refuse"
27    boxes = [tuple(n_coord[i:i+4]) for i in range(0, len(n_coord) - 3, 4)]
28    leftover = len(n_coord) % 4
29    if boxes and leftover in (2, 3):
30        return boxes, "trunc_2pt"
31    if not boxes and leftover > 0:
32        return [], "trunc_2pt"

说明
`parse(txt)` 中 `refuse = "none" in txt.lower()` 会把任何含 "none" 子串的输出都判成拒识，而词汤分支 `if soup and not refuse` 又把拒识优先级置于词汤之上——一旦模型输出乱码里恰好带 `none` 子串（词汤常见），就会被记为「正确拒识」，直接污染 `refuse` 与 `token_soup` 两项分类计数。建议用词边界匹配：`re.search(r"\bnone\b", txt, re.I)`。
建议
    refuse = bool(re.search(r"\bnone\b", txt, re.I))
65
警告
wevisone_vl_rknn/scripts/compare_bf16_w8a8.py:27
`trunc_2pt` 判定 `leftover in (2, 3)` 与 `boxes` 非空的组合：当输出共 6 个坐标（= 1 完整框 + 2 个残坐标）时返回 `boxes=[框1], "trunc_2pt"`，而 `main()` 里只对 `c1 == "format_ok" and c2 == "format_ok"` 的样本做 IoU 配对——因此只要一侧多一个残坐标就整张图退出坐标对账，与另一侧完全对齐的那一个框也不会计入 `deltas`，会低估坐标一致性。建议分类与对账解耦：只要两侧都能解出至少一个完整框就参与配对。
代码
第 17–37 行
17    # 词汤判定：去掉标签与合法词(persons/person/none)后，仍残留 >=3 个英文单词才算汤
18    bare = re.sub(r"</?\w+>", " ", txt)
19    bare = re.sub(r"\b(persons?|none)\b", " ", bare, flags=re.I)
20    words = re.findall(r"[a-zA-Z]{3,}", bare)
21    soup = len(words) >= 3
22    refuse = "none" in txt.lower() or "<box>none" in txt
23    if soup and not refuse:
24        return [], "token_soup"
25    if refuse:
26        return [], "refuse"
27    boxes = [tuple(n_coord[i:i+4]) for i in range(0, len(n_coord) - 3, 4)]
28    leftover = len(n_coord) % 4
29    if boxes and leftover in (2, 3):
30        return boxes, "trunc_2pt"
31    if not boxes and leftover > 0:
32        return [], "trunc_2pt"
33    return boxes, "format_ok" if boxes else "empty"
34
35def iou(a, b):
36    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
37    x2, y2 = min(a[2], b[2]), min(a[3], b[3])

说明
`trunc_2pt` 判定 `leftover in (2, 3)` 与 `boxes` 非空的组合：当输出共 6 个坐标（= 1 完整框 + 2 个残坐标）时返回 `boxes=[框1], "trunc_2pt"`，而 `main()` 里只对 `c1 == "format_ok" and c2 == "format_ok"` 的样本做 IoU 配对——因此只要一侧多一个残坐标就整张图退出坐标对账，与另一侧完全对齐的那一个框也不会计入 `deltas`，会低估坐标一致性。建议分类与对账解耦：只要两侧都能解出至少一个完整框就参与配对。
66
警告
wevisone_vl_rknn/scripts/compare_bf16_w8a8.py:47
`greedy_match` 以 `best=0.5` 作初始阈值，但循环里写的是 `if v > best`，意味着 IoU 恰好等于 0.5 的配对被丢弃；与阈值相邻的浮点结果因此不稳定（同一对框在 bf16/w8a8 两侧差 1e-16 就会从「配对」变成「丢弃」）。请改成 `v >= IOU_TH` 并与已选候选比较，或者用 `max()` 取最优后再统一应阈值过滤。
代码
第 37–57 行
37    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
38    inter = max(0, x2 - x1) * max(0, y2 - y1)
39    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
40    return inter / ua if ua > 0 else 0.0
41
42def greedy_match(b1, b2):
43    """返回配对 [(i,j,iou)], 贪心取 IoU 最大。"""
44    pairs, used2 = [], set()
45    for i, a in enumerate(b1):
46        best, bj = 0.5, None
47        for j, b in enumerate(b2):
48            if j in used2: continue
49            v = iou(a, b)
50            if v > best: best, bj = v, j
51        if bj is not None:
52            pairs.append((i, bj, best)); used2.add(bj)
53    return pairs
54
55def main(bf16_path, board_path):
56    bf = json.load(open(bf16_path))
57    bd = {}

说明
`greedy_match` 以 `best=0.5` 作初始阈值，但循环里写的是 `if v > best`，意味着 IoU 恰好等于 0.5 的配对被丢弃；与阈值相邻的浮点结果因此不稳定（同一对框在 bf16/w8a8 两侧差 1e-16 就会从「配对」变成「丢弃」）。请改成 `v >= IOU_TH` 并与已选候选比较，或者用 `max()` 取最优后再统一应阈值过滤。
建议
        cands = [(iou(a, b), j) for j, b in enumerate(b2) if j not in used2]
        if not cands: continue
        best, bj = max(cands)
        if best < 0.5: bj = None
67
警告
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:40
`assert len(...) == 20` 用的是硬编码常量和 `assert`：一旦板端脚本某张图 bench 失败（`full_board.txt` 少行）或正则没匹配上，脚本只抛 `AssertionError` 并打印三个长度，不会告诉用户少了哪个 key，排查成本高；且 `python -O` 下 assert 被剥离，随后 `w8[k]` 会直接 KeyError。改成显式校验 + 打印差集（并让张数来自 bf16 实际数量而非常量 20）。
代码
第 30–50 行
30    mismatch = ("<point>" in txt and "</box>" in txt and "</point>" not in txt)
31    trailing_junk = txt.rstrip().endswith(("}", ",", ","))
32    return dict(n=len(nums), groups=n_groups, truncated=truncated,
33                garbage=garbage, mismatch=mismatch, junk=trailing_junk)
34
35def main():
36    base = sys.argv[1] if len(sys.argv) > 1 else "."
37    bf = parse_bf16("/tmp/wevisone_ab/host_full_native.json")
38    w8 = parse_board(f"{base}/full_board.txt")
39    fp = parse_board(f"{base}/fp16_board.txt")
40    assert len(bf) == len(w8) == len(fp) == 20, (len(bf), len(w8), len(fp))
41
42    rows, agg = [], {k: [0, 0] for k in ("truncated", "garbage", "mismatch", "junk")}
43    for k in sorted(bf):
44        mb, mw, mf = metrics(bf[k]), metrics(w8[k]), metrics(fp[k])
45        # 截断/词汤：以 bf16 为参考，板端比 bf16 差才算退化
46        w8_trunc = mw["truncated"] and not mb["truncated"]
47        fp_trunc = mf["truncated"] and not mb["truncated"]
48        w8_garb = mw["garbage"] and not mb["garbage"]
49        fp_garb = mf["garbage"] and not mb["garbage"]
50        rows.append((k, mb["n"], mw["n"], mf["n"], mb["groups"], mw["groups"], mf["groups"],

说明
`assert len(...) == 20` 用的是硬编码常量和 `assert`：一旦板端脚本某张图 bench 失败（`full_board.txt` 少行）或正则没匹配上，脚本只抛 `AssertionError` 并打印三个长度，不会告诉用户少了哪个 key，排查成本高；且 `python -O` 下 assert 被剥离，随后 `w8[k]` 会直接 KeyError。改成显式校验 + 打印差集（并让张数来自 bf16 实际数量而非常量 20）。
建议
    for tag, d in (("w8a8", w8), ("fp16", fp)):
        missing = sorted(set(bf) - set(d))
        if missing:
            sys.exit(f"{tag} 缺少 {len(missing)}/{len(bf)} 张图（解析失败或板端漏跑）: {missing[:5]}")
68
警告
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:19
`parse_board` 的键取自 bf16 侧的 `k.split("_")[0]`（如 `"04"`），而板端 sed 前缀是完整文件名（如 `04_debug_xxx.jpg`），正则捕获组会带上 `.jpg` 后缀；同时逐行 `if m:` 静默跳过不匹配行。结果 `metrics(w8[k])` 直接 KeyError，或板端结果被静默丢光导致「全部退化为 0」的错误结论。建议：捕获组统一去掉扩展名，并在解析结束后打印匹配条数作为自检。
代码
第 9–29 行
 9def parse_board(path):
10    out = {}
11    for line in open(path, encoding="utf-8"):
12        m = re.match(r"\[(\d+)_debug[^\]]*\]\s+末次输出\(\d+字\):\s*(.*)", line.strip())
13        if m:
14            out[m.group(1)] = m.group(2)
15    return out
16
17def parse_bf16(path):
18    d = json.load(open(path, encoding="utf-8"))
19    return {k.split("_")[0]: v["out"] for k, v in d.items()}
20
21def metrics(txt):
22    nums = [int(x) for x in NUM.findall(txt)]
23    # 按标签/逗号切段：正常一段=一个 4 坐标框；仅 2 坐标=box→point 截断
24    segs = [s for s in re.split(r"[,，]|</?point>|</?box>|</ref>|<ref>.*?</ref>|<OBJ>", txt) if NUM.search(s)]
25    counts = [len(NUM.findall(s)) for s in segs]
26    n_groups = sum(1 for c in counts if c == 4)
27    truncated = any(c == 2 for c in counts)  # 逐段：出现 2 坐标即闭合的段
28    stripped = re.sub(r"</?[A-Za-z]+>|<ref>.*?</ref>", " ", txt)
29    garbage = len(ALPHA.findall(stripped)) >= 3  # 属性词汤：≥3 个英文词

说明
`parse_board` 的键取自 bf16 侧的 `k.split("_")[0]`（如 `"04"`），而板端 sed 前缀是完整文件名（如 `04_debug_xxx.jpg`），正则捕获组会带上 `.jpg` 后缀；同时逐行 `if m:` 静默跳过不匹配行。结果 `metrics(w8[k])` 直接 KeyError，或板端结果被静默丢光导致「全部退化为 0」的错误结论。建议：捕获组统一去掉扩展名，并在解析结束后打印匹配条数作为自检。
建议
    out = {k.split("_")[0].split(".")[0]: v["out"] for k, v in d.items()}
    print(f"[parse_bf16] {len(out)} 条", file=sys.stderr)
    return out
69
警告
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:44
`main()` 里 `w8[k]` / `fp[k]` 用下标直接取，任何一侧缺 key 就是裸 KeyError；末尾统计里的 `/20`、`{same_g}` 分母同样是硬编码 20，当输入集不足 20 张时报表数字会失真。建议用 `d.get(k)` 并在缺失时跳过该行，分母改用 `len(bf)`。
代码
第 34–54 行
34
35def main():
36    base = sys.argv[1] if len(sys.argv) > 1 else "."
37    bf = parse_bf16("/tmp/wevisone_ab/host_full_native.json")
38    w8 = parse_board(f"{base}/full_board.txt")
39    fp = parse_board(f"{base}/fp16_board.txt")
40    assert len(bf) == len(w8) == len(fp) == 20, (len(bf), len(w8), len(fp))
41
42    rows, agg = [], {k: [0, 0] for k in ("truncated", "garbage", "mismatch", "junk")}
43    for k in sorted(bf):
44        mb, mw, mf = metrics(bf[k]), metrics(w8[k]), metrics(fp[k])
45        # 截断/词汤：以 bf16 为参考，板端比 bf16 差才算退化
46        w8_trunc = mw["truncated"] and not mb["truncated"]
47        fp_trunc = mf["truncated"] and not mb["truncated"]
48        w8_garb = mw["garbage"] and not mb["garbage"]
49        fp_garb = mf["garbage"] and not mb["garbage"]
50        rows.append((k, mb["n"], mw["n"], mf["n"], mb["groups"], mw["groups"], mf["groups"],
51                     w8_trunc, fp_trunc, w8_garb, fp_garb, mw["mismatch"], mf["mismatch"]))
52        agg["truncated"][0] += w8_trunc; agg["truncated"][1] += fp_trunc
53        agg["garbage"][0] += w8_garb;    agg["garbage"][1] += fp_garb
54        agg["mismatch"][0] += mw["mismatch"]; agg["mismatch"][1] += mf["mismatch"]

说明
`main()` 里 `w8[k]` / `fp[k]` 用下标直接取，任何一侧缺 key 就是裸 KeyError；末尾统计里的 `/20`、`{same_g}` 分母同样是硬编码 20，当输入集不足 20 张时报表数字会失真。建议用 `d.get(k)` 并在缺失时跳过该行，分母改用 `len(bf)`。
建议
        if k not in w8 or k not in fp:
            continue
        mb, mw, mf = metrics(bf[k]), metrics(w8[k]), metrics(fp[k])
70
警告
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:21
`metrics(txt)` 里 `nums = [int(x) for x in NUM.findall(txt)]` 不限制坐标范围，而 `compare_bf16_w8a8.py` 会过滤 `<=1000`；两个脚本对同一份输出会得出不同的 `n`，对照时轻易对不上。另外 `segs` 的切分模式里 `<ref>.*?</ref>` 排在 `<ref>` 开标签前面，对未闭合的 `<ref>`（板端常见丢闭合）则无法剔除 ref 文本，导致 `persons` 进入 `ALPHA` 计数，`garbage` 偏商。建议与 `compare_bf16_w8a8.py` 共用一份解析实现，并
代码
第 11–31 行
11    for line in open(path, encoding="utf-8"):
12        m = re.match(r"\[(\d+)_debug[^\]]*\]\s+末次输出\(\d+字\):\s*(.*)", line.strip())
13        if m:
14            out[m.group(1)] = m.group(2)
15    return out
16
17def parse_bf16(path):
18    d = json.load(open(path, encoding="utf-8"))
19    return {k.split("_")[0]: v["out"] for k, v in d.items()}
20
21def metrics(txt):
22    nums = [int(x) for x in NUM.findall(txt)]
23    # 按标签/逗号切段：正常一段=一个 4 坐标框；仅 2 坐标=box→point 截断
24    segs = [s for s in re.split(r"[,，]|</?point>|</?box>|</ref>|<ref>.*?</ref>|<OBJ>", txt) if NUM.search(s)]
25    counts = [len(NUM.findall(s)) for s in segs]
26    n_groups = sum(1 for c in counts if c == 4)
27    truncated = any(c == 2 for c in counts)  # 逐段：出现 2 坐标即闭合的段
28    stripped = re.sub(r"</?[A-Za-z]+>|<ref>.*?</ref>", " ", txt)
29    garbage = len(ALPHA.findall(stripped)) >= 3  # 属性词汤：≥3 个英文词
30    mismatch = ("<point>" in txt and "</box>" in txt and "</point>" not in txt)
31    trailing_junk = txt.rstrip().endswith(("}", ",", ","))

说明
`metrics(txt)` 里 `nums = [int(x) for x in NUM.findall(txt)]` 不限制坐标范围，而 `compare_bf16_w8a8.py` 会过滤 `<=1000`；两个脚本对同一份输出会得出不同的 `n`，对照时轻易对不上。另外 `segs` 的切分模式里 `<ref>.*?</ref>` 排在 `<ref>` 开标签前面，对未闭合的 `<ref>`（板端常见丢闭合）则无法剔除 ref 文本，导致 `persons` 进入 `ALPHA` 计数，`garbage` 偏商。建议与 `compare_bf16_w8a8.py` 共用一份解析实现，并在剔除时额外处理未闭合标签。
建议
def metrics(txt):
    nums = [int(x) for x in NUM.findall(txt) if int(x) <= 1000]  # 与 compare_bf16_w8a8.py 口径一致
71
警告
wevisone_vl_rknn/scripts/compare_cross_logits.py:20
`os.listdir(a.board)` 在目录不存在时直接抛 `FileNotFoundError`，而本脚本的输入依赖 `run_cross_ab_loop.sh` 逐步 pull 回来的产物（目录是脚本运行中途逐次创建的）；同时脚本是顶层可执行代码（不在 `main()` 里），一旦中途任何一步抛异常，已算出的 `out` 全部丢失（`json.dump` 在循环后才执行）。建议：① 先校验目录存在并给可读提示；② 把循环体包进函数并在异常路径上也落盘已完成的部分结果。
代码
第 10–30 行
10HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
11PROT = {152670: "<ref>", 152671: "</ref>", 152672: "<box>", 152673: "</box>",
12        152674: "<point>", 152675: "</point>", 152678: "<OBJ>", 11: ",",
13        151645: "EOS"}
14
15ap = argparse.ArgumentParser()
16ap.add_argument("--board", default=os.path.join(HERE, "data", "cross_ab"))
17ap.add_argument("--bf16-suf", default="", help="主机侧后缀（'' 或 _pen）")
18a = ap.parse_args()
19
20out = {}
21for f in sorted(os.listdir(a.board)):
22    if not f.startswith("step") or not f.endswith(".f32"):
23        continue
24    stem = f[:-4]                       # step00N
25    bp = os.path.join(a.board, f)
26    hp = os.path.join(a.board, f"bf16_{stem}{a.bf16_suf}.f32")
27    if not os.path.exists(hp):
28        print(f"skip {stem}: 主机侧缺 {os.path.basename(hp)}")
29        continue
30    b = np.fromfile(bp, dtype=np.float32)

说明
`os.listdir(a.board)` 在目录不存在时直接抛 `FileNotFoundError`，而本脚本的输入依赖 `run_cross_ab_loop.sh` 逐步 pull 回来的产物（目录是脚本运行中途逐次创建的）；同时脚本是顶层可执行代码（不在 `main()` 里），一旦中途任何一步抛异常，已算出的 `out` 全部丢失（`json.dump` 在循环后才执行）。建议：① 先校验目录存在并给可读提示；② 把循环体包进函数并在异常路径上也落盘已完成的部分结果。
建议
if not os.path.isdir(a.board):
    raise SystemExit(f"目录不存在: {a.board}（先跑 deploy/run_cross_ab_loop.sh 拉回 step*.f32）")
out = {}
72
警告
wevisone_vl_rknn/scripts/compare_cross_logits.py:22
文件名过滤仅用 `f.startswith("step")`，但 `dump_bf16_full_logits.py` 在 `--prefix w8a8seq_fp16` 等自定义前缀下产出的文件名形如 `w8a8_step000.f32`（不以 `step` 开头），会被静默跳过；而 `stem = f[:-4]` 直接削后缀，如果目录里有 `step000.f32.bak` 一类文件也不会报错。建议改用正则 `^step\d+\.f32$` 匹配并在跳过时计数。
代码
第 12–32 行
12        152674: "<point>", 152675: "</point>", 152678: "<OBJ>", 11: ",",
13        151645: "EOS"}
14
15ap = argparse.ArgumentParser()
16ap.add_argument("--board", default=os.path.join(HERE, "data", "cross_ab"))
17ap.add_argument("--bf16-suf", default="", help="主机侧后缀（'' 或 _pen）")
18a = ap.parse_args()
19
20out = {}
21for f in sorted(os.listdir(a.board)):
22    if not f.startswith("step") or not f.endswith(".f32"):
23        continue
24    stem = f[:-4]                       # step00N
25    bp = os.path.join(a.board, f)
26    hp = os.path.join(a.board, f"bf16_{stem}{a.bf16_suf}.f32")
27    if not os.path.exists(hp):
28        print(f"skip {stem}: 主机侧缺 {os.path.basename(hp)}")
29        continue
30    b = np.fromfile(bp, dtype=np.float32)
31    h = np.fromfile(hp, dtype=np.float32)
32    assert b.shape == h.shape, (b.shape, h.shape)

说明
文件名过滤仅用 `f.startswith("step")`，但 `dump_bf16_full_logits.py` 在 `--prefix w8a8seq_fp16` 等自定义前缀下产出的文件名形如 `w8a8_step000.f32`（不以 `step` 开头），会被静默跳过；而 `stem = f[:-4]` 直接削后缀，如果目录里有 `step000.f32.bak` 一类文件也不会报错。建议改用正则 `^step\d+\.f32$` 匹配并在跳过时计数。
建议
    if not re.fullmatch(r"step\d+\.f32", f):
        continue
73
警告
wevisone_vl_rknn/scripts/compare_cross_logits.py:17
脚本声明的默认对比对象是「板端 fp16 vs 主机 bf16」，但主机侧文件名固定拼为 `bf16_{stem}{suf}.f32`，而 `dump_bf16_full_logits.py` 的实际产物名由 `PREF = a.prefix or a.dtype` 决定，带 `--prefix` 时变成 `w8a8seq_bf16_stepNNN.f32`，本脚本没有任何参数可以传入这个自定义前缀（`--bf16-suf` 只能填 `_pen` 一类后缀）。结果同序列对照只能靠手工重命名文件，很容易把不同 teacher 序列的 logits 对到一起。建议把 `--bf16-pre` 也参
代码
第 7–27 行
 7import argparse, json, os
 8import numpy as np
 9
10HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
11PROT = {152670: "<ref>", 152671: "</ref>", 152672: "<box>", 152673: "</box>",
12        152674: "<point>", 152675: "</point>", 152678: "<OBJ>", 11: ",",
13        151645: "EOS"}
14
15ap = argparse.ArgumentParser()
16ap.add_argument("--board", default=os.path.join(HERE, "data", "cross_ab"))
17ap.add_argument("--bf16-suf", default="", help="主机侧后缀（'' 或 _pen）")
18a = ap.parse_args()
19
20out = {}
21for f in sorted(os.listdir(a.board)):
22    if not f.startswith("step") or not f.endswith(".f32"):
23        continue
24    stem = f[:-4]                       # step00N
25    bp = os.path.join(a.board, f)
26    hp = os.path.join(a.board, f"bf16_{stem}{a.bf16_suf}.f32")
27    if not os.path.exists(hp):

说明
脚本声明的默认对比对象是「板端 fp16 vs 主机 bf16」，但主机侧文件名固定拼为 `bf16_{stem}{suf}.f32`，而 `dump_bf16_full_logits.py` 的实际产物名由 `PREF = a.prefix or a.dtype` 决定，带 `--prefix` 时变成 `w8a8seq_bf16_stepNNN.f32`，本脚本没有任何参数可以传入这个自定义前缀（`--bf16-suf` 只能填 `_pen` 一类后缀）。结果同序列对照只能靠手工重命名文件，很容易把不同 teacher 序列的 logits 对到一起。建议把 `--bf16-pre` 也参数化。
建议
ap.add_argument("--bf16-pre", default="bf16", help="主机侧前缀（与 dump 脚本的 --prefix/dtype 一致）")
ap.add_argument("--bf16-suf", default="", help="主机侧后缀（'' 或 _pen）")
74
警告
wevisone_vl_rknn/scripts/compare_cross_logits.py:32
`assert b.shape == h.shape` 只能拦截长度不同，但不能拦截「同长度不同语义」：两个 dump 文件的词表大小不同（模型换代）时 shape 仍可能相等但内容错位；更重要的是 `assert` 在 `python -O` 下被剥离，后续 `b[tid]`/KL 计算会默默给出错误结果。请改用显式校验 + `sys.exit`。同理 `np.argpartition(b, -32)` 在 `b.size < 32` 时会抛 `ValueError`，建议先校验词表尺寸。
代码
第 22–42 行
22    if not f.startswith("step") or not f.endswith(".f32"):
23        continue
24    stem = f[:-4]                       # step00N
25    bp = os.path.join(a.board, f)
26    hp = os.path.join(a.board, f"bf16_{stem}{a.bf16_suf}.f32")
27    if not os.path.exists(hp):
28        print(f"skip {stem}: 主机侧缺 {os.path.basename(hp)}")
29        continue
30    b = np.fromfile(bp, dtype=np.float32)
31    h = np.fromfile(hp, dtype=np.float32)
32    assert b.shape == h.shape, (b.shape, h.shape)
33    cos = float(b @ h / (np.linalg.norm(b) * np.linalg.norm(h)))
34    ab, ah = int(b.argmax()), int(h.argmax())
35    tb = set(np.argpartition(b, -32)[-32:])
36    th = set(np.argpartition(h, -32)[-32:])
37    # KL(h||b) 在 top-1024 并集支撑上近似
38    idx = np.union1d(np.argpartition(h, -1024)[-1024:],
39                     np.argpartition(b, -1024)[-1024:])
40    lh = h[idx] - h[idx].max(); lh = np.exp(lh); lh /= lh.sum()
41    lb = b[idx] - b[idx].max(); lb = np.exp(lb); lb /= lb.sum()
42    kl = float((lh * np.log(lh / np.clip(lb, 1e-12, None))).sum())

说明
`assert b.shape == h.shape` 只能拦截长度不同，但不能拦截「同长度不同语义」：两个 dump 文件的词表大小不同（模型换代）时 shape 仍可能相等但内容错位；更重要的是 `assert` 在 `python -O` 下被剥离，后续 `b[tid]`/KL 计算会默默给出错误结果。请改用显式校验 + `sys.exit`。同理 `np.argpartition(b, -32)` 在 `b.size < 32` 时会抛 `ValueError`，建议先校验词表尺寸。
建议
    if b.shape != h.shape or b.size < 1024:
        print(f"skip {stem}: 形状/长度异常 b={b.shape} h={h.shape}")
        continue
75
警告
wevisone_vl_rknn/scripts/compare_cross_logits.py:42
`np.clip(lb, 1e-12, None)` 对板侧概率做下限，但未对 `lh` 做下限，`lh` 极小时 `np.log(lh/lb)` 仍会产生接近 -inf 的项；更关键的是 `lh` 在 top-1024 并集上归一化，如果 `h` 与 `b` 的 top-1024 几乎不相交（prefill 分叉场景正好如此），两个归一化分布已不可比，KL 会估得很高，与文档里记录的 KL=5.19 一类数值对应。建议在输出里同时打印 `len(idx)` 与 `h/b` 各自 top-1024 的交集大小，便于判读 KL 可信度。
代码
第 32–52 行
32    assert b.shape == h.shape, (b.shape, h.shape)
33    cos = float(b @ h / (np.linalg.norm(b) * np.linalg.norm(h)))
34    ab, ah = int(b.argmax()), int(h.argmax())
35    tb = set(np.argpartition(b, -32)[-32:])
36    th = set(np.argpartition(h, -32)[-32:])
37    # KL(h||b) 在 top-1024 并集支撑上近似
38    idx = np.union1d(np.argpartition(h, -1024)[-1024:],
39                     np.argpartition(b, -1024)[-1024:])
40    lh = h[idx] - h[idx].max(); lh = np.exp(lh); lh /= lh.sum()
41    lb = b[idx] - b[idx].max(); lb = np.exp(lb); lb /= lb.sum()
42    kl = float((lh * np.log(lh / np.clip(lb, 1e-12, None))).sum())
43    rec = {"cos": round(cos, 6), "argmax_board": ab, "argmax_bf16": ah,
44           "top32_overlap": len(tb & th), "KL": round(kl, 6),
45           "maxabs": round(float(np.abs(b - h).max()), 4),
46           "rmse": round(float(np.sqrt(((b - h) ** 2).mean())), 4), "prot": {}}
47    for tid, name in PROT.items():
48        rec["prot"][name] = {"board": round(float(b[tid]), 3),
49                             "bf16": round(float(h[tid]), 3),
50                             "rank_board": int((b > b[tid]).sum()),
51                             "rank_bf16": int((h > h[tid]).sum())}
52    out[stem] = rec

说明
`np.clip(lb, 1e-12, None)` 对板侧概率做下限，但未对 `lh` 做下限，`lh` 极小时 `np.log(lh/lb)` 仍会产生接近 -inf 的项；更关键的是 `lh` 在 top-1024 并集上归一化，如果 `h` 与 `b` 的 top-1024 几乎不相交（prefill 分叉场景正好如此），两个归一化分布已不可比，KL 会估得很高，与文档里记录的 KL=5.19 一类数值对应。建议在输出里同时打印 `len(idx)` 与 `h/b` 各自 top-1024 的交集大小，便于判读 KL 可信度。
建议
    kl = float((lh * np.log(np.clip(lh, 1e-12, None) / np.clip(lb, 1e-12, None))).sum())
76
警告
wevisone_vl_rknn/scripts/compare_cross_logits.py:11
`rec["prot"]` 硬编码的协议 token id（包括 `152678: "<OBJ>"`）与 `rkllm_constrained_probe.py` 的 `DEF_IDS` 一整套重复；而 `dump_protocol_ids.py` 已经会产出 `data/protocol_ids.json`。三处硬编码一旦模型换代就默默错位（本脚本会打印出完整的数值表，很难看出 id 对错了）。建议从 `protocol_ids.json` 加载，仅在文件缺失时回退硬编码并告警。
代码
第 1–21 行
 1#!/usr/bin/env python3
 2"""交叉余弦对账：板端 fp16 .rkllm GET_LOGITS 全量 logits  vs  主机 bf16 同前缀 logits。
 3逐行（step0..N）算：余弦 / argmax 一致性 / top-k 重合 / KL(bf16||board) / 协议 token 名次与差值。
 4用法：
 5  python3 scripts/compare_cross_logits.py --prefix board_dir/bf16_step  # 自动配对 stepNNN
 6"""
 7import argparse, json, os
 8import numpy as np
 9
10HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
11PROT = {152670: "<ref>", 152671: "</ref>", 152672: "<box>", 152673: "</box>",
12        152674: "<point>", 152675: "</point>", 152678: "<OBJ>", 11: ",",
13        151645: "EOS"}
14
15ap = argparse.ArgumentParser()
16ap.add_argument("--board", default=os.path.join(HERE, "data", "cross_ab"))
17ap.add_argument("--bf16-suf", default="", help="主机侧后缀（'' 或 _pen）")
18a = ap.parse_args()
19
20out = {}
21for f in sorted(os.listdir(a.board)):

说明
`rec["prot"]` 硬编码的协议 token id（包括 `152678: "<OBJ>"`）与 `rkllm_constrained_probe.py` 的 `DEF_IDS` 一整套重复；而 `dump_protocol_ids.py` 已经会产出 `data/protocol_ids.json`。三处硬编码一旦模型换代就默默错位（本脚本会打印出完整的数值表，很难看出 id 对错了）。建议从 `protocol_ids.json` 加载，仅在文件缺失时回退硬编码并告警。
建议
PROT = {152670: "<ref>", 152671: "</ref>", 152672: "<box>", 152673: "</box>",
        152674: "<point>", 152675: "</point>", 152678: "<OBJ>", 11: ",",
        151645: "EOS"}
_ids_path = os.path.join(HERE, "data", "protocol_ids.json")
if os.path.exists(_ids_path):
    _raw = json.load(open(_ids_path))
    PROT = {v[0] if isinstance(v, list) else v: k for k, v in _raw.items()
            if not k.startswith("_") and isinstance(v, list) and len(v) == 1}
77
警告
wevisone_vl_rknn/scripts/compare_vision_sim.py:35
余弦分母未做零范数保护：任一侧输出全零（量化塔退化、dump 截断成空文件时很常见）就会得到 `nan`/`inf` 并直接打印成 `cosine: nan`，脚本仍以退出码 0 结束，容易把「输出塌成零」误读成「对拍通过」。同一行 `rel` 用 `+1e-9` 兜了分母，这里口径应保持一致。建议加范数下限判定并显式 FAIL。
代码
第 25–41 行
25assert rk.load_onnx(ONNX, inputs=["pixel", "grid_thw"],
26                    input_size_list=[[1, 3, H, W], [1, 3]],
27                    input_initial_val=[None, grid]) == 0
28assert rk.build(do_quantization=False) == 0
29o_npu = np.array(rk.inference(inputs=[pixel, grid])[0]).astype(np.float32)
30rk.release_runtime()
31
32assert o_ref.shape == o_npu.shape, (o_ref.shape, o_npu.shape)
33d = np.abs(o_ref - o_npu)
34rel = d.max() / (np.abs(o_ref).max() + 1e-9)
35cos = (o_ref.ravel() @ o_npu.ravel()) / (np.linalg.norm(o_ref) * np.linalg.norm(o_npu))
36print(f"shape        : {o_ref.shape}")
37print(f"max|Δ|       : {d.max():.5f}")
38print(f"max abs ref  : {np.abs(o_ref).max():.3f}   max abs npu: {np.abs(o_npu).max():.3f}")
39print(f"rel max|Δ|   : {rel*100:.2f}%")
40print(f"cosine       : {cos:.6f}")
41print(f"mean|Δ|      : {d.mean():.6f}")

说明
余弦分母未做零范数保护：任一侧输出全零（量化塔退化、dump 截断成空文件时很常见）就会得到 `nan`/`inf` 并直接打印成 `cosine: nan`，脚本仍以退出码 0 结束，容易把「输出塌成零」误读成「对拍通过」。同一行 `rel` 用 `+1e-9` 兜了分母，这里口径应保持一致。建议加范数下限判定并显式 FAIL。
建议
nrm = np.linalg.norm(o_ref) * np.linalg.norm(o_npu)
assert nrm > 1e-12, f"degenerate output, norms ref={np.linalg.norm(o_ref)} npu={np.linalg.norm(o_npu)}"
cos = (o_ref.ravel() @ o_npu.ravel()) / nrm
78
警告
wevisone_vl_rknn/scripts/deploy/find_board.py:21
本脚本把板端口令 `pi/pi` 以明文硬编码提交入库，并同时关闭 host-key 校验（`StrictHostKeyChecking=no` + `UserKnownHostsFile=/dev/null`），批量网段探测时无法发现中间人。与既有 `ssh_pi.py`/`scp_pi.py`（同样硬编码）风格一致，但这不代表可以接受：口令泄露即等于部署机（含线上服务）root 级可用。建议至少改从环境变量/`~/.netrc`/ssh key 读取，并在 README 里显式标注这是内网调试机的临时口令。
代码
第 11–31 行
11    CAND = r.stdout.split()
12
13def probe(ip):
14    cmd = (f"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
15           f"-o ConnectTimeout=5 -o PreferredAuthentications=password "
16           f"-o PubkeyAuthentication=no pi@{ip} "
17           f"'uname -m; hostname; ls -d /home/web_vllm_rknn 2>/dev/null'")
18    sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)
19    i = sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT])
20    if i == 0:
21        sp.sendline("pi")
22        sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
23    out = (sp.before or "").strip()
24    sp.close()
25    return out
26
27hits = []
28for ip in CAND:
29    out = probe(ip)
30    low = out.lower()
31    if "aarch64" in out or "web_vllm_rknn" in out:

说明
本脚本把板端口令 `pi/pi` 以明文硬编码提交入库，并同时关闭 host-key 校验（`StrictHostKeyChecking=no` + `UserKnownHostsFile=/dev/null`），批量网段探测时无法发现中间人。与既有 `ssh_pi.py`/`scp_pi.py`（同样硬编码）风格一致，但这不代表可以接受：口令泄露即等于部署机（含线上服务）root 级可用。建议至少改从环境变量/`~/.netrc`/ssh key 读取，并在 README 里显式标注这是内网调试机的临时口令。
建议
        sp.sendline(os.environ.get("BOARD_PASSWD", getpass.getpass("board passwd: ")))
79
警告
wevisone_vl_rknn/scripts/deploy/find_board.py:27
与同批 `find_board.py` 一样，本脚本对整 /24 网段做主动探测（`seq 1 254` 并行 ping）后对每个存活 IP 发起 SSH 登录，并对所有响应打开 `StrictHostKeyChecking=no` + `UserKnownHostsFile=/dev/null`（第 14-15 行）——完全关闭主机密钥校验，在共享内网里等于放弃了对中间人/ARP 欺骗的防护，而登录之后的 `probe(ip)` 输出会直接被当作“候选部署机”使用（第 31-33 行）。
代码
第 17–37 行
17           f"'uname -m; hostname; ls -d /home/web_vllm_rknn 2>/dev/null'")
18    sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)
19    i = sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT])
20    if i == 0:
21        sp.sendline("pi")
22        sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
23    out = (sp.before or "").strip()
24    sp.close()
25    return out
26
27hits = []
28for ip in CAND:
29    out = probe(ip)
30    low = out.lower()
31    if "aarch64" in out or "web_vllm_rknn" in out:
32        hits.append((ip, out))
33        print(f"*** 候选命中 {ip}: {out}")
34    elif "denied" in low:
35        print(f"{ip}: 密码不对")
36    elif out:
37        print(f"{ip}: {out[:100]}")

说明
与同批 `find_board.py` 一样，本脚本对整 /24 网段做主动探测（`seq 1 254` 并行 ping）后对每个存活 IP 发起 SSH 登录，并对所有响应打开 `StrictHostKeyChecking=no` + `UserKnownHostsFile=/dev/null`（第 14-15 行）——完全关闭主机密钥校验，在共享内网里等于放弃了对中间人/ARP 欺骗的防护，而登录之后的 `probe(ip)` 输出会直接被当作“候选部署机”使用（第 31-33 行）。
另外两个实现层面的问题：
• `probe()` 只 `expect` 一次 `Password:`，`sp.before` 只包含密码提示之前的输出，`uname -m` / `hostname` 实际落在 after 里，命中判定完整依赖 `web_vllm_rknn` 目录是否存在（第 31 行的 `"aarch64" in out` 基本不会成立），判定条件易误报漏报；
• `sp.close()` 未 `close(force=True)`/等待回收，并发场景下会留僵尸 ssh 进程；子进程也没有超时外的 `kill` 兜底（`timeout=12` 后 `expect` 抛 `TIMEOUT` 会直接抛出，整个扫描循环中断）。
建议：限定扫描范围（只扫已知网段/从配置文件读候选 IP）、改用密钥登录、失败时 `sp.expect` 上 `TIMEOUT` 后显式 `sp.close(force=True)` 并 `continue`。
80
警告
wevisone_vl_rknn/scripts/deploy/find_board.py:8
`shell=True` 里用 `{}` 直接拼接 `seq | xargs` 命令：本例 IP 前缀是常量，暂无注入风险；但 `timeout=120` 一超时会抛 `subprocess.TimeoutExpired` 直接抛穿进程（无 try），无 ping 权限（非 root / 无 CAP_NET_RAW）时 `ping -c1` 会全部失败导致 CAND 为空，脚本会直接输出「未找到」而给不出真正原因。建议捕获 TimeoutExpired/PermissionError 并区分提示“无 ICMP 权限，请手动传 IP”。
代码
第 1–18 行
 1#!/usr/bin/env python3
 2"""板子失联时用：扫给定 IP 列表，找 pi/pi 可登录且是 aarch64 / 有 /home/web_vllm_rknn 的机器。
 3用法: python3 find_board.py [ip.ip.ip.ip ...]（缺省扫 10.8.18.0/24 里 ping 通的）"""
 4import sys, pexpect, subprocess
 5
 6CAND = sys.argv[1:]
 7if not CAND:
 8    r = subprocess.run(
 9        "seq 1 254 | xargs -P64 -I{} sh -c 'ping -c1 -W1 -w2 10.8.18.{} >/dev/null 2>&1 && echo 10.8.18.{}'",
10        shell=True, capture_output=True, text=True, timeout=120)
11    CAND = r.stdout.split()
12
13def probe(ip):
14    cmd = (f"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
15           f"-o ConnectTimeout=5 -o PreferredAuthentications=password "
16           f"-o PubkeyAuthentication=no pi@{ip} "
17           f"'uname -m; hostname; ls -d /home/web_vllm_rknn 2>/dev/null'")
18    sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)

说明
`shell=True` 里用 `{}` 直接拼接 `seq | xargs` 命令：本例 IP 前缀是常量，暂无注入风险；但 `timeout=120` 一超时会抛 `subprocess.TimeoutExpired` 直接抛穿进程（无 try），无 ping 权限（非 root / 无 CAP_NET_RAW）时 `ping -c1` 会全部失败导致 CAND 为空，脚本会直接输出「未找到」而给不出真正原因。建议捕获 TimeoutExpired/PermissionError 并区分提示“无 ICMP 权限，请手动传 IP”。
建议
try:
    r = subprocess.run(
        "seq 1 254 | xargs -P64 -I{} sh -c 'ping -c1 -W1 -w2 10.8.18.{} >/dev/null 2>&1 && echo 10.8.18.{}'",
        shell=True, capture_output=True, text=True, timeout=120)
except subprocess.TimeoutExpired:
    sys.exit("ping 扇描超时，请手动传入 IP：python3 find_board.py <ip> ...")
CAND = r.stdout.split()
if not CAND:
    sys.exit("/24 内 ping 不通：无 ICMP 权限？或板子在其他网段，请手动传 IP")
81
警告
wevisone_vl_rknn/scripts/deploy/find_board.py:27
`find_board.py` 的命中判定与预期不符：`probe()` 只用 `expect([r"[Pp]assword:", EOF, TIMEOUT])` 取了一次 `sp.before`（即密码提示**之前**的输出），密码发送后的 `expect` 结果未读 `before`/`after`，所以远端 `uname -m` / `hostname` / `ls -d /home/web_vllm_rknn` 的实际回显基本不在这个循环的判定字符串里。
代码
第 17–37 行
17           f"'uname -m; hostname; ls -d /home/web_vllm_rknn 2>/dev/null'")
18    sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)
19    i = sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT])
20    if i == 0:
21        sp.sendline("pi")
22        sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
23    out = (sp.before or "").strip()
24    sp.close()
25    return out
26
27hits = []
28for ip in CAND:
29    out = probe(ip)
30    low = out.lower()
31    if "aarch64" in out or "web_vllm_rknn" in out:
32        hits.append((ip, out))
33        print(f"*** 候选命中 {ip}: {out}")
34    elif "denied" in low:
35        print(f"{ip}: 密码不对")
36    elif out:
37        print(f"{ip}: {out[:100]}")

说明
`find_board.py` 的命中判定与预期不符：`probe()` 只用 `expect([r"[Pp]assword:", EOF, TIMEOUT])` 取了一次 `sp.before`（即密码提示**之前**的输出），密码发送后的 `expect` 结果未读 `before`/`after`，所以远端 `uname -m` / `hostname` / `ls -d /home/web_vllm_rknn` 的实际回显基本不在这个循环的判定字符串里。
后果：第 31 行 `if "aarch64" in out or "web_vllm_rknn" in out` 几乎永远不成立（只会拿到 banner 或空串），脚本最后打印“板子大概率关机/死机/在别的网段”，把一次成功的扫描误报成“找不到”，反而误导排障（把在线的板子判死、去改 IP/重刷）。另外若目标机配置成 keyboard-interactive 之外的提示措辞（如 `Enter password:` 已匹配，但 `Password for pi@...:` 也匹配，而部分系统会先回显 `Permission denied (publickey,password)` 后直接 EOF），也会被归入“密码不对”误判。
建议：密码发送后再取一次完整输出并统一累积：
```python
sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)
if sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT]) == 0:
sp.sendline(PASS)
sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
out = (sp.before or "") # 已在密码后，包含命令回显
sp.expect(pexpect.EOF, timeout=5) # 可选：等收完
sp.close(force=True)
```
82
警告
wevisone_vl_rknn/scripts/deploy/run_constrained_probe_board.sh:25
`cd "$(dirname "$0")/.."` 后直接用相对路径 `bash start_svc_board.sh`：本仓其他同类 runner（run_wevisone_smoke_board.sh:33、run_cross_ab_loop.sh:28）都写绝对路径 `/home/web_vllm_rknn/start_svc_board.sh`，此处一旦脚本被放到 `$T` 之外执行或目录层级有变动就会静默找不到文件；而脚本 `set -uo pipefail`（无 -e），启动失败不会报错退出，最终结果是线上服务被 pkill 后没能拉起，服务默默下线。建议改绝对路径并校验退出码。
说明
`cd "$(dirname "$0")/.."` 后直接用相对路径 `bash start_svc_board.sh`：本仓其他同类 runner（run_wevisone_smoke_board.sh:33、run_cross_ab_loop.sh:28）都写绝对路径 `/home/web_vllm_rknn/start_svc_board.sh`，此处一旦脚本被放到 `$T` 之外执行或目录层级有变动就会静默找不到文件；而脚本 `set -uo pipefail`（无 -e），启动失败不会报错退出，最终结果是线上服务被 pkill 后没能拉起，服务默默下线。建议改绝对路径并校验退出码。
建议
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo "DONE rc=$RC out=$OUT"
83
警告
wevisone_vl_rknn/scripts/deploy/run_cross_ab_dump_board.sh:2
注释里的板盘假设与事实不符：全词表 f32 = 152680×4B ≈ 0.61MB/步（test.md 12-21 已正式勘误为「610MB/步」是笔误），根本不存在「板盘装不下 4 步全 dump」的限制。据此设计的「主机循环 S=0..4 逐步调用 + pull + 板删」流水把一次 probe 拆成 5 次板端 `rkllm_init`（每次加载 fp16/w8a8 塔数十秒），并把线上服务多轮置于停止状态，成本远超必要——直接 `--dump-steps 0,1,2,3,4` 一次跑完再批量拉取即可。
代码
第 1–12 行
 1#!/bin/bash
 2# 交叉余弦板端侧：fp16 .rkllm GET_LOGITS dump 单步全量 logits（610MB/步）。
 3# 板盘装不下 4 步全 dump（w8a8 保留、fp16 4.1G 在场），故一次只 dump 一步：
 4# 主机循环 S=0..4 调本脚本 → pull step00S.f32 → 板删该文件 → 下一步。
 5# env SKIP_SVC=1：不 pkill/重启线上服务（主机循环自行管理，避免 5 次重启）。
 6# 用法：run_cross_ab_dump_board.sh <key> <dump-step>
 7set -uo pipefail
 8T=/home/pi/wevisone_test
 9KEY="${1:?usage: $0 <key> <dump-step>}"
10DUMP="${2:?usage: $0 <key> <dump-step>}"
11MODEL="${MODEL:-$T/wevisone-vl-2b_fp16_rk3588.rkllm}"
12OUT="$T/probe_out/cross_${KEY}_fp16"

说明
注释里的板盘假设与事实不符：全词表 f32 = 152680×4B ≈ 0.61MB/步（test.md 12-21 已正式勘误为「610MB/步」是笔误），根本不存在「板盘装不下 4 步全 dump」的限制。据此设计的「主机循环 S=0..4 逐步调用 + pull + 板删」流水把一次 probe 拆成 5 次板端 `rkllm_init`（每次加载 fp16/w8a8 塔数十秒），并把线上服务多轮置于停止状态，成本远超必要——直接 `--dump-steps 0,1,2,3,4` 一次跑完再批量拉取即可。
建议
# 交叉余弦板端侧：fp16 .rkllm GET_LOGITS dump 全量 logits（152680×4B ≈ 0.61MB/步）。
# 单次运行即可用 --dump-steps 0,1,2,3,4 全 dump，无需逐步重启；本脚本保留 <dump-step>
# 参数仅为兼容旧流水（见 run_cross_ab_loop.sh），新用法建议一次传逗号列表。
84
警告
wevisone_vl_rknn/scripts/deploy/run_cross_ab_dump_board.sh:16
`SKIP_SVC=1` 时脚本既不 pkill 也不重启线上服务，但结尾仍打印 `DONE rc=$RC`，与默认路径输出完全一致；调用方（run_cross_ab_loop.sh）无法区分「已确认服务在线」与「服务可能被上一轮 pkill 后没人拉起」。更关键的是：本脚本自身没有 NPU 互斥保护（同目录 run_wevisone_*_board.sh 都有 `flock -n 9`），在 SKIP_SVC 模式下若线上服务仍在跑，会直接与其并发抢占 NPU/内存，触发 test.md 记录的 OOM 整机假死。建议 SKIP_SVC 分支加一次服务存活探测（pgrep -x web_vl
代码
第 6–26 行
 6# 用法：run_cross_ab_dump_board.sh <key> <dump-step>
 7set -uo pipefail
 8T=/home/pi/wevisone_test
 9KEY="${1:?usage: $0 <key> <dump-step>}"
10DUMP="${2:?usage: $0 <key> <dump-step>}"
11MODEL="${MODEL:-$T/wevisone-vl-2b_fp16_rk3588.rkllm}"
12OUT="$T/probe_out/cross_${KEY}_fp16"
13LOG="$OUT/console_${DUMP}.log"
14mkdir -p "$OUT"
15
16if [ "${SKIP_SVC:-0}" != 1 ]; then
17  pkill -x web_vllm_rknn || true
18  sleep 3
19fi
20
21cd /home/web_vllm_rknn
22export LD_LIBRARY_PATH="$PWD/lib:${LD_LIBRARY_PATH:-}"
23python3 -u "$T/rkllm_logit_probe.py" \
24  --model "$MODEL" \
25  --emb "$T/probe_emb/${KEY}.f32" \
26  --outdir "$OUT" \

说明
`SKIP_SVC=1` 时脚本既不 pkill 也不重启线上服务，但结尾仍打印 `DONE rc=$RC`，与默认路径输出完全一致；调用方（run_cross_ab_loop.sh）无法区分「已确认服务在线」与「服务可能被上一轮 pkill 后没人拉起」。更关键的是：本脚本自身没有 NPU 互斥保护（同目录 run_wevisone_*_board.sh 都有 `flock -n 9`），在 SKIP_SVC 模式下若线上服务仍在跑，会直接与其并发抢占 NPU/内存，触发 test.md 记录的 OOM 整机假死。建议 SKIP_SVC 分支加一次服务存活探测（pgrep -x web_vllm_rknn）并在输出里区分标注，同时补上 flock 保护。
建议
if [ "${SKIP_SVC:-0}" != 1 ]; then
  pkill -x web_vllm_rknn || true
  sleep 3
elif pgrep -x web_vllm_rknn >/dev/null; then
  echo "WARN: SKIP_SVC=1 但线上服务仍在跑，NPU/内存争用会 OOM" >&2
fi
85
警告
wevisone_vl_rknn/scripts/deploy/run_cross_ab_loop.sh:20
`step00${S}` 把步数硬编码成 3 位零填充：一旦把 steps 传到 10 及以上，板端 probe 写的是 `step010.f32`（`step{n:03d}`），而这里拼出的是 `step0010.f32`，pull 会静默拉到不存在的路径，脚本在此 exit 1 但提示只是「pull 失败」，排查方向容易跑偏。建议用 `printf 'step%03d' "$S"` 生成文件名，并把 steps 限定在 0-9 或直接拒绝越界输入。
代码
第 10–29 行
10
11echo "== 拉板端 runner =="
12python3 "$HERE/scp_pi.py" push --dest /home/pi/wevisone_test/ "$HERE/run_cross_ab_dump_board.sh"
13
14# 先停服务一次，之后 SKIP_SVC=1 逐步跑
15python3 "$HERE/ssh_pi.py" "pkill -x web_vllm_rknn || true; sleep 2; true" >/dev/null 2>&1 || true
16
17for S in $STEPS; do
18  echo "== board dump step $S =="
19  python3 "$HERE/ssh_pi.py" "SKIP_SVC=1 bash /home/pi/wevisone_test/run_cross_ab_dump_board.sh $KEY $S" 2>&1 | tail -4
20  python3 "$HERE/scp_pi.py" pull "/home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/step00${S}.f32" --dest "$OUT" || { echo "pull step$S 失败"; exit 1; }
21  python3 "$HERE/ssh_pi.py" "rm -f /home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/step00${S}.f32" >/dev/null 2>&1
22  ls -la "$OUT/step00${S}.f32"
23done
24
25echo "== 拉 steps.jsonl =="
26python3 "$HERE/scp_pi.py" pull "/home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/steps.jsonl" --dest "$OUT/board_steps" || true
27echo "== 重启线上服务 =="
28python3 "$HERE/ssh_pi.py" "bash /home/web_vllm_rknn/start_svc_board.sh" 2>&1 | tail -1 || true
29echo LOOP_DONE

说明
`step00${S}` 把步数硬编码成 3 位零填充：一旦把 steps 传到 10 及以上，板端 probe 写的是 `step010.f32`（`step{n:03d}`），而这里拼出的是 `step0010.f32`，pull 会静默拉到不存在的路径，脚本在此 exit 1 但提示只是「pull 失败」，排查方向容易跑偏。建议用 `printf 'step%03d' "$S"` 生成文件名，并把 steps 限定在 0-9 或直接拒绝越界输入。
建议
  F="step$(printf '%03d' "$S").f32"
  python3 "$HERE/scp_pi.py" pull "/home/pi/wevisone_test/probe_out/cross_${KEY}_fp16/mode2/$F" --dest "$OUT" || { echo "pull $F 失败"; exit 1; }
86
警告
wevisone_vl_rknn/scripts/deploy/run_logit_probe_board.sh:25
与 run_constrained_probe_board.sh 同型问题：`bash start_svc_board.sh` 依赖上一行 `cd /home/web_vllm_rknn` 的副作用（跨目录隐式约定，其他 runner 均用绝对路径），且 `set -uo pipefail` 下启动失败不蹟退出码——探针把线上服务 pkill 后若拉起失败，脚本仍会打印 `DONE rc=…`，服务默默下线。建议用绝对路径并显式判定退出码。
说明
与 run_constrained_probe_board.sh 同型问题：`bash start_svc_board.sh` 依赖上一行 `cd /home/web_vllm_rknn` 的副作用（跨目录隐式约定，其他 runner 均用绝对路径），且 `set -uo pipefail` 下启动失败不蹟退出码——探针把线上服务 pkill 后若拉起失败，脚本仍会打印 `DONE rc=…`，服务默默下线。建议用绝对路径并显式判定退出码。
建议
flock -u 9 2>/dev/null || true
bash /home/web_vllm_rknn/start_svc_board.sh || echo "WARN: start_svc_board.sh 拉起失败，线上服务未恢复" >&2
echo "DONE rc=$RC log=$LOG"
87
警告
wevisone_vl_rknn/scripts/deploy/run_prompt_ab2_board.sh:8
异常退出时线上服务不会被拉起：脚本开头 `pkill -x web_vllm_rknn` 停服，但恢复动作只写在脚本末尾。`set -uo pipefail` 下，一旦 `cd /home/web_vllm_rknn` 失败、`$T` 目录不存在（`: > "$L"` 直接报错退出）、或被 Ctrl-C/kill 打断，都会跳过最后的 `bash start_svc_board.sh`，板子长期停在「服务已死」状态且无任何提示。建议加 `trap` 兜底，例如 `trap 'flock -u 9 2>/dev/null; bash /home/web_vllm_rknn/start_svc_b
说明
异常退出时线上服务不会被拉起：脚本开头 `pkill -x web_vllm_rknn` 停服，但恢复动作只写在脚本末尾。`set -uo pipefail` 下，一旦 `cd /home/web_vllm_rknn` 失败、`$T` 目录不存在（`: > "$L"` 直接报错退出）、或被 Ctrl-C/kill 打断，都会跳过最后的 `bash start_svc_board.sh`，板子长期停在「服务已死」状态且无任何提示。建议加 `trap` 兜底，例如 `trap 'flock -u 9 2>/dev/null; bash /home/web_vllm_rknn/start_svc_board.sh' EXIT`（run_prompt_ab_board.sh / run_wevisone_full_board.sh / run_wevisone_fp16_board.sh / run_wevisone_penalty_sweep.sh / run_wevisone_ab_board.sh / run_wevisone_smoke_board.sh 同样问题）。
建议
trap 'flock -u 9 2>/dev/null; bash /home/web_vllm_rknn/start_svc_board.sh' EXIT
pkill -x web_vllm_rknn || true
sleep 3
cd /home/web_vllm_rknn || exit 1
88
警告
wevisone_vl_rknn/scripts/deploy/run_prompt_ab2_board.sh:21
`F` 未做空值/多值校验：若 `full_imgs/` 下没有 `${img}_debug_*.jpg`，`ls` 走 stderr（被丢弃）后 `F` 为空，`--image ""` 会让 bench_models 落到 `collect_images("")` 分支，用 1280x720 合成图跑完一整轮；结果行照样写进 `prompt_ab2.txt`，看上去是 18/18 满额完成，实际全部是无效样本，直接污染 P3 组 A/B 结论。多匹配时 `F` 含换行同样会让 `--image` 收到错误参数。建议加 `[ -n "$F" ] && [ -f "$F" ] || { echo
说明
`F` 未做空值/多值校验：若 `full_imgs/` 下没有 `${img}_debug_*.jpg`，`ls` 走 stderr（被丢弃）后 `F` 为空，`--image ""` 会让 bench_models 落到 `collect_images("")` 分支，用 1280x720 合成图跑完一整轮；结果行照样写进 `prompt_ab2.txt`，看上去是 18/18 满额完成，实际全部是无效样本，直接污染 P3 组 A/B 结论。多匹配时 `F` 含换行同样会让 `--image` 收到错误参数。建议加 `[ -n "$F" ] && [ -f "$F" ] || { echo "[$img] 缺图，跳过" >> "$L"; continue; }`。
建议
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg 2>/dev/null | head -1)
  [ -n "$F" ] || { echo "[$img] 缺 ${img}_debug_*.jpg，跳过" >> "$L"; continue; }
89
警告
wevisone_vl_rknn/scripts/deploy/run_prompt_ab_board.sh:18
同上：`F` 未校验存在性，缺图时静默退化为合成图并在日志里留下看似正常的结果行。另外此处 `grep 末次输出` 无匹配时（模型零输出/bench 崩溃，stderr 已被 `2>/dev/null` 吞掉）会让 `$(...)` 返回非零，后续 `echo` 虽继续执行，但这条 prompt 的真实失败原因完全不可见。建议同时校验文件与 bench 退出码。
说明
同上：`F` 未校验存在性，缺图时静默退化为合成图并在日志里留下看似正常的结果行。另外此处 `grep 末次输出` 无匹配时（模型零输出/bench 崩溃，stderr 已被 `2>/dev/null` 吞掉）会让 `$(...)` 返回非零，后续 `echo` 虽继续执行，但这条 prompt 的真实失败原因完全不可见。建议同时校验文件与 bench 退出码。
建议
  F=$(ls "$T"/full_imgs/${img}_debug_*.jpg 2>/dev/null | head -1)
  [ -n "$F" ] || { echo "[$img] 缺 ${img}_debug_*.jpg，跳过" >> "$L"; continue; }
90
警告
wevisone_vl_rknn/scripts/deploy/run_wevisone_ab_board.sh:37
`echo "AB done rc=$?"` 取到的是 `bash $PWD/start_svc_board.sh` 的退出码，而不是 A/B 主循环的退出码；结合 `set -uo pipefail`，任一 `run_one` 里 `grep` 无匹配（模型零输出）都会让该轮静默丢数据，而脚本最终却报「成功」。建议在循环结束后立即 `RC=$?` 之前先记录 `RC=$?`（或直接 `RC=0; for ... || RC=1`），并用 `flock -u 9; bash "$PWD/start_svc_board.sh"; echo "AB done rc=$RC"`。同时建议把 star
说明
`echo "AB done rc=$?"` 取到的是 `bash $PWD/start_svc_board.sh` 的退出码，而不是 A/B 主循环的退出码；结合 `set -uo pipefail`，任一 `run_one` 里 `grep` 无匹配（模型零输出）都会让该轮静默丢数据，而脚本最终却报「成功」。建议在循环结束后立即 `RC=$?` 之前先记录 `RC=$?`（或直接 `RC=0; for ... || RC=1`），并用 `flock -u 9; bash "$PWD/start_svc_board.sh"; echo "AB done rc=$RC"`。同时建议把 start_svc 的绝对路径写全（`/home/web_vllm_rknn/start_svc_board.sh`），与 run_wevisone_smoke_board.sh 保持一致。
建议
flock -u 9   # 释放锁再拉起服务，否则新服务继承 fd9、下次 bench 又被自己挡
bash /home/web_vllm_rknn/start_svc_board.sh
echo "AB done rc=$RC ; results in $OUTD"
91
警告
wevisone_vl_rknn/scripts/deploy/run_wevisone_ab_board.sh:19
`run_one` 里的 `grep -E "末次输出|单帧生成"` 在 bench_models 失败时会命中 0 行：bench_models 的模型加载/`单帧生成` 统计只在 bench_vlm 正常走完时才打印，而 `require_file`/`VlmDescriber 初始化失败`/`--image 指定的路径下没有可用图像` 这些错误全走 stderr，却被 `2>/dev/null` 丢弃。叠加 `set -uo pipefail`，该次 `run_one` 静默产出空行，A/B 结果里少一条却没有任何失败痕迹（配合下一条 rc 取值问题，最终还会报「成功」）。建议去掉 `2
说明
`run_one` 里的 `grep -E "末次输出|单帧生成"` 在 bench_models 失败时会命中 0 行：bench_models 的模型加载/`单帧生成` 统计只在 bench_vlm 正常走完时才打印，而 `require_file`/`VlmDescriber 初始化失败`/`--image 指定的路径下没有可用图像` 这些错误全走 stderr，却被 `2>/dev/null` 丢弃。叠加 `set -uo pipefail`，该次 `run_one` 静默产出空行，A/B 结果里少一条却没有任何失败痕迹（配合下一条 rc 取值问题，最终还会报「成功」）。建议去掉 `2>/dev/null` 改为 `2>>"$OUTD/${1}.err"`，并在 `run_one` 内校验 bench 退出码/输出非空。
建议
run_one () {  # $1=tag $2=vision $3=rkllm $4=img
  # 注：stderr 单独留档，避免 bench_models 加载失败时被 2>/dev/null 吞掉、静默丢样本
92
警告
wevisone_vl_rknn/scripts/deploy/run_wevisone_ab_board.sh:32
目录不存在或无 jpg 时，glob 会保留字面量 `/home/pi/wevisone_test/ab_imgs/*.jpg` 并被当作单个图片路径喂给 `--image`；bench_models 对该路径 `load_image_file` 失败后抛异常、由 main 打印「图像输入失败」并 `return 1`，即整轮 A/B 一条记录都没写出就结束，但脚本仍会继续拉起服务。建议加 `shopt -s nullglob` 并在进入循环前判空退出（此时服务已被 pkill，需同时拉起）。
说明
目录不存在或无 jpg 时，glob 会保留字面量 `/home/pi/wevisone_test/ab_imgs/*.jpg` 并被当作单个图片路径喂给 `--image`；bench_models 对该路径 `load_image_file` 失败后抛异常、由 main 打印「图像输入失败」并 `return 1`，即整轮 A/B 一条记录都没写出就结束，但脚本仍会继续拉起服务。建议加 `shopt -s nullglob` 并在进入循环前判空退出（此时服务已被 pkill，需同时拉起）。
建议
shopt -s nullglob
imgs=("$IMGPDIR"/*.jpg)
if [ ${#imgs[@]} -eq 0 ]; then echo "no jpg under $IMGPDIR" >&2; flock -u 9; bash $PWD/start_svc_board.sh; exit 1; fi
for img in "${imgs[@]}"; do
93
警告
wevisone_vl_rknn/scripts/deploy/run_wevisone_fp16_board.sh:9
脚本结尾 `flock -u 9 2>/dev/null || true` 假设本脚本持有 bench 锁，但全文从未 `exec 9>/tmp/bench_vlm_cpu.lock` + `flock -n 9` 真正持锁：唯一持有 fd9 的是被 pkill 停掉的线上服务。两个后果：①这句 unlock 是无实际作用的噪音（`flock -u 9` 因 fd 9 不存在而失败，靠 `|| true` 掩盖）；②本脚本在 NPU 上独占跑 20 张图（分钟级）却不受锁保护，与 run_wevisone_smoke_board.sh / run_wevisone_ab_board.sh 用同
说明
脚本结尾 `flock -u 9 2>/dev/null || true` 假设本脚本持有 bench 锁，但全文从未 `exec 9>/tmp/bench_vlm_cpu.lock` + `flock -n 9` 真正持锁：唯一持有 fd9 的是被 pkill 停掉的线上服务。两个后果：①这句 unlock 是无实际作用的噪音（`flock -u 9` 因 fd 9 不存在而失败，靠 `|| true` 掩盖）；②本脚本在 NPU 上独占跑 20 张图（分钟级）却不受锁保护，与 run_wevisone_smoke_board.sh / run_wevisone_ab_board.sh 用同一把锁的 bench 可并行触发，两个 bench 抢 NPU 会互相打死（板端内存 7.6G，历史上已出现 OOM 假死）。要么补上 `exec 9>/tmp/bench_vlm_cpu.lock; flock -n 9 || exit 1`，要么删掉误导性的 `flock -u 9`。run_wevisone_full_board.sh、run_wevisone_penalty_sweep.sh、run_prompt_ab(_board).sh 同一写法，同样问题。
建议
exec 9>/tmp/bench_vlm_cpu.lock
flock -n 9 || { echo "another bench already running" >&2; bash start_svc_board.sh; exit 1; }
pkill -x web_vllm_rknn || true
sleep 3
94
警告
wevisone_vl_rknn/scripts/deploy/run_wevisone_penalty_sweep.sh:15
`img` 未校验：缺图时 `img` 为空串，`--image ""` 会使 bench_models 走 `collect_images("")` 用合成图跑满该 pen 档位，写出的 `[pen=... img=04]` 行看起来完全正常，penalty 扫描结论会被静默污染。另外 `echo "$(wc -l < "$L")/32"` 的分母写死 32，而本脚本 IMGS 实际只有 8 张（注释写「6 张 + 正常 2 张」，正好 8），若后续增删 IMGS 计数即失真，建议改为动态 `$(printf '%s\n' $IMGS | wc -l)`。
说明
`img` 未校验：缺图时 `img` 为空串，`--image ""` 会使 bench_models 走 `collect_images("")` 用合成图跑满该 pen 档位，写出的 `[pen=... img=04]` 行看起来完全正常，penalty 扫描结论会被静默污染。另外 `echo "$(wc -l < "$L")/32"` 的分母写死 32，而本脚本 IMGS 实际只有 8 张（注释写「6 张 + 正常 2 张」，正好 8），若后续增删 IMGS 计数即失真，建议改为动态 `$(printf '%s\n' $IMGS | wc -l)`。
建议
    img=$(ls /home/pi/wevisone_test/full_imgs/${n}_*.jpg 2>/dev/null | head -1)
    [ -n "$img" ] || { echo "[pen=$pen img=$n] 缺图，跳过" >> "$L"; continue; }
95
警告
wevisone_vl_rknn/scripts/deploy/run_wevisone_smoke_board.sh:28
`RC=$?` 取的是 `tee` 的退出码（恒 0），并非 `./bench_models` 的退出码；`bench_models` 崩溃或返回非零时这里仍报 `bench rc=0`，与文件头「跑完必须拉起服务」的排查意图相悖。建议加 `set -o pipefail`（本脚本未开）或改用 `... | tee log; RC=${PIPESTATUS[0]}`。另外 `2>&1` 会把 bench 的 stderr 一并写进 smoke 日志，便于失败归因，这点是好的，保留即可。
说明
`RC=$?` 取的是 `tee` 的退出码（恒 0），并非 `./bench_models` 的退出码；`bench_models` 崩溃或返回非零时这里仍报 `bench rc=0`，与文件头「跑完必须拉起服务」的排查意图相悖。建议加 `set -o pipefail`（本脚本未开）或改用 `... | tee log; RC=${PIPESTATUS[0]}`。另外 `2>&1` 会把 bench 的 stderr 一并写进 smoke 日志，便于失败归因，这点是好的，保留即可。
建议
./bench_models --skip yolo,bge --image /home/pi/test_imgs --iters 2 --warmup 1 \
  --vlm-max-tokens 256 2>&1 | tee /home/pi/wevisone_test/smoke_$(date +%m%d_%H%M).log
RC=${PIPESTATUS[0]}
96
警告
wevisone_vl_rknn/scripts/deploy/run_wevisone_smoke_board.sh:25
抢锁失败的退出路径没有恢复线上服务：脚本开头已经 `pkill -x web_vllm_rknn` 把服务停掉，若此时 `flock -n 9` 失败（锁被别的 bench / 继承了 fd9 的进程持有，正是本文件注释里描述的高频场景）就直接 `exit 1`，末尾的 `start_svc_board.sh` 被完全跳过，板子停在「服务已死 + 只有一句 stderr」的状态。同类退出路径还有 `cd /home/web_vllm_rknn` 失败、`exec 9>...` 因权限/只读 /tmp 失败（`set -u` 下会直接终止脚本）。建议加 trap 兜底：`trap 'flock
说明
抢锁失败的退出路径没有恢复线上服务：脚本开头已经 `pkill -x web_vllm_rknn` 把服务停掉，若此时 `flock -n 9` 失败（锁被别的 bench / 继承了 fd9 的进程持有，正是本文件注释里描述的高频场景）就直接 `exit 1`，末尾的 `start_svc_board.sh` 被完全跳过，板子停在「服务已死 + 只有一句 stderr」的状态。同类退出路径还有 `cd /home/web_vllm_rknn` 失败、`exec 9>...` 因权限/只读 /tmp 失败（`set -u` 下会直接终止脚本）。建议加 trap 兜底：`trap 'flock -u 9 2>/dev/null; bash /home/web_vllm_rknn/start_svc_board.sh' EXIT`，并把抢锁失败的分支改成先拉起服务再退出。
建议
flock -n 9 || { echo "another bench already running" >&2; bash /home/web_vllm_rknn/start_svc_board.sh; exit 1; }
97
警告
wevisone_vl_rknn/scripts/download_model.sh:10
跳过下载的判断只校验 `model.safetensors` 单个文件：若上一次 `hf download` 被中断（4.88 GB 大文件很容易断），`model.safetensors` 可能已落盘但 `tokenizer.json` / `tokenizer_config.json` / `config.json` 缺失或不完整，本脚本会直接报「已存在，跳过下载」退出，后续 `make_compat_dir.sh`（要读 `tokenizer_config.json`）与导出脚本才以难定位的方式失败。
说明
跳过下载的判断只校验 `model.safetensors` 单个文件：若上一次 `hf download` 被中断（4.88 GB 大文件很容易断），`model.safetensors` 可能已落盘但 `tokenizer.json` / `tokenizer_config.json` / `config.json` 缺失或不完整，本脚本会直接报「已存在，跳过下载」退出，后续 `make_compat_dir.sh`（要读 `tokenizer_config.json`）与导出脚本才以难定位的方式失败。
建议改为校验关键文件集齐全（或直接用 `hf download` 的幂等续传能力，不做存在性短路）。
建议
M=models/WeVisOne-VL-2B
if [ -s "$M/model.safetensors" ] && [ -s "$M/config.json" ] \
   && [ -s "$M/tokenizer.json" ] && [ -s "$M/tokenizer_config.json" ]; then
  echo "已存在 $M/，跳过下载"
  exit 0
fi
98
警告
wevisone_vl_rknn/scripts/dump_bf16_full_logits.py:82
重复惩罚的实现与 HF `RepetitionPenaltyLogitsProcessor` 不一致：HF 先把本步 `input_ids` 包自 prompt）传入并对整行做缩放，而这里用的是 `ids[0].unique()`，只覆盖 prompt + 已 teacher-force 部分，与板端「逐 token 维护历史」的口径仍不同；更要紧的是 `ids` 里含 prompt token，把 prompt 中的普通词一并降权，会把 dump 出的 logits 带向与板端不成对照的方向。至少请在 `meta` 里记录 `penalty_scope=prompt+teacher` 并只在
说明
重复惩罚的实现与 HF `RepetitionPenaltyLogitsProcessor` 不一致：HF 先把本步 `input_ids` 包自 prompt）传入并对整行做缩放，而这里用的是 `ids[0].unique()`，只覆盖 prompt + 已 teacher-force 部分，与板端「逐 token 维护历史」的口径仍不同；更要紧的是 `ids` 里含 prompt token，把 prompt 中的普通词一并降权，会把 dump 出的 logits 带向与板端不成对照的方向。至少请在 `meta` 里记录 `penalty_scope=prompt+teacher` 并只在无罚分口径上下结论。
建议
        seen = ids[0][n0:].unique()  # 只惩罚生成段，不工 prompt 词降权
        sel = logits[seen]
        logits[seen] = torch.where(sel > 0, sel / a.penalty, sel * a.penalty)
99
警告
wevisone_vl_rknn/scripts/dump_bf16_full_logits.py:95
`json.dump(..., open(path, "w"))` 未使用 `with`：在写盘完成前抛异常则文件处于半写状态，且依赖 GC 才刷盘（meta 里记录的是本次 dump 的步数/teacher 序列，与旁边的 `.f32` 产物必须同代，半写的 meta 会直接把后续余弦对表带假）。同理第 86 行 `tofile(p)` 中途失败也会留下被截断的 `.f32`（`compare_cross_logits.py` 的 `assert b.shape == h.shape` 只能抦截一部分）。建议统一用 `with open(...)` 写入。
说明
`json.dump(..., open(path, "w"))` 未使用 `with`：在写盘完成前抛异常则文件处于半写状态，且依赖 GC 才刷盘（meta 里记录的是本次 dump 的步数/teacher 序列，与旁边的 `.f32` 产物必须同代，半写的 meta 会直接把后续余弦对表带假）。同理第 86 行 `tofile(p)` 中途失败也会留下被截断的 `.f32`（`compare_cross_logits.py` 的 `assert b.shape == h.shape` 只能抦截一部分）。建议统一用 `with open(...)` 写入。
建议
with open(os.path.join(OUT, f"{PREF}_meta{SUF}.json"), "w", encoding="utf-8") as fp:
    json.dump(meta, fp, ensure_ascii=False, indent=1)
100
警告
wevisone_vl_rknn/scripts/export_rkllm.sh:32
导出产物目录 `artifacts/` 在脚本里从未创建，直接 `mv` 会失败：
说明
导出产物目录 `artifacts/` 在脚本里从未创建，直接 `mv` 会失败：
• 本脚本第 16 行只 `mkdir -p "$WORK/data"`（在 `/tmp` 下干活）；
• 第 32 行 `mv "$OUT" "$HERE/artifacts/wevisone-vl-2b_w8a8_rk3588.rkllm"` 的目的地目录 `wevisone_vl_rknn/artifacts/` 全靠手工预先存在。
而本次 `.gitignore` 又把 `/wevisone_vl_rknn/artifacts/` 列入忽略，意味着新 clone / 新工作目录下这个目录**肯定不存在**（git 不会保留空目录），于是新环境第一次跑 `export_rkllm.sh` 会白跑几十分钟导出，最后倒在最后一步 `mv`（`Destination ... does not exist`），且因为 `set -euo pipefail` 直接退出，产物留在 `/tmp` 里易被清理。
`export_rkllm_fp16.sh:33`、`export_vision.sh:33` 完全同款（后者 `DEMO` 侧的 `rknn/` 存在，但 `$HERE/artifacts/` 一样没人建）。
建议三个脚本统一在 mv 前补一行：
```bash
mkdir -p "$HERE/artifacts"
```
101
警告
wevisone_vl_rknn/scripts/export_rkllm.sh:30
产物落盘目录未创建：`artifacts/` 被 `.gitignore:129` 忽略，仓库里不会存在该目录，首次跑本脚本时 `mv` 会报 `No such file or directory` 并丢弃整个导出耗时（数小时量化）的结果。`export_rkllm_fp16.sh` 同样缺这一步。建议在此处补 `mkdir -p "$HERE/artifacts"`。
说明
产物落盘目录未创建：`artifacts/` 被 `.gitignore:129` 忽略，仓库里不会存在该目录，首次跑本脚本时 `mv` 会报 `No such file or directory` 并丢弃整个导出耗时（数小时量化）的结果。`export_rkllm_fp16.sh` 同样缺这一步。建议在此处补 `mkdir -p "$HERE/artifacts"`。
建议
mkdir -p "$HERE/artifacts"
OUT=rkllm/wevisone-vl-2b_w8a8_rk3588.rkllm
102
警告
wevisone_vl_rknn/scripts/export_rkllm_fp16.sh:33
同上：`mv "$OUT" "$HERE/artifacts/..."` 前的 `artifacts/` 目录无人创建（本脚本只 `mkdir -p "$WORK"` 和 `mkdir -p rkllm`），而 `.gitignore` 新规则 `/wevisone_vl_rknn/artifacts/` 保证了一个干净 clone 里该目录不存在，新环境跑到最后一行必挂。
说明
同上：`mv "$OUT" "$HERE/artifacts/..."` 前的 `artifacts/` 目录无人创建（本脚本只 `mkdir -p "$WORK"` 和 `mkdir -p rkllm`），而 `.gitignore` 新规则 `/wevisone_vl_rknn/artifacts/` 保证了一个干净 clone 里该目录不存在，新环境跑到最后一行必挂。
103
警告
wevisone_vl_rknn/scripts/export_rkllm_fp16.sh:31
同上：`$HERE/artifacts/` 不存在时 `mv` 直接失败（脚本第 13 行只 mkdir 了工作目录下的 `rkllm`，没有 mkdir 目标目录）。
说明
同上：`$HERE/artifacts/` 不存在时 `mv` 直接失败（脚本第 13 行只 mkdir 了工作目录下的 `rkllm`，没有 mkdir 目标目录）。
建议
mkdir -p "$HERE/artifacts"
OUT=rkllm/wevisone-vl-2b_fp16_rk3588.rkllm
104
警告
wevisone_vl_rknn/scripts/export_vision.sh:32
产物名与仓库内所有下游消费方不一致，会把链路上游的改名保护逻辑变成静默覆盖。
代码
第 22–35 行
22python export/export_vision.py \
23  --path="$MODEL" --model_name=qwen3-vl --height=448 --width=448
24# 改名隔离
25mv onnx/qwen3-vl_vision.onnx onnx/wevisone_vl_vision.onnx
26
27# 2) ONNX → RKNN（注意是连字符 --target-platform，脚本作者没收下划线版）
28python export/export_vision_rknn.py \
29  --path=onnx/wevisone_vl_vision.onnx --model_name=qwen3-vl \
30  --target-platform rk3588 --height=448 --width=448
31
32OUT=$(ls -t rknn/*.rknn | head -1)
33mv "$OUT" "$HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
34echo "产物: $HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
35echo "下一步 CPU 仿真对拍: cd $DEMO && python infer.py --target onnx / --target rknn （见其 README）"

说明
产物名与仓库内所有下游消费方不一致，会把链路上游的改名保护逻辑变成静默覆盖。
本脚本把产物命名为 `wevisone_vl_2b_vision_rk3588.rknn`，但仓库中所有板端脚本（`deploy/run_wevisone_ab_board.sh:27`、`run_wevisone_full_board.sh:11`、`run_wevisone_smoke_board.sh:9`、`run_wevisone_penalty_sweep.sh:16`、`run_prompt_ab_board.sh:23`、`board_pull_npu_emb.sh:25`）以及 `test.md:21/29` 记录的落地产物均为 `wevisone_vl_vision_rk3588.rknn`（无 `_2b`）。手工按下游脚本名推板后再次执行本脚本，就会产出一个同义但不同名的新文件，极易导致「板上跑的是 A、主机对拍的是 B」这类静默错配（与第 18-20 行注释里记录的 ONNX 覆盖事故属同一类风险）。
建议与下游统一为 `wevisone_vl_vision_rk3588.rknn`，或把产物名提成变量在脚本头集中声明。
建议
OUT=$(ls -t rknn/*.rknn | head -1)
ART="$HERE/artifacts/wevisone_vl_vision_rk3588.rknn"   # 与 deploy/run_wevisone_*_board.sh 保持一致
mv "$OUT" "$ART"
echo "产物: $ART"
105
警告
wevisone_vl_rknn/scripts/export_vision.sh:32
同样缺少 `mkdir -p "$HERE/artifacts"`（本脚本只保证 `$DEMO` 下的 `onnx/`、`rknn/` 存在）；另这里 `OUT=$(ls -t rknn/*.rknn | head -1)` 取“最新一个”，但本仓库已有 `*.rknn` 全局忽略（第 26 行）并不影响目录内容：若 `$DEMO/rknn/` 里残留着上一次基座转换的 .rknn（且本次转换失败未产出新文件），会静默把**基座的 .rknn** 改名成 `wevisone_vl_2b_vision_rk3588.rknn` 归档，属于典型的误归档。建议先断言新产物存在（或先清空/限定名字）再
代码
第 22–35 行
22python export/export_vision.py \
23  --path="$MODEL" --model_name=qwen3-vl --height=448 --width=448
24# 改名隔离
25mv onnx/qwen3-vl_vision.onnx onnx/wevisone_vl_vision.onnx
26
27# 2) ONNX → RKNN（注意是连字符 --target-platform，脚本作者没收下划线版）
28python export/export_vision_rknn.py \
29  --path=onnx/wevisone_vl_vision.onnx --model_name=qwen3-vl \
30  --target-platform rk3588 --height=448 --width=448
31
32OUT=$(ls -t rknn/*.rknn | head -1)
33mv "$OUT" "$HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
34echo "产物: $HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
35echo "下一步 CPU 仿真对拍: cd $DEMO && python infer.py --target onnx / --target rknn （见其 README）"

说明
同样缺少 `mkdir -p "$HERE/artifacts"`（本脚本只保证 `$DEMO` 下的 `onnx/`、`rknn/` 存在）；另这里 `OUT=$(ls -t rknn/*.rknn | head -1)` 取“最新一个”，但本仓库已有 `*.rknn` 全局忽略（第 26 行）并不影响目录内容：若 `$DEMO/rknn/` 里残留着上一次基座转换的 .rknn（且本次转换失败未产出新文件），会静默把**基座的 .rknn** 改名成 `wevisone_vl_2b_vision_rk3588.rknn` 归档，属于典型的误归档。建议先断言新产物存在（或先清空/限定名字）再 mv。
106
警告
wevisone_vl_rknn/scripts/export_vision.sh:32
`ls -t rknn/*.rknn | head -1` 两个隐患：① 在 `set -e` + `pipefail` 下，若 `rknn/` 目录为空或不存在，`ls` 失败会让脚本以难懂的方式退出（且因 `pipefail`，`head` 提前关闭管道也可能带来 SIGPIPE 退出码），不如显式判空并给出「export_vision_rknn.py 未产出 rknn」的明确提示；② 取「最新 rknn」的启发式有风险——本脚本第 20 行专门保护基座 ONNX 不被覆盖，说明该 demo 目录里混有基座产物；一旦 `mv` 目标已存在（如上次跑挂后残留）而本次 build 实际未产出新
代码
第 22–35 行
22python export/export_vision.py \
23  --path="$MODEL" --model_name=qwen3-vl --height=448 --width=448
24# 改名隔离
25mv onnx/qwen3-vl_vision.onnx onnx/wevisone_vl_vision.onnx
26
27# 2) ONNX → RKNN（注意是连字符 --target-platform，脚本作者没收下划线版）
28python export/export_vision_rknn.py \
29  --path=onnx/wevisone_vl_vision.onnx --model_name=qwen3-vl \
30  --target-platform rk3588 --height=448 --width=448
31
32OUT=$(ls -t rknn/*.rknn | head -1)
33mv "$OUT" "$HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
34echo "产物: $HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
35echo "下一步 CPU 仿真对拍: cd $DEMO && python infer.py --target onnx / --target rknn （见其 README）"

说明
`ls -t rknn/*.rknn | head -1` 两个隐患：① 在 `set -e` + `pipefail` 下，若 `rknn/` 目录为空或不存在，`ls` 失败会让脚本以难懂的方式退出（且因 `pipefail`，`head` 提前关闭管道也可能带来 SIGPIPE 退出码），不如显式判空并给出「export_vision_rknn.py 未产出 rknn」的明确提示；② 取「最新 rknn」的启发式有风险——本脚本第 20 行专门保护基座 ONNX 不被覆盖，说明该 demo 目录里混有基座产物；一旦 `mv` 目标已存在（如上次跑挂后残留）而本次 build 实际未产出新文件，就会把上一次（甚至别人的）产物改名成本模型artifact，产出「名字对、权重错」的模型文件，比直接失败危险得多。建议直接锁定 export_vision_rknn.py 预期输出的具体文件名，并在 mv 前判 `[ -f ]`。
建议
OUT=$(ls -t rknn/*.rknn 2>/dev/null | head -1 || true)
[ -n "$OUT" ] || { echo "export_vision_rknn.py 未产出 rknn/$MODEL_NAME 产物"; exit 1; }
mkdir -p "$HERE/artifacts"
mv "$OUT" "$HERE/artifacts/wevisone_vl_2b_vision_rk3588.rknn"
107
警告
wevisone_vl_rknn/scripts/fp16_logits_prefix.py:34
`--wonly` 模式的语义与实现不一致：先以 `dtype=torch.float16` 加载，再 `model.to(torch.bfloat16)` 会把权重做 fp16→bf16 二次舍入，得到的既不是「fp16 权重 + bf16 激活」也不是原模型权重，与文件头声明的「只审权重转换本身」不符。即使注释里承认这是「下界参考」，输出文件名 `{key}_wonly.json` 仍会被当成有效对照数据使用。建议在结果 json 里显式记录 `approx=True` 并打印一次警告，或干脆去掉该模式。
说明
`--wonly` 模式的语义与实现不一致：先以 `dtype=torch.float16` 加载，再 `model.to(torch.bfloat16)` 会把权重做 fp16→bf16 二次舍入，得到的既不是「fp16 权重 + bf16 激活」也不是原模型权重，与文件头声明的「只审权重转换本身」不符。即使注释里承认这是「下界参考」，输出文件名 `{key}_wonly.json` 仍会被当成有效对照数据使用。建议在结果 json 里显式记录 `approx=True` 并打印一次警告，或干脆去掉该模式。
建议
if a.mode == "wonly":
    # 注意：fp16 加载后再 cast 到 bf16 = 二次量化，仅作下界参考，不是「只换权重」
    model = model.to(torch.bfloat16)
    print("[warn] wonly = fp16→bf16 二次量化近似，非真实 fp16 权重前向", flush=True)
108
警告
wevisone_vl_rknn/scripts/fp16_logits_prefix.py:41
同一目录下的同类脚本参数命名不一致：`bf16_logits_prefix.py` 用 `--nods`（store_true）表达「deepstack 置零」，本脚本却固定不带该开关，而 `dump_bf16_full_logits.py` 则用 `--dtype`/`--prefix`。四个 logits/inject 脚本里 `MODEL`/`IMGDIR`/`EMBDIR`/`PROMPT`/embedding reshape 这段配置完整重复，一旦 `npu_emb` 布局（4×[196,2048]）或 prompt 改动，很容易只改到其中一份，仍会得出不一致的对照结论。建议把 em
说明
同一目录下的同类脚本参数命名不一致：`bf16_logits_prefix.py` 用 `--nods`（store_true）表达「deepstack 置零」，本脚本却固定不带该开关，而 `dump_bf16_full_logits.py` 则用 `--dtype`/`--prefix`。四个 logits/inject 脚本里 `MODEL`/`IMGDIR`/`EMBDIR`/`PROMPT`/embedding reshape 这段配置完整重复，一旦 `npu_emb` 布局（4×[196,2048]）或 prompt 改动，很容易只改到其中一份，仍会得出不一致的对照结论。建议把 embedding 加载 + `get_image_features` monkey-patch 提到一个共享模块（如 `scripts/_npu_emb.py`）。
109
警告
wevisone_vl_rknn/scripts/infer_host_bf16.py:57
`main` 里 `del inputs, gen` 之后紧接 `torch.cuda.empty_cache()`，但 `out[key]` 已落盘，问题不在这里；真正的隐患是本脚本按 `os.path.basename(f)[:8]` 生成 key，而 `compare_bf16_w8a8_fp16.py` 用 `k.split("_")[0]` 反查，两者对同一张图截出的 key 不同（前者取前 8 字符如 `04_debug_x`，后者取 `04`），跨脚本对账必须再切一刀，极易错位。建议在这里就统一输出短 key（如 `os.path.basename(f).split("_")[0
说明
`main` 里 `del inputs, gen` 之后紧接 `torch.cuda.empty_cache()`，但 `out[key]` 已落盘，问题不在这里；真正的隐患是本脚本按 `os.path.basename(f)[:8]` 生成 key，而 `compare_bf16_w8a8_fp16.py` 用 `k.split("_")[0]` 反查，两者对同一张图截出的 key 不同（前者取前 8 字符如 `04_debug_x`，后者取 `04`），跨脚本对账必须再切一刀，极易错位。建议在这里就统一输出短 key（如 `os.path.basename(f).split("_")[0]`）。
建议
        key = os.path.basename(f).split("_")[0].split(".")[0]
110
警告
wevisone_vl_rknn/scripts/infer_host_bf16.py:57
`key = os.path.basename(f)[:8]` 与 `inject_npu_embed_bf16.py` 的 `[:2]` 不一致：前者得到 `04_debug_x`（10 张图的 `1a2b3c4d_...jpg` 则得到 8 位全名），后者得到 `04`。两个脚本的输出 json 会被下游 `compare_bf16_w8a8*.py` 当同一图集对账，key 口径不一致时需要再次截断，极易错位。建议统一成 `os.path.basename(f).split("_")[0]`（同时适用于 `[:2]` 只能照到两位编号、三/四位编号图会截错的场景）。
说明
`key = os.path.basename(f)[:8]` 与 `inject_npu_embed_bf16.py` 的 `[:2]` 不一致：前者得到 `04_debug_x`（10 张图的 `1a2b3c4d_...jpg` 则得到 8 位全名），后者得到 `04`。两个脚本的输出 json 会被下游 `compare_bf16_w8a8*.py` 当同一图集对账，key 口径不一致时需要再次截断，极易错位。建议统一成 `os.path.basename(f).split("_")[0]`（同时适用于 `[:2]` 只能照到两位编号、三/四位编号图会截错的场景）。
建议
        key = os.path.basename(f).split("_")[0]
111
警告
wevisone_vl_rknn/scripts/infer_host_bf16.py:81
`compare_bf16_w8a8.py` / `compare_bf16_w8a8_fp16.py` 默认读 `/tmp/wevisone_ab/host_full_native.json`，而本脚本输出名是 `host_{tag}.json`（`tag` 默认等于 `mode`，即 `host_native.json` / `host_fixed448.json`），不会自动产生 `host_full_native.json`。默认参数跟产出对不上，直接无参运行新对账脚本就会 `FileNotFoundError`。建议把默认 tag 对齐（如 `--tag full_native`）或
说明
`compare_bf16_w8a8.py` / `compare_bf16_w8a8_fp16.py` 默认读 `/tmp/wevisone_ab/host_full_native.json`，而本脚本输出名是 `host_{tag}.json`（`tag` 默认等于 `mode`，即 `host_native.json` / `host_fixed448.json`），不会自动产生 `host_full_native.json`。默认参数跟产出对不上，直接无参运行新对账脚本就会 `FileNotFoundError`。建议把默认 tag 对齐（如 `--tag full_native`）或在比对脚本里把默认路径改成 `host_native.json`。
建议
    tag = args.tag or ("full_native" if args.mode == "native" else "fixed448")
112
警告
wevisone_vl_rknn/scripts/infer_host_bf16.py:25
`smart_resize` 重写了 Qwen 官方逻辑，但两处取整与参考实现不一致：官方用 `round(h/factor)`（四舍六聚五、且 Python `round` 是 banker's rounding），这里写 `max(factor, round(h/factor)*factor)`，当 `h < factor` 时得到 `factor` 而非官方 `max(factor, hbar)` 后再保证 `hbar % factor == 0`；更关键的是 `max(h,w)/min(h,w) > 200` 以外的分支，`hbar*wbar < min_pixels` 时官方会 `h
说明
`smart_resize` 重写了 Qwen 官方逻辑，但两处取整与参考实现不一致：官方用 `round(h/factor)`（四舍六聚五、且 Python `round` 是 banker's rounding），这里写 `max(factor, round(h/factor)*factor)`，当 `h < factor` 时得到 `factor` 而非官方 `max(factor, hbar)` 后再保证 `hbar % factor == 0`；更关键的是 `max(h,w)/min(h,w) > 200` 以外的分支，`hbar*wbar < min_pixels` 时官方会 `hbar = max(hbar, factor)` 保护，本实现 `math.ceil(h*beta/factor)*factor` 已为 factor 倍数，这部分等价。真正的风险在于本侧 resize 结果与 HF `QwenVLProcessor` 内部 `smart_resize` 不一致时，`proc` 会根据 `image_grid_thw` 插入图 token，导致预处理的图与 token 数不匹配，与板端 448 固定输入的对照基线失效。建议直接调用 `transformers` 自带的 `smart_resize` 而非自己重写，避免版本间默默漂移。
建议
# 优先用 transformers 自带实现，避免与 processor 内部 resize 漂移：
# from transformers.models.qwen3_vl.image_processing_qwen3_vl import smart_resize
113
警告
wevisone_vl_rknn/scripts/infer_host_bf16.py:70
`inputs = proc(...).to(model.device, torch.bfloat16)` 会把整个 BatchFeature 转 bf16，其中包括 `input_ids` 和 `image_grid_thw`——整型张量被 cast 后行为依赖具体 transformers 版本（部分版本会静默保留 dtype，部分会转成 float 导致后续 embedding 查表报错）。本目录其他脚本均用 `.to("cuda")` 不指定 dtype，这里口径不一。建议只转 `pixel_values`：`.to(model.device)` 后单独 `inputs["pixel_
说明
`inputs = proc(...).to(model.device, torch.bfloat16)` 会把整个 BatchFeature 转 bf16，其中包括 `input_ids` 和 `image_grid_thw`——整型张量被 cast 后行为依赖具体 transformers 版本（部分版本会静默保留 dtype，部分会转成 float 导致后续 embedding 查表报错）。本目录其他脚本均用 `.to("cuda")` 不指定 dtype，这里口径不一。建议只转 `pixel_values`：`.to(model.device)` 后单独 `inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)`。
建议
        inputs = proc(images=[img_r], text=[text], return_tensors="pt").to(model.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
114
警告
wevisone_vl_rknn/scripts/inject_npu_embed_bf16.py:47
本脚本用 `open(..., allow_pickle=True)` 读取从板端 scp 回来的 `.npy`。这些文件由 `board_vision_npu.py` 以 `np.save(..., allow_pickle=True)` 写出（object 数组），因此确实需要 pickle，但 `allow_pickle=True` 等同于对该文件赋予任意代码执行能力，而这些 npy 属于跨机器传输的外部产物。建议改成把 4 路 embedding 展平成单一 float32 数组（如 `np.stack`）落盘，读取侧即可去掉 `allow_pickle`；若必须保留，请在文档中明确「
代码
第 37–57 行
37        return image_embeds, deepstack
38    model.model.get_image_features = patched
39
40    from PIL import Image
41    out = {}
42    for f in sorted(glob.glob(os.path.join(IMGDIR, "*.jpg"))):
43        key = os.path.basename(f)[:2]
44        ep = os.path.join(EMBDIR, f"{key}.npy")
45        if not os.path.exists(ep):
46            print(f"[{key}] 缺 embedding {ep}，跳过"); continue
47        arr = np.load(ep, allow_pickle=True)
48        main = arr[0].reshape(196, 2048)
49        ds = [arr[i].reshape(196, 2048) for i in range(1, 4)]
50        state["emb"] = (torch.from_numpy(main), [torch.from_numpy(d) for d in ds])
51
52        img = Image.open(f).convert("RGB").resize((448, 448))
53        msgs = [{"role": "user", "content": [
54            {"type": "image", "image": img},
55            {"type": "text", "text": PROMPT}]}]
56        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
57        inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")

说明
本脚本用 `open(..., allow_pickle=True)` 读取从板端 scp 回来的 `.npy`。这些文件由 `board_vision_npu.py` 以 `np.save(..., allow_pickle=True)` 写出（object 数组），因此确实需要 pickle，但 `allow_pickle=True` 等同于对该文件赋予任意代码执行能力，而这些 npy 属于跨机器传输的外部产物。建议改成把 4 路 embedding 展平成单一 float32 数组（如 `np.stack`）落盘，读取侧即可去掉 `allow_pickle`；若必须保留，请在文档中明确「只加载自产 npy，禁止加载来源不明的 npy」。同一模式还出现在 `inject_npu_embed_nods.py`、`prec_ab.py`、`make_probe_emb.py`、`bf16_logits_prefix.py`、`fp16_logits_prefix.py`。
建议
        arr = np.load(ep)  # 需在 board_vision_npu.py 侧改为 np.stack(results) 存单一 f32 数组
115
警告
wevisone_vl_rknn/scripts/inject_npu_embed_bf16.py:30
`orig(...)` 先用真实 `pixel_values` 跑一遍完整视觉塔，只为拿到 `deepstack` 的形状/设备，然后返回值就被直接丢弃——在 448×448/2B 模型上这是每图一次的无谓 GPU 前向（`inject_npu_embed_nods.py`、`prec_ab.py`、`bf16_logits_prefix.py`、`dump_bf16_full_logits.py` 同一模式），会拉低批量对账脚本的吞吐，也会干扰计时/显存测量。既然注入值完全覆写了返回值，建议直接根据 `image_grid_thw` 构造返回值，不再调用 `orig`。
代码
第 20–40 行
20
21def main():
22    proc = Qwen3VLProcessor.from_pretrained(MODEL)
23    model = Qwen3VLForConditionalGeneration.from_pretrained(
24        MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
25    model.eval()
26
27    state = {"emb": None}
28
29    orig = model.model.get_image_features
30    def patched(pixel_values, image_grid_thw=None):
31        image_embeds, deepstack = orig(pixel_values, image_grid_thw)
32        if state["emb"] is not None:
33            main, ds = state["emb"]
34            image_embeds = torch.split(main.to(pixel_values.dtype).cuda(),
35                                       (image_grid_thw.prod(-1) // 4).tolist())
36            deepstack = [d.to(pixel_values.dtype).cuda() for d in ds]
37        return image_embeds, deepstack
38    model.model.get_image_features = patched
39
40    from PIL import Image

说明
`orig(...)` 先用真实 `pixel_values` 跑一遍完整视觉塔，只为拿到 `deepstack` 的形状/设备，然后返回值就被直接丢弃——在 448×448/2B 模型上这是每图一次的无谓 GPU 前向（`inject_npu_embed_nods.py`、`prec_ab.py`、`bf16_logits_prefix.py`、`dump_bf16_full_logits.py` 同一模式），会拉低批量对账脚本的吞吐，也会干扰计时/显存测量。既然注入值完全覆写了返回值，建议直接根据 `image_grid_thw` 构造返回值，不再调用 `orig`。
建议
    def patched(pixel_values, image_grid_thw=None):
        if state["emb"] is None:
            return orig(pixel_values, image_grid_thw)
        if True:
116
警告
wevisone_vl_rknn/scripts/inject_npu_embed_bf16.py:50
`state["emb"]` 只包含 `main` + `ds`，但 `patched` 里的 `deepstack` 分支依赖 `orig` 返回的 `deepstack` 数量与 `ds` 一致；当 `state["emb"]` 在循环里逐图覆写时，`generate()` 内部多次调用 `get_image_features`（如 beam/多帧场景）会读到循环已经推进后的下一张图 embedding。当前 `do_sample=False` 单次前向不会触发，但这是一个依赖调用次数的隐式共享状态，请至少在循环末尾把 `state["emb"] = None` 显式清除（`inject_
代码
第 40–60 行
40    from PIL import Image
41    out = {}
42    for f in sorted(glob.glob(os.path.join(IMGDIR, "*.jpg"))):
43        key = os.path.basename(f)[:2]
44        ep = os.path.join(EMBDIR, f"{key}.npy")
45        if not os.path.exists(ep):
46            print(f"[{key}] 缺 embedding {ep}，跳过"); continue
47        arr = np.load(ep, allow_pickle=True)
48        main = arr[0].reshape(196, 2048)
49        ds = [arr[i].reshape(196, 2048) for i in range(1, 4)]
50        state["emb"] = (torch.from_numpy(main), [torch.from_numpy(d) for d in ds])
51
52        img = Image.open(f).convert("RGB").resize((448, 448))
53        msgs = [{"role": "user", "content": [
54            {"type": "image", "image": img},
55            {"type": "text", "text": PROMPT}]}]
56        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
57        inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
58        with torch.no_grad():
59            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False,
60                                 repetition_penalty=1.2)

说明
`state["emb"]` 只包含 `main` + `ds`，但 `patched` 里的 `deepstack` 分支依赖 `orig` 返回的 `deepstack` 数量与 `ds` 一致；当 `state["emb"]` 在循环里逐图覆写时，`generate()` 内部多次调用 `get_image_features`（如 beam/多帧场景）会读到循环已经推进后的下一张图 embedding。当前 `do_sample=False` 单次前向不会触发，但这是一个依赖调用次数的隐式共享状态，请至少在循环末尾把 `state["emb"] = None` 显式清除（`inject_npu_embed_nods.py` 同理）。
建议
        state["emb"] = (torch.from_numpy(main), [torch.from_numpy(d) for d in ds])
        # 注：generate() 多次调 get_image_features 会读到同一份 emb，循环结束后必须清空
117
警告
wevisone_vl_rknn/scripts/inject_npu_embed_bf16.py:47
`arr = np.load(ep, allow_pickle=True)` 后 `arr[0].reshape(196, 2048)` 直接交给 `torch.from_numpy`，但没有像 `make_probe_emb.py` 那样先 `np.asarray(a, dtype=np.float32)`。`board_vision_npu.py` 存的是 object 数组，元素 dtype 取决于 runtime 回传；若 dtype 不是 float32，`from_numpy` 得到的张量会在后续 `.to(pixel_values.dtype)` 前占额外显存，`reshape`
代码
第 37–57 行
37        return image_embeds, deepstack
38    model.model.get_image_features = patched
39
40    from PIL import Image
41    out = {}
42    for f in sorted(glob.glob(os.path.join(IMGDIR, "*.jpg"))):
43        key = os.path.basename(f)[:2]
44        ep = os.path.join(EMBDIR, f"{key}.npy")
45        if not os.path.exists(ep):
46            print(f"[{key}] 缺 embedding {ep}，跳过"); continue
47        arr = np.load(ep, allow_pickle=True)
48        main = arr[0].reshape(196, 2048)
49        ds = [arr[i].reshape(196, 2048) for i in range(1, 4)]
50        state["emb"] = (torch.from_numpy(main), [torch.from_numpy(d) for d in ds])
51
52        img = Image.open(f).convert("RGB").resize((448, 448))
53        msgs = [{"role": "user", "content": [
54            {"type": "image", "image": img},
55            {"type": "text", "text": PROMPT}]}]
56        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
57        inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")

说明
`arr = np.load(ep, allow_pickle=True)` 后 `arr[0].reshape(196, 2048)` 直接交给 `torch.from_numpy`，但没有像 `make_probe_emb.py` 那样先 `np.asarray(a, dtype=np.float32)`。`board_vision_npu.py` 存的是 object 数组，元素 dtype 取决于 runtime 回传；若 dtype 不是 float32，`from_numpy` 得到的张量会在后续 `.to(pixel_values.dtype)` 前占额外显存，`reshape` 也会在元素数不等于 `196*2048` 时抛 `ValueError`（无图名上下文，难定位）。请统一先转 f32 并先校验段数。
建议
        arr = np.load(ep, allow_pickle=True)
        if len(arr) != 4:
            print(f"[{key}] 期望 4 路 embedding，实为 {len(arr)}，跳过"); continue
        main = np.asarray(arr[0], np.float32).reshape(196, 2048)
        ds = [np.asarray(arr[i], np.float32).reshape(196, 2048) for i in range(1, 4)]
118
警告
wevisone_vl_rknn/scripts/inject_npu_embed_bf16.py:66
输出路径 `/tmp/wevisone_ab/host_inject_npu.json` 硬编码且未 `os.makedirs`：同目录其他注入脚本（`inject_npu_embed_nods.py`）已经改用 `data/` 下的 `OUT` 常量，两派不一致；`/tmp` 在重启后清空，而该文件被 `test.md` 当作长期基线引用（“与 bf16 注入基线坐标差 ≤±6”），基线会静默消失。建议统一写到仓库内 `data/` 目录并先建目录。
代码
第 56–71 行
56        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
57        inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
58        with torch.no_grad():
59            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False,
60                                 repetition_penalty=1.2)
61        txt = proc.tokenizer.decode(gen[0][inputs.input_ids.shape[1]:],
62                                    skip_special_tokens=False)
63        out[key] = txt
64        print(f"[{key}] {txt[:150]}", flush=True)
65
66    with open("/tmp/wevisone_ab/host_inject_npu.json", "w") as fp:
67        json.dump(out, fp, ensure_ascii=False, indent=1)
68    print("saved /tmp/wevisone_ab/host_inject_npu.json")
69
70if __name__ == "__main__":
71    main()

说明
输出路径 `/tmp/wevisone_ab/host_inject_npu.json` 硬编码且未 `os.makedirs`：同目录其他注入脚本（`inject_npu_embed_nods.py`）已经改用 `data/` 下的 `OUT` 常量，两派不一致；`/tmp` 在重启后清空，而该文件被 `test.md` 当作长期基线引用（“与 bf16 注入基线坐标差 ≤±6”），基线会静默消失。建议统一写到仓库内 `data/` 目录并先建目录。
建议
    out_path = os.path.join(os.path.dirname(EMBDIR), "host_inject_npu.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(f"saved {out_path}")
119
警告
wevisone_vl_rknn/scripts/inject_npu_embed_nods.py:48
`arr = np.load(ep, allow_pickle=True)` 后直接 `arr[0].reshape(196, 2048)`，未校验首元素形状：若 npy 是空对象数组或板端 `board_vision_npu.py` 输出长度与预期不符，会抛 `IndexError`/`ValueError` 中断整轮消融（此时 GPU 上的 2B 模型已加载，重跑成本很高）。同族脚本（prec_ab.py / bf16_logits_prefix.py）用的是 `np.asarray(arr[0], np.float32).reshape(...)`，顺带做了 dtype 归一，这里 `t
说明
`arr = np.load(ep, allow_pickle=True)` 后直接 `arr[0].reshape(196, 2048)`，未校验首元素形状：若 npy 是空对象数组或板端 `board_vision_npu.py` 输出长度与预期不符，会抛 `IndexError`/`ValueError` 中断整轮消融（此时 GPU 上的 2B 模型已加载，重跑成本很高）。同族脚本（prec_ab.py / bf16_logits_prefix.py）用的是 `np.asarray(arr[0], np.float32).reshape(...)`，顺带做了 dtype 归一，这里 `torch.from_numpy(main)` 直接吃 reshape 后的原 dtype，若板端存的是非 float32 会得到错误张量。建议 try/except 单图容错并显式转 dtype。
建议
        try:
            arr = np.load(ep, allow_pickle=True)
            main = np.asarray(arr[0], np.float32).reshape(196, 2048)
        except Exception as e:
            print(f"[{key}] embedding 异常 {ep}: {e}，跳过"); continue
        state["emb"] = torch.from_numpy(main)
120
警告
wevisone_vl_rknn/scripts/make_compat_dir.sh:10
短路 + `set -e` 的隐患：`[ -e "$C/config.json" ] && { ...; exit 0; }` 作为独立语句，在 `$C/config.json` 不存在时整条返回 1，会被 `-e` 判定为失败而直接终止脚本（视 bash 版本/调用方式而定，`bash make_compat_dir.sh` 场景下会提前退出，导致后面的建目录与改写逻辑全部不执行）。
说明
短路 + `set -e` 的隐患：`[ -e "$C/config.json" ] && { ...; exit 0; }` 作为独立语句，在 `$C/config.json` 不存在时整条返回 1，会被 `-e` 判定为失败而直接终止脚本（视 bash 版本/调用方式而定，`bash make_compat_dir.sh` 场景下会提前退出，导致后面的建目录与改写逻辑全部不执行）。
另外第 19 行 `c["text_config"].pop("rope_parameters")` 与第 21 行 `rp["rope_theta"]` 都是硬索引：若上游 checkpoint 已改回 4.57 schema（无 `rope_parameters`），会抛 `KeyError` 且已在 `mkdir -p "$C"` 之后留下半空的 compat 目录，下次运行还会因缺 config.json 而重复走失败路径。建议 pop 用 `.pop("rope_parameters", None)` 并在缺失时跳过改写。
建议
if [ -e "$C/config.json" ]; then echo "已存在 $C"; exit 0; fi
mkdir -p "$C"
121
警告
wevisone_vl_rknn/scripts/make_compat_dir.sh:15
本脚本把 `make_compat_dir.sh` 产出的软链目录当成**普通目录递归处理**，会造成两套隐患：
说明
本脚本把 `make_compat_dir.sh` 产出的软链目录当成**普通目录递归处理**，会造成两套隐患：
1. 第 17 行 `os.symlink(os.path.join(src, f), os.path.join(dst, f))` 建的软链，在下一行 `if f in ('config.json','tokenizer_config.json'): continue` 之后被当成“已经存在的普通文件”，而第 10 行的幂等守卫只看 `[ -e "$C/config.json" ]`。一旦原模型目录被重新下载（`download_model.sh` 可反复跑）或权重文件名变动，软链会变成悬空链接（`-e` 对悬空链返回 false），下次跑 `make_compat_dir.sh` 会因 `-e` 不成立而重试 `os.symlink` 并抛 `FileExistsError`（目标名已占），脚本直接挂。建议守卫改为 `[ -L "$C/config.json" ] || [ -e ... ]` 并在重建前清理旧链。
2. 第 15 行 `os.listdir(src)` 逐文件建链，但 HF `--local-dir` 下载会在模型目录里留 `*.bin`/`mask_decoder.pt` 以及 **指向 `HF_HOME` blobs 的相对软链**（新版 hf CLI 默认启用符号链接）。当 `dst` 与 `src` 不在同一父目录层级时，这些**相对**软链在 `dst` 下会全部悬空（这里 `src`/`dst` 同层，暂时侥幸安全），一旦目录结构调整就会默默指向不存在的权重。建议 `os.symlink(os.path.abspath(os.path.join(src, f)), ...)` 强制绝对路径。
122
警告
wevisone_vl_rknn/scripts/make_probe_emb.py:12
脚本在模块顶层直接干活（`os.makedirs` + 遍历转换），并且对输入 npy 只用 `assert len(arr) == 4` 做校验，带来两个问题：
说明
脚本在模块顶层直接干活（`os.makedirs` + 遍历转换），并且对输入 npy 只用 `assert len(arr) == 4` 做校验，带来两个问题：
1. `SRC = data/npu_emb` 不存在时，`os.makedirs(DST)` 已成功建出一个空目录，随后的 `os.listdir(SRC)` 抛裸 `FileNotFoundError`，栈信息与「请先跑 scripts/board_pull_npu_emb.sh 拉回 embedding」这条真实修复路径无关（同目录 `inject_npu_embed_bf16.py` 是按 key 判存在后提示并跳过，语义更友好）；
2. 两处 `assert` 属于对外部数据的运行时校验，`python -O` 下会被整体剔除，届时形状不符（`reshape(196, 2048)`）会退化成含糊的 `ValueError`，或元素数不同却凑巧能 reshape 时静默产出字节序错位的 bin，而板端 `rkllm_logit_probe.py` 只用 `len(emb) == 196*4*2048*4` 兜底，错位的 embedding 会一路喂进 rkllm，得出的对拍结论整体作废。建议改成显式 `if ... : raise SystemExit(...)`，并在开头校验 `SRC` 存在。
3. 顺带：`print(f"... {interleaved.size*4} B")` 与上一行 `out = os.path.join(...)` 变量名 `out` 与循环内其他含义无冲突但可读性差，建议改名 `out_path`。
建议
SRC = os.path.join(HERE, "data", "npu_emb")
DST = os.path.join(HERE, "data", "probe_emb")
if not os.path.isdir(SRC):
    raise SystemExit(f"missing {SRC}: 先跑 scripts/board_pull_npu_emb.sh 拉回板端 embedding")
os.makedirs(DST, exist_ok=True)

for fn in sorted(os.listdir(SRC)):
123
警告
wevisone_vl_rknn/scripts/prec_ab.py:111
逐张图的分析结果（top8/watch 序列）只累在内存 `out` 中，脚本要跑 6 张图 × 2 精度× 128 token 贪心解码，中途任何异常（0OM、下一张图/ embedding 文件缺失等）都会让已完成的几轮结果全部丢失。建议在循环内每完成一张就刷盘（或 `try/finally` 兜底保存），与同目录 `dump_bf16_full_logits.py` 逐 key 落盘的做法保持一致。
说明
逐张图的分析结果（top8/watch 序列）只累在内存 `out` 中，脚本要跑 6 张图 × 2 精度× 128 token 贪心解码，中途任何异常（0OM、下一张图/ embedding 文件缺失等）都会让已完成的几轮结果全部丢失。建议在循环内每完成一张就刷盘（或 `try/finally` 兜底保存），与同目录 `dump_bf16_full_logits.py` 逐 key 落盘的做法保持一致。
建议
        out[key] = rec
        with open(os.path.join(HERE, "data", "prec_ab_bf16_fp16.json"), "w") as fp:
            json.dump(out, fp, ensure_ascii=False)
124
警告
wevisone_vl_rknn/scripts/prec_ab.py:37
`build_patched` 在每张图的循环里被重复调用，而第二次起 `orig = m.model.get_image_features` 拿到的已经是上一轮返回的 `patched`（因为这里直接赋值覆盖了实例属性，不是包在原始方法外层保存）。结果就是 `orig(...)` 会递归重入上一轮的 patched（虽然本次覆写的返回值不用、结果仍正确，但会多算一次完整视觉塔前向，且一旦日后 patched 内部引入副作用就会跳错数据。建 `inject_npu_embed_*.py` 那种“只 patch 一次 + state 字典切换 embedding”的写法，既能避免重入，也能避免每
说明
`build_patched` 在每张图的循环里被重复调用，而第二次起 `orig = m.model.get_image_features` 拿到的已经是上一轮返回的 `patched`（因为这里直接赋值覆盖了实例属性，不是包在原始方法外层保存）。结果就是 `orig(...)` 会递归重入上一轮的 patched（虽然本次覆写的返回值不用、结果仍正确，但会多算一次完整视觉塔前向，且一旦日后 patched 内部引入副作用就会跳错数据。建 `inject_npu_embed_*.py` 那种“只 patch 一次 + state 字典切换 embedding”的写法，既能避免重入，也能避免每图重复 patch。
建议
    if getattr(m, "_orig_get_image_features", None) is None:
        m._orig_get_image_features = m.model.get_image_features
    orig = m._orig_get_image_features

    def patched(pixel_values, image_grid_thw=None):
        e, d = orig(pixel_values, image_grid_thw)
125
警告
wevisone_vl_rknn/scripts/prec_ab.py:62
`next(f for f in os.listdir(IMGDIR) if f.startswith(key))` 在找不到匹配文件时会抛裸 `StopIteration`（Python 3.7+ 生成器内 `StopIteration` 不再被隐式转成 StopIteration 语义，直接冒泡成 `RuntimeError: generator raised StopIteration` 之类的晦涩栈），而本脚本的 KEYS 是硬编码的 6 个 key，只要 `data/full_imgs` 少一张图（仓库 test.md 里就记录过「主机 data 缺失、需从板端拉回重建」）就会在跑到
说明
`next(f for f in os.listdir(IMGDIR) if f.startswith(key))` 在找不到匹配文件时会抛裸 `StopIteration`（Python 3.7+ 生成器内 `StopIteration` 不再被隐式转成 StopIteration 语义，直接冒泡成 `RuntimeError: generator raised StopIteration` 之类的晦涩栈），而本脚本的 KEYS 是硬编码的 6 个 key，只要 `data/full_imgs` 少一张图（仓库 test.md 里就记录过「主机 data 缺失、需从板端拉回重建」）就会在跑到该 key 时炸掉整轮（与已确认的「结果只在内存里、中途异常全丢」叠加）。建议显式取列表并校验，顺带避免 `StopIteration` 语义坑。
建议
        cands = [f for f in sorted(os.listdir(IMGDIR)) if f.startswith(key)]
        assert cands, f"[{key}] {IMGDIR} 下找不到图片，请先跑 scripts/board_pull_npu_emb.sh 备数据"
        img = Image.open(os.path.join(IMGDIR, cands[0])
                         ).convert("RGB").resize((448, 448))
126
警告
wevisone_vl_rknn/scripts/prepare_quant_data.sh:37
`cd "$HERE"` 的返回值未被检查：`$HERE` 由脚本第 8 行 `$(cd ... && pwd)` 求得，正常必存在，这里问题不大；但真正需要加固的是紧随其后的 `python ../web_vllm_rknn/...` —— 它依赖相对 CWD 的路径，一旦被上层以 `bash -c 'cd /x && bash prepare_quant_data.sh'` 之类方式间接改写工作目录（或该 repo 未与 web_vllm_rknn 同级 clone），报错信息是「No such file or directory」而非明确指向依赖缺失。建议改用绝对路径 `$HERE/..
说明
`cd "$HERE"` 的返回值未被检查：`$HERE` 由脚本第 8 行 `$(cd ... && pwd)` 求得，正常必存在，这里问题不大；但真正需要加固的是紧随其后的 `python ../web_vllm_rknn/...` —— 它依赖相对 CWD 的路径，一旦被上层以 `bash -c 'cd /x && bash prepare_quant_data.sh'` 之类方式间接改写工作目录（或该 repo 未与 web_vllm_rknn 同级 clone），报错信息是「No such file or directory」而非明确指向依赖缺失。建议改用绝对路径 `$HERE/../web_vllm_rknn/...`（脚本里已有 `DEMO` 风格常量可复用）。
建议
cd "$HERE"
QUANT_PY="$HERE/../web_vllm_rknn/rknn-llm/examples/multimodal_model_demo/data/make_input_embeds_for_quantize.py"
[ -f "$QUANT_PY" ] || { echo "缺依赖：$QUANT_PY（需与 web_vllm_rknn 同级 clone）"; exit 1; }
python "$QUANT_PY" --path="$HERE/models/WeVisOne-VL-2B" --model_type=qwen3vl
127
警告
wevisone_vl_rknn/scripts/prepare_quant_data.sh:15
`curl -sL --retry 3` 静默失败：curl 在 HTTP 404 时仍返回 0（未加 `-f`），此时 `-o` 会把 GitHub 的 404 HTML 页面写成 `livingroom.jpg`，脚本继续跑并生成一份「图片全是 HTML」的校准集，直到量化阶段才以难以定位的形式报错。
说明
`curl -sL --retry 3` 静默失败：curl 在 HTTP 404 时仍返回 0（未加 `-f`），此时 `-o` 会把 GitHub 的 404 HTML 页面写成 `livingroom.jpg`，脚本继续跑并生成一份「图片全是 HTML」的校准集，直到量化阶段才以难以定位的形式报错。
建议加 `-f` 让 HTTP 错误码非零退出，并在下载后校验文件非空。
建议
  [ -s "$IMGDIR/$im" ] || curl -fsSL --retry 3 \
    "https://raw.githubusercontent.com/Tencent/WeVisOne-VL/main/demo/examples/images/$im" \
    -o "$IMGDIR/$im" || { echo "下载失败：$im"; rm -f "$IMGDIR/$im"; exit 1; }
128
警告
wevisone_vl_rknn/scripts/prepare_quant_data.sh:32
`prepare_quant_data.sh` 里步骤 2 的写入路径与步骤 1/3 不一致，会对错工作目录：
说明
`prepare_quant_data.sh` 里步骤 2 的写入路径与步骤 1/3 不一致，会对错工作目录：
• 第 8/12 行用 `HERE` 算出 `IMGDIR="$HERE/data/datasets"` 下载图片（与 CWD 无关）；
• 但步骤 2 的内联 python 在第 32 行写的是 **CWD 相对路径** `open("data/datasets.json", "w")`，而 `cd "$HERE"` 直到第 37 行才执行；脚本头注释（第 6 行）自己也写了“该脚本按 CWD 相对路径读写 data/，故必须在本目录根下运行”。
后果：只要不从 `wevisone_vl_rknn/` 目录里调用（例如 `bash vit_align/../wevisone_vl_rknn/scripts/prepare_quant_data.sh`、从仓库根目录跑、或 CI/别的 shell 里跑），`datasets.json` 就会静默写到当前目录（甚至报 `No such file or directory: 'data/datasets.json'`，因为目标 `data/` 可能不存在）；即使写了，也会污染调用方的仓库目录，而步骤 3 读的是 `$HERE/data/`。同时 `python3 - "$IMGDIR"` 块内 `import os` 未使用。
建议把 `cd "$HERE"` 提到变量定义之后、第一次读写 data/ 之前（并删掉后面重复的那次）：
```bash
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
export PYTHONNOUSERSITE=1
```
（同理第 32 行可写成 `os.path.join(imgdir, "..", "datasets.json")` 彻底消除 CWD 依赖。）
129
警告
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:346
`drive()` 的续推循环没有对 `chosen` 做空值兜底。`masked_argmax` 在 logits 行为空（`arr` 长度 0，例如 runtime 回传 `vocab_size>0` 但指针内容/行数异常）时会返回 `raw_top1=None`，此时 `chosen != tok` 成立 → `self.pending = None`、`pause_now = True`；drive 里 `ret = lib.rkllm_run(...)` 会把 `None` 送进 `(ctypes.c_int32 * 1)(chosen)` 或 `self.id2text.get(N
代码
第 336–356 行
336
337    def drive(self, emb_buf, prompt):
338        """首帧 multimodal → 每次回调 return 1 暂停后注入合法 token 续推。
339
340        待实证语义（一次板跑回答）：注入 token 是「替换被暂停的非法步」还是
341        「追加」；非法步 KV 是否需先 rkllm_clear_kv_cache 回滚。v0 先不回滚
342        （header note：区间回滚需 start/end pos，我们未追踪位置），观察输出
343        里非法 token 是否残留来判定 runtime 行为。
344        """
345        self.first_run(emb_buf, prompt)
346        while self.pause_now and not self.abort and self.n_steps < self.max_new:
347            chosen = self.pending
348            self.pause_now = False
349            self.pending = None
350            inp, ip, arr = self._resume(chosen)
351            ret = lib.rkllm_run(self.h, ctypes.byref(inp), ctypes.byref(ip), None)
352            self.proto.feed(chosen)   # 注入的 token 由我们记账（不会再走回调）
353            self.seq.append(chosen)
354            self.write({"event": "resume", "ret": ret, "injected": chosen,
355                        "steps": self.n_steps, "seq_len": len(self.seq)})
356            if ret != 0:

说明
`drive()` 的续推循环没有对 `chosen` 做空值兜底。`masked_argmax` 在 logits 行为空（`arr` 长度 0，例如 runtime 回传 `vocab_size>0` 但指针内容/行数异常）时会返回 `raw_top1=None`，此时 `chosen != tok` 成立 → `self.pending = None`、`pause_now = True`；drive 里 `ret = lib.rkllm_run(...)` 会把 `None` 送进 `(ctypes.c_int32 * 1)(chosen)` 或 `self.id2text.get(None, "")`，前者抛 TypeError 直接崩在回调外，后者静默注入空 prompt 造成无意义续推。同时 drive 里 `arr` 这个变量名承载的是 `keep`（c_char_p / 数组），命名也与实际含义不符。
建议
        while self.pause_now and not self.abort and self.n_steps < self.max_new:
            chosen = self.pending
            self.pause_now = False
            self.pending = None
            if chosen is None:      # masked_argmax 无候选：无法干预，直接收尾
                self.write({"event": "resume_skip", "reason": "chosen is None"})
                break
            inp, ip, keep = self._resume(chosen)
130
警告
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:263
`state != 0` 就一律当成「收尾回调」并 return 2，但 `rkllm.h` 的 `LLMCallState` 中 1=`RKLLM_RUN_WAITING`（等待 UTF-8 组合完整字符，属于**正常生成中间态**，仍会携带本步 token/logits），只有 2=FINISH、3=ERROR 才是终止态。
代码
第 253–273 行
253    def write(self, rec):
254        self.log.write(json.dumps(rec, ensure_ascii=False) + "\n")
255        self.log.flush()
256        sys.stderr.write("  " + json.dumps(rec, ensure_ascii=False)[:160] + "\n")
257        sys.stderr.flush()
258
259    def cb(self, result, userdata, state):
260        r = result.contents
261        tok = r.token_id
262        rec = {"step": self.n_steps, "state": state, "emitted": tok}
263        if state != 0:  # 收尾回调（2=FINISH）：记账放行，勿再暂停（v1 误续推）
264            self.n_steps += 1
265            self.write(rec)
266            return 2
267        if r.text:
268            rec["text"] = r.text.decode("utf-8", "replace")
269        want_logits = (r.logits.vocab_size > 0 and r.logits.num_tokens > 0)
270        if want_logits:
271            import array
272            n = r.logits.vocab_size
273            base = ctypes.addressof(r.logits.logits.contents)

说明
`state != 0` 就一律当成「收尾回调」并 return 2，但 `rkllm.h` 的 `LLMCallState` 中 1=`RKLLM_RUN_WAITING`（等待 UTF-8 组合完整字符，属于**正常生成中间态**，仍会携带本步 token/logits），只有 2=FINISH、3=ERROR 才是终止态。
按当前写法，多字节 UTF-8 落在 WAITING 的那些步会被直接记为 `emitted`、跳过 logits 计算与状态机约束（`proto.feed` 也没走），既污染了 steps.jsonl 的序列（这些 token 之后可能还会再回调一次），也让约束在这些步上完全失效。应只对 `state >= 2` 走收尾分支。
建议
        if state >= 2:  # 仅 FINISH/ERROR 是收尾态；1=WAITING 仍在生成中，勿当收尾
            self.n_steps += 1
            self.write(rec)
            return 2
131
警告
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:326
`id2text` 只登记了协议 token、逗号(11) 和空格(220)，但被 mask 判定为「合法」而可能被选为 `chosen` 的 token 远不止这些（协议里 `<ref>xxx</ref>` 的文本段、`none` 中的字母 `n/o/e` 等，见 dump_protocol_ids.py 的 NAMES 与板端实测输出 `<ref>persons</ref>`）。这些 id 走 `.get(chosen, "")` 会拿到空串，于是向 PROMPT 注入长度为 0 的内容——续推退化成「空 prompt 继续生成」，steps.jsonl 里却记成一次正常注入，很容易把探针
代码
第 316–336 行
316        inp = RKLLMInput()
317        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(RKLLMInput))
318        inp.role = b"user"
319        keep = None
320        if self.resume == "token":
321            tok_arr = (ctypes.c_int32 * 1)(chosen)
322            inp.input_type = 2  # RKLLM_INPUT_TOKEN
323            inp.token_input.input_ids = tok_arr
324            keep = tok_arr
325        else:
326            txt = ctypes.c_char_p(self.id2text.get(chosen, "").encode())
327            inp.input_type = 1  # RKLLM_INPUT_PROMPT
328            inp.prompt_input = txt
329            keep = txt
330        ip = RKLLMInferParam()
331        ctypes.memset(ctypes.byref(ip), 0, ctypes.sizeof(RKLLMInferParam))
332        ip.mode = 2          # 仍走 GET_LOGITS 以便下一步继续拿 logits
333        ip.keep_history = 1  # 保留已生成 KV
334        ip.max_new_tokens = max(1, self.max_new - self.n_steps)
335        return inp, ip, keep

说明
`id2text` 只登记了协议 token、逗号(11) 和空格(220)，但被 mask 判定为「合法」而可能被选为 `chosen` 的 token 远不止这些（协议里 `<ref>xxx</ref>` 的文本段、`none` 中的字母 `n/o/e` 等，见 dump_protocol_ids.py 的 NAMES 与板端实测输出 `<ref>persons</ref>`）。这些 id 走 `.get(chosen, "")` 会拿到空串，于是向 PROMPT 注入长度为 0 的内容——续推退化成「空 prompt 继续生成」，steps.jsonl 里却记成一次正常注入，很容易把探针结论带偏。至少应对未登记的 id 显式记事件并终止，而不是注入空串。
建议
            s = self.id2text.get(chosen)
            if s is None:   # 无文本反查表：无法用 PROMPT 注入，避免喂空 prompt
                return None
            txt = ctypes.c_char_p(s.encode())
132
警告
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:389
`param.max_new_tokens = 64` 与 `--max-new`（默认 48，board runner 可传更大值）是两套互不相干的值：init 里写死 64，drive/`_resume` 用的是 `a.max_new`。`RKLLMInferParam.max_new_tokens` 虽然会在 run 时覆盖 init 值，但一旦 `--max-new` 传 >64，init 侧的 64 会与 `max_context_len=4096` 一起构成隐性截断上限（且 `_resume` 里 `max(1, self.max_new - self.n_steps)` 在 n_
代码
第 379–399 行
379        ip.keep_history = 0
380        ip.max_new_tokens = self.max_new
381        ret = lib.rkllm_run(self.h, ctypes.byref(inp), ctypes.byref(ip), None)
382        self.write({"event": "first_run", "ret": ret, "steps": self.n_steps})
383
384
385def init_model(model_path):
386    lib.rkllm_createDefaultParam.restype = RKLLMParam
387    param = lib.rkllm_createDefaultParam()
388    param.model_path = model_path.encode()
389    param.max_context_len = 4096
390    param.max_new_tokens = 64
391    param.top_k = 1
392    param.temperature = 0.0
393    param.repeat_penalty = 1.2
394    param.skip_special_token = True
395    param.ignore_eos_token = False
396    param.is_async = False
397    param.extend_param.base_domain_id = 1
398    return param

说明
`param.max_new_tokens = 64` 与 `--max-new`（默认 48，board runner 可传更大值）是两套互不相干的值：init 里写死 64，drive/`_resume` 用的是 `a.max_new`。`RKLLMInferParam.max_new_tokens` 虽然会在 run 时覆盖 init 值，但一旦 `--max-new` 传 >64，init 侧的 64 会与 `max_context_len=4096` 一起构成隐性截断上限（且 `_resume` 里 `max(1, self.max_new - self.n_steps)` 在 n_steps 超 max_new 后恒为 1，循环看似还在跑实则每步只允许 1 token），排查代价高。建议 init 直接使用 CLI 值，单一真源。
建议
    param.max_context_len = 4096
    param.max_new_tokens = max_new   # 与 --max-new 单一真源，避免 >64 时被 init 默认截断
133
警告
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:419
`init_model(a.model)` 在 `Runner(...)` 之后才被调用，而 `Runner.__init__` 里已经 `open(...steps.jsonl, "w")` 截断输出。后果：模型 init 失败时脚本走 `sys.exit(1)`，outdir 里留下一份**空** steps.jsonl；`analyze_constrained_spike.py` 只捕获 `FileNotFoundError`，读到空文件时会 `json.loads('')` 抛 JSONDecodeError（或统计出 `n_steps=0` 的假结果），把「模型没起来」误报成「STI
代码
第 409–429 行
409    ap.add_argument("--resume", default="prompt", choices=["prompt", "token"],
410                    help="续推注入方式：prompt=文本（v2）/ token=id（v1，已证冻结）")
411    a = ap.parse_args()
412
413    os.makedirs(a.outdir, exist_ok=True)
414    ids = load_ids(a.ids)
415    emb = open(a.emb, "rb").read()
416    assert len(emb) == N_TOK * N_OUT * EMB * 4, f"emb size {len(emb)}"
417    buf = ctypes.create_string_buffer(emb, len(emb))  # 须比整个 run 存活
418
419    runner = Runner(None, ids, a.outdir, a.max_new, resume=a.resume)
420    cbs = RKLLMCallback()
421    cbs.result_callback = ResultCb(runner.cb)
422    cbs.tokenizer_callback = TokCb()
423    cbs.embed_callback = EmbCb()
424
425    param = init_model(a.model)
426    handle = ctypes.c_void_p()
427    lib.rkllm_init.argtypes = [ctypes.POINTER(ctypes.c_void_p),
428                               ctypes.POINTER(RKLLMParam), ctypes.POINTER(RKLLMCallback)]
429    lib.rkllm_init.restype = ctypes.c_int

说明
`init_model(a.model)` 在 `Runner(...)` 之后才被调用，而 `Runner.__init__` 里已经 `open(...steps.jsonl, "w")` 截断输出。后果：模型 init 失败时脚本走 `sys.exit(1)`，outdir 里留下一份**空** steps.jsonl；`analyze_constrained_spike.py` 只捕获 `FileNotFoundError`，读到空文件时会 `json.loads('')` 抛 JSONDecodeError（或统计出 `n_steps=0` 的假结果），把「模型没起来」误报成「STILL-TRUNC」。另外 `main()` 里 `emb = open(...).read()`、`load_ids` 里 `json.load(open(path))` 同样没有 with/关闭，异常路径句柄泄漏。建议：先 init 成功再建 Runner（或先写一条 `{"event":"init", "ret":ret}` 记录），文件读写统一用 with。
建议
    param = init_model(a.model, a.max_new)
    handle = ctypes.c_void_p()
    lib.rkllm_init.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(RKLLMParam), ctypes.POINTER(RKLLMCallback)]
    lib.rkllm_init.restype = ctypes.c_int
    ret = lib.rkllm_init(ctypes.byref(handle), ctypes.byref(param), ctypes.byref(cbs))
    print(f"[init] ret={ret}", flush=True)
    if ret != 0:
        sys.exit(1)
    runner = Runner(handle, ids, a.outdir, a.max_new, resume=a.resume)
    cbs = RKLLMCallback()
134
警告
wevisone_vl_rknn/scripts/rkllm_constrained_probe.py:289
`return 1` 冻结分支与「非法步干预」分支共用同一条 `pause_now` 路径：abort 时 `self.pending` 仍是上一次干预遗留的 token（或 None，见另一条空值问题），且 `first_run`/`_resume` 返回的 `ret != 0` 时既不记录 `first_run` 的失败也不置 `abort`——`first_run` 只把 ret 写进 jsonl 就进入 while，若首帧 run 就失败（ret!=0、回调一次没进）则 `pause_now` 为 False，脚本直接打印 `steps=0 seq_len=0` 的「成功」收尾。建议：
代码
第 279–299 行
279            rec.update(logits_nt=r.logits.num_tokens, raw_top1=raw1,
280                       chosen=chosen, overridden=overridden,
281                       illegal=self.proto.mask_illegal(tok))
282        self.n_steps += 1
283        # v1 教训：续推后回调带 emitted=0 占位（text='!'）。占位=无真实 token，
284        # 不入 seq；连续占位=生成器冻结，≥5 次判死早停（v1 烧满 48 步的教训）。
285        if tok == 0:
286            self.n_zero += 1
287            rec["note"] = "freeze-abort" if self.n_zero >= 5 else "placeholder"
288            self.write(rec)
289            if self.n_zero >= 5:
290                self.abort = True
291                return 1          # 回卷到 drive，drive 见 abort 即停
292            return 2              # 放行占位，生成继续
293        self.n_zero = 0
294        self.write(rec)
295
296        # 放行判断：无 logits（如收尾步）或 chosen==emitted → 继续。
297        if not want_logits:
298            self.proto.feed(tok)
299            self.seq.append(tok)

说明
`return 1` 冻结分支与「非法步干预」分支共用同一条 `pause_now` 路径：abort 时 `self.pending` 仍是上一次干预遗留的 token（或 None，见另一条空值问题），且 `first_run`/`_resume` 返回的 `ret != 0` 时既不记录 `first_run` 的失败也不置 `abort`——`first_run` 只把 ret 写进 jsonl 就进入 while，若首帧 run 就失败（ret!=0、回调一次没进）则 `pause_now` 为 False，脚本直接打印 `steps=0 seq_len=0` 的「成功」收尾。建议：abort 分支显式 `self.pending = None`；`first_run` 在 `ret != 0` 时置 `self.abort = True` 并在 drive 里先判 abort 再进循环。
建议
            if self.n_zero >= 5:
                self.abort = True
                self.pause_now = False
                self.pending = None
                return 1          # 回卷到 drive，drive 见 abort 即停
135
警告
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:287
`assert len(emb) == ...` 用作外部输入（`--emb` 文件）的运行时校验：在 `python -O` 下会被整条剥离，尺寸不符的 embedding 会被直接交给 `rkllm_run`，按本脚本注释里记录的经验（结构体/长度不匹配 → 段错误且无 flush 不留痕），排查成本极高。
说明
`assert len(emb) == ...` 用作外部输入（`--emb` 文件）的运行时校验：在 `python -O` 下会被整条剥离，尺寸不符的 embedding 会被直接交给 `rkllm_run`，按本脚本注释里记录的经验（结构体/长度不匹配 → 段错误且无 flush 不留痕），排查成本极高。
建议换成显式 `if ... : raise SystemExit(...)`。
建议
    with open(a.emb, "rb") as f:
        emb = f.read()
    if len(emb) != N_TOK * N_OUT * EMB * 4:
        raise SystemExit(f"emb size {len(emb)} != {N_TOK * N_OUT * EMB * 4}（{a.emb}）")
136
警告
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:291
`run_mode` 返回非 0（`rkllm_init` 失败）时直接 `return ret`，外层循环不中断也不累积退出码，main 最后无条件打印 `PROBE DONE` 并以 0 退出。本脚本由多个板端 runner 通过 `RC=$?` 判定成败：若因 fp16 模型未推上板、emb 尺寸不符等原因 init 失败，runner 仍会报 `probe rc=0`、`DONE`，而 dump 文件其实不存在（只能靠后续 `ls`/pull 环节间接发现），严重拖长排障。建议收集各 mode 返回码，非 0 则 `sys.exit`。
说明
`run_mode` 返回非 0（`rkllm_init` 失败）时直接 `return ret`，外层循环不中断也不累积退出码，main 最后无条件打印 `PROBE DONE` 并以 0 退出。本脚本由多个板端 runner 通过 `RC=$?` 判定成败：若因 fp16 模型未推上板、emb 尺寸不符等原因 init 失败，runner 仍会报 `probe rc=0`、`DONE`，而 dump 文件其实不存在（只能靠后续 `ls`/pull 环节间接发现），严重拖长排障。建议收集各 mode 返回码，非 0 则 `sys.exit`。
建议
    bad = []
    for m in [int(x) for x in a.modes.split(",")]:
        rc = run_mode(a.model, buf, os.path.join(a.outdir, f"mode{m}"), m, a.max_new)
        if rc:
            bad.append((m, rc))
    if bad:
        print(f"PROBE FAILED modes={bad}", flush=True)
        sys.exit(1)
    print("PROBE DONE", flush=True)
137
警告
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:200
`cbs` 是 `run_mode` 的局部变量，而 `rkllm_run` 的调用方持有的回调对象只在整个函数期间被引用。虽然当前是同步调用、函数返回前仍存活，但 `lib.rkllm_destroy(handle)` 之前若 runtime 内部（异步收尾）仍会回调，`cbf`/`cbs` 一旦在解释器优化或后续重构中提前释放，就会变成野指针回调（表现为板上无 traceback 的段错误，正是本脚本注释里反复提到的老坑）。建议把回调可调用对象挂到 handle 生命周期上，例如 `cbf._keepalive = cbs` 并在 `rkllm_destroy` 之后再释放引用（或模块级
说明
`cbs` 是 `run_mode` 的局部变量，而 `rkllm_run` 的调用方持有的回调对象只在整个函数期间被引用。虽然当前是同步调用、函数返回前仍存活，但 `lib.rkllm_destroy(handle)` 之前若 runtime 内部（异步收尾）仍会回调，`cbf`/`cbs` 一旦在解释器优化或后续重构中提前释放，就会变成野指针回调（表现为板上无 traceback 的段错误，正是本脚本注释里反复提到的老坑）。建议把回调可调用对象挂到 handle 生命周期上，例如 `cbf._keepalive = cbs` 并在 `rkllm_destroy` 之后再释放引用（或模块级 `_KEEP.append(cbf)`，destroy 后清空）。
138
警告
wevisone_vl_rknn/scripts/yolo_crosscheck.py:38
`glob.glob(f"{p}_*.jpg")[0]` 在匹配不到文件时抛 `IndexError` 直接中断整个脚本，而后续 19 张图本可继续对账；`cv2.imread` 同理，读不到时返回 `None`，第 39 行 `img.shape` 会抛 `AttributeError`。
说明
`glob.glob(f"{p}_*.jpg")[0]` 在匹配不到文件时抛 `IndexError` 直接中断整个脚本，而后续 19 张图本可继续对账；`cv2.imread` 同理，读不到时返回 `None`，第 39 行 `img.shape` 会抛 `AttributeError`。
这类交叉验证脚本最需要在单图缺失时跳过并汇总告警，否则一条坏数据就吞掉全部结论。
建议
    hits = glob.glob(f"{p}_*.jpg")
    if not hits:
        print(f"[skip] 未找到 {p}_*.jpg（cwd={os.getcwd()}）"); continue
    img = cv2.imread(hits[0])
    if img is None:
        print(f"[skip] 图片读取失败：{hits[0]}"); continue
    h0,w0 = img.shape[:2]
139
警告
wevisone_vl_rknn/scripts/yolo_crosscheck.py:48
输出目录 `/tmp/wevisone_ab_boxed/` 从未创建：`cv2.imwrite` 在目录不存在时只打一条 OpenCV 告警并静默返回 False（不抛异常），脚本仍打印完整的 IoU 汇总表，看起来一切正常，但叠框对比图一张都没落盘——而 `test.md:42` 记录结论时引用的正是这批叠框图。
说明
输出目录 `/tmp/wevisone_ab_boxed/` 从未创建：`cv2.imwrite` 在目录不存在时只打一条 OpenCV 告警并静默返回 False（不抛异常），脚本仍打印完整的 IoU 汇总表，看起来一切正常，但叠框对比图一张都没落盘——而 `test.md:42` 记录结论时引用的正是这批叠框图。
脚本第 12 行刚 chdir 到 `__file__` 所在目录（`scripts/`），而 `test.md` 记录的产物在 `data/ab_boxed/`，路径也与文档不符。建议显式建目录并检查 imwrite 返回值。
建议
    outdir = "/tmp/wevisone_ab_boxed"; os.makedirs(outdir, exist_ok=True)
    ok = cv2.imwrite(f"{outdir}/cmp_{p}.jpg", cv2.resize(dv,(448,448)))
    if not ok: print(f"[warn] 写图失败：cmp_{p}.jpg")
140
警告
wevisone_vl_rknn/scripts/yolo_crosscheck.py:12
`os.chdir(os.path.dirname(os.path.abspath(__file__)))` 把工作目录切到 `scripts/`，随后 `glob.glob(f"{p}_*.jpg")` 就只在 `scripts/` 下找测试图。仓库内没有任何说明指向这些 `{hash}_*.jpg` 的存放位置（`test.md:42` 只提到产物目录 `data/ab_boxed/`），按当前 chdir 目标几乎必然匹配不到文件，与上面第 38 行的 `IndexError` 叠在一起会让脚本首张图就崩。
说明
`os.chdir(os.path.dirname(os.path.abspath(__file__)))` 把工作目录切到 `scripts/`，随后 `glob.glob(f"{p}_*.jpg")` 就只在 `scripts/` 下找测试图。仓库内没有任何说明指向这些 `{hash}_*.jpg` 的存放位置（`test.md:42` 只提到产物目录 `data/ab_boxed/`），按当前 chdir 目标几乎必然匹配不到文件，与上面第 38 行的 `IndexError` 叠在一起会让脚本首张图就崩。
建议把图片根目录提为常量并指向 `data/ab_boxed/`（或删除 chdir、显式拼接绝对路径）。
建议
IMG_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ab_boxed")
os.chdir(IMG_ROOT)
141
警告
wevisone_vl_rknn/scripts/yolo_crosscheck.py:26
`yolo_persons` 里 `sc = out[4]` 把「第 5 行是物体置信度」写死（YOLOv8 的 [84, 8400]：4 box + 80 cls）。本脚本结论直接用于判定 WeVisOne 框的准确性，一旦换权重（如 YOLOv5 的 [25200, 85] 布局、或多一个 obj 通道），会静默地把类别分数当置信度用，得到的「mean IoU」全是假数据而不会有任何报错。建议改为按 `out.shape[0]` 推断布局（`out.shape[0] == 4 + nc`），或在加载后断言 `out.shape == (84, 8400)`，让模型不匹配立即失败。另外 NM
说明
`yolo_persons` 里 `sc = out[4]` 把「第 5 行是物体置信度」写死（YOLOv8 的 [84, 8400]：4 box + 80 cls）。本脚本结论直接用于判定 WeVisOne 框的准确性，一旦换权重（如 YOLOv5 的 [25200, 85] 布局、或多一个 obj 通道），会静默地把类别分数当置信度用，得到的「mean IoU」全是假数据而不会有任何报错。建议改为按 `out.shape[0]` 推断布局（`out.shape[0] == 4 + nc`），或在加载后断言 `out.shape == (84, 8400)`，让模型不匹配立即失败。另外 NMS 阈值 0.35 / IoU 0.5 也建议提成常量，方便复现。
建议
    out = sess.run(None,{iname:s.transpose(2,0,1)[None]})[0][0]   # [84,8400]
    assert out.shape[0] == 84, f"非 YOLOv8 布局: {out.shape}"
    sc = out[4]; keep = np.where(sc>CONF_THR)[0]
142
警告
wevisone_vl_rknn/scripts/yolo_crosscheck.py:38
`os.chdir` 之后用 `glob.glob(f"{p}_*.jpg")[0]` 隐式假设「每张图只有一个匹配」：若同一 hash 前缀存在多张图（重跑/多帧），会随机取到非预期的一张，而 `picked[:3]` 与 IoU 结果看起来完全正常，结论却是对错图得出的。建议 `matches = sorted(glob.glob(...))`，`len(matches) != 1` 时打印告警并跳过该图。
说明
`os.chdir` 之后用 `glob.glob(f"{p}_*.jpg")[0]` 隐式假设「每张图只有一个匹配」：若同一 hash 前缀存在多张图（重跑/多帧），会随机取到非预期的一张，而 `picked[:3]` 与 IoU 结果看起来完全正常，结论却是对错图得出的。建议 `matches = sorted(glob.glob(...))`，`len(matches) != 1` 时打印告警并跳过该图。
建议
    matches = sorted(glob.glob(f"{p}_*.jpg"))
    if len(matches) != 1:
        print(f"[skip] {p}: 匹配到 {len(matches)} 张图，跳过"); continue
    f = matches[0]
143
提示
.gitignore:130
`/wevisone_vl_rknn/onnx/` 是一条**死规则**：本目录的 ONNX 产物并不落在 `wevisone_vl_rknn/onnx/`。
代码
第 120–133 行
120# 追加（2026-12-08）：板端数据备份 / w8a8 真实行人图（隐私）
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
`/wevisone_vl_rknn/onnx/` 是一条**死规则**：本目录的 ONNX 产物并不落在 `wevisone_vl_rknn/onnx/`。
`export_vision.sh` 在 `cd "$DEMO"` 之后才产出 onnx（第 17/23/25 行），$DEMO = `wevisone_vl_rknn/../web_vllm_rknn/rknn-llm/examples/multimodal_model_demo`，所以 `onnx/wevisone_vl_vision.onnx`（test.md 记录 1.63 GB）实际在 **web_vllm_rknn 那一侧**；`compare_vision_sim.py:12` 的 `ONNX = f"{DEMO}/onnx/wevisone_vl_vision.onnx"` 也印证了这一点。
两个后果：
1. 这行没起到任何拦截作用，真正的 1.6 GB ONNX 落在 `web_vllm_rknn/rknn-llm/...`，而该路径已被第 37 行 `/web_vllm_rknn/rknn-llm/` 整体忽略（属于别人仓库，我们往里面写产物本身就是上一个问题）；
2. 后来者看到这条规则会误以为 wevisone 的 onnx 已被处理，一旦有人把导出改成本地输出目录（比如给 export_vision.py 加 `--output_dir`），大文件就会直接进暂存区。
建议：删掉这条无效规则，或按真实落盘位置补一条 `web_vllm_rknn/rknn-llm/examples/multimodal_model_demo/onnx/wevisone_*`（顺带修脚本，把 wevisone 产物写到本目录 `onnx/` 下再让这条规则真正生效）。
144
提示
.gitignore:132
与已确认的 `rr_ab_*` 漏 txt 同一个坑，这里是 **attr 侧漏掉了非 json 产物**：
代码
第 122–133 行
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
与已确认的 `rr_ab_*` 漏 txt 同一个坑，这里是 **attr 侧漏掉了非 json 产物**：
`make_attr_json.py` 除了写 `data/json_mars_zh_attr/*.json`，还会写 `_meta.json`（第 96 行），但它在 `out_dir` 里，被本行目录规则盖住了（OK）。真正漏的是 **幂等锁文件**：`extract_mars_zh.sh:39/42` 写 `cache/mtrain_at.done` / `cache/mtest_a.done`，`cache/` 已有规则（第 83 行）——OK。
但目录级规则把**整个目录**吞掉后，一个常见工作流会被默默坑掉：`make_attr_json.py --out-dir /tmp/json_attr_smoke` 这类冒烟产物不在忽略范围（预期如此），而正式产物目录内若后续需要放一个需要入库的小文件（例：人工修正的属性词表补丁 / 摇测过的样本子集）， git 会完全看不见它，且 `git status` 不提示（需 `-uall`）——这是目录级忽略的陷阱。
建议改成只忽内容、不忽目录，便于后续加 `!` 白名单：
```
/vit_align/data/json_mars_zh_attr/*
!/vit_align/data/json_mars_zh_attr/*.md # 如需保留说明文件
```
同理适用于本批其他目录级规则（`/wevisone_vl_rknn/data/` 等）。
145
提示
.gitignore:128
本次在 vit_align 里加了一整套属性短 query 链路（`configs/attr_lexicon.yaml`、`data/attr_query.py`、`tools/make_attr_json.py`、`tools/extract_attr_query.py`、`configs/mars_zh_attr.yaml`，以及 `train.py` 新增 `train_json_dir` 分支、`eval.py` 新增 `eval_attr`/`--attr-cache`/`--attr-prefix-cache`），但 `vit_align/BUILD_CHANGES.md` 沿用的
代码
第 118–133 行
118
119# ============================================================
120# 追加（2026-12-08）：板端数据备份 / w8a8 真实行人图（隐私）
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
本次在 vit_align 里加了一整套属性短 query 链路（`configs/attr_lexicon.yaml`、`data/attr_query.py`、`tools/make_attr_json.py`、`tools/extract_attr_query.py`、`configs/mars_zh_attr.yaml`，以及 `train.py` 新增 `train_json_dir` 分支、`eval.py` 新增 `eval_attr`/`--attr-cache`/`--attr-prefix-cache`），但 `vit_align/BUILD_CHANGES.md` 沿用的惯例是“每个特性底部追加一条”（最后一条停在 2026-11-26），本次没跟进。
这套链路里有几个典型需要落文档的坑：属性变体靠 seed 冻结落盘（改 seed/词表 = 得重新生成 json + 重提 `mtrain_at_*` 缓存，否则 `train.py:84` 的 caption 数校验会直接挂）、`train_json_dir` 与 `json_dir` 分目录（train 读 attr 版、test 读原 版）、短 query 口径只能做实验间相对比较。
建议补一条 2026-12-21 条目（并在 `mars_zh_attr.yaml` 里注明“改词表/seed 后需重跑 `extract_mars_zh.sh attr`”）。
146
提示
.gitignore:125
本次在 `.gitignore` 里给 `wevisone_vl_rknn` 开了一整套目录级忽略（models/artifacts/onnx/data），但**新目录本身没有任何 README/初始化脚本**保证这些目录可创建（`download_model.sh` 有 `hf --local-dir` 会建 `models/`，但 `artifacts/`、`data/` 靠导出脚本 `mv` 直接写入，本次已在 `export_rkllm.sh` 等地反馈过 `mv` 目的地目录不存在会挂）。
代码
第 115–133 行
115/web_vllm_rknn/scripts/deploy/board_pull/
116/web_vllm_rknn/scripts/deploy/alerts_verify/
117/web_vllm_rknn/scripts/deploy/alerts_verify_result/**/*.jpg
118
119# ============================================================
120# 追加（2026-12-08）：板端数据备份 / w8a8 真实行人图（隐私）
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
本次在 `.gitignore` 里给 `wevisone_vl_rknn` 开了一整套目录级忽略（models/artifacts/onnx/data），但**新目录本身没有任何 README/初始化脚本**保证这些目录可创建（`download_model.sh` 有 `hf --local-dir` 会建 `models/`，但 `artifacts/`、`data/` 靠导出脚本 `mv` 直接写入，本次已在 `export_rkllm.sh` 等地反馈过 `mv` 目的地目录不存在会挂）。
另外仓库已有的 `/data/*` + `!` 白名单写法（第 65-71 行）说明项目存量惯例是“忽内容、放白名单”，本次新增的四条却是“忽整个目录”写法，两种风格共存。建议：
1. 新增区里注明每条对应哪个脚本的产物（models→download_model.sh / make_compat_dir.sh，artifacts→export_*.sh，data→prepare_quant_data.sh + 板端拉回）；
2. 若日后需要把 `data/` 下的小体积对比结果（如 `compare_cross.json`）入库，目录级规则会静默拦下，建议预先写成 `/wevisone_vl_rknn/data/*` + 需要的 `!` 项。
147
提示
.gitignore:128
本次三条 wevisone 目录规则都用了绝对路径形式（前导 `/`，仅匹配 `wevisone_vl_rknn/xxx/` 本身），而仓库已有的 `third_party/`、`build/`、`__pycache__/` 等用的是无前缀形式。两种风格本身没问题，但本次新增的目录规则与仓库已有的 `!/...` 白名单惯例（第 66-71 行）搭配时是个陷阱：目录一旦被整体忽略，git **不会进入该目录**，后续的 `!/wevisone_vl_rknn/data/xxx.json` 不生效（必须写成“忽内容 + 放目录”：`/wevisone_vl_rknn/data/*` 配合 `!/
代码
第 118–133 行
118
119# ============================================================
120# 追加（2026-12-08）：板端数据备份 / w8a8 真实行人图（隐私）
121# ============================================================
122data.bak*/
123web_vllm_rknn/scripts/eval/w8a8_ab/images/
124
125# ============================================================
126# 追加（2026-12-21）：wevisone 模型/实验数据、attr 训练 json、reranker A/B 隐私数据
127# ============================================================
128/wevisone_vl_rknn/models/
129/wevisone_vl_rknn/artifacts/
130/wevisone_vl_rknn/onnx/
131/wevisone_vl_rknn/data/
132/vit_align/data/json_mars_zh_attr/
133/structbert_npu/rkllm/rr_ab_*

说明
本次三条 wevisone 目录规则都用了绝对路径形式（前导 `/`，仅匹配 `wevisone_vl_rknn/xxx/` 本身），而仓库已有的 `third_party/`、`build/`、`__pycache__/` 等用的是无前缀形式。两种风格本身没问题，但本次新增的目录规则与仓库已有的 `!/...` 白名单惯例（第 66-71 行）搭配时是个陷阱：目录一旦被整体忽略，git **不会进入该目录**，后续的 `!/wevisone_vl_rknn/data/xxx.json` 不生效（必须写成“忽内容 + 放目录”：`/wevisone_vl_rknn/data/*` 配合 `!/wevisone_vl_rknn/data/keep.json`）。
建议本批四条目录规则统一改成 `dir/*` 而非 `dir/`，既保留“全忽”的默认行为，又留出后续加白名单的可能（已确认的 `_compat457` 落规则外、`cross_ab` 靠单层规则兜底等问题也会一并缓解）。
建议
/wevisone_vl_rknn/models*/
/wevisone_vl_rknn/artifacts/
/wevisone_vl_rknn/onnx/
/wevisone_vl_rknn/data/*
148
提示
structbert_npu/rkllm/cmp_rr_ab.py:26
分位数索引未做上界保护：`int(n*0.9)` / `int(n*0.99)` 在 n=10 / n=100 时等于 n，`ad[n]` 直接 IndexError。当前 1202 对恰好安全，但板端跑挂只剩几十条、或按规则子集对账时就会崩，且崩在最后打印阶段浪费整轮板端推理。用 `min(..., n-1)` 更稳。
代码
第 16–36 行
16        w[int(lab[1:])] = float(kv["P(yes)"])
17
18idx = sorted(set(host) & set(w))
19print(f"paired={len(idx)}  host={len(host)}  w8a8={len(w)}")
20if not idx:
21    sys.exit("no pairs")
22
23d = [w[i] - host[i]["P_bf16"] for i in idx]
24ad = sorted(abs(x) for x in d)
25n = len(d)
26print(f"|ΔP|  mean={sum(ad)/n:.4f}  median={ad[n//2]:.4f}  p90={ad[int(n*0.9)]:.4f}  p99={ad[int(n*0.99)]:.4f}  max={ad[-1]:.4f}")
27
28# 相关
29def rank(v):
30    s = sorted(range(len(v)), key=lambda i: v[i])
31    r = [0.0] * len(v)
32    for k, i in enumerate(s):
33        r[i] = k
34    return r
35
36a = [host[i]["P_bf16"] for i in idx]

说明
分位数索引未做上界保护：`int(n*0.9)` / `int(n*0.99)` 在 n=10 / n=100 时等于 n，`ad[n]` 直接 IndexError。当前 1202 对恰好安全，但板端跑挂只剩几十条、或按规则子集对账时就会崩，且崩在最后打印阶段浪费整轮板端推理。用 `min(..., n-1)` 更稳。
另：模块级 `json.load(open(...))`、`for line in open(...)` 均未用 with，文件缺失时只有裸 FileNotFoundError，建议在入口显式校验并给出可读提示。
建议
p90, p99 = ad[min(int(n*0.9), n-1)], ad[min(int(n*0.99), n-1)]
print(f"|ΔP|  mean={sum(ad)/n:.4f}  median={ad[n//2]:.4f}  p90={p90:.4f}  p99={p99:.4f}  max={ad[-1]:.4f}")
149
提示
structbert_npu/rkllm/gen_rr_ab.py:124
两处小问题：
代码
第 114–134 行
114    tok = AutoTokenizer.from_pretrained(MODEL)
115    texts = [build_chatml(q, d) for q, d in pairs]
116    enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
117    maxlen = max(len(x) for x in enc)
118    print("max tokens:", maxlen)
119
120    # 主机 bf16：padding 右侧、取每行自己末位位置 logits
121    device = "cuda" if torch.cuda.is_available() else "cpu"
122    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
123    import torch.nn.functional as F
124    pad_id = tok.pad_token_id or 0
125    out = []
126    B = 8
127    with torch.no_grad():
128        for s in range(0, len(enc), B):
129            batch = enc[s:s + B]
130            L = max(len(x) for x in batch)
131            ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
132            am = torch.zeros_like(ids)
133            for i, x in enumerate(batch):
134                ids[i, :len(x)] = torch.tensor(x)

说明
两处小问题：
1. `pad_id = tok.pad_token_id or 0`：当 pad_token_id 恰为 0（BERT 系 <pad> 即 0）或被显式置为 None 时都会静默落到 0，把“该 checkpoint 没配 pad_token”这类真实配置错误掩盖成一次看似成功的打分——而本文件的产出是下游对账的基准，基准本身错会更难排查。建议显式校验并 fail fast。
2. `qi += 1`（第 55/64 行同类）与 `import sys` 在本文件中均未被使用，属死代码。
建议
    if tok.pad_token_id is None:
        raise RuntimeError("tokenizer 未配置 pad_token，拒绝用 id=0 兜底以免污染基准")
    pad_id = tok.pad_token_id
150
提示
structbert_npu/rkllm/gen_rr_ab.py:123
`torch.nn.functional` 导入为 `F` 但从未使用（第 140 行用的是 `torch.softmax`），可删除这行死导入。
代码
第 113–133 行
113
114    tok = AutoTokenizer.from_pretrained(MODEL)
115    texts = [build_chatml(q, d) for q, d in pairs]
116    enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
117    maxlen = max(len(x) for x in enc)
118    print("max tokens:", maxlen)
119
120    # 主机 bf16：padding 右侧、取每行自己末位位置 logits
121    device = "cuda" if torch.cuda.is_available() else "cpu"
122    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
123    import torch.nn.functional as F
124    pad_id = tok.pad_token_id or 0
125    out = []
126    B = 8
127    with torch.no_grad():
128        for s in range(0, len(enc), B):
129            batch = enc[s:s + B]
130            L = max(len(x) for x in batch)
131            ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
132            am = torch.zeros_like(ids)
133            for i, x in enumerate(batch):

说明
`torch.nn.functional` 导入为 `F` 但从未使用（第 140 行用的是 `torch.softmax`），可删除这行死导入。
151
提示
structbert_npu/rkllm/gen_rr_ab.py:52
仅检查 `if pos`（即列表非空），但未校验 `pos[0]` 本身是否为非空字符串。若 `tasks.json` 中某规则的 `positive[0]` 为空串 `""`，它会通过检查并被当作 query 送入 `build_chatml`，产生一条无意义校准/评测样本，且因其“短”会被优先选入校准池。建议加一行过滤：
代码
第 42–62 行
42    s += IM_END + "\n"
43    s += IM_START + "assistant\n" + TH_S + "\n\n" + TH_E + "\n\n"
44    return s
45
46
47def load_rules():
48    """线上同款：positive[0] 作 query。去重后返回 [(query, rule_repr)]。"""
49    seen, out = set(), []
50    for t in json.load(open(TASKS)):
51        for r in t.get("rules", []):
52            pos = r.get("positive") or []
53            if pos and pos[0] not in seen:
54                seen.add(pos[0])
55                out.append((pos[0], r))
56    return out
57
58
59def load_descs(n_alerts=80, n_debug=60):
60    descs = []
61    for f in reversed(ALERTS):
62        for a in json.load(open(f)):

说明
仅检查 `if pos`（即列表非空），但未校验 `pos[0]` 本身是否为非空字符串。若 `tasks.json` 中某规则的 `positive[0]` 为空串 `""`，它会通过检查并被当作 query 送入 `build_chatml`，产生一条无意义校准/评测样本，且因其“短”会被优先选入校准池。建议加一行过滤：
```python
if pos and pos[0] and pos[0] not in seen:
```
152
提示
vit_align/configs/attr_lexicon.yaml:7
模块 docstring 声明「canon 子句用『、』连接」，但 `render()` 实际用「，」连接；同一文件的顿号细切规则 `SPAN_SPLIT2` 正是按「、」切分长句的。两处分隔符约定不一致，会让按 docstring 校准 query 风格的人（以及后续调参比对实验）对不上口径。
代码
第 1–17 行
 1# 属性键 -> 中文短语（属性短 query 模板词表，data/attr_query.py 读取）
 2# 排除说明：
 3#   hair_length  —— 99.5% 为 -1 且 0/1 语义未知，不用
 4#   Front/Side/Back —— 姿态/视角，线上 query 几乎不说，不用
 5#   attributes_path/text_path 等 —— 非属性列，代码内黑名单
 6# 短语按"属性罗列式"短句设计：名词短语/动宾短语，子句用「、」连接。
 7# 例：一名年轻女性行人，戴眼镜，背双肩包，上装白色短袖，下装黑色长裤。
 8
 9Female: "女性"
10AgeOver60: "老年人"
11Age18-60: "中年人"
12AgeLess18: "小孩"
13
14Hat: "戴帽子"
15Glasses: "戴眼镜"
16HandBag: "手提包"
17ShoulderBag: "单肩包"

说明
模块 docstring 声明「canon 子句用『、』连接」，但 `render()` 实际用「，」连接；同一文件的顿号细切规则 `SPAN_SPLIT2` 正是按「、」切分长句的。两处分隔符约定不一致，会让按 docstring 校准 query 风格的人（以及后续调参比对实验）对不上口径。
建议统一：改 docstring 为「，」，或让 `render` 真的用「、」连接属性子句。
建议
# 例：一名年轻女性行人，戴眼镜，背双肩包，上装白色短袖，下装黑色长裤。（子句以「，」连接）
153
提示
vit_align/configs/attr_lexicon.yaml:23
`UpperStride` 应为 `UpperStripe`（与下装侧 `LowerStripe` 对齐）—— 若上游 json 列名本就是 `UpperStride`（很可能是上游沿用的同一拼写错误），则此处必须保持不一致才能匹配，但请在行尾加注释说明“列名沿上游拼写，非 typo”，否则后续维护者会把它“修正”成 Stripe，导数属性静默失配（`pos_attrs` 按词表 key 取 `entry.get(k)`，key 写错只会少一个子句，不会报错）。同理 `boots` 小写开头、与其余 `Hat/Glasses/...` 的大驼峰不一致，建议确认与上游列名完全一致后加注释固化。
代码
第 13–33 行
13
14Hat: "戴帽子"
15Glasses: "戴眼镜"
16HandBag: "手提包"
17ShoulderBag: "单肩包"
18Backpack: "背双肩包"
19HoldObjectsInFront: "手持物品"
20
21ShortSleeve: "短袖上衣"
22LongSleeve: "长袖上衣"
23UpperStride: "上装条纹"
24UpperLogo: "上装带图案logo"
25UpperPlaid: "上装格子"
26UpperSplice: "上装拼色"
27LowerStripe: "下装条纹"
28LowerPattern: "下装带图案"
29LongCoat: "长款外套"
30Trousers: "长裤"
31Shorts: "短裤"
32Skirt&Dress: "裙子或连衣裙"
33boots: "穿靴子"

说明
`UpperStride` 应为 `UpperStripe`（与下装侧 `LowerStripe` 对齐）—— 若上游 json 列名本就是 `UpperStride`（很可能是上游沿用的同一拼写错误），则此处必须保持不一致才能匹配，但请在行尾加注释说明“列名沿上游拼写，非 typo”，否则后续维护者会把它“修正”成 Stripe，导数属性静默失配（`pos_attrs` 按词表 key 取 `entry.get(k)`，key 写错只会少一个子句，不会报错）。同理 `boots` 小写开头、与其余 `Hat/Glasses/...` 的大驼峰不一致，建议确认与上游列名完全一致后加注释固化。
建议
UpperStride: "上装条纹"   # 列名沿上游 json 原拼写（非 Stripe），勿改
154
提示
vit_align/configs/attr_lexicon.yaml:32
`Skirt&Dress` 这个 key 未加引号。本文件当前用 `yaml.safe_load` 解析正常（plain scalar 允许 `&` 不在首字符），但它在 YAML 里属于可疑写法：一旦有人把它顶格重排、或换用对 plain-scalar 更严格的解析器/手动编辑到行首，`&` 会被当锚点起始而改变语义。同一文件其他 key（如 `Age18-60`）也有 `-` 尾随风险。建议统一加双引号，避免预置属性列因编辑而静默失配（key 错→`pos_attrs` 只是少一个子句，不会报错）。
代码
第 22–42 行
22LongSleeve: "长袖上衣"
23UpperStride: "上装条纹"
24UpperLogo: "上装带图案logo"
25UpperPlaid: "上装格子"
26UpperSplice: "上装拼色"
27LowerStripe: "下装条纹"
28LowerPattern: "下装带图案"
29LongCoat: "长款外套"
30Trousers: "长裤"
31Shorts: "短裤"
32Skirt&Dress: "裙子或连衣裙"
33boots: "穿靴子"
34
35# 上装颜色（ustriped_color/umulticolor 是花纹不是颜色，单独放花纹组）
36ublack: "上装黑色"
37ugray: "上装灰色"
38ugreen: "上装绿色"
39uwhite: "上装白色"
40upurple: "上装紫色"
41ured: "上装红色"
42ubrown: "上装棕色"

说明
`Skirt&Dress` 这个 key 未加引号。本文件当前用 `yaml.safe_load` 解析正常（plain scalar 允许 `&` 不在首字符），但它在 YAML 里属于可疑写法：一旦有人把它顶格重排、或换用对 plain-scalar 更严格的解析器/手动编辑到行首，`&` 会被当锚点起始而改变语义。同一文件其他 key（如 `Age18-60`）也有 `-` 尾随风险。建议统一加双引号，避免预置属性列因编辑而静默失配（key 错→`pos_attrs` 只是少一个子句，不会报错）。
建议
"Skirt&Dress": "裙子或连衣裙"
155
提示
vit_align/configs/mars_zh_attr.yaml:43
注释里的换算不成立：基线是 6.35M pairs×300ep ≈ 1.905B pair-epochs，本版按注释的 13.5M×150ep = 2.025B，两者相差约 6%，并不是“300ep×基线 = 150ep×本版”的严格等价。另 `warmup_steps: 4000` 写的是“步数翻倍同步加倍”（基线 2000），而实际步数/ep 只翻倍于基线——在新配置下 `n_iter = 13.5M/4096 ≈ 3299` 步/ep，150ep 共约 495k 步，warmup 占比 ≈ 0.8%，基线为 2000/(1550×300) ≈ 0.43%，占比实际翻倍而非保持。这类注释会
代码
第 33–53 行
33    19w_train_zh.json, T4V1_train_zh.json, T4V2_train_zh.json,
34  ]
35  test_jsons: [
36    PA100K_test_zh.json, PA100K_val_zh.json, 19w_val_zh.json, T4V1_val_zh.json,
37  ]
38
39train:
40  img_cache: cache/mtrain_i_*
41  txt_cache: cache/mtrain_at_*      # attr 版全量文本缓存（extract_mars_zh.sh attr 模式）
42  batch_size: 4096
43  epochs: 150                       # pairs 翻倍（~13.5M）→ 步数/ep 翻倍；300ep×基线=150ep×本版
44  lr: 0.002
45  weight_decay: 0.0001
46  warmup_steps: 4000                # 步数翻倍同步加倍，保持 warmup 占比
47  num_workers: 0
48  multi_positive: true
49  eval_every: 5
50  runs_dir: runs
51
52eval:
53  img_cache: cache/mtest_i_*

说明
注释里的换算不成立：基线是 6.35M pairs×300ep ≈ 1.905B pair-epochs，本版按注释的 13.5M×150ep = 2.025B，两者相差约 6%，并不是“300ep×基线 = 150ep×本版”的严格等价。另 `warmup_steps: 4000` 写的是“步数翻倍同步加倍”（基线 2000），而实际步数/ep 只翻倍于基线——在新配置下 `n_iter = 13.5M/4096 ≈ 3299` 步/ep，150ep 共约 495k 步，warmup 占比 ≈ 0.8%，基线为 2000/(1550×300) ≈ 0.43%，占比实际翻倍而非保持。这类注释会被后续调参直接当作依据，建议按真实步数重新对齐（或写成 `warmup_ratio`）并修正等式。
156
提示
vit_align/configs/mars_zh_attr.yaml:43
注释中的换算与实际不符：基线 6.35M pairs × 300ep ≈ 1.905e9 pair-epoch，本版按注释的 13.5M × 150ep = 2.025e9，并不严格相等（差约 6%）。同理 `warmup_steps: 4000` 注释写“步数翻倍同步加倍，保持 warmup 占比”：新配置 n_iter ≈ 13.5M/4096 ≈ 3299 步/ep，150ep 约 495k 步，warmup 占比 ≈ 0.81%；基线 2000/(6.35M/4096≈1550 × 300 ≈ 465k) ≈ 0.43%，占比实际是翻倍而非“保持”。这类注释会被后续调参直接当作依据，建
代码
第 33–53 行
33    19w_train_zh.json, T4V1_train_zh.json, T4V2_train_zh.json,
34  ]
35  test_jsons: [
36    PA100K_test_zh.json, PA100K_val_zh.json, 19w_val_zh.json, T4V1_val_zh.json,
37  ]
38
39train:
40  img_cache: cache/mtrain_i_*
41  txt_cache: cache/mtrain_at_*      # attr 版全量文本缓存（extract_mars_zh.sh attr 模式）
42  batch_size: 4096
43  epochs: 150                       # pairs 翻倍（~13.5M）→ 步数/ep 翻倍；300ep×基线=150ep×本版
44  lr: 0.002
45  weight_decay: 0.0001
46  warmup_steps: 4000                # 步数翻倍同步加倍，保持 warmup 占比
47  num_workers: 0
48  multi_positive: true
49  eval_every: 5
50  runs_dir: runs
51
52eval:
53  img_cache: cache/mtest_i_*

说明
注释中的换算与实际不符：基线 6.35M pairs × 300ep ≈ 1.905e9 pair-epoch，本版按注释的 13.5M × 150ep = 2.025e9，并不严格相等（差约 6%）。同理 `warmup_steps: 4000` 注释写“步数翻倍同步加倍，保持 warmup 占比”：新配置 n_iter ≈ 13.5M/4096 ≈ 3299 步/ep，150ep 约 495k 步，warmup 占比 ≈ 0.81%；基线 2000/(6.35M/4096≈1550 × 300 ≈ 465k) ≈ 0.43%，占比实际是翻倍而非“保持”。这类注释会被后续调参直接当作依据，建议按真实步数重算后再写（或改成 warmup_ratio 表达）。
建议
  epochs: 150                       # pairs ~13.5M（×2.1），n_iter≈3299 步/ep；总 pair-epoch 2.0e9 ≈ 基线 1.9e9
157
提示
vit_align/data/attr_query.py:40
`str(e.get(k, "-1")) == "1"` 这种「字符串化后比字面量」的写法把属性列类型隐式限定为 int 1 或 str "1"：若上游 json 里出现 `True`（`str(True)=="True"`）、`1.0`（`str(1.0)=="1.0"`）或带空白的 `"1 "`，该属性会被静默判为负，既丢 query 又不报错——而本文件的属性短句完全依赖这些判断。
代码
第 30–50 行
30
31
32def load_lexicon(path=LEXICON_PATH):
33    """-> dict[attr_key -> 中文短语]，迭代序即 canon 子句序（分组：人群/配件/服装/颜色）。"""
34    with open(path, "r", encoding="utf-8") as f:
35        return yaml.safe_load(f)
36
37
38def pos_attrs(entry, lexicon):
39    """条目正属性（值==1 且在词表内）按词表序 -> [短语]。性别/年龄走主语不进子句。"""
40    return [lexicon[k] for k in lexicon if k not in GENDER_AGE_KEYS
41            and str(entry.get(k, "-1")) == "1"]
42
43
44def render(phrase_attrs, gender_age):
45    """短语列表 -> 自然短句。gender_age 如 '中年女性'（可空）。"""
46    who = f"一名{gender_age}行人" if gender_age else "一名行人"
47    return who + "".join("，" + p for p in phrase_attrs) + "。"
48
49
50def gender_age_of(entry):

说明
`str(e.get(k, "-1")) == "1"` 这种「字符串化后比字面量」的写法把属性列类型隐式限定为 int 1 或 str "1"：若上游 json 里出现 `True`（`str(True)=="True"`）、`1.0`（`str(1.0)=="1.0"`）或带空白的 `"1 "`，该属性会被静默判为负，既丢 query 又不报错——而本文件的属性短句完全依赖这些判断。
仓库其他处（qwen_classifer/common.py）统一用 `int(e.get(a, -1))` 归一化。建议此处也做数值归一化（对无法解析的值按 -1 处理并计数告警），避免静默丢属性。
158
提示
vit_align/data/dataset.py:63
`import numpy as np` 放在被 `PairDataset.__init__` 每次调用的小函数里，且 `__init__` 的 docstring 被写成了描述参数类型的形式（`"img/txt_matrix 可为 fp16…"`），与同文件其他函数用 `"""-> 返回值"""` 说明返回值的约定不一致；numpy 在本仓已是顶层依赖（common.py 直接 import），建议提到模块顶部。
代码
第 53–65 行
53
54    def __len__(self):
55        return len(self.ids)
56
57    def batch(self, idx):
58        ip = self.img_pos[idx]
59        cp = self.cap_pos[idx]
60        return self.img[ip].float(), self.txt[cp].float(), self.ids[idx]
61
62
63def _pairs_np(pairs):
64    import numpy as np
65    return np.asarray(pairs, dtype=np.int64)

说明
`import numpy as np` 放在被 `PairDataset.__init__` 每次调用的小函数里，且 `__init__` 的 docstring 被写成了描述参数类型的形式（`"img/txt_matrix 可为 fp16…"`），与同文件其他函数用 `"""-> 返回值"""` 说明返回值的约定不一致；numpy 在本仓已是顶层依赖（common.py 直接 import），建议提到模块顶部。
建议
def _pairs_np(pairs):
    return np.asarray(pairs, dtype=np.int64)
159
提示
vit_align/data/dataset.py:63
`numpy` 在函数内才 import，而模块已有的 `torch`/`os`/`sys` 都在顶部；`dataset.py` 属于被 train/tools 多处导入的热路径模块，延迟 import 到这里没任任好处（不会避开循环依赖，numpy 也一定会被 torch 先加载）。另外 `_pairs_np` 只对 `_pairs` 这一处使用，却单独下划线命名放在文件尾，与上方 `PairDataset` 相隔较远。建议提到模块顶部 `import numpy as np` 并内联一行 `torch.from_numpy(np.asarray(pairs, dtype=np.int64)
代码
第 53–65 行
53
54    def __len__(self):
55        return len(self.ids)
56
57    def batch(self, idx):
58        ip = self.img_pos[idx]
59        cp = self.cap_pos[idx]
60        return self.img[ip].float(), self.txt[cp].float(), self.ids[idx]
61
62
63def _pairs_np(pairs):
64    import numpy as np
65    return np.asarray(pairs, dtype=np.int64)

说明
`numpy` 在函数内才 import，而模块已有的 `torch`/`os`/`sys` 都在顶部；`dataset.py` 属于被 train/tools 多处导入的热路径模块，延迟 import 到这里没任任好处（不会避开循环依赖，numpy 也一定会被 torch 先加载）。另外 `_pairs_np` 只对 `_pairs` 这一处使用，却单独下划线命名放在文件尾，与上方 `PairDataset` 相隔较远。建议提到模块顶部 `import numpy as np` 并内联一行 `torch.from_numpy(np.asarray(pairs, dtype=np.int64))`。
建议
import numpy as np
import torch
160
提示
vit_align/data/dataset.py:60
`batch()` 新增的 `.float()` 是个阱隘：当 `img_matrix` 本来就是 fp32（`train.py` 的 eval 侧、以及 `stack_cache(..., dtype=None)` 的历史调用方仍会传 fp32）时，每次取 batch 都会多拷贝一份 [4096,2048]/[4096,512] 的 GPU 张量，而逐位结果与不拷贝完全一致。同时 `PairDataset.__init__` 直接按引用持有外部传入的 GPU 矩阵（`train.py:86` 传入 `img_x.to(device)` 后不再保留引用，暂时安全），但没有断言两个矩阵 dtyp
代码
第 50–65 行
50        self.img_pos = p[:, 0]                                       # 走 numpy 中转，
51        self.cap_pos = p[:, 1]                                       # torch.tensor(list) 太慢
52        self.ids = p[:, 2]
53
54    def __len__(self):
55        return len(self.ids)
56
57    def batch(self, idx):
58        ip = self.img_pos[idx]
59        cp = self.cap_pos[idx]
60        return self.img[ip].float(), self.txt[cp].float(), self.ids[idx]
61
62
63def _pairs_np(pairs):
64    import numpy as np
65    return np.asarray(pairs, dtype=np.int64)

说明
`batch()` 新增的 `.float()` 是个阱隘：当 `img_matrix` 本来就是 fp32（`train.py` 的 eval 侧、以及 `stack_cache(..., dtype=None)` 的历史调用方仍会传 fp32）时，每次取 batch 都会多拷贝一份 [4096,2048]/[4096,512] 的 GPU 张量，而逐位结果与不拷贝完全一致。同时 `PairDataset.__init__` 直接按引用持有外部传入的 GPU 矩阵（`train.py:86` 传入 `img_x.to(device)` 后不再保留引用，暂时安全），但没有断言两个矩阵 dtype/设备一致，若一方 fp16 一方 fp32 会默默产生不同精度的两路嵌入。建议只在需要时转换，并加一行 dtype 断言。
建议
        img = self.img[ip]
        txt = self.txt[cp]
        return (img.float() if img.dtype != torch.float32 else img,
                txt.float() if txt.dtype != torch.float32 else txt,
                self.ids[idx])
161
提示
vit_align/eval.py:25
`eval_attr` 逐块 `read_chunk(p)` 后直接 `torch.cat(feats)`（默认 fp32），全部堆积在 CPU 然后 `.to(device)`。虽然 `extract_attr_query.py` 以 `emb.half()` 存盘，但 `read_chunk` 会无条件升 fp32（common.py:62），12.7k 条短 query 对 512 维只有几十 MB，当前规模不会出错；但 `stack_cache` 新增 `dtype` 参数后，本函数作为同族的缓存读取入口却保住了 fp32 路径，与 `stack_cache(..., dtype=to
代码
第 15–35 行
15
16from common import abspath, expand_cache_paths, load_config, read_chunk, stack_cache
17from core.metrics import recall_ap_from_emb
18from core.model import load_model
19from data.dataset import build_index
20
21
22def eval_attr(model, img, img_ids, pattern, device="cuda"):
23    """属性短 query 口径：query 检索整个 test gallery，按 id 判相关（真实检索语义）。
24    缓存自带 ids，不依赖 test caption 行序；entry_pos 仅作溯源校验。"""
25    feats, ids, pos = [], [], []
26    for p in expand_cache_paths([pattern] if isinstance(pattern, str) else pattern):
27        d = read_chunk(p)
28        feats.append(d["feats"])
29        ids.append(d["ids"])
30        pos.append(d["entry_pos"].long())
31    pos = torch.cat(pos)
32    assert int(pos.max()) < img.shape[0], f"{pattern} entry_pos 越界，缓存与图像不匹配"
33    q = model.encode_text(torch.cat(feats).to(device))
34    return recall_ap_from_emb(q, img, torch.cat(ids).to(device), img_ids)

说明
`eval_attr` 逐块 `read_chunk(p)` 后直接 `torch.cat(feats)`（默认 fp32），全部堆积在 CPU 然后 `.to(device)`。虽然 `extract_attr_query.py` 以 `emb.half()` 存盘，但 `read_chunk` 会无条件升 fp32（common.py:62），12.7k 条短 query 对 512 维只有几十 MB，当前规模不会出错；但 `stack_cache` 新增 `dtype` 参数后，本函数作为同族的缓存读取入口却保住了 fp32 路径，与 `stack_cache(..., dtype=torch.float16)` 的新约定不一致：若日后把属性缓存规模放到 train split（百 MB 到 GB 量级），这里会先多一份 fp32 副本。建议直接复用 `stack_cache(pattern, cfg['text']['feat_dim'], dtype=torch.float16)`，同时可以一并消除与 `stack_cache` 重复的分片展开逻辑。
建议
    feats, ids, pos = [], [], []
    for p in expand_cache_paths([pattern] if isinstance(pattern, str) else pattern):
        d = read_chunk(p)
        feats.append(d["feats"].half())      # 与 stack_cache(dtype=fp16) 约定对齐
        ids.append(d["ids"])
        pos.append(d["entry_pos"].long())
162
提示
vit_align/scripts/train_mars_zh.sh:20
两个问题：1) `$TXTG` 未加引号且直接交给 shell 做 glob 展开，若 yaml 里的 `txt_cache` 含空格或将来改成逗号分隔的多模式会意外分词；2) `${TXTG}_*.pt` 这个兜底对当前两个配置都是冗余的——`mars_zh.yaml` 是 `cache/mtrain_t_*`，`mars_zh_attr.yaml` 是 `cache/mtrain_at_*`，本身已含 `*`，第一条 `ls $TXTG` 就能命中；只有当 `txt_cache` 写成不带通配的前缀时第二条才生效，但那时拼出的 `cache/xxx_*.pt` 与 common.py 里
代码
第 10–30 行
10LOG=${LOG:-logs/train_mars_zh.log}; mkdir -p logs
11
12run() { echo "== $(date '+%m-%d %H:%M') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "!! 失败: $*" | tee -a "$LOG"; exit 1; }; }
13
14# ---- 缓存完整性检查 ----
15LIVE=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CFG'))['text'].get('live',False))")
16for f in cache/mtrain_i.done cache/mtest_i.done; do
17  [ -f "$f" ] || { echo "缺 $f —— 先跑: bash scripts/extract_mars_zh.sh image"; exit 1; }
18done
19if [ "$LIVE" != "True" ]; then
20  TXTG=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CFG'))['train']['txt_cache'])")
21  [ -n "$(ls $TXTG 2>/dev/null || ls ${TXTG}_*.pt 2>/dev/null)" ] \
22    || { echo "缺文本缓存($TXTG) —— 先跑: bash scripts/extract_mars_zh.sh text（attr 配置用 attr 模式）"; exit 1; }
23fi
24
25run "$PY" train.py --config $CFG --name "$NAME"
26
27# 评测：无前缀 + 加前缀双口径（live 模式前缀 query 现场推理，免缓存）；
28# 有属性短 query 缓存时附带短query/短query+前缀两口径（短query 绝对值受属性
29# 组合歧义硬上限约束，只做实验间相对比较）
30ATTRS=""

说明
两个问题：1) `$TXTG` 未加引号且直接交给 shell 做 glob 展开，若 yaml 里的 `txt_cache` 含空格或将来改成逗号分隔的多模式会意外分词；2) `${TXTG}_*.pt` 这个兜底对当前两个配置都是冗余的——`mars_zh.yaml` 是 `cache/mtrain_t_*`，`mars_zh_attr.yaml` 是 `cache/mtrain_at_*`，本身已含 `*`，第一条 `ls $TXTG` 就能命中；只有当 `txt_cache` 写成不带通配的前缀时第二条才生效，但那时拼出的 `cache/xxx_*.pt` 与 common.py 里 `expand_cache_paths` 的 `pat + "_*.pt"` 规则一致，逻辑重复且易漂移。建议直接用 python 复用 `expand_cache_paths` 做校验，只保留一种判定。
建议
  TXTG=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CFG'))['train']['txt_cache'])")
  "$PY" -c "import sys;sys.path.insert(0,'.');from common import expand_cache_paths;expand_cache_paths([sys.argv[1]])" "$TXTG" \
    || { echo "缺文本缓存($TXTG) —— 先跑: bash scripts/extract_mars_zh.sh text（attr 配置用 attr 模式）"; exit 1; }
163
提示
vit_align/scripts/train_mars_zh.sh:31
短 query 缓存探测的 glob 与本文件前面“防 shell 展开”的写法不一致：上面三条（第 28-30 行）都把通配符**加了引号**（`"$(ls cache/mtest_t_c*.pt ...)"`，注释里还专门解释了 `mtest_t_q_*` 不能先被 shell 展开），而这两行没加引号。
代码
第 21–38 行
21  [ -n "$(ls $TXTG 2>/dev/null || ls ${TXTG}_*.pt 2>/dev/null)" ] \
22    || { echo "缺文本缓存($TXTG) —— 先跑: bash scripts/extract_mars_zh.sh text（attr 配置用 attr 模式）"; exit 1; }
23fi
24
25run "$PY" train.py --config $CFG --name "$NAME"
26
27# 评测：无前缀 + 加前缀双口径（live 模式前缀 query 现场推理，免缓存）；
28# 有属性短 query 缓存时附带短query/短query+前缀两口径（短query 绝对值受属性
29# 组合歧义硬上限约束，只做实验间相对比较）
30ATTRS=""
31[ -n "$(ls cache/mtest_a_c*.pt 2>/dev/null)" ] && ATTRS="--attr-cache cache/mtest_a_c*"
32[ -n "$(ls cache/mtest_aq_c*.pt 2>/dev/null)" ] && ATTRS="$ATTRS --attr-prefix-cache cache/mtest_aq_c*"
33if [ "$LIVE" = "True" ]; then
34  run "$PY" eval.py --config $CFG --ckpt "runs/$NAME/best.pt" $ATTRS
35else
36  run "$PY" eval.py --config $CFG --ckpt "runs/$NAME/best.pt" --prefix-cache "cache/mtest_t_q_c*" $ATTRS
37fi
38echo "== 训练+评测完成 $(date '+%m-%d %H:%M')" | tee -a "$LOG"

说明
短 query 缓存探测的 glob 与本文件前面“防 shell 展开”的写法不一致：上面三条（第 28-30 行）都把通配符**加了引号**（`"$(ls cache/mtest_t_c*.pt ...)"`，注释里还专门解释了 `mtest_t_q_*` 不能先被 shell 展开），而这两行没加引号。
在 `bash -u` 脚本里这是个真实隐患：若 `cache/` 下一个匹配都没有（首次跑 attr 实验、或 `clean cache` 后），`ls` 失败后 `[ -n "" ]` 为假，`&&` 短路使整条复合命令返回 **1**；本脚本第 9 行是 `set -uo pipefail`（无 `-e`，所以下一行还会继续），但 `run()` 里的 `[ "${PIPESTATUS[0]}" -eq 0 ]` 之外，一旦以后有人补上 `-e`，这两行会直接干掉整个脚本。
建议加引号并显式给退出码兜底：
```bash
[ -n "$(ls cache/mtest_a_c*.pt 2>/dev/null || true)" ] && ATTRS="--attr-cache cache/mtest_a_c*"
[ -n "$(ls cache/mtest_aq_c*.pt 2>/dev/null || true)" ] && ATTRS="$ATTRS --attr-prefix-cache cache/mtest_aq_c*"
```
164
提示
vit_align/scripts/train_mars_zh.sh:30
本次把 `vit_align` 的 attr 链路开关注释写进了 `mars_zh_attr.yaml`（第 41 行“extract_mars_zh.sh attr 模式”），但 `extract_mars_zh.sh` 新加的 attr 分支与 `train_mars_zh.sh` 的默认配置存在一个静默失配：
代码
第 20–38 行
20  TXTG=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CFG'))['train']['txt_cache'])")
21  [ -n "$(ls $TXTG 2>/dev/null || ls ${TXTG}_*.pt 2>/dev/null)" ] \
22    || { echo "缺文本缓存($TXTG) —— 先跑: bash scripts/extract_mars_zh.sh text（attr 配置用 attr 模式）"; exit 1; }
23fi
24
25run "$PY" train.py --config $CFG --name "$NAME"
26
27# 评测：无前缀 + 加前缀双口径（live 模式前缀 query 现场推理，免缓存）；
28# 有属性短 query 缓存时附带短query/短query+前缀两口径（短query 绝对值受属性
29# 组合歧义硬上限约束，只做实验间相对比较）
30ATTRS=""
31[ -n "$(ls cache/mtest_a_c*.pt 2>/dev/null)" ] && ATTRS="--attr-cache cache/mtest_a_c*"
32[ -n "$(ls cache/mtest_aq_c*.pt 2>/dev/null)" ] && ATTRS="$ATTRS --attr-prefix-cache cache/mtest_aq_c*"
33if [ "$LIVE" = "True" ]; then
34  run "$PY" eval.py --config $CFG --ckpt "runs/$NAME/best.pt" $ATTRS
35else
36  run "$PY" eval.py --config $CFG --ckpt "runs/$NAME/best.pt" --prefix-cache "cache/mtest_t_q_c*" $ATTRS
37fi
38echo "== 训练+评测完成 $(date '+%m-%d %H:%M')" | tee -a "$LOG"

说明
本次把 `vit_align` 的 attr 链路开关注释写进了 `mars_zh_attr.yaml`（第 41 行“extract_mars_zh.sh attr 模式”），但 `extract_mars_zh.sh` 新加的 attr 分支与 `train_mars_zh.sh` 的默认配置存在一个静默失配：
`train_mars_zh.sh:8` 的 `CFG=${CFG:-configs/mars_zh.yaml}`，而第 30-32 行的 attr 缓存探测无条件执行：只按 `cache/mtest_a_c*.pt` 存在与否就拼 `--attr-cache`。若用户只跑了 `extract_mars_zh.sh attr`（产出 `mtest_a*`）却用**基线** `mars_zh.yaml` 训练（没设 `CFG=configs/mars_zh_attr.yaml`），eval 仍会把 attr 短 query 缓存送进 `eval_attr`，报告里多出一行“[短query]”，容易被当成基线指标误读（两套口径的 gallery/正例定义不同）。
建议在拼 `ATTRS` 前加一个配置门禁，或在输出里标出当前 CFG，例如：
```bash
if grep -q 'json_dir_attr' "$CFG" 2>/dev/null; then
[ -n "$(ls cache/mtest_a_c*.pt 2>/dev/null)" ] && ATTRS="--attr-cache cache/mtest_a_c*"
...
fi
```
165
提示
vit_align/tools/extract_attr_query.py:62
这里用 `random.Random(seed * 1000 + fi * 10**7 + i)` 造子种子，但 `i`（条目序）无上界：test 四个 split 拼接后累计条目数约 12.7 万，看似不会越界，但一旦 `10**7` 的步长与 `fi*10**7` 的组合被条目数溢出（例如后续把 train 规模的 json 涌入 span 口径，或 `fi` 增大），不同 (fi, i) 会碰撞到同一子序列，从而在不同文件/条目上重复同一取句决策，破坏“每条目确定性取 1 句”的可复现性。另外 `seed*1000` 只能区分到千位，两个临近 seed（如 20261127 / 2026
代码
第 52–72 行
52
53    pfx = tcfg["query_prefix"] if args.prefix else ""
54    texts, ids, entry_pos = [], [], []
55    img_rows = 0
56    for fi, name in enumerate(names):
57        entries = load_entries([os.path.join(json_dir, name)])   # canon 只用属性列，免读 txt
58        for i, e in enumerate(entries):
59            if args.mode == "span":
60                # 每条目确定性取 1 句（seed+文件序+条目序，跨实验可复现）
61                cap = " ".join(entry_captions(e))
62                got = span_queries(cap, random.Random(args.seed * 1000 + fi * 10**7 + i), k=1)
63                q = got[0] if got else None
64            else:
65                q = canon_query(e, lex)
66            if q is None:
67                continue
68            texts.append(pfx + q)        # 前缀必须在去重/编码之前加（否则 feats 无前缀）
69            ids.append(int(e["id"]))
70            entry_pos.append(img_rows + i)
71        img_rows += len(entries)
72        print(f"{name}: 条目 {len(entries)}  累计 query {len(texts)}")

说明
这里用 `random.Random(seed * 1000 + fi * 10**7 + i)` 造子种子，但 `i`（条目序）无上界：test 四个 split 拼接后累计条目数约 12.7 万，看似不会越界，但一旦 `10**7` 的步长与 `fi*10**7` 的组合被条目数溢出（例如后续把 train 规模的 json 涌入 span 口径，或 `fi` 增大），不同 (fi, i) 会碰撞到同一子序列，从而在不同文件/条目上重复同一取句决策，破坏“每条目确定性取 1 句”的可复现性。另外 `seed*1000` 只能区分到千位，两个临近 seed（如 20261127 / 20261128）会产生大量重叠子序列，削弱“换 seed = 换口径”的对比意义。建讯用无碰撞的组合子种子，例如 `random.Random(f"{args.seed}:{fi}:{i}")`（`random.Random` 接受 str 种子，内部做完整哈希）。
建议
                got = span_queries(cap, random.Random(f"{args.seed}:{fi}:{i}"), k=1)
166
提示
vit_align/tools/make_attr_json.py:77
`e2 = dict(e)` 浅拷贝后立刻 `e2["captions"] = caps`，而 `caps` 在 `entry_captions(e)` 返回内联列表时就是源条目的同一个 list 对象。此时 `caps = caps + sp` 会产生新 list（安全），但如果 `--span-k 0`（默认）且 `allowed` 不命中，`e2["captions"]` 就与源 `entries[i]["captions"]` 指向同一对象。目前只读不写，不会造成数据损坏，但一旦后续有人改成 `caps.append(...)`/`caps.extend(...)`（很自然的写法）就会
代码
第 67–87 行
67        src = os.path.join(json_dir, name)
68        entries = load_entries([src])
69        if args.limit:
70            entries = entries[:args.limit]
71        allowed = None
72        if name.startswith(MARS_PREFIX):
73            allowed = downsample_by_attrs(entries, cap_per_combo=args.mars_cap)
74
75        out, n_var, n_span = [], 0, 0
76        for i, e in enumerate(entries):
77            e2 = dict(e)
78            caps = entry_captions(e)      # 长描述原文（build_index 规范形，共用函数）
79            if args.span_k:               # span 只从长描述切；全库生效（SYNTH/PAB 也受益）
80                sp = span_queries(" ".join(caps), rng, k=args.span_k)
81                caps = caps + sp
82                n_span += len(sp)
83            if allowed is None or i in allowed:
84                vs = variant_queries(e, lex, rng, k=args.k)
85                caps = caps + vs
86                n_var += len(vs)
87            e2["captions"] = caps

说明
`e2 = dict(e)` 浅拷贝后立刻 `e2["captions"] = caps`，而 `caps` 在 `entry_captions(e)` 返回内联列表时就是源条目的同一个 list 对象。此时 `caps = caps + sp` 会产生新 list（安全），但如果 `--span-k 0`（默认）且 `allowed` 不命中，`e2["captions"]` 就与源 `entries[i]["captions"]` 指向同一对象。目前只读不写，不会造成数据损坏，但一旦后续有人改成 `caps.append(...)`/`caps.extend(...)`（很自然的写法）就会原地改写已 `load_entries` 入内存的源条目，导致同一 json 多次处理时变体叠加。建议在此处显式做 `caps = list(entry_captions(e))` 并在后续统一用 `extend`，避免依赖 `+` 的隐式拷贝。
建议
            e2 = dict(e)
            caps = list(entry_captions(e))   # 拷贝：避免与源条目共享 captions list
            # 长描述原文（build_index 规范形，共用函数）
167
提示
vit_align/train.py:80
`live_encode` 内部只读 `text_cfg["model_path"]` / `max_length`，`device` 用的是默认值 `"cuda"`（见 core/text.py:62）。当无 CUDA（train.py 里 device 会退成 "cpu"）时，这里仍会把 BGE 塔搬到 cuda 并在 `torch.cuda.empty_cache()` 处报错。建议把外层的 `device` 透传进来：`live_encode(captions, cfg["text"], device=device)`。
代码
第 70–90 行
70    # text.live: true 时文本侧不落盘缓存，启动时用 BGE 现场推理（BGE 冻结，全程等价）
71    live_txt = str(cfg["text"].get("live", False)).lower() == "true"
72    entries, captions, cap_ids, pairs = build_index(train_json)
73    # 训练矩阵原生 fp16 上卡（batch 时升 fp32，与历史 fp32 逐位等价）；eval 矩阵不动
74    img_x, img_ids = stack_cache(tcfg["img_cache"], cfg["vision"]["feat_dim"],
75                                 dtype=torch.float16)
76    if img_x.shape[0] != len(entries):
77        raise SystemExit(f"图像缓存 {img_x.shape[0]} != json 条目 {len(entries)}，请先重新提取")
78    if live_txt:
79        from core.text import live_encode
80        txt_x = live_encode(captions, cfg["text"]).half()
81    else:
82        txt_x, _ = stack_cache(tcfg["txt_cache"], cfg["text"]["feat_dim"],
83                               dtype=torch.float16)
84        if txt_x.shape[0] != len(captions):
85            raise SystemExit(f"文本缓存 {txt_x.shape[0]} != caption 数 {len(captions)}")
86    ds = PairDataset(img_x.to(device), txt_x.to(device), pairs)
87    print(f"train pairs: {len(ds)}  imgs {img_x.shape}  caps {txt_x.shape}")
88
89    # ---- 评估缓存（test，doc 无前缀空间） ----
90    t_entries, t_caps, t_cap_ids, _ = build_index(test_json)

说明
`live_encode` 内部只读 `text_cfg["model_path"]` / `max_length`，`device` 用的是默认值 `"cuda"`（见 core/text.py:62）。当无 CUDA（train.py 里 device 会退成 "cpu"）时，这里仍会把 BGE 塔搬到 cuda 并在 `torch.cuda.empty_cache()` 处报错。建议把外层的 `device` 透传进来：`live_encode(captions, cfg["text"], device=device)`。
建议
        txt_x = live_encode(captions, cfg["text"], device=device).half()
168
提示
vit_align/train.py:127
`logf` 用裸 `open` 打开且从未 `close`，训练中途抛异常（如 OOM、shape 校验失败）时尾部 log 行只能靠 flush 兜住。另外本次改动后 `"loss": tot / max(n, 1)` 与 `n = max(seen, 1)` 中有一处 `max` 是冗余的。建议改用 `with open(...) as logf:` 包住训练循环。
代码
第 117–137 行
117    def lr_at(s):
118        if s < warmup:
119            return (s + 1) / max(1, warmup)
120        import math
121        return 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))
122
123    sched = LambdaLR(opt, lr_at)
124
125    runs_dir = abspath(os.path.join(tcfg["runs_dir"], args.name))
126    os.makedirs(runs_dir, exist_ok=True)
127    logf = open(os.path.join(runs_dir, "log.jsonl"), "a", encoding="utf-8")
128    best_r1 = 0.0
129    eval_every = int(tcfg["eval_every"])
130
131    for epoch in range(1, epochs + 1):
132        model.train()
133        perm = torch.randperm(len(ds), device=device)
134        tot = acc_sum = 0.0
135        seen = 0
136        t0 = time.time()
137        for i in range(0, len(ds) - bs + 1, bs):

说明
`logf` 用裸 `open` 打开且从未 `close`，训练中途抛异常（如 OOM、shape 校验失败）时尾部 log 行只能靠 flush 兜住。另外本次改动后 `"loss": tot / max(n, 1)` 与 `n = max(seen, 1)` 中有一处 `max` 是冗余的。建议改用 `with open(...) as logf:` 包住训练循环。
169
提示
vit_align/train.py:80
注释里的「与历史 fp32 逐位等价」在 `live: true` 分支上不成立：`live_encode` 返回的是 BGE 现场推理的 **fp32** 张量（core/text.py 里 `F.normalize(cls.float())`，不落盘），此处 `.half()` 会真做一次 fp32→fp16 截断（512 维、值域 ±1 附近，误差约 1e-3），随后 `batch()` 里的 `.float()` 只能扩回 fp32 位宽、恢复不了丢掉的尾数。而 fp16 缓存分支之所以等价，是因为磁盘本身就是 fp16（extract_text_feats.py 存 `emb.hal
代码
第 70–90 行
70    # text.live: true 时文本侧不落盘缓存，启动时用 BGE 现场推理（BGE 冻结，全程等价）
71    live_txt = str(cfg["text"].get("live", False)).lower() == "true"
72    entries, captions, cap_ids, pairs = build_index(train_json)
73    # 训练矩阵原生 fp16 上卡（batch 时升 fp32，与历史 fp32 逐位等价）；eval 矩阵不动
74    img_x, img_ids = stack_cache(tcfg["img_cache"], cfg["vision"]["feat_dim"],
75                                 dtype=torch.float16)
76    if img_x.shape[0] != len(entries):
77        raise SystemExit(f"图像缓存 {img_x.shape[0]} != json 条目 {len(entries)}，请先重新提取")
78    if live_txt:
79        from core.text import live_encode
80        txt_x = live_encode(captions, cfg["text"]).half()
81    else:
82        txt_x, _ = stack_cache(tcfg["txt_cache"], cfg["text"]["feat_dim"],
83                               dtype=torch.float16)
84        if txt_x.shape[0] != len(captions):
85            raise SystemExit(f"文本缓存 {txt_x.shape[0]} != caption 数 {len(captions)}")
86    ds = PairDataset(img_x.to(device), txt_x.to(device), pairs)
87    print(f"train pairs: {len(ds)}  imgs {img_x.shape}  caps {txt_x.shape}")
88
89    # ---- 评估缓存（test，doc 无前缀空间） ----
90    t_entries, t_caps, t_cap_ids, _ = build_index(test_json)

说明
注释里的「与历史 fp32 逐位等价」在 `live: true` 分支上不成立：`live_encode` 返回的是 BGE 现场推理的 **fp32** 张量（core/text.py 里 `F.normalize(cls.float())`，不落盘），此处 `.half()` 会真做一次 fp32→fp16 截断（512 维、值域 ±1 附近，误差约 1e-3），随后 `batch()` 里的 `.float()` 只能扩回 fp32 位宽、恢复不了丢掉的尾数。而 fp16 缓存分支之所以等价，是因为磁盘本身就是 fp16（extract_text_feats.py 存 `emb.half()`）、`read_chunk` 升 fp32 后再降回去是无损往返。建议：live 分支不要 `.half()`（文本侧 13.5M×512 只占约 26GB fp32，显存压力主要来自图像侧 2048 维），或在注释中明确区分两种路径的精度语义，避免后续调精度时无据可查。
建议
        txt_x = live_encode(captions, cfg["text"])  # 保持 fp32：无磁盘 fp16 母本，.half() 会真掉精度
170
提示
vit_align/train.py:60
`base or json_dir` 用真值判断选目录：`train_json_dir` 被显式配成空串时 `abspath("")` 返回 `""`（`os.path.isabs("")` 为假、走 `os.path.join(ROOT, "")`），falsy 会静默回落成 `json_dir`，即 attr 配置悄悄退回读原始 json（长描述、无短 query 变体），caption 数与 `mtrain_at_*` 文本缓存对不上才报错，排查成本高。建议显式判 None，并对空值直接报错。
代码
第 50–70 行
50    bs = args.batch_size or int(tcfg["batch_size"])
51    multi_pos = (str(tcfg.get("multi_positive", True)).lower() == "true")
52    if args.multi_positive is not None:
53        multi_pos = args.multi_positive == "true"
54    set_seed()
55
56    device = "cuda" if torch.cuda.is_available() else "cpu"
57    json_dir = abspath(cfg["data"]["json_dir"])
58    # json_dir 下按文件名取；train_jsons/test_jsons 可给列表（多数据集），不给则退回 train.json/test.json
59    # train_json_dir 可单独指（attr 版训练 json 与 test 原始 json 不同目录时用）
60    train_dir = abspath(cfg["data"].get("train_json_dir", json_dir))
61
62    def _jl(key, default, base=None):
63        v = cfg["data"].get(key, default)
64        v = v if isinstance(v, list) else [v]
65        return [os.path.join(base or json_dir, x) for x in v]
66    train_json = _jl("train_jsons", "train.json", train_dir)
67    test_json = _jl("test_jsons", "test.json")
68
69    # ---- 训练缓存：图像 [Ni,2048]，caption [Nc,512] ----
70    # text.live: true 时文本侧不落盘缓存，启动时用 BGE 现场推理（BGE 冻结，全程等价）

说明
`base or json_dir` 用真值判断选目录：`train_json_dir` 被显式配成空串时 `abspath("")` 返回 `""`（`os.path.isabs("")` 为假、走 `os.path.join(ROOT, "")`），falsy 会静默回落成 `json_dir`，即 attr 配置悄悄退回读原始 json（长描述、无短 query 变体），caption 数与 `mtrain_at_*` 文本缓存对不上才报错，排查成本高。建议显式判 None，并对空值直接报错。
建议
    _tjd = cfg["data"].get("train_json_dir", json_dir)
    if _tjd is not None and not str(_tjd).strip():
        raise SystemExit("data.train_json_dir 配成空值，要么删掉该键、要么给目录")
    train_dir = abspath(_tjd or json_dir)
171
提示
vit_align/train.py:60
配置里同时存在 `json_dir_attr`（make_attr_json.py 的输出目录）和 `train_json_dir`（train.py 新读的输入目录），两个键必须人工保持一致：只改其中一个（例如 `make_attr_json.py --out-dir` 写到别处）时，train 会静默读到旧的 attr json，caption 数与新缓存对不上才报错，或更槽糕地旧 attr json 行数恰好相同而静默训旧变体。建议 train.py 直接复用 `json_dir_attr`（存在则优先），只保留一个旋钮。
代码
第 50–70 行
50    bs = args.batch_size or int(tcfg["batch_size"])
51    multi_pos = (str(tcfg.get("multi_positive", True)).lower() == "true")
52    if args.multi_positive is not None:
53        multi_pos = args.multi_positive == "true"
54    set_seed()
55
56    device = "cuda" if torch.cuda.is_available() else "cpu"
57    json_dir = abspath(cfg["data"]["json_dir"])
58    # json_dir 下按文件名取；train_jsons/test_jsons 可给列表（多数据集），不给则退回 train.json/test.json
59    # train_json_dir 可单独指（attr 版训练 json 与 test 原始 json 不同目录时用）
60    train_dir = abspath(cfg["data"].get("train_json_dir", json_dir))
61
62    def _jl(key, default, base=None):
63        v = cfg["data"].get(key, default)
64        v = v if isinstance(v, list) else [v]
65        return [os.path.join(base or json_dir, x) for x in v]
66    train_json = _jl("train_jsons", "train.json", train_dir)
67    test_json = _jl("test_jsons", "test.json")
68
69    # ---- 训练缓存：图像 [Ni,2048]，caption [Nc,512] ----
70    # text.live: true 时文本侧不落盘缓存，启动时用 BGE 现场推理（BGE 冻结，全程等价）

说明
配置里同时存在 `json_dir_attr`（make_attr_json.py 的输出目录）和 `train_json_dir`（train.py 新读的输入目录），两个键必须人工保持一致：只改其中一个（例如 `make_attr_json.py --out-dir` 写到别处）时，train 会静默读到旧的 attr json，caption 数与新缓存对不上才报错，或更槽糕地旧 attr json 行数恰好相同而静默训旧变体。建议 train.py 直接复用 `json_dir_attr`（存在则优先），只保留一个旋钮。
建议
    # 优先用 json_dir_attr（tools/make_attr_json.py 的产物目录），避免两个键人工对齐
    train_dir = abspath(cfg["data"].get("train_json_dir")
                        or cfg["data"].get("json_dir_attr") or json_dir)
172
提示
wevisone_vl_rknn/scripts/analyze_constrained_spike.py:11
`EOS = 151645` 定义后从未被引用（序列重建与统计里都没用到），属于死变量；要么在统计里真正用它判定「输出是否被 EOS 正常收尾」，要么删掉，避免误导读者以为已统计收尾状态。
代码
第 1–21 行
 1#!/usr/bin/env python3
 2# -*- coding: utf-8 -*-
 3# 分析 rkllm_constrained_probe 的 steps.jsonl：截断是否被治 + 续推/KV 语义判定。
 4# 用法：python scripts/analyze_constrained_spike.py constraint_out/04 [more_dirs...]
 5import json
 6import sys
 7
 8COORD = (151669, 152669)
 9OPENS = {152672: "box", 152674: "point", 152670: "ref"}
10CLOSES = {152673: "box", 152675: "point", 152671: "ref"}
11EOS = 151645
12
13
14def analyze(path):
15    import os
16    sp = os.path.join(path, "steps.jsonl")
17    recs = [json.loads(l) for l in open(sp) if l.strip()]
18    emitted = []       # runtime 逐步发（含被覆盖的非法步）
19    injected = []      # 我们 return1 后注入的 token
20    events = [r for r in recs if "event" in r]
21    steps = [r for r in recs if "step" in r and "emitted" in r]

说明
`EOS = 151645` 定义后从未被引用（序列重建与统计里都没用到），属于死变量；要么在统计里真正用它判定「输出是否被 EOS 正常收尾」，要么删掉，避免误导读者以为已统计收尾状态。
173
提示
wevisone_vl_rknn/scripts/analyze_constrained_spike.py:17
`for l in open(sp)` 直接打开外部 jsonl 且未用 `with`：文件句柄依赖 GC 回收，且若中途中断（Ctrl-C）已写入的日志内容可能不落盘——本脚本正是靠 jsonl 判定板跑结论，建议统一用 `with open(...) as f` 读取。
代码
第 7–27 行
 7
 8COORD = (151669, 152669)
 9OPENS = {152672: "box", 152674: "point", 152670: "ref"}
10CLOSES = {152673: "box", 152675: "point", 152671: "ref"}
11EOS = 151645
12
13
14def analyze(path):
15    import os
16    sp = os.path.join(path, "steps.jsonl")
17    recs = [json.loads(l) for l in open(sp) if l.strip()]
18    emitted = []       # runtime 逐步发（含被覆盖的非法步）
19    injected = []      # 我们 return1 后注入的 token
20    events = [r for r in recs if "event" in r]
21    steps = [r for r in recs if "step" in r and "emitted" in r]
22    for r in steps:
23        emitted.append(r["emitted"])
24    for e in events:
25        if e.get("event") == "resume":
26            injected.append(e["injected"])

说明
`for l in open(sp)` 直接打开外部 jsonl 且未用 `with`：文件句柄依赖 GC 回收，且若中途中断（Ctrl-C）已写入的日志内容可能不落盘——本脚本正是靠 jsonl 判定板跑结论，建议统一用 `with open(...) as f` 读取。
建议
    with open(sp, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
174
提示
wevisone_vl_rknn/scripts/analyze_constrained_spike.py:56
`dirs` 默认值 `constraint_out/04` 是板端路径（`run_constrained_probe_board.sh` 里 `OUT=$T/constraint_out/${KEY}`，`T=/home/pi/wevisone_test`），而本脚本在主机跑；同时没有 `--ids` 入口沿用协议 id 文件。建议把默认值改为主机侧 pull 目录并在 docstring 里说明先拉回 steps.jsonl。
代码
第 46–66 行
46    trunc = sum(1 for b in boxes if b[1] < 4)
47    over = sum(1 for b in boxes if b[1] > 4)
48    return dict(dir=path, n_steps=len(steps), n_override=n_override,
49                n_inject=len(injected), n_boxes=len(boxes), box4=n4,
50                truncated=trunc, over4=over, seq_len=len(seq),
51                res_aborts=sum(1 for e in events
52                               if e.get("event") == "resume_abort"))
53
54
55def main():
56    dirs = sys.argv[1:] or ["constraint_out/04"]
57    for d in dirs:
58        try:
59            a = analyze(d)
60        except FileNotFoundError:
61            print(d, "MISSING steps.jsonl"); continue
62        flag = "FIXED" if a["truncated"] == 0 and a["box4"] >= 1 else \
63               ("PARTIAL" if a["box4"] >= 1 else "STILL-TRUNC")
64        print(f"{a['dir']}: {flag}  steps={a['n_steps']} overrides={a['n_override']} "
65              f"boxes={a['n_boxes']} (4coord={a['box4']} trunc={a['truncated']} "
66              f"over4={a['over4']}) injects={a['n_inject']} aborts={a['res_aborts']}")

说明
`dirs` 默认值 `constraint_out/04` 是板端路径（`run_constrained_probe_board.sh` 里 `OUT=$T/constraint_out/${KEY}`，`T=/home/pi/wevisone_test`），而本脚本在主机跑；同时没有 `--ids` 入口沿用协议 id 文件。建议把默认值改为主机侧 pull 目录并在 docstring 里说明先拉回 steps.jsonl。
建议
    dirs = sys.argv[1:] or ["data/constraint_out/04"]
175
提示
wevisone_vl_rknn/scripts/bf16_logits_prefix.py:23
`--prefix` 声明为必填，但本脚本真正需要的是 `data/npu_emb/<key>.npy`；在 embedding 文件缺失时先报错更合理。此外本文件顶层没有 `import json`（第 60 行才在文件末尾临时 import），把 `json` 提到顶部统一 import 更清晰，也避免后续有人在前面代码里用 `json` 时踩到 NameError。
代码
第 13–33 行
13from PIL import Image
14
15HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
16MODEL = os.path.join(HERE, "models", "WeVisOne-VL-2B-compat457")
17IMGDIR = os.path.join(HERE, "data", "full_imgs")
18EMBDIR = os.path.join(HERE, "data", "npu_emb")
19PROMPT = "Detect all persons in the image and output their boxes."
20
21ap = argparse.ArgumentParser()
22ap.add_argument("--key", default="04")
23ap.add_argument("--prefix", required=True)
24ap.add_argument("--nods", action="store_true", help="deepstack 置零（模拟 rkllm 不融合）")
25a = ap.parse_args()
26
27proc = Qwen3VLProcessor.from_pretrained(MODEL)
28model = Qwen3VLForConditionalGeneration.from_pretrained(
29    MODEL, dtype=torch.bfloat16, device_map="cuda")
30model.eval()
31
32arr = np.load(os.path.join(EMBDIR, f"{a.key}.npy"), allow_pickle=True)
33main = torch.from_numpy(np.asarray(arr[0], np.float32).reshape(196, 2048))

说明
`--prefix` 声明为必填，但本脚本真正需要的是 `data/npu_emb/<key>.npy`；在 embedding 文件缺失时先报错更合理。此外本文件顶层没有 `import json`（第 60 行才在文件末尾临时 import），把 `json` 提到顶部统一 import 更清晰，也避免后续有人在前面代码里用 `json` 时踩到 NameError。
建议
ap.add_argument("--prefix", default="", help="teacher-force 的 assistant 前缀，可空")
176
提示
wevisone_vl_rknn/scripts/board_vision_npu.py:50
`h, w, c` 三个变量赋值后从未被使用（既没有和模型 input dims 比对，也没参与 size 计算）。这既是死代码，也丢了一次本可以免费拿到的输入形状校验——一旦主机侧 npy 与板端 .rknn 分辨率不一致（例如 224 vs 448），此处不会有任何提示。建议用查询到的输入 tensor dims 做一次显式比对。
代码
第 40–60 行
40
41
42def main():
43    model, px_path, out_npy = sys.argv[1:4]
44    lib = sys.argv[4] if len(sys.argv) > 4 else "/home/web_vllm_rknn/lib/librknnrt.so"
45
46    px = np.load(px_path)
47    if px.ndim == 4:
48        px = px[0]
49    px = np.ascontiguousarray(px, dtype=np.uint8)
50    h, w, c = px.shape
51
52    L = ctypes.CDLL(lib)
53    ctx = ctypes.c_void_p()
54    blob = open(model, "rb").read()
55    buf = ctypes.create_string_buffer(blob, len(blob))
56    rc = L.rknn_init(ctypes.byref(ctx), buf, u32(len(blob)), u32(0), None)
57    assert rc == 0, f"rknn_init {rc}"
58
59    io = InOutNum()
60    assert L.rknn_query(ctx, 0, ctypes.byref(io), ctypes.sizeof(io)) == 0

说明
`h, w, c` 三个变量赋值后从未被使用（既没有和模型 input dims 比对，也没参与 size 计算）。这既是死代码，也丢了一次本可以免费拿到的输入形状校验——一旦主机侧 npy 与板端 .rknn 分辨率不一致（例如 224 vs 448），此处不会有任何提示。建议用查询到的输入 tensor dims 做一次显式比对。
建议
    h, w, c = px.shape
    print(f"input NHWC: {h}x{w}x{c} bytes={px.nbytes}")
177
提示
wevisone_vl_rknn/scripts/board_vision_npu.py:54
`rknn_init` 成功之后，后续任一 `assert` 失败（inputs_set / run / outputs_get）都会直接抛异常退出，`rknn_outputs_release` / `rknn_destroy` 不会被调用；`open(model, "rb")` 也未用 with 包裹。虽然是短生命周期脚本（进程退出会回收），但在板端 7.6G 内存 + NPU 驱动有历史挂死记录的环境下，异常路径不释放 NPU context 会放大下一次启动的「load model file error / 驱动竞态」风险。建议用 try/finally 包住 run 段并显式销毁 ct
代码
第 44–64 行
44    lib = sys.argv[4] if len(sys.argv) > 4 else "/home/web_vllm_rknn/lib/librknnrt.so"
45
46    px = np.load(px_path)
47    if px.ndim == 4:
48        px = px[0]
49    px = np.ascontiguousarray(px, dtype=np.uint8)
50    h, w, c = px.shape
51
52    L = ctypes.CDLL(lib)
53    ctx = ctypes.c_void_p()
54    blob = open(model, "rb").read()
55    buf = ctypes.create_string_buffer(blob, len(blob))
56    rc = L.rknn_init(ctypes.byref(ctx), buf, u32(len(blob)), u32(0), None)
57    assert rc == 0, f"rknn_init {rc}"
58
59    io = InOutNum()
60    assert L.rknn_query(ctx, 0, ctypes.byref(io), ctypes.sizeof(io)) == 0
61    print(f"inputs={io.n_input} outputs={io.n_output}")
62    for i in range(io.n_input):
63        a = TensorAttr(); a.index = i
64        L.rknn_query(ctx, 1, ctypes.byref(a), ctypes.sizeof(a))

说明
`rknn_init` 成功之后，后续任一 `assert` 失败（inputs_set / run / outputs_get）都会直接抛异常退出，`rknn_outputs_release` / `rknn_destroy` 不会被调用；`open(model, "rb")` 也未用 with 包裹。虽然是短生命周期脚本（进程退出会回收），但在板端 7.6G 内存 + NPU 驱动有历史挂死记录的环境下，异常路径不释放 NPU context 会放大下一次启动的「load model file error / 驱动竞态」风险。建议用 try/finally 包住 run 段并显式销毁 ctx。
建议
    with open(model, "rb") as fp:
        blob = fp.read()
    buf = ctypes.create_string_buffer(blob, len(blob))
178
提示
wevisone_vl_rknn/scripts/check_vocab.sh:11
脚本把整张模型目录的文件名硬写死（`config.json`、`tokenizer.json`），且 `tok["model"]["vocab"]`、`cfg["text_config"]["vocab_size"]` 多层下标直接，一旦模型目录不存在、或 config 是 `preprocessor`/扁平结构（无 `text_config`），会以裸 FileNotFoundError/KeyError 退出，与脚本想做的“核验”职责不符。另外文件句柄未用 with 关。建议先做目录/字段存在性检查并给出可读提示。
代码
第 1–21 行
 1#!/usr/bin/env bash
 2# 词表/坐标 token 核验（任何带 python 的 env 均可，无需 rknn/rkllm）
 3# 结论（2026-12-15 远程核验已过）：1001 个 <0>..<1000> 坐标 token 全部为普通 added token。
 4set -euo pipefail
 5cd "$(dirname "$0")/.."
 6M=models/WeVisOne-VL-2B
 7
 8python3 - "$M" <<'EOF'
 9import json, sys, os
10m = sys.argv[1]
11cfg = json.load(open(f"{m}/config.json"))
12tok = json.load(open(f"{m}/tokenizer.json"))
13at = tok.get("added_tokens", [])
14base = len(tok["model"]["vocab"])
15coords = sorted(int(x["content"][1:-1]) for x in at
16                if x["content"].startswith("<") and x["content"][1:-1].isdigit())
17print(f"arch          : {cfg['architectures']}  model_type={cfg['model_type']}")
18print(f"vocab_size    : {cfg['text_config']['vocab_size']} (base BPE {base} + added {len(at)})")
19print(f"coord tokens  : {len(coords)}  range [{coords[0]},{coords[-1]}]" if coords else "coord tokens: NONE!")
20missing = sorted(set(range(0, 1001)) - set(coords))
21print(f"missing coords: {missing[:10]}{'...' if len(missing)>10 else ''}" if missing else "missing coords: none (<0>..<1000> 齐全)")

说明
脚本把整张模型目录的文件名硬写死（`config.json`、`tokenizer.json`），且 `tok["model"]["vocab"]`、`cfg["text_config"]["vocab_size"]` 多层下标直接，一旦模型目录不存在、或 config 是 `preprocessor`/扁平结构（无 `text_config`），会以裸 FileNotFoundError/KeyError 退出，与脚本想做的“核验”职责不符。另外文件句柄未用 with 关。建议先做目录/字段存在性检查并给出可读提示。
建议
for fn in config.json tokenizer.json:
    if not os.path.exists(f"{m}/{fn}"):
        sys.exit(f"缺 {m}/{fn}，先跑 scripts/download_model.sh")
with open(f"{m}/config.json") as fp:
    cfg = json.load(fp)
with open(f"{m}/tokenizer.json") as fp:
    tok = json.load(fp)
assert "text_config" in cfg, "config.json 无 text_config，本脚本只适配 Qwen3VL 形拓"

179
提示
wevisone_vl_rknn/scripts/check_vocab.sh:24
这里用 `assert` 做外部仓库形态校验，与核验目的不匹配：一是 `python -O` 下会被剔除（本仓其他脚本也有同样写法，但这里是入口核验，影响更大）；二是 `and` 合成一个条件，无论“preprocessor_config.json 存在”还是“processor_config.json 缺失”都打同一句提示，无法定位到底哪侧不符。建议拆成两个显式 if + print 告警（或分别 assert）。
代码
第 14–27 行
14base = len(tok["model"]["vocab"])
15coords = sorted(int(x["content"][1:-1]) for x in at
16                if x["content"].startswith("<") and x["content"][1:-1].isdigit())
17print(f"arch          : {cfg['architectures']}  model_type={cfg['model_type']}")
18print(f"vocab_size    : {cfg['text_config']['vocab_size']} (base BPE {base} + added {len(at)})")
19print(f"coord tokens  : {len(coords)}  range [{coords[0]},{coords[-1]}]" if coords else "coord tokens: NONE!")
20missing = sorted(set(range(0, 1001)) - set(coords))
21print(f"missing coords: {missing[:10]}{'...' if len(missing)>10 else ''}" if missing else "missing coords: none (<0>..<1000> 齐全)")
22others = [x["content"] for x in at if not (x["content"].startswith("<") and x["content"][1:-1].isdigit())]
23print(f"other added   : {others}")
24assert not os.path.exists(f"{m}/preprocessor_config.json") and os.path.exists(f"{m}/processor_config.json"), \
25    "processor 配置文件名需留意（新仓库用 processor_config.json，老 transformers 找 preprocessor_config.json）"
26print("\n[OK] 坐标 token 为普通 vocab 条目，板端按文本解析即可")
27EOF

说明
这里用 `assert` 做外部仓库形态校验，与核验目的不匹配：一是 `python -O` 下会被剔除（本仓其他脚本也有同样写法，但这里是入口核验，影响更大）；二是 `and` 合成一个条件，无论“preprocessor_config.json 存在”还是“processor_config.json 缺失”都打同一句提示，无法定位到底哪侧不符。建议拆成两个显式 if + print 告警（或分别 assert）。
建议
if os.path.exists(f"{m}/preprocessor_config.json"):
    print("[WARN] 存在 preprocessor_config.json（老 transformers 会优先读它，与 5.x 导出链相冲）")
if not os.path.exists(f"{m}/processor_config.json"):
    print("[WARN] 缺 processor_config.json（新仓库命名）5.x 处理器可能加载失败")
180
提示
wevisone_vl_rknn/scripts/compare_bf16_w8a8.py:46
`greedy_match` 的初始阈值写成 `best, bj = 0.5, None`，把 IoU 阈值 0.5 与「尚未找到候选」两个语义塞进同一个变量：如果后续想调整阈值，很容易漏改末尾的 `if bj is not None`（它依赖的是 bj 而不是 best）。请把阈值提为常量/参数，判断条件写清楚。
代码
第 36–56 行
36    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
37    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
38    inter = max(0, x2 - x1) * max(0, y2 - y1)
39    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
40    return inter / ua if ua > 0 else 0.0
41
42def greedy_match(b1, b2):
43    """返回配对 [(i,j,iou)], 贪心取 IoU 最大。"""
44    pairs, used2 = [], set()
45    for i, a in enumerate(b1):
46        best, bj = 0.5, None
47        for j, b in enumerate(b2):
48            if j in used2: continue
49            v = iou(a, b)
50            if v > best: best, bj = v, j
51        if bj is not None:
52            pairs.append((i, bj, best)); used2.add(bj)
53    return pairs
54
55def main(bf16_path, board_path):
56    bf = json.load(open(bf16_path))

说明
`greedy_match` 的初始阈值写成 `best, bj = 0.5, None`，把 IoU 阈值 0.5 与「尚未找到候选」两个语义塞进同一个变量：如果后续想调整阈值，很容易漏改末尾的 `if bj is not None`（它依赖的是 bj 而不是 best）。请把阈值提为常量/参数，判断条件写清楚。
建议
        IOU_TH = 0.5
        best, bj = IOU_TH, None
181
提示
wevisone_vl_rknn/scripts/compare_bf16_w8a8.py:56
多处 `open(...)` 未用 `with`：`open(bf16_path)`、`open(board_path)`（循环边读边在异常中泄漏句柄）。另外 `p90 = sorted(deltas)[int(len(deltas)*0.9)]` 在 `len(deltas)` 为 10 的整数倍时 `int(len*0.9)` 恰好落在最后一个下标之外？不会越界（`len=10 → idx=9` 合法），但 `len(deltas)=0` 时不会进入（已有 `if deltas` 保护）；真正需要注意的是 `int()` 下取整会偏低估 p90，建议用 `min(len-1, ...)`
代码
第 46–66 行
46        best, bj = 0.5, None
47        for j, b in enumerate(b2):
48            if j in used2: continue
49            v = iou(a, b)
50            if v > best: best, bj = v, j
51        if bj is not None:
52            pairs.append((i, bj, best)); used2.add(bj)
53    return pairs
54
55def main(bf16_path, board_path):
56    bf = json.load(open(bf16_path))
57    bd = {}
58    for line in open(board_path):
59        k, v = line.strip().split("|", 1)
60        bd[k[:8]] = v
61    rows, deltas, n_both = [], [], 0
62    for k, v in bf.items():
63        b1, c1 = parse(v["out"])
64        b2, c2 = parse(bd.get(k, ""))
65        # 拒识口径：bf16 拒识 + w8a8 只出一个点且无意义 → 算丢失拒识
66        rows.append((k, c1, c2, len(b1), len(b2)))

说明
多处 `open(...)` 未用 `with`：`open(bf16_path)`、`open(board_path)`（循环边读边在异常中泄漏句柄）。另外 `p90 = sorted(deltas)[int(len(deltas)*0.9)]` 在 `len(deltas)` 为 10 的整数倍时 `int(len*0.9)` 恰好落在最后一个下标之外？不会越界（`len=10 → idx=9` 合法），但 `len(deltas)=0` 时不会进入（已有 `if deltas` 保护）；真正需要注意的是 `int()` 下取整会偏低估 p90，建议用 `min(len-1, ...)` 明确夹住。
建议
    with open(bf16_path, encoding="utf-8") as fp:
        bf = json.load(fp)
182
提示
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:36
`parse_board(f"{base}/full_board.txt")` / `fp16_board.txt` 用 `sys.argv[1]` 作为 `base`，但同目录的 `compare_bf16_w8a8.py` 默认用 `/tmp/wevisone_ab/`，而板上产物实际在 `/home/pi/wevisone_test/`（需先 pull 下来）。无参运行时 `base="."` 几乎必然文件不存在，`open()` 直接 `FileNotFoundError`，提示不友好。建议对输入路径做存在性检查并提示应先跑哪个 pull 脚本。
代码
第 26–46 行
26    n_groups = sum(1 for c in counts if c == 4)
27    truncated = any(c == 2 for c in counts)  # 逐段：出现 2 坐标即闭合的段
28    stripped = re.sub(r"</?[A-Za-z]+>|<ref>.*?</ref>", " ", txt)
29    garbage = len(ALPHA.findall(stripped)) >= 3  # 属性词汤：≥3 个英文词
30    mismatch = ("<point>" in txt and "</box>" in txt and "</point>" not in txt)
31    trailing_junk = txt.rstrip().endswith(("}", ",", ","))
32    return dict(n=len(nums), groups=n_groups, truncated=truncated,
33                garbage=garbage, mismatch=mismatch, junk=trailing_junk)
34
35def main():
36    base = sys.argv[1] if len(sys.argv) > 1 else "."
37    bf = parse_bf16("/tmp/wevisone_ab/host_full_native.json")
38    w8 = parse_board(f"{base}/full_board.txt")
39    fp = parse_board(f"{base}/fp16_board.txt")
40    assert len(bf) == len(w8) == len(fp) == 20, (len(bf), len(w8), len(fp))
41
42    rows, agg = [], {k: [0, 0] for k in ("truncated", "garbage", "mismatch", "junk")}
43    for k in sorted(bf):
44        mb, mw, mf = metrics(bf[k]), metrics(w8[k]), metrics(fp[k])
45        # 截断/词汤：以 bf16 为参考，板端比 bf16 差才算退化
46        w8_trunc = mw["truncated"] and not mb["truncated"]

说明
`parse_board(f"{base}/full_board.txt")` / `fp16_board.txt` 用 `sys.argv[1]` 作为 `base`，但同目录的 `compare_bf16_w8a8.py` 默认用 `/tmp/wevisone_ab/`，而板上产物实际在 `/home/pi/wevisone_test/`（需先 pull 下来）。无参运行时 `base="."` 几乎必然文件不存在，`open()` 直接 `FileNotFoundError`，提示不友好。建议对输入路径做存在性检查并提示应先跑哪个 pull 脚本。
建议
    base = sys.argv[1] if len(sys.argv) > 1 else "/tmp/wevisone_ab"
    for p in (f"{base}/full_board.txt", f"{base}/fp16_board.txt"):
        if not os.path.exists(p):
            sys.exit(f"缺 {p}；先跑 scripts/deploy/run_wevisone_{{full,fp16}}_board.sh 再拉回 {base}/")
183
提示
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:76
`cmp_n = len(a)` 赋值后从未被读取（死变量），末尾统计也没把坐标个数输出；如果想展示参与比较的坐标量，请把它加进 `print`，否则删掉。同一行循环里 `a`、`b` 变量名也遮蔽了外层 `bf`/`fp` 语义，建议改成 `bf_nums`/`dev_nums`。
代码
第 66–82 行
66
67    # 坐标一致性：bf16 vs 各自（框数一致时比坐标，±20 容差）
68    for tag, d in (("w8a8", w8), ("fp16", fp)):
69        same_g = coord_close = cmp_n = 0
70        for k in sorted(bf):
71            mb, md = metrics(bf[k]), metrics(d[k])
72            if mb["groups"] == md["groups"] and mb["groups"] > 0:
73                same_g += 1
74                a = sorted(int(x) for x in NUM.findall(bf[k]))
75                b = sorted(int(x) for x in NUM.findall(d[k]))
76                cmp_n = len(a)
77                if len(a) == len(b) and all(abs(x - y) <= 20 for x, y in zip(a, b)):
78                    coord_close += 1
79        print(f"  {tag}: 与 bf16 框数一致 {same_g}/20，其中坐标 ±20 内全对 {coord_close}/{same_g}")
80
81if __name__ == "__main__":
82    main()

说明
`cmp_n = len(a)` 赋值后从未被读取（死变量），末尾统计也没把坐标个数输出；如果想展示参与比较的坐标量，请把它加进 `print`，否则删掉。同一行循环里 `a`、`b` 变量名也遮蔽了外层 `bf`/`fp` 语义，建议改成 `bf_nums`/`dev_nums`。
建议
                cmp_n += len(a)
184
提示
wevisone_vl_rknn/scripts/compare_bf16_w8a8_fp16.py:37
`parse_bf16` 默认读 `/tmp/wevisone_ab/host_full_native.json`（硬编码，不接受命令行参数），而 `base` 参数只作用于板端文件；两个输入源的路径基准不一致，想在另一目录复现对比时必须改代码。建议把 bf16 路径也提到 `argv` 或统一用 `base` 拼接。
代码
第 27–47 行
27    truncated = any(c == 2 for c in counts)  # 逐段：出现 2 坐标即闭合的段
28    stripped = re.sub(r"</?[A-Za-z]+>|<ref>.*?</ref>", " ", txt)
29    garbage = len(ALPHA.findall(stripped)) >= 3  # 属性词汤：≥3 个英文词
30    mismatch = ("<point>" in txt and "</box>" in txt and "</point>" not in txt)
31    trailing_junk = txt.rstrip().endswith(("}", ",", ","))
32    return dict(n=len(nums), groups=n_groups, truncated=truncated,
33                garbage=garbage, mismatch=mismatch, junk=trailing_junk)
34
35def main():
36    base = sys.argv[1] if len(sys.argv) > 1 else "."
37    bf = parse_bf16("/tmp/wevisone_ab/host_full_native.json")
38    w8 = parse_board(f"{base}/full_board.txt")
39    fp = parse_board(f"{base}/fp16_board.txt")
40    assert len(bf) == len(w8) == len(fp) == 20, (len(bf), len(w8), len(fp))
41
42    rows, agg = [], {k: [0, 0] for k in ("truncated", "garbage", "mismatch", "junk")}
43    for k in sorted(bf):
44        mb, mw, mf = metrics(bf[k]), metrics(w8[k]), metrics(fp[k])
45        # 截断/词汤：以 bf16 为参考，板端比 bf16 差才算退化
46        w8_trunc = mw["truncated"] and not mb["truncated"]
47        fp_trunc = mf["truncated"] and not mb["truncated"]

说明
`parse_bf16` 默认读 `/tmp/wevisone_ab/host_full_native.json`（硬编码，不接受命令行参数），而 `base` 参数只作用于板端文件；两个输入源的路径基准不一致，想在另一目录复现对比时必须改代码。建议把 bf16 路径也提到 `argv` 或统一用 `base` 拼接。
建议
    bf = parse_bf16(sys.argv[2] if len(sys.argv) > 2 else f"{base}/host_full_native.json")
185
提示
wevisone_vl_rknn/scripts/compare_cross_logits.py:42
文档字符串写的是 `KL(bf16||board)`，代码实际算的是 `KL(h||b)`（h=主机 bf16，b=板端），而第 3 行注释与下方变量命名把 board 放在前面，读者容易把方向理解反（KL 不对称，0.921 与 5.19 这类数值方向换了差异很大）。请把注释与实现统一成一种记法。
代码
第 32–52 行
32    assert b.shape == h.shape, (b.shape, h.shape)
33    cos = float(b @ h / (np.linalg.norm(b) * np.linalg.norm(h)))
34    ab, ah = int(b.argmax()), int(h.argmax())
35    tb = set(np.argpartition(b, -32)[-32:])
36    th = set(np.argpartition(h, -32)[-32:])
37    # KL(h||b) 在 top-1024 并集支撑上近似
38    idx = np.union1d(np.argpartition(h, -1024)[-1024:],
39                     np.argpartition(b, -1024)[-1024:])
40    lh = h[idx] - h[idx].max(); lh = np.exp(lh); lh /= lh.sum()
41    lb = b[idx] - b[idx].max(); lb = np.exp(lb); lb /= lb.sum()
42    kl = float((lh * np.log(lh / np.clip(lb, 1e-12, None))).sum())
43    rec = {"cos": round(cos, 6), "argmax_board": ab, "argmax_bf16": ah,
44           "top32_overlap": len(tb & th), "KL": round(kl, 6),
45           "maxabs": round(float(np.abs(b - h).max()), 4),
46           "rmse": round(float(np.sqrt(((b - h) ** 2).mean())), 4), "prot": {}}
47    for tid, name in PROT.items():
48        rec["prot"][name] = {"board": round(float(b[tid]), 3),
49                             "bf16": round(float(h[tid]), 3),
50                             "rank_board": int((b > b[tid]).sum()),
51                             "rank_bf16": int((h > h[tid]).sum())}
52    out[stem] = rec

说明
文档字符串写的是 `KL(bf16||board)`，代码实际算的是 `KL(h||b)`（h=主机 bf16，b=板端），而第 3 行注释与下方变量命名把 board 放在前面，读者容易把方向理解反（KL 不对称，0.921 与 5.19 这类数值方向换了差异很大）。请把注释与实现统一成一种记法。
建议
    kl = float((lh * np.log(lh / np.clip(lb, 1e-12, None))).sum())  # KL(bf16 || board)
186
提示
wevisone_vl_rknn/scripts/compare_cross_logits.py:35
`set(np.argpartition(...)[-32:])` 得到的集合元素是 `np.int64`，与下方 `len(tb & th)` 配合没问题；但 `argpartition` 的 top-k 在存在相等 logits 时不保证确定性（board 侧量化后大量 logit 相等很常见），`top32_overlap` 因此带有仱差，不宜当作硬指标。建议用 `np.argsort(b)[-32:]`（稳定排序）或至少多跑一个口径对照。
代码
第 25–45 行
25    bp = os.path.join(a.board, f)
26    hp = os.path.join(a.board, f"bf16_{stem}{a.bf16_suf}.f32")
27    if not os.path.exists(hp):
28        print(f"skip {stem}: 主机侧缺 {os.path.basename(hp)}")
29        continue
30    b = np.fromfile(bp, dtype=np.float32)
31    h = np.fromfile(hp, dtype=np.float32)
32    assert b.shape == h.shape, (b.shape, h.shape)
33    cos = float(b @ h / (np.linalg.norm(b) * np.linalg.norm(h)))
34    ab, ah = int(b.argmax()), int(h.argmax())
35    tb = set(np.argpartition(b, -32)[-32:])
36    th = set(np.argpartition(h, -32)[-32:])
37    # KL(h||b) 在 top-1024 并集支撑上近似
38    idx = np.union1d(np.argpartition(h, -1024)[-1024:],
39                     np.argpartition(b, -1024)[-1024:])
40    lh = h[idx] - h[idx].max(); lh = np.exp(lh); lh /= lh.sum()
41    lb = b[idx] - b[idx].max(); lb = np.exp(lb); lb /= lb.sum()
42    kl = float((lh * np.log(lh / np.clip(lb, 1e-12, None))).sum())
43    rec = {"cos": round(cos, 6), "argmax_board": ab, "argmax_bf16": ah,
44           "top32_overlap": len(tb & th), "KL": round(kl, 6),
45           "maxabs": round(float(np.abs(b - h).max()), 4),

说明
`set(np.argpartition(...)[-32:])` 得到的集合元素是 `np.int64`，与下方 `len(tb & th)` 配合没问题；但 `argpartition` 的 top-k 在存在相等 logits 时不保证确定性（board 侧量化后大量 logit 相等很常见），`top32_overlap` 因此带有仱差，不宜当作硬指标。建议用 `np.argsort(b)[-32:]`（稳定排序）或至少多跑一个口径对照。
建议
    tb = set(np.argsort(b, kind="stable")[-32:])
    th = set(np.argsort(h, kind="stable")[-32:])
187
提示
wevisone_vl_rknn/scripts/compare_vision_sim.py:11
`DEMO` 是他人机器上的绝对路径（`/data/yuesang/...`），脚本既没有 `os.path.exists` 前置校验，也没提供 env 覆盖；换机器/换用户后 `ort.InferenceSession` 会抛出裸的 ONNX 加载错误，排查成本高。同目录其他脚本（如 export_vision.sh）已用 `HERE=$(cd $(dirname $0)/.. && pwd)` 定位仓库根，建议对齐。
代码
第 1–21 行
 1"""视觉塔 ONNX vs RKNN(CPU 仿真) 对拍：同输入同 seed，报 max|Δ| / 相对误差 / 余弦。
 2注意：load_rknn 的产物不能跑仿真（需真机），仿真必须 load_onnx+build（不带 target），
 3      与 export_vision_rknn.py 的 config/load 参数保持一致；数值与板端 build 可能有细微差异，
 4      真机验收在阶段 2。
 5用法（conda rknn env）：python scripts/compare_vision_sim.py
 6"""
 7import numpy as np
 8import onnxruntime as ort
 9from rknn.api import RKNN
10
11DEMO = "/data/yuesang/LLM/FG-CLIP/web_vllm_rknn/rknn-llm/examples/multimodal_model_demo"
12ONNX = f"{DEMO}/onnx/wevisone_vl_vision.onnx"
13H = W = 448
14
15rng = np.random.default_rng(0)
16pixel = rng.standard_normal((1, 3, H, W), dtype=np.float32)
17grid = np.array([[1, H // 16, W // 16]], dtype=np.int64)
18
19s_out = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
20o_ref = s_out.run(None, {"pixel": pixel, "grid_thw": grid})[0].astype(np.float32)

说明
`DEMO` 是他人机器上的绝对路径（`/data/yuesang/...`），脚本既没有 `os.path.exists` 前置校验，也没提供 env 覆盖；换机器/换用户后 `ort.InferenceSession` 会抛出裸的 ONNX 加载错误，排查成本高。同目录其他脚本（如 export_vision.sh）已用 `HERE=$(cd $(dirname $0)/.. && pwd)` 定位仓库根，建议对齐。
建议
import os
DEMO = os.environ.get("DEMO", "/data/yuesang/LLM/FG-CLIP/web_vllm_rknn/rknn-llm/examples/multimodal_model_demo")
ONNX = f"{DEMO}/onnx/wevisone_vl_vision.onnx"
assert os.path.exists(ONNX), f"missing {ONNX}, 先跑 scripts/export_vision.sh 或设 DEMO 环境变量"
188
提示
wevisone_vl_rknn/scripts/deploy/find_board.py:15
`pi/pi` 口令以明文写在建库脚本里，并且向 254 个 IP 批量发起登录尝试：一旦这个仓库外传/入镜像，部署口令直接泄露（与 ssh_pi.py/scp_pi.py 属同一隐患，但本脚本把面扩大到了整个 /24）。建议改从环境变量读（`BOARD_PASSWD`）或改用 ssh key，并在注释里注明该口令仅限内网调试机。
代码
第 5–25 行
 5
 6CAND = sys.argv[1:]
 7if not CAND:
 8    r = subprocess.run(
 9        "seq 1 254 | xargs -P64 -I{} sh -c 'ping -c1 -W1 -w2 10.8.18.{} >/dev/null 2>&1 && echo 10.8.18.{}'",
10        shell=True, capture_output=True, text=True, timeout=120)
11    CAND = r.stdout.split()
12
13def probe(ip):
14    cmd = (f"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
15           f"-o ConnectTimeout=5 -o PreferredAuthentications=password "
16           f"-o PubkeyAuthentication=no pi@{ip} "
17           f"'uname -m; hostname; ls -d /home/web_vllm_rknn 2>/dev/null'")
18    sp = pexpect.spawn(cmd, encoding="utf-8", timeout=12)
19    i = sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT])
20    if i == 0:
21        sp.sendline("pi")
22        sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
23    out = (sp.before or "").strip()
24    sp.close()
25    return out

说明
`pi/pi` 口令以明文写在建库脚本里，并且向 254 个 IP 批量发起登录尝试：一旦这个仓库外传/入镜像，部署口令直接泄露（与 ssh_pi.py/scp_pi.py 属同一隐患，但本脚本把面扩大到了整个 /24）。建议改从环境变量读（`BOARD_PASSWD`）或改用 ssh key，并在注释里注明该口令仅限内网调试机。
189
提示
wevisone_vl_rknn/scripts/deploy/find_board.py:29
命中判定只看字符串包含 `aarch64`，而 `probe()` 失败时 `sp.before` 会把 `Permission denied` 整行（含 stderr）一并返回；更关键的是 `sp.expect` 超时时 `sp.before` 可能包含命令回显（包含 `uname -m` 命令本身），存在误判为命中的可能。另外 `low` 只在 `denied` 分支使用，上层的 `aarch64` 判定未做大小写归一。建议只取 `uname -m` 那一行做比较。
代码
第 19–39 行
19    i = sp.expect([r"[Pp]assword:", pexpect.EOF, pexpect.TIMEOUT])
20    if i == 0:
21        sp.sendline("pi")
22        sp.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=12)
23    out = (sp.before or "").strip()
24    sp.close()
25    return out
26
27hits = []
28for ip in CAND:
29    out = probe(ip)
30    low = out.lower()
31    if "aarch64" in out or "web_vllm_rknn" in out:
32        hits.append((ip, out))
33        print(f"*** 候选命中 {ip}: {out}")
34    elif "denied" in low:
35        print(f"{ip}: 密码不对")
36    elif out:
37        print(f"{ip}: {out[:100]}")
38
39if not hits:

说明
命中判定只看字符串包含 `aarch64`，而 `probe()` 失败时 `sp.before` 会把 `Permission denied` 整行（含 stderr）一并返回；更关键的是 `sp.expect` 超时时 `sp.before` 可能包含命令回显（包含 `uname -m` 命令本身），存在误判为命中的可能。另外 `low` 只在 `denied` 分支使用，上层的 `aarch64` 判定未做大小写归一。建议只取 `uname -m` 那一行做比较。
建议
    out = probe(ip)
    low = out.lower()
    arch = next((l.strip() for l in out.splitlines() if l.strip() in ("aarch64", "x86_64")), "")
    if arch == "aarch64" or "web_vllm_rknn" in out:
190
提示
wevisone_vl_rknn/scripts/deploy/run_fix_probe_board.sh:47
`ls -la "$OUT"/*.f32 2>/dev/null || true` 不区分“确实 dump 出文件”与“dump 未生成”，加上前面 `probe rc=$RC` 又不反映真实失败（probe 失败仍返 0），本脚本最终输出无法用于判定实验 A/B 成败。建议显式统计关键产物（如 steps.jsonl 行数、Prompt tokens 行是否抳到）并在缺失时给出 FAIL 标记。
代码
第 37–49 行
37python3 -u "$T/rkllm_logit_probe.py" \
38  --model "${MODEL:-$T/wevisone-vl-2b_fp16_rk3588.rkllm}" \
39  --emb "$T/probe_emb/${KEY}.f32" \
40  --outdir "$OUT" \
41  --modes "${MODE:-2}" \
42  --max-new "${MAXNEW:-8}" \
43  --img-start "$A_START" --img-end "$A_END" --img-content "$A_CONTENT" \
44  "${TARGS[@]}" "${DARGS[@]}" > "$LOG" 2>&1
45RC=$?
46echo "probe rc=$RC"
47grep -a "Prompt text\|Prompt tokens\|Prefill\|chat_template\|chat template" "$LOG" | head -8
48ls -la "$OUT"/*.f32 2>/dev/null || true
49echo DONE

说明
`ls -la "$OUT"/*.f32 2>/dev/null || true` 不区分“确实 dump 出文件”与“dump 未生成”，加上前面 `probe rc=$RC` 又不反映真实失败（probe 失败仍返 0），本脚本最终输出无法用于判定实验 A/B 成败。建议显式统计关键产物（如 steps.jsonl 行数、Prompt tokens 行是否抳到）并在缺失时给出 FAIL 标记。
建议
grep -a "Prompt text\|Prompt tokens\|Prefill\|chat_template\|chat template" "$LOG" | head -8
ls -la "$OUT"/*.f32 2>/dev/null || echo "(no dump f32; DUMP 未设定或 dump 未生成)"
[ -s "$OUT/mode${MODE:-2}/steps.jsonl" ] && echo "steps=$(wc -l < "$OUT/mode${MODE:-2}/steps.jsonl")" || echo "FAIL: steps.jsonl 缺失或为空"
echo DONE
191
提示
wevisone_vl_rknn/scripts/deploy/run_logit_probe_board.sh:25
本脚本不像同目录 `run_wevisone_smoke_board.sh` 那样 `exec 9>/tmp/bench_vlm_cpu.lock; flock -n 9`，却在末尾调用 `flock -u 9`：由于从未持有 fd 9，这条解除锁定要么静默失败（已 `2>/dev/null || true` 吞掉），要么在 fd 9 意外继承自父进程时误他人持有的锁。同时缺少并发入口保护，两个 runner 并发跑就会同时 pkill 服务并抖上 NPU（test.md 记录的驱动挂死/OOM 老坑）。建!与 smoke/ab 脚本对齐，先抢锁再跑、跑完再释锁。
说明
本脚本不像同目录 `run_wevisone_smoke_board.sh` 那样 `exec 9>/tmp/bench_vlm_cpu.lock; flock -n 9`，却在末尾调用 `flock -u 9`：由于从未持有 fd 9，这条解除锁定要么静默失败（已 `2>/dev/null || true` 吞掉），要么在 fd 9 意外继承自父进程时误他人持有的锁。同时缺少并发入口保护，两个 runner 并发跑就会同时 pkill 服务并抖上 NPU（test.md 记录的驱动挂死/OOM 老坑）。建!与 smoke/ab 脚本对齐，先抢锁再跑、跑完再释锁。
建议
flock -u 9 2>/dev/null || true   # 未在本脚本 exec 9>，仅防继承锁
192
提示
wevisone_vl_rknn/scripts/deploy/run_wevisone_full_board.sh:10
`wc -l < "$L"` 的分母写死 `/20`，但循环实际遍历 `/home/pi/wevisone_test/full_imgs/*.jpg`；目录被 glob 原样保留（无匹配）或图片数不是 20 时，进度条会与真实条数不一致，容易误判「跑完了」。fp16_board.sh 同样问题。建议分母用 `ls ... | wc -l` 预先算出。同时 `: > "$L"` 在目录缺失时会在 pkill 之前退出，反而不会破坏服务，但 `for img in .../*.jpg` 会把字面量 `*.jpg` 当图片路径喂给 bench，建议加 `shopt -s nullglob` 或 `[
说明
`wc -l < "$L"` 的分母写死 `/20`，但循环实际遍历 `/home/pi/wevisone_test/full_imgs/*.jpg`；目录被 glob 原样保留（无匹配）或图片数不是 20 时，进度条会与真实条数不一致，容易误判「跑完了」。fp16_board.sh 同样问题。建议分母用 `ls ... | wc -l` 预先算出。同时 `: > "$L"` 在目录缺失时会在 pkill 之前退出，反而不会破坏服务，但 `for img in .../*.jpg` 会把字面量 `*.jpg` 当图片路径喂给 bench，建议加 `shopt -s nullglob` 或 `[ -e "$img" ] || continue`。
建议
shopt -s nullglob
IMGS=(/home/pi/wevisone_test/full_imgs/*.jpg)
TOTAL=${#IMGS[@]}
for img in "${IMGS[@]}"; do
193
提示
wevisone_vl_rknn/scripts/download_model.sh:8
硬编码个人机器的 conda 绝对路径 `/home/yuesang/miniconda3/envs/llama/bin/hf`，换机器/换用户即 127（且 `set -e` 下直接崩退，无有效提示）。
说明
硬编码个人机器的 conda 绝对路径 `/home/yuesang/miniconda3/envs/llama/bin/hf`，换机器/换用户即 127（且 `set -e` 下直接崩退，无有效提示）。
同目录其他脚本已用 `${PYTHON:-python}` 形式暴露可覆盖入口（见 `export_rkllm_fp16.sh`），这里建议保持一致。
建议
CLI="${CLI:-$(command -v hf || echo /home/yuesang/miniconda3/envs/llama/bin/hf)}"
[ -x "$CLI" ] || { echo "找不到 hf CLI（可用 CLI=/path/to/hf 覆盖）"; exit 1; }
194
提示
wevisone_vl_rknn/scripts/dump_bf16_full_logits.py:68
`n0 = inputs.input_ids.shape[1]` 取到后只写进了 meta，后面循环里真正使用的是 `ids.shape[1]`；`n0` 本身 isn't 参与任何计算，只是 `n_prompt_tokens` 这一可推导值。同时循环里把 `teacher_tok` 逐 token 解码写入 meta，但 `meta["teacher"]` 已含全量 id，两处冗余且容易不一致。建议去掉 `n0` 中间变量，直接存 `inputs.input_ids.shape[1]`。
说明
`n0 = inputs.input_ids.shape[1]` 取到后只写进了 meta，后面循环里真正使用的是 `ids.shape[1]`；`n0` 本身 isn't 参与任何计算，只是 `n_prompt_tokens` 这一可推导值。同时循环里把 `teacher_tok` 逐 token 解码写入 meta，但 `meta["teacher"]` 已含全量 id，两处冗余且容易不一致。建议去掉 `n0` 中间变量，直接存 `inputs.input_ids.shape[1]`。
建议
meta = {"key": a.key, "n_prompt_tokens": int(inputs.input_ids.shape[1]),
        "penalty": a.penalty, "teacher": TEACHER, "steps": []}
195
提示
wevisone_vl_rknn/scripts/infer_host_bf16.py:9
`import ... re, sys` 中的 `re`、`sys` 以及顶层 `import numpy as np` 在本文件中均未被使用（坐标解析在对比脚本里完成），属于死导入；同理 `inject_npu_embed_bf16.py` 的 `sys`。建议清理，避免依赖 numpy 版本差异时产生无意义的 import 开销。
说明
`import ... re, sys` 中的 `re`、`sys` 以及顶层 `import numpy as np` 在本文件中均未被使用（坐标解析在对比脚本里完成），属于死导入；同理 `inject_npu_embed_bf16.py` 的 `sys`。建议清理，避免依赖 numpy 版本差异时产生无意义的 import 开销。
建议
import argparse, glob, json, math, os
196
提示
wevisone_vl_rknn/scripts/inject_npu_embed_bf16.py:52
`img = Image.open(f)...` 未用 `with`，`PIL.Image.open` 是 lazy 的，循环里逐张打开 20 张图（加上 `sorted(glob(...))`）会同时持有多个文件句柄；同理 `Image.open` 后的 `.convert().resize()` 产生的新图不会关闭原句柄，只靠 GC。建议 `with Image.open(f) as raw: img = raw.convert("RGB").resize((448, 448))`。
代码
第 42–62 行
42    for f in sorted(glob.glob(os.path.join(IMGDIR, "*.jpg"))):
43        key = os.path.basename(f)[:2]
44        ep = os.path.join(EMBDIR, f"{key}.npy")
45        if not os.path.exists(ep):
46            print(f"[{key}] 缺 embedding {ep}，跳过"); continue
47        arr = np.load(ep, allow_pickle=True)
48        main = arr[0].reshape(196, 2048)
49        ds = [arr[i].reshape(196, 2048) for i in range(1, 4)]
50        state["emb"] = (torch.from_numpy(main), [torch.from_numpy(d) for d in ds])
51
52        img = Image.open(f).convert("RGB").resize((448, 448))
53        msgs = [{"role": "user", "content": [
54            {"type": "image", "image": img},
55            {"type": "text", "text": PROMPT}]}]
56        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
57        inputs = proc(images=[img], text=[text], return_tensors="pt").to("cuda")
58        with torch.no_grad():
59            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False,
60                                 repetition_penalty=1.2)
61        txt = proc.tokenizer.decode(gen[0][inputs.input_ids.shape[1]:],
62                                    skip_special_tokens=False)

说明
`img = Image.open(f)...` 未用 `with`，`PIL.Image.open` 是 lazy 的，循环里逐张打开 20 张图（加上 `sorted(glob(...))`）会同时持有多个文件句柄；同理 `Image.open` 后的 `.convert().resize()` 产生的新图不会关闭原句柄，只靠 GC。建议 `with Image.open(f) as raw: img = raw.convert("RGB").resize((448, 448))`。
建议
        with Image.open(f) as raw:
            img = raw.convert("RGB").resize((448, 448))
197
提示
wevisone_vl_rknn/scripts/inject_npu_embed_nods.py:18
作为消融对照，本脚本与 `inject_npu_embed_bf16.py` 的唯一变量应当只是「deepstack 是否置零」，但实际还漂移了两个变量：1) 输出路径从 `/tmp/wevisone_ab/host_inject_npu.json` 改成了仓库内的 `data/host_inject_nods.json`（同时 `data/` 目录必须预先存在，否则最后 `open(OUT,"w")` 直接 FileNotFoundError，整轮 GPU 结果丢失）；2) 同族脚本读 embedding 统一用 `np.asarray(arr[i], np.float32)` 做 dtyp
说明
作为消融对照，本脚本与 `inject_npu_embed_bf16.py` 的唯一变量应当只是「deepstack 是否置零」，但实际还漂移了两个变量：1) 输出路径从 `/tmp/wevisone_ab/host_inject_npu.json` 改成了仓库内的 `data/host_inject_nods.json`（同时 `data/` 目录必须预先存在，否则最后 `open(OUT,"w")` 直接 FileNotFoundError，整轮 GPU 结果丢失）；2) 同族脚本读 embedding 统一用 `np.asarray(arr[i], np.float32)` 做 dtype 归一，这里跳过了。建议 `os.makedirs(os.path.dirname(OUT), exist_ok=True)` 并把输出目录与 bf16 版对齐，方便下游对账脚本直接复用。
198
提示
wevisone_vl_rknn/scripts/make_probe_emb.py:22
确认无问题：`arr[0]` 已显式转为 float32 后再 reshape，能兼容 board_vision_npu.py 落盘的 object 数组。
说明
确认无问题：`arr[0]` 已显式转为 float32 后再 reshape，能兼容 board_vision_npu.py 落盘的 object 数组。
199
提示
wevisone_vl_rknn/scripts/make_probe_emb.py:22
这里逐元素 `np.asarray(a, dtype=np.float32)` 在 object dtype 数组上是逐 Python 对象转换，能止行；但同一仓库里 `inject_npu_embed_bf16.py` / `inject_npu_embed_nods.py` 因直接 `arr[0].reshape(...)` （object dtype 无 reshape）已踩过坑。建议统一成按索引显式转换，语义更直白且与 `prec_ab.py` 一致。
说明
这里逐元素 `np.asarray(a, dtype=np.float32)` 在 object dtype 数组上是逐 Python 对象转换，能止行；但同一仓库里 `inject_npu_embed_bf16.py` / `inject_npu_embed_nods.py` 因直接 `arr[0].reshape(...)` （object dtype 无 reshape）已踩过坑。建议统一成按索引显式转换，语义更直白且与 `prec_ab.py` 一致。
建议
    outs = [np.asarray(arr[i], dtype=np.float32).reshape(196, 2048) for i in range(4)]
200
提示
wevisone_vl_rknn/scripts/prec_ab.py:120
文件句柄未用 `with` 管理，`json.dump` 写入中途抛异常时 fd 泄露，且 bigram 缓冲可能未刷完。本文件其他处写盘（`inject_npu_embed_bf16.py` 等）均用 `with open(...)`，建议保持一致。
说明
文件句柄未用 `with` 管理，`json.dump` 写入中途抛异常时 fd 泄露，且 bigram 缓冲可能未刷完。本文件其他处写盘（`inject_npu_embed_bf16.py` 等）均用 `with open(...)`，建议保持一致。
建议
    with open(path, "w") as fp:
        json.dump(out, fp, ensure_ascii=False)
201
提示
wevisone_vl_rknn/scripts/prec_ab.py:89
当两张序列长度不等且较短侧为空时，`n = 0` 会使 `cos.min()` / `cos.mean()` 作用在空张量上，得到 `nan`（`float(nan)` 后 `round(nan, 6)` 仍是 nan，`json.dump` 会写出非法 JSON 的 `NaN`）。同理 `logit_maxabsdiff` 也会是 nan。建议先判 `n == 0` 直接写入哨兵值。
说明
当两张序列长度不等且较短侧为空时，`n = 0` 会使 `cos.min()` / `cos.mean()` 作用在空张量上，得到 `nan`（`float(nan)` 后 `round(nan, 6)` 仍是 nan，`json.dump` 会写出非法 JSON 的 `NaN`）。同理 `logit_maxabsdiff` 也会是 nan。建议先判 `n == 0` 直接写入哨兵值。
202
提示
wevisone_vl_rknn/scripts/prec_ab.py:109
硬编码的协议 token id（152670/152672/... 与仓库其他脚本一致，但 `11` 为逗号）依赖具体 tokenizer。若换 tokenizer／新词表，这里会默默拿到错误监控位。另外 `lg[:, i]` 直接列索引，若 `i >= vocab_size` 会直接 IndexError；建议改为按需用 `proc.tokenizer.convert_tokens_to_ids("<box>")` 等解析，并校验 id 有效后再索引。
说明
硬编码的协议 token id（152670/152672/... 与仓库其他脚本一致，但 `11` 为逗号）依赖具体 tokenizer。若换 tokenizer／新词表，这里会默默拿到错误监控位。另外 `lg[:, i]` 直接列索引，若 `i >= vocab_size` 会直接 IndexError；建议改为按需用 `proc.tokenizer.convert_tokens_to_ids("<box>")` 等解析，并校验 id 有效后再索引。
203
提示
wevisone_vl_rknn/scripts/prec_ab.py:79
`rec` 里保留了 `"ids"`（新 pad token 的 id 序列），但没有任何地方做 `skip_special_tokens=False` 的解码：`"text"` 是 **整段生成序列** 的解码结果，`"top8"` 的 token id 也只能靠查 `compare_cross_logits.PROT` 之类的表还原。整个脚本的结论就是「逐 token 是否一致 / 分叉在哪一步」，只落 id 会让事后读 JSON 时必须重新拿 tokenizer 反查（协议 token 152674=`<point>`、11=`,` 这类硬编码在仓库里已散落三处）。建议一并落一份可读文本
说明
`rec` 里保留了 `"ids"`（新 pad token 的 id 序列），但没有任何地方做 `skip_special_tokens=False` 的解码：`"text"` 是 **整段生成序列** 的解码结果，`"top8"` 的 token id 也只能靠查 `compare_cross_logits.PROT` 之类的表还原。整个脚本的结论就是「逐 token 是否一致 / 分叉在哪一步」，只落 id 会让事后读 JSON 时必须重新拿 tokenizer 反查（协议 token 152674=`<point>`、11=`,` 这类硬编码在仓库里已散落三处）。建议一并落一份可读文本，例如对 `ids` 与每步 top1 id 直接 `proc.tokenizer.convert_ids_to_tokens(...)`，省掉下游再解析。
204
提示
wevisone_vl_rknn/scripts/prepare_quant_data.sh:14
第 10 行注释「小文件直连 GitHub 即可」：`raw.githubusercontent.com` 在国内主机上常常需要走镜像（本仓库其他脚本已统一 `export HF_ENDPOINT=https://hf-mirror.com`），这里却无任何镜像/代理兜底；结合 curl 静默失败的问题，最坏情况会拿不到图却继续产出校准集。建议把 URL 提为可覆盖变量（如 `IMG_BASE=${IMG_BASE:-https://raw.githubusercontent.com/...}`）并在下载后校验图片可被解码（PIL `open().verify()`）。
说明
第 10 行注释「小文件直连 GitHub 即可」：`raw.githubusercontent.com` 在国内主机上常常需要走镜像（本仓库其他脚本已统一 `export HF_ENDPOINT=https://hf-mirror.com`），这里却无任何镜像/代理兜底；结合 curl 静默失败的问题，最坏情况会拿不到图却继续产出校准集。建议把 URL 提为可覆盖变量（如 `IMG_BASE=${IMG_BASE:-https://raw.githubusercontent.com/...}`）并在下载后校验图片可被解码（PIL `open().verify()`）。
建议
IMG_BASE="${IMG_BASE:-https://raw.githubusercontent.com/Tencent/WeVisOne-VL/main/demo/examples/images}"
for im in livingroom.jpg seabreeze.jpg; do
205
提示
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:241
`infer = ctypes.c_void_p * 0` 紧接着 `del infer`，是一处永远不会产生作用的死代码（夹在真实入参组装之间，反而让人怀疑漏掉了什么占位逻辑）。下面的 `RKLLMInferParam` 类定义也建议提到模块级：放在函数体内会导致每次 `run_mode` 都重新构造一次 ctypes 结构体类型，且无法被其他脚本（如 `rkllm_constrained_probe.py`）复用。
说明
`infer = ctypes.c_void_p * 0` 紧接着 `del infer`，是一处永远不会产生作用的死代码（夹在真实入参组装之间，反而让人怀疑漏掉了什么占位逻辑）。下面的 `RKLLMInferParam` 类定义也建议提到模块级：放在函数体内会导致每次 `run_mode` 都重新构造一次 ctypes 结构体类型，且无法被其他脚本（如 `rkllm_constrained_probe.py`）复用。
建议
    # RKLLMInferParam（照 flask_server：memset 0 + mode/keep_history）
206
提示
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:154
`if r.logits.num_tokens >= 1:` 与外层 `if want_logits and r.logits.num_tokens > 0 ...` 条件完全重合，因此 `else: pass`（注释写「非单步形态：只记录，不写盘」）是永远不可达的死分支，读者会误以为存在被处理的兜底路径。
说明
`if r.logits.num_tokens >= 1:` 与外层 `if want_logits and r.logits.num_tokens > 0 ...` 条件完全重合，因此 `else: pass`（注释写「非单步形态：只记录，不写盘」）是永远不可达的死分支，读者会误以为存在被处理的兜底路径。
建议直接删掉这层冗余判断与空 else。
建议
            if True:  # 外层已保证 num_tokens > 0，此处无需重复判断
                # prefill 回传多行时取末行 = 下一 token 分布
                arr = logits_array(r.logits.logits, r.logits.vocab_size,
                                   row=r.logits.num_tokens - 1)
207
提示
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:165
`--dump-steps` 的产物命名是 `step{NNN}.f32`，而 `run_cross_ab_loop.sh` 会按 `step00{S}.f32`（S=0..4）pull 回来，与 `dump_bf16_full_logits.py` 的产物命名约定一致。但当 dump 步数超过 9 时，`step00{S}` 会拼成 `step0010`（4 位），pull 侧就再也对不上文件名，脚本会在中途 `exit 1`。建议把循环侧改成 `%03d` 格式化，或在本脚本里对步数上限做显式校验。
说明
`--dump-steps` 的产物命名是 `step{NNN}.f32`，而 `run_cross_ab_loop.sh` 会按 `step00{S}.f32`（S=0..4）pull 回来，与 `dump_bf16_full_logits.py` 的产物命名约定一致。但当 dump 步数超过 9 时，`step00{S}` 会拼成 `step0010`（4 位），pull 侧就再也对不上文件名，脚本会在中途 `exit 1`。建议把循环侧改成 `%03d` 格式化，或在本脚本里对步数上限做显式校验。
208
提示
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:183
第 13 行 `open(..., "w").close()`、第 165/171 行 `open(...)` 与第 287 行 `emb = open(a.emb, "rb").read()` 都未用 `with`：中间任意一处抛异常（如 top_k/写盘失败）都会留下 fd。本脚本在板上长时间运行且回调内异常会被 runtime 吞掉（见 test.md 记录的「回调抛异常 → runtime 提前 FINISH 且无 traceback」），fd 泄漏会进一步放大排障难度。建议统一改成 `with open(...)`。
说明
第 13 行 `open(..., "w").close()`、第 165/171 行 `open(...)` 与第 287 行 `emb = open(a.emb, "rb").read()` 都未用 `with`：中间任意一处抛异常（如 top_k/写盘失败）都会留下 fd。本脚本在板上长时间运行且回调内异常会被 runtime 吞掉（见 test.md 记录的「回调抛异常 → runtime 提前 FINISH 且无 traceback」），fd 泄漏会进一步放大排障难度。建议统一改成 `with open(...)`。
建议
    open(os.path.join(outdir, "steps.jsonl"), "w").close()  # noqa: SIM115 建议改 with
209
提示
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:129
模块级 `TOPK = 32` 注释写「全量 logits ~610MB/步不可承受」，`--dump-steps` 的 help 同样写「每步 ~610MB」。实际全词表 f32 = 152680×4B ≈ 0.61MB/步（test.md:110 已勘误为「610MB 是笔误，板盘限制不存在」）。这个 1000 倍误差会让后人误以为不能多 dump 几步，从而绕远路做「逐步 dump→拉回→板删」流水，属实质性误导，建议直接修正注释/help。
说明
模块级 `TOPK = 32` 注释写「全量 logits ~610MB/步不可承受」，`--dump-steps` 的 help 同样写「每步 ~610MB」。实际全词表 f32 = 152680×4B ≈ 0.61MB/步（test.md:110 已勘误为「610MB 是笔误，板盘限制不存在」）。这个 1000 倍误差会让后人误以为不能多 dump 几步，从而绕远路做「逐步 dump→拉回→板删」流水，属实质性误导，建议直接修正注释/help。
建议
TOPK = 32          # 每步记录 top-K（全量 logits ~0.61MB/步，可放心多 dump 几步）
DUMP_STEPS = set() # --dump-steps 指定的步才写全量 .f32
210
提示
wevisone_vl_rknn/scripts/rkllm_logit_probe.py:31
PROMPT_TEXT、N_TOK/N_OUT/EMB 以及 `max_context_len=4096`、`repeat_penalty=1.2`、448×448 全部硬编码，`--emb` 又强制校验必须是 196×4×2048 的 f32。这使探针只能服务「448 输入 + 单图 + 2048 隐藏维 + 那条 person 检测 prompt」这一种实验：一旦换分辨率（196 会变）或换 prompt，就得改源码，且错误只会以 emb 尺寸断言/黑盒数值异常的形式暴露。建议至少把 `--prompt`、`--n-tokens`、`--n-out`、`--embed-dim`、`--im
说明
PROMPT_TEXT、N_TOK/N_OUT/EMB 以及 `max_context_len=4096`、`repeat_penalty=1.2`、448×448 全部硬编码，`--emb` 又强制校验必须是 196×4×2048 的 f32。这使探针只能服务「448 输入 + 单图 + 2048 隐藏维 + 那条 person 检测 prompt」这一种实验：一旦换分辨率（196 会变）或换 prompt，就得改源码，且错误只会以 emb 尺寸断言/黑盒数值异常的形式暴露。建议至少把 `--prompt`、`--n-tokens`、`--n-out`、`--embed-dim`、`--img-size` 提成命令行参数（保留当前默认值以兼容既有 runner），并在 `--emb` 尺寸不匹配时给出期望值的显式报错。
建议
PROMPT_TEXT = os.environ.get("PROBE_PROMPT",
                             "Detect all persons in the image and output their boxes.")
211
提示
wevisone_vl_rknn/scripts/yolo_crosscheck.py:13
`sess = ort.InferenceSession(...)` 的模型路径是写死的个人机绝对路径（`/data/yuesang/LLM/FG-CLIP/models/onnx/yolov8n-640.onnx`），换机器直接抛 `NoSuchFile` 且提示不指向「缺 YOLO ONNX」。与本目录其他脚本暴露可覆盖入口的做法（如 `export_rkllm_fp16.sh` 的 `${PYTHON:-python}`）不一致。建议提成 `YOLO_ONNX = os.environ.get("YOLO_ONNX", ...)` 并在加载前显式检查文件存在、给出获取方式提示。
说明
`sess = ort.InferenceSession(...)` 的模型路径是写死的个人机绝对路径（`/data/yuesang/LLM/FG-CLIP/models/onnx/yolov8n-640.onnx`），换机器直接抛 `NoSuchFile` 且提示不指向「缺 YOLO ONNX」。与本目录其他脚本暴露可覆盖入口的做法（如 `export_rkllm_fp16.sh` 的 `${PYTHON:-python}`）不一致。建议提成 `YOLO_ONNX = os.environ.get("YOLO_ONNX", ...)` 并在加载前显式检查文件存在、给出获取方式提示。
建议
YOLO_ONNX = os.environ.get("YOLO_ONNX",
                           "/data/yuesang/LLM/FG-CLIP/models/onnx/yolov8n-640.onnx")
sess = ort.InferenceSession(YOLO_ONNX, providers=["CPUExecutionProvider"])