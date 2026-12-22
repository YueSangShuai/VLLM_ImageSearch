#!/usr/bin/env python3
# reranker w8a8-vs-bf16 A/B：评测集生成 + 主机 bf16 打分（同一 token ids 双端同喂）。
# 口径 = 线上 reranker.cpp：buildChatML(instruction, query, document)，query=规则 positive[0]，
# document=VLM 描述；P(yes)=softmax(last_logits[no=2152, yes=9693])[yes]。
# 用法（llama env，CPU bf16）：
#   /home/yuesang/miniconda3/envs/llama/bin/python gen_rr_ab.py
# 产物：rr_ab_tokens.txt（label\tids...，喂板端 rerank_bench）
#       rr_ab_host.json（label/query/doc/P_bf16）
import glob
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "/data/yuesang/LLM/FG-CLIP/models/.ms_cache/models/Qwen--Qwen3-Reranker-0.6B/snapshots/master"
TASKS = "/data/yuesang/LLM/FG-CLIP/web_config/web_siglip_reid_rknn/data/tasks.json"
ALERTS = sorted(glob.glob("/data/yuesang/LLM/FG-CLIP/web_vllm_rknn/output_cpp/data/alerts_history/alerts_*.json"))
DEBUGLOG = "/data/yuesang/LLM/FG-CLIP/web_vllm_rknn/output_cpp/data/debug_log.jsonl"

INSTRUCTION = ("Given a pedestrian rule, retrieve person descriptions that satisfy "
               "the rule. A description satisfies the rule if it contains all "
               "attributes required by the rule (extra attributes are allowed).")

IM_START = "<" + "|im_start|" + ">"
IM_END = "<" + "|im_end|" + ">"
TH_S = "<" + "|think" + ">"
TH_E = "<" + "|/think" + ">"
YES_ID, NO_ID = 9693, 2152


def build_chatml(query, document):
    s = IM_START + "system\n"
    s += ('Judge whether the Document meets the requirements based on the Query '
          'and the Instruct provided. Note that the answer can only be "yes" or "no".')
    s += IM_END + "\n"
    s += IM_START + "user\n"
    s += "<Instruct>: " + INSTRUCTION + "\n"
    s += "<Query>: " + query + "\n"
    s += "<Document>: " + document
    s += IM_END + "\n"
    s += IM_START + "assistant\n" + TH_S + "\n\n" + TH_E + "\n\n"
    return s


def load_rules():
    """线上同款：positive[0] 作 query。去重后返回 [(query, rule_repr)]。"""
    seen, out = set(), []
    for t in json.load(open(TASKS)):
        for r in t.get("rules", []):
            pos = r.get("positive") or []
            if pos and pos[0] not in seen:
                seen.add(pos[0])
                out.append((pos[0], r))
    return out


def load_descs(n_alerts=80, n_debug=60):
    descs = []
    for f in reversed(ALERTS):
        for a in json.load(open(f)):
            d = (a.get("description") or "").strip()
            if len(d) > 5:
                descs.append(d)
        if len(descs) >= n_alerts:
            break
    descs = descs[:n_alerts]
    # debug 抽非告警帧描述（含"无匹配"式/背景句），步长取样
    dbg = []
    with open(DEBUGLOG) as f:
        for i, line in enumerate(f):
            if i % 11:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = (d.get("description") or "").strip()
            if len(t) > 5:
                dbg.append(t)
    step = max(1, len(dbg) // n_debug)
    descs += dbg[::step][:n_debug]
    return list(dict.fromkeys(descs))


def main():
    rules = load_rules()
    descs = load_descs()
    # 全量 rules×descs 太多（15×140），控制样本量：
    # ① 每条规则 × 全部告警描述（真实分布，含大量应低分的对）
    # ② 每条规则 × 抽 10 条 debug 描述
    # ③ 边界案：6 案老口径显式加入
    EDGE = [("一名穿黑色上衣的男人", d) for d in [
        "一名男性，穿着红色上衣和深色裤子，背着一个黑色背包",
        "一名男性，穿着黑色上衣和深色裤子，背着一个黑色背包",
        "一名男性，穿着黑色上衣",
        "该人员穿黑色短袖",
        "一名男性，穿着蓝色上衣",
        "一名穿白色连衣裙的女性",
    ]]
    dbg_every = descs[80::max(1, (len(descs) - 80) // 10)] if len(descs) > 90 else descs[80:]
    pairs = []
    for q, _ in rules:
        for d in descs[:80]:
            pairs.append((q, d))
    for q, _ in rules:
        for d in dbg_every:
            pairs.append((q, d))
    pairs += EDGE
    pairs = list(dict.fromkeys(pairs))
    print(f"rules={len(rules)} descs={len(descs)} pairs={len(pairs)}")

    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = [build_chatml(q, d) for q, d in pairs]
    enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
    maxlen = max(len(x) for x in enc)
    print("max tokens:", maxlen)
    # 下游板端 max_context_len=512（rerank_bench.cpp:47 / export build max_context=512，
    # 板端日志亦 max_context_limit:512）。超此长度板端会静默截断→基准 token 序列与板端
    # 实际输入不一致，A/B 结论失真。超限必须硬失败而非带病出基线。
    MAX_CONTEXT = 512
    if maxlen > MAX_CONTEXT:
        over = [t for t, x in zip(texts, enc) if len(x) > MAX_CONTEXT]
        raise SystemExit(f"maxlen {maxlen} > 板端 max_context {MAX_CONTEXT}："
                         f"{len(over)} 条序列会被板端截断，A/B 基准不可信，请先缩短 doc/query")

    # 主机 bf16：padding 右侧、取每行自己末位位置 logits
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
    import torch.nn.functional as F
    pad_id = tok.pad_token_id or 0
    out = []
    B = 8
    with torch.no_grad():
        for s in range(0, len(enc), B):
            batch = enc[s:s + B]
            L = max(len(x) for x in batch)
            ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
            am = torch.zeros_like(ids)
            for i, x in enumerate(batch):
                ids[i, :len(x)] = torch.tensor(x)
                am[i, :len(x)] = 1
            ids, am = ids.to(device), am.to(device)
            logits = model(input_ids=ids, attention_mask=am).logits
            # 右 padding：取每行自己最后一个真实 token 位，不是 pad 位
            last = torch.tensor([len(x) - 1 for x in batch])
            p = torch.softmax(logits[torch.arange(len(batch)), last][:, [NO_ID, YES_ID]].float(), -1)[:, 1].cpu().tolist()
            for i, pv in enumerate(p):
                out.append({"idx": s + i, "P_bf16": round(pv, 4),
                            "query": pairs[s + i][0], "doc": pairs[s + i][1]})
            if s % 64 == 0:
                print(f"  {s + len(batch)}/{len(enc)}")

    with open(os.path.join(HERE, "rr_ab_tokens.txt"), "w") as f:
        for r, ids in zip(out, enc):
            f.write(f"t{r['idx']}\t" + " ".join(map(str, ids)) + "\n")
    with open(os.path.join(HERE, "rr_ab_host.json"), "w") as _jf:  # 下游三脚本唯一基准产物，半写=全链读到损坏 JSON
        json.dump(out, _jf, ensure_ascii=False, indent=1)
        _jf.flush()
        os.fsync(_jf.fileno())
    print("DONE", len(out), "→ rr_ab_tokens.txt / rr_ab_host.json")


if __name__ == "__main__":
    main()
