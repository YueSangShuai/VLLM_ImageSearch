#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端约束解码原型：治 box->point 截断（GET_LOGITS 手工贪心 + 协议状态机）。

探针结论（BUILD_CHANGES 2026-12-17）：截断 = 板端 prefill 起协议分叉走 <point>
（语义=2 坐标即合），第 3 坐标处 </point> 与逗号只差 1.5 logit，被数值噪声翻转。
本脚本在 rkllm GET_LOGITS 模式上做手工贪心：每步拿 logits → 协议状态机 mask
非法 token → argmax → 用 RKLLM_INPUT_TOKEN 注入续推。目标：6 张截断图 box 完整。

状态机（宽松模式，对齐 bf16 实际输出观察）：
  INIT          : 禁坐标/闭合。
  IN_BOX(标签)  : 坐标计数；coord<4 时禁 闭合/EOS/其他标签；逗号自由；
                  coord>=4 后反禁「第 5 个坐标」直到逗号或闭合。
  DONE/STUCK    : STUCK=max_steps 兜底。
非法 token 置 -inf 后 argmax；若 top1 被封则退次优（记录 override 事件）。

复刻 bench/vlm_describer 入参（同 logit probe）：n_ctx=4096 skip_special=True
base_domain_id=1；贪心由本脚本执行（runtime 的 top_k/temperature 无参与）。

必须 python3 -u；先 pkill web_vllm_rknn（OOM 老账）。用法（板上）：
  cd /home/web_vllm_rknn && export LD_LIBRARY_PATH=$PWD/lib && \
  python3 -u /home/pi/wevisone_test/rkllm_constrained_probe.py \
      --emb /home/pi/wevisone_test/probe_emb/04.f32 \
      --ids /home/pi/wevisone_test/protocol_ids.json \
      --outdir /home/pi/wevisone_test/constraint_out/04
"""
import argparse
import ctypes
import heapq
import json
import os
import sys

LIB = "librkllmrt.so"  # LD_LIBRARY_PATH=/home/web_vllm_rknn/lib
N_TOK, N_OUT, EMB = 196, 4, 2048
PROMPT_TEXT = "Detect all persons in the image and output their boxes."

lib = ctypes.CDLL(LIB)

# ---------------------------------------------------------------- 结构体（同 logit probe，字段与 rkllm.h 逐字段核对）

class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [("base_domain_id", ctypes.c_int32), ("embed_flash", ctypes.c_int8),
                ("enabled_cpus_num", ctypes.c_int8), ("enabled_cpus_mask", ctypes.c_uint32),
                ("n_batch", ctypes.c_uint8), ("use_cross_attn", ctypes.c_int8),
                ("reserved", ctypes.c_uint8 * 104)]

class RKLLMParam(ctypes.Structure):
    _fields_ = [("model_path", ctypes.c_char_p), ("max_context_len", ctypes.c_int32),
                ("max_new_tokens", ctypes.c_int32), ("top_k", ctypes.c_int32),
                ("n_keep", ctypes.c_int32), ("top_p", ctypes.c_float),
                ("temperature", ctypes.c_float), ("repeat_penalty", ctypes.c_float),
                ("frequency_penalty", ctypes.c_float), ("presence_penalty", ctypes.c_float),
                ("mirostat", ctypes.c_int32), ("mirostat_tau", ctypes.c_float),
                ("mirostat_eta", ctypes.c_float), ("skip_special_token", ctypes.c_bool),
                ("ignore_eos_token", ctypes.c_bool), ("is_async", ctypes.c_bool),
                ("extend_param", RKLLMExtendParam)]

class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [("embed", ctypes.POINTER(ctypes.c_float)), ("n_tokens", ctypes.c_size_t)]

class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [("input_ids", ctypes.POINTER(ctypes.c_int32)), ("n_tokens", ctypes.c_size_t)]

class RKLLMImageInput(ctypes.Structure):
    _fields_ = [("image_embed", ctypes.POINTER(ctypes.c_float)),
                ("n_image_tokens", ctypes.c_size_t), ("n_image", ctypes.c_size_t),
                ("image_start", ctypes.c_char_p), ("image_end", ctypes.c_char_p),
                ("image_content", ctypes.c_char_p), ("image_width", ctypes.c_size_t),
                ("image_height", ctypes.c_size_t)]

class RKLLMVideoInput(ctypes.Structure):
    _fields_ = [("video_embed", ctypes.POINTER(ctypes.c_float)),
                ("n_frame_tokens", ctypes.c_size_t), ("n_frame_per_video", ctypes.c_size_t),
                ("n_video", ctypes.c_size_t), ("video_start", ctypes.c_char_p),
                ("video_end", ctypes.c_char_p), ("video_content", ctypes.c_char_p),
                ("frame_width", ctypes.c_size_t), ("frame_height", ctypes.c_size_t)]

class RKLLMAudioInput(ctypes.Structure):
    _fields_ = [("audio_embed", ctypes.POINTER(ctypes.c_float)),
                ("n_audio_tokens", ctypes.c_size_t), ("n_audio", ctypes.c_size_t),
                ("audio_start", ctypes.c_char_p), ("audio_end", ctypes.c_char_p),
                ("audio_content", ctypes.c_char_p)]

class RKLLMMultiModalInput(ctypes.Structure):
    _fields_ = [("prompt", ctypes.c_char_p), ("image", RKLLMImageInput),
                ("video", RKLLMVideoInput), ("audio", RKLLMAudioInput)]

class RKLLMInputUnion(ctypes.Union):
    _fields_ = [("prompt_input", ctypes.c_char_p), ("embed_input", RKLLMEmbedInput),
                ("token_input", RKLLMTokenInput), ("multimodal_input", RKLLMMultiModalInput)]

class RKLLMInput(ctypes.Structure):
    _anonymous_ = ("input_data",)
    _fields_ = [("role", ctypes.c_char_p), ("enable_thinking", ctypes.c_bool),
                ("input_type", ctypes.c_int), ("input_data", RKLLMInputUnion)]

class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [("hidden_states", ctypes.POINTER(ctypes.c_float)),
                ("embd_size", ctypes.c_int), ("num_tokens", ctypes.c_int)]

class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [("logits", ctypes.POINTER(ctypes.c_float)),
                ("vocab_size", ctypes.c_int), ("num_tokens", ctypes.c_int)]

class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [("prefill_time_ms", ctypes.c_float), ("prefill_tokens", ctypes.c_int),
                ("generate_time_ms", ctypes.c_float), ("generate_tokens", ctypes.c_int),
                ("memory_usage_mb", ctypes.c_float)]

class RKLLMResult(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char_p), ("token_id", ctypes.c_int),
                ("last_hidden_layer", RKLLMResultLastHiddenLayer),
                ("logits", RKLLMResultLogits), ("perf", RKLLMPerfStat)]

ResultCb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(RKLLMResult),
                            ctypes.c_void_p, ctypes.c_int)
TokCb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
                         ctypes.POINTER(ctypes.c_int32), ctypes.c_int32)
EmbCb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
                         ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64)

class RKLLMCallback(ctypes.Structure):
    _fields_ = [("result_callback", ResultCb), ("result_userdata", ctypes.c_void_p),
                ("tokenizer_callback", TokCb), ("tokenizer_userdata", ctypes.c_void_p),
                ("embed_callback", EmbCb), ("embed_userdata", ctypes.c_void_p)]

class RKLLMInferParam(ctypes.Structure):
    _fields_ = [("mode", ctypes.c_int), ("lora_params", ctypes.c_void_p),
                ("prompt_cache_params", ctypes.c_void_p),
                ("sampling_params", ctypes.c_void_p), ("keep_history", ctypes.c_int),
                ("max_new_tokens", ctypes.c_int32)]

# ---------------------------------------------------------------- 协议状态机

# 坐标 token <0>..<1000> = ids [151669, 152669]（PLAN 阶段 0：自 151669 起连续）。
COORD_LO, COORD_HI = 151669, 152669
# 未注入 ids 文件时的兜底默认（已用 dump_protocol_ids.py 核对）。
DEF_IDS = {"box": 152672, "box_c": 152673, "point": 152674, "point_c": 152675,
           "ref": 152670, "ref_c": 152671, "eos": 151645}
KEYMAP = {"<box>": "box", "</box>": "box_c", "<point>": "point",
          "</point>": "point_c", "<ref>": "ref", "</ref>": "ref_c",
          "_eos": "eos"}


def load_ids(path):
    ids = dict(DEF_IDS)
    if path and os.path.exists(path):
        with open(path) as f:
            raw = json.load(f)
        for k, v in raw.items():
            if k == "_eos":
                ids["eos"] = v
            elif k in KEYMAP:
                if isinstance(v, list) and len(v) == 1:
                    ids[KEYMAP[k]] = v[0]
                else:
                    # 不静默：回退 DEF_IDS 会让约束解码按错位的协议 id 做 mask，
                    # 与 dump_protocol_ids.py 的单 token 校验两端呼应。
                    print(f"[warn] protocol id {k!r} 非单 token ({v!r})，"
                          f"回退 DEF_IDS={DEF_IDS[KEYMAP[k]]}，约束 mask 可能错位",
                          file=sys.stderr)
    elif path:
        print(f"[warn] --ids {path} 不存在，全部使用 DEF_IDS 硬编码协议 id", file=sys.stderr)
    return ids


class Proto:
    """协议状态机。policy=force_box4：进入任一开标签后，坐标计数 <4 前禁
    闭合/EOS/新标签；>=4 后禁「第 5+ 个坐标」直到逗号或闭合。逗号自由。
    其余状态（INIT：无坐标约束但禁坐标先行？否——INIT 允许协议标签起始）。
    决策 = 返回该步应强制的 token（若 emitted 非法且 logits 给出合法次优）。
    """

    def __init__(self, ids, policy="force_box4", min_coords=4):
        self.id = ids
        self.policy = policy
        self.min_coords = min_coords
        self.coords = 0          # 当前开标签内已出坐标数
        self.open_tag = None     # 当前开标签名（box/point/ref）
        self.events = []

    def _closes(self, tok):
        return tok in (self.id["box_c"], self.id["point_c"], self.id["ref_c"])

    def _opens(self, tok):
        return tok in (self.id["box"], self.id["point"], self.id["ref"])

    def _is_coord(self, tok):
        return COORD_LO <= tok <= COORD_HI

    def mask_illegal(self, tok):
        """返回 True = 该 token 在当前状态下非法（应被屏蔽）。"""
        if self.policy != "force_box4":
            return False
        if self.open_tag is None:
            return self._is_coord(tok)      # 坐标必须在开标签内
        # 标签内：
        if self._is_coord(tok):
            return self.coords >= self.min_coords   # 出满 4 个后禁第 5 个
        if self._opens(tok):
            return True                             # 协议平铺(<ref>…</ref><box>…</box>)非嵌套，
            #                                       # 已有开标签时不得再开新标签（与 feed 口径一致）
        if self._closes(tok) or tok == self.id["eos"]:
            return self.coords < self.min_coords    # 没满 4 个禁闭合/EOS
        return False                               # 逗号、换行等自由

    def feed(self, tok):
        """提交实际发出的 token，更新状态。"""
        if self._opens(tok):
            if self.open_tag is not None:
                return  # 未闭合又冒新标签：mask 已判非法，防御性忽略，勿静默切标签污染 coords
            self.open_tag = next(k for k in ("box", "point", "ref")
                                 if self.id[k] == tok)
            self.coords = 0
        elif self._is_coord(tok) and self.open_tag:
            self.coords += 1
        elif self._closes(tok):
            self.open_tag = None
            self.coords = 0


def masked_argmax(arr, proto, topk=16):
    """在 logits 上屏蔽非法 token 后取 argmax（top-K 候选内）。
    返回 (chosen_id, overridden, raw_top1)。raw_top1 供埋点看翻转幅度。"""
    import array  # noqa: F401  (arr 已是 list[float])
    cand = heapq.nlargest(topk, range(len(arr)), key=arr.__getitem__)
    raw_top1 = cand[0] if cand else None
    for c in cand:
        if not proto.mask_illegal(c):
            return c, (c != raw_top1), raw_top1
    return raw_top1, False, raw_top1  # 全封（不应发生）→ 放行原 top1

# ---------------------------------------------------------------- 运行时

class Runner:
    """mode2（GET_LOGITS）回调驱动的约束解码循环。

    每步回调：拿本步 logits → Proto 决定合法 chosen → 与 runtime 已发的
    token_id 比较。若非法：记 override → return 1 暂停 → rkllm_run 续推。
    v1 实测（2026-12-17，04 图）：TOKEN 注入 ret=0 但生成器冻结——后续每步
    emitted=0、raw_top1 恒 14('/')，不前进。v2 试 PROMPT 文本注入续推。
    逐步落 steps.jsonl，一次板跑判定语义。
    """

    def __init__(self, handle, ids, outdir, max_new, resume="prompt"):
        self.h = handle
        self.proto = Proto(ids)
        self.outdir = outdir
        self.max_new = max_new
        self.resume = resume    # prompt=以文本注入续推 / token=以 id 注入
        # id→text：PROMPT 注入用。协议 token 反查 KEYMAP；逗号/空格硬编码。
        self.id2text = {}
        for text, key in KEYMAP.items():
            if text not in ("_eos",):
                self.id2text[ids[key]] = text
        self.id2text[11] = ","
        self.id2text[220] = " "
        self.seq = []           # 实际提交的 token 序列
        self.n_steps = 0
        self.n_override = 0
        self.pending = None     # 回调要求注入的 token（None=放行）
        self.pause_now = False
        self.n_zero = 0         # 连续 emitted=0 占位计数（v1 冻结征兆）
        self.abort = False
        self.log = open(os.path.join(outdir, "steps.jsonl"), "w")

    def write(self, rec):
        self.log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.log.flush()
        sys.stderr.write("  " + json.dumps(rec, ensure_ascii=False)[:160] + "\n")
        sys.stderr.flush()

    def cb(self, result, userdata, state):
        r = result.contents
        tok = r.token_id
        rec = {"step": self.n_steps, "state": state, "emitted": tok}
        if state != 0:  # 收尾回调（2=FINISH）：记账放行，勿再暂停（v1 误续推）
            self.n_steps += 1
            self.write(rec)
            return 2
        if r.text:
            rec["text"] = r.text.decode("utf-8", "replace")
        # logits 指针本身可能为 NULL（收尾步 / GET_LOGITS 缓冲已释放）；
        # ctypes NULL 指针为假值，须先判否则下面 .contents 抛 ValueError。
        want_logits = (bool(r.logits.logits) and r.logits.vocab_size > 0
                       and r.logits.num_tokens > 0)
        if want_logits:
            import array
            n = r.logits.vocab_size
            base = ctypes.addressof(r.logits.logits.contents)
            row = r.logits.num_tokens - 1
            arr = array.array("f")
            arr.frombytes(ctypes.string_at(base + row * n * 4, n * 4))
            arr = list(arr)
            chosen, overridden, raw1 = masked_argmax(arr, self.proto)
            rec.update(logits_nt=r.logits.num_tokens, raw_top1=raw1,
                       chosen=chosen, overridden=overridden,
                       illegal=self.proto.mask_illegal(tok))
        self.n_steps += 1
        # v1 教训：续推后回调带 emitted=0 占位（text='!'）。占位=无真实 token，
        # 不入 seq；连续占位=生成器冻结，≥5 次判死早停（v1 烧满 48 步的教训）。
        if tok == 0:
            self.n_zero += 1
            rec["note"] = "freeze-abort" if self.n_zero >= 5 else "placeholder"
            self.write(rec)
            if self.n_zero >= 5:
                self.abort = True
                return 1          # 回卷到 drive，drive 见 abort 即停
            return 2              # 放行占位，生成继续
        self.n_zero = 0
        self.write(rec)

        # 放行判断：无 logits（如收尾步）或 chosen==emitted → 继续。
        if not want_logits:
            self.proto.feed(tok)
            self.seq.append(tok)
            return 2  # 释放本步 logits 缓冲
        if chosen == tok:
            self.proto.feed(tok)
            self.seq.append(tok)
            return 2
        # 需要干预：runtime 发了非法/次优 tok，期望 chosen。
        self.n_override += 1
        self.pending = chosen
        self.pause_now = True
        return 1  # 暂停推理，回调外做 KV 回滚 + 注入续推

    def _resume(self, chosen):
        # 数组/字符串必须比 rkllm_run 调用存活——由调用方 drive() 持有返回值。
        # v1 语义探测（04 板跑）：TOKEN 注入 ret=0 但生成器冻结
        # （回调 emitted=0、raw_top1 恒 14），续推不前进。v2 试 PROMPT 注入
        # （头文件 return-1 原文 "call rkllm_run with updated content"）。
        inp = RKLLMInput()
        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(RKLLMInput))
        inp.role = b"user"
        keep = None
        if self.resume == "token":
            tok_arr = (ctypes.c_int32 * 1)(chosen)
            inp.input_type = 1  # RKLLM_INPUT_TOKEN（rkllm.h: PROMPT=0/TOKEN=1/EMBED=2/MULTIMODAL=3）
            inp.token_input.input_ids = tok_arr
            inp.token_input.n_tokens = 1  # memset 后须显式赋值，否则 runtime 读 0 token=注入落空
            keep = tok_arr
        else:
            txt = ctypes.c_char_p(self.id2text.get(chosen, "").encode())
            inp.input_type = 0  # RKLLM_INPUT_PROMPT
            inp.prompt_input = txt
            keep = txt
        ip = RKLLMInferParam()
        ctypes.memset(ctypes.byref(ip), 0, ctypes.sizeof(RKLLMInferParam))
        ip.mode = 2          # 仍走 GET_LOGITS 以便下一步继续拿 logits
        ip.keep_history = 1  # 保留已生成 KV
        ip.max_new_tokens = max(1, self.max_new - self.n_steps)
        return inp, ip, keep

    def drive(self, emb_buf, prompt):
        """首帧 multimodal → 每次回调 return 1 暂停后注入合法 token 续推。

        待实证语义（一次板跑回答）：注入 token 是「替换被暂停的非法步」还是
        「追加」；非法步 KV 是否需先 rkllm_clear_kv_cache 回滚。v0 先不回滚
        （header note：区间回滚需 start/end pos，我们未追踪位置），观察输出
        里非法 token 是否残留来判定 runtime 行为。
        """
        self.first_run(emb_buf, prompt)
        while self.pause_now and not self.abort and self.n_steps < self.max_new:
            chosen = self.pending
            self.pause_now = False
            self.pending = None
            inp, ip, arr = self._resume(chosen)
            ret = lib.rkllm_run(self.h, ctypes.byref(inp), ctypes.byref(ip), None)
            self.proto.feed(chosen)   # 注入的 token 由我们记账（不会再走回调）
            self.seq.append(chosen)
            self.write({"event": "resume", "ret": ret, "injected": chosen,
                        "steps": self.n_steps, "seq_len": len(self.seq)})
            if ret != 0:
                self.write({"event": "resume_abort", "ret": ret})
                break

    def first_run(self, emb_buf, prompt):
        # 首帧：multimodal 输入
        inp = RKLLMInput()
        ctypes.memset(ctypes.byref(inp), 0, ctypes.sizeof(RKLLMInput))
        inp.role = b"user"
        inp.input_type = 3
        inp.multimodal_input.prompt = ("<image>" + prompt).encode()
        inp.multimodal_input.image.image_embed = ctypes.cast(
            emb_buf, ctypes.POINTER(ctypes.c_float))
        inp.multimodal_input.image.n_image_tokens = N_TOK
        inp.multimodal_input.image.n_image = 1
        inp.multimodal_input.image.image_start = b" vision_start"
        inp.multimodal_input.image.image_end = b" vision_end"
        inp.multimodal_input.image.image_content = b" vision"
        inp.multimodal_input.image.image_width = 448
        inp.multimodal_input.image.image_height = 448
        ip = RKLLMInferParam()
        ctypes.memset(ctypes.byref(ip), 0, ctypes.sizeof(RKLLMInferParam))
        ip.mode = 2
        ip.keep_history = 0
        ip.max_new_tokens = self.max_new
        ret = lib.rkllm_run(self.h, ctypes.byref(inp), ctypes.byref(ip), None)
        self.write({"event": "first_run", "ret": ret, "steps": self.n_steps})


def init_model(model_path):
    lib.rkllm_createDefaultParam.restype = RKLLMParam
    param = lib.rkllm_createDefaultParam()
    param.model_path = model_path.encode()
    param.max_context_len = 4096
    param.max_new_tokens = 64
    param.top_k = 1
    param.temperature = 0.0
    param.repeat_penalty = 1.2
    param.skip_special_token = True
    param.ignore_eos_token = False
    param.is_async = False
    param.extend_param.base_domain_id = 1
    return param


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",
                    default="/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm")
    ap.add_argument("--emb", required=True)
    ap.add_argument("--ids", default="protocol_ids.json")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--resume", default="prompt", choices=["prompt", "token"],
                    help="续推注入方式：prompt=文本（v2）/ token=id（v1，已证冻结）")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    ids = load_ids(a.ids)
    emb = open(a.emb, "rb").read()
    assert len(emb) == N_TOK * N_OUT * EMB * 4, f"emb size {len(emb)}"
    buf = ctypes.create_string_buffer(emb, len(emb))  # 须比整个 run 存活

    runner = Runner(None, ids, a.outdir, a.max_new, resume=a.resume)
    cbs = RKLLMCallback()
    cbs.result_callback = ResultCb(runner.cb)
    cbs.tokenizer_callback = TokCb()
    cbs.embed_callback = EmbCb()

    param = init_model(a.model)
    handle = ctypes.c_void_p()
    lib.rkllm_init.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(RKLLMParam), ctypes.POINTER(RKLLMCallback)]
    lib.rkllm_init.restype = ctypes.c_int
    ret = lib.rkllm_init(ctypes.byref(handle), ctypes.byref(param), ctypes.byref(cbs))
    print(f"[init] ret={ret}", flush=True)
    if ret != 0:
        sys.exit(1)
    runner.h = handle

    runner.drive(buf, PROMPT_TEXT)
    print(f"[done] steps={runner.n_steps} overrides={runner.n_override} "
          f"seq_len={len(runner.seq)}", flush=True)
    lib.rkllm_destroy(handle)
    runner.log.close()


if __name__ == "__main__":
    main()
