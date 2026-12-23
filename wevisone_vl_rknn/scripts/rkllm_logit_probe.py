#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""板端 rkllm 解码黑盒探针（纯 ctypes 直调 librkllmrt.so，免编译）。
目标：复现 bench 的截断（<point> 出 2 坐标即闭合），并把每一步的
token_id / text / logits 落盘，供主机与 bf16 同前缀 logits 对比定分叉点。

复刻 bench（vlm_describer.cpp）全部入参：
  prompt = "<image>" + text；img_start=" vision_start" img_end=" vision_end"
  img_content=" vision"；top_k=1 temperature=0 repeat_penalty=1.2
  skip_special_token=True；n_ctx=4096；multimodal 交错 embedding（主机已打好 bin）。

模式：GENERATE 与 GET_LOGITS 各跑一遍——
  GENERATE：确认截断是否复现 + 逐步 token 序列；
  GET_LOGITS：验证该模式能否逐步解码并回传 logits（语义未实证，实测为准）。

必须 python3 -u 跑（段错误无 flush 不留痕的教训）。
先 pkill web_vllm_rknn（7.6G 内存不够与线上共存）。
用法（板上）：
  cd /home/web_vllm_rknn && export LD_LIBRARY_PATH=$PWD/lib && \
  python3 -u /home/pi/wevisone_test/rkllm_logit_probe.py \
      --emb /home/pi/wevisone_test/probe_emb/04.f32 --outdir /home/pi/wevisone_test/probe_out/04
"""
import argparse
import ctypes
import json
import os
import sys

LIB = "librkllmrt.so"  # 依赖 LD_LIBRARY_PATH=/home/web_vllm_rknn/lib
N_TOK, N_OUT, EMB = 196, 4, 2048
PROMPT_TEXT = "Detect all persons in the image and output their boxes."
SAMP_STRUCT = 0  # 0=NULL(默认) 1=bench 同款 struct(top_p=0) 2=修正版(top_p=1.0)

# 2026-12-18 实验 A/B：镜像标记默认留旧值（" vision_start" 文本串 → [11129,4906]），
# 新命令行参数可传 HF 真特殊 token（<|vision_start|> → 151652 等）。
IMG_START, IMG_END, IMG_CONTENT = " vision_start", " vision_end", " vision"
CHAT_TEMPLATE = None  # (system_prompt, prompt_prefix, prompt_postfix) → rkllm_set_chat_template

lib = ctypes.CDLL(LIB)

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

# ------------------------------------------------------------------

STEP = {"n": 0}
TOPK = 32          # 每步记录 top-K（板盘小，全量 logits ~610MB/步不可承受）
DUMP_STEPS = set() # --dump-steps 指定的步才写全量 .f32（一步 ~610MB，慎用）
WATCH_IDS = []     # --watch 指定的 token id，每步额外记其 logit（分叉分析用）

def logits_array(logits_ptr, n, row=0):
    import array
    arr = array.array("f")
    base = ctypes.addressof(logits_ptr.contents) + row * n * 4
    arr.frombytes(ctypes.string_at(base, n * 4))
    return arr

def top_k(arr, k=TOPK):
    import heapq
    return [(i, arr[i]) for i in heapq.nlargest(k, range(len(arr)), key=arr.__getitem__)]

def make_cb(outdir, want_logits):
    def cb(result, userdata, state):
        r = result.contents
        rec = {"step": STEP["n"], "state": state}
        if r.text:
            rec["text"] = r.text.decode("utf-8", "replace")
        rec["token_id"] = r.token_id
        if want_logits and r.logits.num_tokens > 0 and r.logits.vocab_size > 0:
            rec["vocab_size"] = r.logits.vocab_size
            rec["logits_num_tokens"] = r.logits.num_tokens
            if r.logits.num_tokens >= 1:
                # prefill 回传多行时取末行 = 下一 token 分布
                arr = logits_array(r.logits.logits, r.logits.vocab_size,
                                   row=r.logits.num_tokens - 1)
                rec["top"] = top_k(arr)
                if WATCH_IDS:
                    rec["watch"] = {str(i): arr[i] for i in WATCH_IDS
                                    if i < len(arr)}
                if STEP["n"] in DUMP_STEPS:
                    base = (ctypes.addressof(r.logits.logits.contents)
                            + (r.logits.num_tokens - 1) * r.logits.vocab_size * 4)
                    with open(os.path.join(outdir, f"step{STEP['n']:03d}.f32"), "wb") as f:
                        f.write(ctypes.string_at(base, r.logits.vocab_size * 4))
            else:
                # 非单步形态（可能一次回传整个 prompt）：只记录，不写盘
                pass
        STEP["n"] += 1
        with open(os.path.join(outdir, "steps.jsonl"), "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sys.stderr.write(f"  step={rec['step']} state={state} tok={rec['token_id']} "
                         f"text={rec.get('text','')!r} logits_nt={rec.get('logits_num_tokens','-')}\n")
        sys.stderr.flush()
        return 2 if want_logits else 0  # 2 = 立即释放 logits 缓冲（大词表）
    return cb


def run_mode(model, emb_buf, outdir, mode, max_new):
    STEP["n"] = 0
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, "steps.jsonl"), "w").close()

    handle = ctypes.c_void_p()
    lib.rkllm_createDefaultParam.restype = RKLLMParam
    param = lib.rkllm_createDefaultParam()
    param.model_path = model.encode()
    param.max_context_len = 4096
    param.max_new_tokens = max_new
    param.top_k = 1
    param.temperature = 0.0
    param.repeat_penalty = 1.2
    param.skip_special_token = True
    param.ignore_eos_token = False
    param.is_async = False
    # 对齐线上 VlmDescriber（vlm_describer.cpp:94-95）：base_domain_id=1，余留默认
    param.extend_param.base_domain_id = 1

    cbf = make_cb(outdir, want_logits=(mode == 2))
    cbs = RKLLMCallback()
    cbs.result_callback = ResultCb(cbf)
    cbs.result_userdata = None
    cbs.tokenizer_callback = TokCb()
    cbs.embed_callback = EmbCb()

    lib.rkllm_init.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(RKLLMParam), ctypes.POINTER(RKLLMCallback)]
    lib.rkllm_init.restype = ctypes.c_int
    ret = lib.rkllm_init(ctypes.byref(handle), ctypes.byref(param), ctypes.byref(cbs))
    print(f"[init mode={mode}] ret={ret}", flush=True)
    if ret != 0:
        return ret

    if CHAT_TEMPLATE is not None:
        # 实验 A：rkllm_set_chat_template(handle, system_prompt, prompt_prefix, prompt_postfix)
        lib.rkllm_set_chat_template.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                                ctypes.c_char_p, ctypes.c_char_p]
        lib.rkllm_set_chat_template.restype = ctypes.c_int
        sys_s, pre_s, post_s = CHAT_TEMPLATE
        tr = lib.rkllm_set_chat_template(handle, sys_s.encode(), pre_s.encode(),
                                         post_s.encode())
        print(f"[chat_template] ret={tr} sys={sys_s!r} pre={pre_s!r} post={post_s!r}",
              flush=True)

    inp = RKLLMInput()
    inp.role = b"user"
    inp.enable_thinking = False
    inp.input_type = 3  # MULTIMODAL
    inp.multimodal_input.prompt = ("<image>" + PROMPT_TEXT).encode()
    inp.multimodal_input.image.image_embed = ctypes.cast(
        emb_buf, ctypes.POINTER(ctypes.c_float))
    inp.multimodal_input.image.n_image_tokens = N_TOK
    inp.multimodal_input.image.n_image = 1
    inp.multimodal_input.image.image_start = IMG_START.encode()
    inp.multimodal_input.image.image_end = IMG_END.encode()
    inp.multimodal_input.image.image_content = IMG_CONTENT.encode()
    inp.multimodal_input.image.image_width = 448
    inp.multimodal_input.image.image_height = 448

    infer = ctypes.c_void_p * 0  # placeholder to avoid confusion
    del infer
    # RKLLMInferParam（照 flask_server：memset 0 + mode/keep_history）
    class RKLLMInferParam(ctypes.Structure):
        _fields_ = [("mode", ctypes.c_int), ("lora_params", ctypes.c_void_p),
                    ("prompt_cache_params", ctypes.c_void_p),
                    ("sampling_params", ctypes.c_void_p), ("keep_history", ctypes.c_int),
                    ("max_new_tokens", ctypes.c_int32)]
    ip = RKLLMInferParam()
    ctypes.memset(ctypes.byref(ip), 0, ctypes.sizeof(RKLLMInferParam))
    ip.mode = mode            # 0=GENERATE 2=GET_LOGITS
    ip.keep_history = 0
    ip.max_new_tokens = max_new

    if SAMP_STRUCT:
        # 复刻 vlm_describer.cpp:218-221 的 per-run sampling struct（零初始化 → top_p=0!）
        # 1=bench 同款(top_p=0)，2=修正版(top_p=1.0)——验证 rkllm 对 top_p=0 的字面解释
        class RKLLMSamplingParam(ctypes.Structure):
            _fields_ = [("top_k", ctypes.c_int32), ("top_p", ctypes.c_float),
                        ("temperature", ctypes.c_float), ("repeat_penalty", ctypes.c_float),
                        ("frequency_penalty", ctypes.c_float), ("presence_penalty", ctypes.c_float),
                        ("mirostat", ctypes.c_int32), ("mirostat_tau", ctypes.c_float),
                        ("mirostat_eta", ctypes.c_float)]
        samp = RKLLMSamplingParam()
        ctypes.memset(ctypes.byref(samp), 0, ctypes.sizeof(samp))
        samp.top_k = 1
        samp.temperature = 0.0
        samp.repeat_penalty = 1.2
        if SAMP_STRUCT == 2:
            samp.top_p = 1.0
        ip.sampling_params = ctypes.cast(ctypes.byref(samp), ctypes.c_void_p)

    lib.rkllm_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(RKLLMInput),
                              ctypes.POINTER(RKLLMInferParam), ctypes.c_void_p]
    lib.rkllm_run.restype = ctypes.c_int
    ret = lib.rkllm_run(handle, ctypes.byref(inp), ctypes.byref(ip), None)
    print(f"[run mode={mode}] ret={ret} steps={STEP['n']}", flush=True)
    lib.rkllm_destroy(handle)
    return ret


def main():
    global IMG_START, IMG_END, IMG_CONTENT, CHAT_TEMPLATE, SAMP_STRUCT, PROMPT_TEXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/pi/wevisone_test/wevisone-vl-2b_w8a8_rk3588.rkllm")
    ap.add_argument("--emb", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max-new", type=int, default=64)  # 截断发生在前 ~25 token，够
    ap.add_argument("--modes", default="0,2")
    ap.add_argument("--dump-steps", default="", help="comma list: 写这些步的全量 logits（每步 ~610MB）")
    ap.add_argument("--watch", default="", help="comma list: 每步额外记录这些 token id 的 logit")
    ap.add_argument("--img-start", default=IMG_START)
    ap.add_argument("--img-end", default=IMG_END)
    ap.add_argument("--img-content", default=IMG_CONTENT)
    ap.add_argument("--tmpl-sys", default=None, help="实验 A：rkllm_set_chat_template system_prompt")
    ap.add_argument("--tmpl-pre", default=None, help="实验 A：rkllm_set_chat_template prompt_prefix")
    ap.add_argument("--tmpl-post", default=None, help="实验 A：rkllm_set_chat_template prompt_postfix")
    ap.add_argument("--prompt", default=None, help="覆盖 PROMPT_TEXT")
    ap.add_argument("--samp-struct", type=int, default=0, choices=[0, 1, 2],
                    help="per-run sampling struct: 0=NULL 1=bench同款top_p=0 2=修正top_p=1")
    a = ap.parse_args()
    IMG_START, IMG_END, IMG_CONTENT = a.img_start, a.img_end, a.img_content
    SAMP_STRUCT = a.samp_struct
    if a.prompt:
        PROMPT_TEXT = a.prompt
    if a.tmpl_sys is not None or a.tmpl_pre is not None or a.tmpl_post is not None:
        CHAT_TEMPLATE = (a.tmpl_sys or "", a.tmpl_pre or "", a.tmpl_post or "")
    DUMP_STEPS.update(int(x) for x in a.dump_steps.split(",") if x.strip())
    WATCH_IDS.extend(int(x) for x in a.watch.split(",") if x.strip())

    emb = open(a.emb, "rb").read()
    assert len(emb) == N_TOK * N_OUT * EMB * 4, f"emb size {len(emb)}"
    buf = ctypes.create_string_buffer(emb, len(emb))

    for m in [int(x) for x in a.modes.split(",")]:
        run_mode(a.model, buf, os.path.join(a.outdir, f"mode{m}"), m, a.max_new)
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
