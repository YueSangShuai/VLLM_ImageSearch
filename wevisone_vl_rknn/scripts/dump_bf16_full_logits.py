#!/usr/bin/env python3
"""交叉余弦主机侧：teacher-force 板端贪心前缀，dump bf16 全量 next-token logits（f32）。
与板端 rkllm GET_LOGITS --dump-steps 产物逐行对表算余弦。
--teacher 传板端 steps.jsonl 里 step0..N-1 实际 token_id（逗号分隔，
含 EOS/FINISH 步）；teacher 序列的 token 即「板端自己的选择」，
故每步 logits 记录时机与板端一致（第 n 步 = 第 n 次前向的 logits，与吐什么无关）。
可选 --penalty 复刻板端 repeat_penalty=1.2 作第二口径（主口径为无罚分）。
用法（Qwen env）：
  /home/yuesang/miniconda3/envs/Qwen/bin/python -u scripts/dump_bf16_full_logits.py \
      --key 04 --teacher 152674,152277,152262,152675 --penalty 1.2
产物：data/cross_ab/{bf16,fp16}_step{000..}.f32（每个 152680×4B = 0.61MB）+ meta.json（--dtype fp16 对照板端 fp16）
"""
import argparse, json, os
import numpy as np
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "models", "WeVisOne-VL-2B-compat457")
IMGDIR = os.path.join(HERE, "data", "full_imgs")
EMBDIR = os.path.join(HERE, "data", "npu_emb")
PROMPT = "Detect all persons in the image and output their boxes."

ap = argparse.ArgumentParser()
ap.add_argument("--key", default="04")
ap.add_argument("--teacher", required=True,
                help="板端 step0..N-1 的 token_id，逗号分隔（决定 dump 几步）")
ap.add_argument("--penalty", type=float, default=0.0,
                help="复刻板端 repeat_penalty（>1 生效），后缀带 _pen")
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"],
                help="主机侧权重精度（fp16 → 产物前缀 fp16_，与板端 fp16 同精度对照）")
ap.add_argument("--prefix", default=None,
                help="覆盖产物前缀（默认=dtype；多组 teacher 序列共存时用，如 w8a8seq_fp16）")
a = ap.parse_args()
TEACHER = [int(x) for x in a.teacher.split(",") if x.strip()]
SUF = "_pen" if a.penalty and a.penalty > 1.0 else ""
PREF = a.prefix or a.dtype
DT = torch.bfloat16 if a.dtype == "bf16" else torch.float16
OUT = os.path.join(HERE, "data", "cross_ab")
os.makedirs(OUT, exist_ok=True)

proc = Qwen3VLProcessor.from_pretrained(MODEL)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL, dtype=DT, device_map="cuda")
model.eval()

arr = np.load(os.path.join(EMBDIR, f"{a.key}.npy"), allow_pickle=True)
main = torch.from_numpy(np.asarray(arr[0], np.float32).reshape(196, 2048))
ds = [torch.from_numpy(np.asarray(arr[i], np.float32).reshape(196, 2048)) for i in range(1, 4)]
orig = model.model.get_image_features
def patched(pixel_values, image_grid_thw=None):
    e, _ = orig(pixel_values, image_grid_thw)
    e = torch.split(main.to(pixel_values.dtype).cuda(),
                    (image_grid_thw.prod(-1) // 4).tolist())
    d = [x.to(pixel_values.dtype).cuda() for x in ds]
    return e, d
model.model.get_image_features = patched

img = Image.open(os.path.join(IMGDIR, next(
    f for f in os.listdir(IMGDIR) if f.startswith(a.key)))).convert("RGB").resize((448, 448))
msgs = [{"role": "user", "content": [
    {"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
base_text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

# 贪心自推进前缀（不 teacher-force 文本串，避免 BPE 重分词；直接喂回 token id）
inputs = proc(images=[img], text=[base_text], return_tensors="pt").to("cuda")
n0 = inputs.input_ids.shape[1]
meta = {"key": a.key, "n_prompt_tokens": int(n0), "penalty": a.penalty,
        "teacher": TEACHER, "steps": []}
ids = inputs.input_ids.clone()
for s, nxt in enumerate(TEACHER):
    forward_kwargs = {k: v for k, v in inputs.items()}
    forward_kwargs["input_ids"] = ids
    # batch-1 无 padding：mask 恒为全 1，长度随 teacher 追加同步（别拿旧 mask 拼长度）
    forward_kwargs["attention_mask"] = torch.ones_like(ids)
    with torch.no_grad():
        logits = model(**forward_kwargs).logits[0, -1].float()
    if a.penalty and a.penalty > 1.0:
        # HF/transformers 风格 repeat penalty（对已出现 token 除/乘），板端 rkllm
        # 实现不可见，此为近似口径；主口径用无罚分对照
        seen = ids[0].unique()
        sel = logits[seen]
        logits[seen] = torch.where(sel > 0, sel / a.penalty, sel * a.penalty)
    # #99：先写 .part 再 rename——中途异常不再留下与 meta 不同代的半截 .f32
    #（下游 compare_cross_logits 的形状校验挡不住「同词表、值截尾」的截断）。
    p = os.path.join(OUT, f"{PREF}_step{s:03d}{SUF}.f32")
    tmp = p + ".part"
    logits.cpu().numpy().astype(np.float32).tofile(tmp)
    os.replace(tmp, p)
    meta["steps"].append({"step": s, "teacher_id": nxt,
                          "teacher_tok": proc.tokenizer.convert_ids_to_tokens(nxt),
                          "argmax_id": int(logits.argmax()),
                          "n_ctx": int(ids.shape[1])})
    print(f"step{s}: n_ctx={ids.shape[1]} teacher={nxt} argmax={int(logits.argmax())}",
          flush=True)
    ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)

# #99：with + flush + fsync：meta 与 .f32 必须同代，半写 meta 会把后续余弦对表带假
with open(os.path.join(OUT, f"{PREF}_meta{SUF}.json"), "w", encoding="utf-8") as fp:
    json.dump(meta, fp, ensure_ascii=False, indent=1)
    fp.flush()
    os.fsync(fp.fileno())
print("saved", OUT)
