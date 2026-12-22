#!/usr/bin/env python
# Dump WeVisOne detection-protocol token ids for the board-side constrained
# decoding state machine (scripts/rkllm_constrained_probe.py consumes this).
# Pure tokenizer work; rknn or rkllm env both fine.  Usage:
#   python scripts/dump_protocol_ids.py
# Writes data/protocol_ids.json
import argparse
import json
import os
import sys

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

NAMES = ['<box>', '</box>', '<point>', '</point>', '<ref>', '</ref>',
         '<OBJ>', '</OBJ>', '<quad>', '</quad>', '<poly>', '</poly>',
         ',', ' ', 'none']

# 下游 rkllm_constrained_probe.py::load_ids 只消费这些键，且只接受单 token。
# 它们被切成多个 subword 时下游会静默回退到 DEF_IDS 硬编码值——协议 id 错位直接
# 体现为板端约束解码误 mask，所以这里必须显式报错，不能只打印一整套看着正常的数字。
CONSUMED = {'<box>', '</box>', '<point>', '</point>', '<ref>', '</ref>'}

IM_END = '<' + '|im_end|' + '>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path',
                    default=os.path.join(ROOT, 'models',
                                         'WeVisOne-VL-2B-compat457'))
    ap.add_argument('--out',
                    default=os.path.join(ROOT, 'data', 'protocol_ids.json'))
    a = ap.parse_args()

    tk = AutoTokenizer.from_pretrained(a.path, trust_remote_code=True)
    out = {'_vocab_size': tk.vocab_size, '_eos': tk.eos_token_id,
           '_im_end': tk.convert_tokens_to_ids(IM_END)}
    bad = []
    for t in NAMES:
        ids = tk.encode(t, add_special_tokens=False)
        out[t] = ids
        if len(ids) != 1:
            if t in CONSUMED:
                bad.append((t, ids))
            else:
                # 非约束消费项：仅提示，下游不会用它们覆盖 DEF_IDS
                print(f'[info] {t!r} 非单 token -> {ids}（不被 load_ids 消费，无碍）')

    for k, v in out.items():
        print(k, v)
    if bad:
        for t, ids in bad:
            print(f'[error] 协议标签 {t!r} 不是单 token -> {ids}；'
                  f'下游 load_ids 只接受单 token，会静默回退 DEF_IDS 造成 id 错位。', file=sys.stderr)
        sys.exit(1)
    with open(a.out, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
