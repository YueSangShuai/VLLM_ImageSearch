#!/usr/bin/env python
# Dump WeVisOne detection-protocol token ids for the board-side constrained
# decoding state machine (scripts/rkllm_constrained_probe.py consumes this).
# Pure tokenizer work; rknn or rkllm env both fine.  Usage:
#   python scripts/dump_protocol_ids.py
# Writes data/protocol_ids.json
import argparse
import json
import os

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

NAMES = ['<box>', '</box>', '<point>', '</point>', '<ref>', '</ref>',
         '<OBJ>', '</OBJ>', '<quad>', '</quad>', '<poly>', '</poly>',
         ',', ' ', 'none']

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
    for t in NAMES:
        out[t] = tk.encode(t, add_special_tokens=False)

    for k, v in out.items():
        print(k, v)
    with open(a.out, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
