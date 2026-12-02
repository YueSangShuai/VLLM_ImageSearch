# -*- coding: utf-8 -*-
"""从 MARS 的 *_zh.json 生成 vit_align 可直接训练的中文 json 三件套。

条目格式（dataset.build_index 所需）：
    {"id": int, "image_path": str, "text_path": 中文txt路径, "captions": [中文描述]}

用法：
    python data/make_mars_zh_json.py                 # 全量 -> data/json_mars_zh/{train,val,test}.json
    python data/make_mars_zh_json.py --limit 2000    # 冒烟
"""
import argparse
import json
import os

TRAIN_ZH = [
    "/data/yuesang/person_data/SYNTH-PEDES/json/train_new_processed_zh.json",
    "/data/yuesang/person_data/MARS/json/val_new_processed_zh.json",
    "/data/yuesang/person_data/MARS/json/train_new_processed_zh.json",
    "/data/yuesang/person_data/PAB/json/val_new_processed_zh.json",
    "/data/yuesang/person_data/PAB/json/train_new_processed_zh.json",
    "/data/yuesang/person_data/pa100k/json/train_new_processed_zh.json",
    "/data/yuesang/person_data/19w/json/train_new_relabel_zh.json",
    "/data/yuesang/person_data/T4/V1/json/train_new_relabel_zh.json",
    "/data/yuesang/person_data/T4/V2/json/train_new_relabel_zh.json",
]
VAL_ZH = [
    "/data/yuesang/person_data/pa100k/json/test_new_processed_zh.json",
    "/data/yuesang/person_data/pa100k/json/val_new_processed_zh.json",
    "/data/yuesang/person_data/19w/json/val_new_relabel_zh.json",
    "/data/yuesang/person_data/T4/V1/json/val_new_relabel_zh.json",
]


def build(jsons, out_path, limit=0):
    out, miss = [], 0
    for jf in jsons:
        data = json.load(open(jf, encoding="utf-8"))
        for r in data:
            zh_p = r["text_path"]
            try:
                with open(zh_p, encoding="utf-8") as f:
                    cap = f.read().strip()
            except OSError:
                miss += 1
                continue
            if not cap:
                miss += 1
                continue
            out.append({
                "id": int(r["id"]),
                "image_path": r["image_path"],
                "text_path": zh_p,
                "captions": [cap],
            })
            if limit and len(out) >= limit:
                break
        if limit and len(out) >= limit:
            break
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"{out_path}: {len(out)} 条 (跳过 {miss})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "json_mars_zh"))
    ap.add_argument("--limit", type=int, default=0, help="每个 split 最多条数（冒烟用）")
    args = ap.parse_args()
    # split 划分与 MARS configs/PS_cuhk_pedes.yaml 保持一致
    build(TRAIN_ZH, os.path.join(args.out_dir, "train.json"), args.limit)
    build(VAL_ZH, os.path.join(args.out_dir, "val.json"), args.limit)
    # MARS 配置里 test_file 与 val_file 同一批文件，保持一致
    build(VAL_ZH, os.path.join(args.out_dir, "test.json"), args.limit)


if __name__ == "__main__":
    main()
