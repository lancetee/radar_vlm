"""生成 few-shot 支持集划分（对应论文表：1/5/10-shot × 各 SNR 桶）。

输出：splits/{1,5,10}shot_support.csv 与 query.csv，行 = fname,class,snr_db,split
训练时 train.py 仍按常规划分，eval_fs.py 会自己按这些文件取支持样本，保证可复现。
"""
import os
import csv
import argparse
import random
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--tfi-dir", default=None)
    ap.add_argument("--out", default="splits")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--snr-bins", type=float, nargs="+", default=[-10, -6, 0, 10])
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    with open(args.label, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"fname": r["fname"], "class": r["class"].strip().upper(),
                         "snr": float(r.get("snr_db", 0.0))})
    os.makedirs(args.out, exist_ok=True)
    bins = list(zip(args.snr_bins[:-1], args.snr_bins[1:]))

    for K in args.shots:
        support, query = [], []
        for c, grp in defaultdict(list, {c: [] for c in set(r["class"] for r in rows)}).items() or defaultdict(list):
            pass
        by_cls = defaultdict(list)
        for r in rows:
            by_cls[r["class"]].append(r)

        for c, grp in by_cls.items():
            # 每个 SNR 桶内独立采样，避免支持集偏到某个 SNR
            for lo, hi in bins:
                pool = [r for r in grp if lo <= r["snr"] < hi]
                rng.shuffle(pool)
                n = min(K, len(pool))
                support += [dict(r, role="support") for r in pool[:n]]
                query += [dict(r, role="query") for r in pool[n:]]
        for role, data in (("support", support), ("query", query)):
            fn = os.path.join(args.out, f"{K}shot_{role}.csv")
            with open(fn, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["fname", "class", "snr_db", "role"])
                w.writeheader()
                for r in data:
                    w.writerow({"fname": r["fname"], "class": r["class"],
                               "snr_db": r["snr"], "role": r["role"]})
        print(f"[shot={K}] support={len(support)} query={len(query)} -> {args.out}")
    # 也写一个 class 顺序，供 eval 对齐
    classes = sorted({r["class"] for r in rows})
    with open(os.path.join(args.out, "classes.txt"), "w") as f:
        f.write("\n".join(classes))
    print("classes:", classes)


if __name__ == "__main__":
    main()
