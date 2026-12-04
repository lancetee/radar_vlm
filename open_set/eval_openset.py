#!/usr/bin/env python3
"""Leave-one-class-out open-set evaluation for pooled CLIP k-NN features."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def cosine_distance(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return 1.0 - b.dot(a)


def knn_nearest(X, y, query, k=1):
    d = cosine_distance(query, X)
    order = np.argsort(d)[:k]
    weights = {}
    for j in order:
        label = str(y[j])
        weights[label] = weights.get(label, 0.0) + 1.0 / (1.0 + float(d[j]))
    label = max(weights, key=weights.get)
    return label, float(np.mean(d[order]))


def evaluate(X, y, k=1):
    labels = sorted(set(y.tolist()))
    known_correct = 0
    known_total = 0
    score_known = []
    score_unknown = []
    tau_candidates = []

    for held in labels:
        train_mask = y != held
        test_mask = y == held
        if not np.any(train_mask) or not np.any(test_mask):
            continue

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        held_known_scores = []
        held_unknown_scores = []
        for query, actual in zip(X_test, y_test):
            pred, dist = knn_nearest(X_train, y_train, query, k)
            held_unknown_scores.append(dist)
            if pred == actual:
                known_correct += 1
            known_total += 1

        for cls in sorted(set(y_train.tolist())):
            cls_mask = y_train == cls
            for i in np.where(cls_mask)[0]:
                q = X_train[i]
                remaining = np.where(np.arange(len(X_train)) != i)[0]
                if len(remaining):
                    held_known_scores.append(float(np.min(cosine_distance(q, X_train[remaining]))))

        score_unknown.extend(held_unknown_scores)
        score_known.extend(held_known_scores)
        tau_candidates.extend(held_known_scores)
        tau_candidates.extend(held_unknown_scores)

    score_known = np.asarray(score_known, dtype=np.float32)
    score_unknown = np.asarray(score_unknown, dtype=np.float32)

    best = None
    for tau in np.unique(np.r_[score_known, score_unknown]):
        known_recall = float(np.mean(score_known <= tau)) if len(score_known) else 0.0
        unknown_recall = float(np.mean(score_unknown > tau)) if len(score_unknown) else 0.0
        balanced = 0.5 * (known_recall + unknown_recall)
        if best is None or balanced > best[0]:
            best = (balanced, float(tau), known_recall, unknown_recall)

    tau = best[1] if best else 1.0
    y_true = np.r_[np.ones(len(score_known)), np.zeros(len(score_unknown))]
    scores = np.r_[-score_known, -score_unknown]
    try:
        from sklearn.metrics import roc_auc_score
        auroc = float(roc_auc_score(y_true, scores))
    except Exception:
        auroc = None

    return {
        "held_out_classes": labels,
        "k": k,
        "tau": tau,
        "AUROC": auroc,
        "known_accuracy_proxy": float(known_correct / known_total) if known_total else 0.0,
        "known_recall": best[2] if best else 0.0,
        "unknown_recall": best[3] if best else 0.0,
        "balanced_accuracy": best[0] if best else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=str(ROOT / "open_set" / "bank.npz"))
    ap.add_argument("--k", type=int, default=1)
    args = ap.parse_args()
    z = np.load(args.bank, allow_pickle=True)
    X = z["features"].astype(np.float32)
    y = z["labels"].astype(str)
    result = evaluate(X, y, args.k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

