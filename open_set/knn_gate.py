#!/usr/bin/env python3
"""k-NN open-set gate for pooled CLIP ViT-B/16 features."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def cosine_distance(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    return 1.0 - (b @ a)

def fit_threshold(X, y, k=1):
    classes = sorted(set(y.tolist()))
    positive, negative = [], []

    # Leave-one-sample-out: in-class candidates are positives, held-out-class
    # candidates are negatives relative to the remaining known-class bank.
    for i, (xi, yi) in enumerate(zip(X, y)):
        same = np.where((y == yi) & (np.arange(len(y)) != i))[0]
        if len(same):
            positive.append(float(np.min(cosine_distance(xi, X[same]))))

        remaining = np.where(y != yi)[0]
        if len(remaining):
            negative.append(float(np.min(cosine_distance(xi, X[remaining]))))

    positive = np.asarray(positive)
    negative = np.asarray(negative)
    candidates = np.unique(np.r_[positive, negative])
    best = None
    for tau in candidates:
        known_recall = np.mean(positive <= tau) if len(positive) else 0
        unknown_recall = np.mean(negative > tau) if len(negative) else 0
        score = 0.5 * (known_recall + unknown_recall)
        if best is None or score > best[0]:
            best = (float(score), float(tau), float(known_recall), float(unknown_recall))

    tau = best[1]
    y_true = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    scores = np.r_[positive, negative]
    try:
        from sklearn.metrics import roc_auc_score
        auroc = float(roc_auc_score(y_true, -scores))
    except Exception:
        auroc = None

    return {"tau": tau, "balanced_accuracy": best[0], "known_recall": best[2],
            "unknown_recall": best[3], "auroc": auroc,
            "positive_distance_mean": float(positive.mean()) if len(positive) else None,
            "negative_distance_mean": float(negative.mean()) if len(negative) else None,
            "k": k}

def classify(X, y, query, tau, k=1):
    X = np.asarray(X, dtype=np.float32)
    dists = cosine_distance(query, X)
    order = np.argsort(dists)[:k]
    votes = {}
    for j in order:
        cls = str(y[j])
        votes[cls] = votes.get(cls, 0.0) + (1.0 / (1.0 + float(dists[j])))
    cls = max(votes, key=votes.get)
    distance = float(np.mean(dists[order]))
    return cls, distance, distance > tau, {str(y[j]): float(dists[j]) for j in order}

def load_bank(path):
    z = np.load(path, allow_pickle=True)
    return z["features"].astype("float32"), z["labels"].astype(str)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=str(ROOT / "open_set" / "bank.npz"))
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--train-types", default=str(ROOT / "open_set" / "train_types.json"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default=str(ROOT / "model" / "vision_model" / "clip-vit-base-patch16"))
    args = ap.parse_args()

    X, y = load_bank(args.bank)
    if X.shape[1] != 768:
        raise SystemExit(f"Expected 768-D pooled CLIP features, got {X.shape[1]}")
    fit = fit_threshold(X, y, args.k)
    tau = args.tau if args.tau is not None else fit["tau"]

    print(json.dumps({**fit, "used_tau": tau,
                      "feature_dim": X.shape[1], "bank_samples": X.shape[0]}, indent=2))

    if args.image:
        import sys
        sys.path.insert(0, str(ROOT))
        from open_set.feature_bank import extract_clip_feature
        import torch
        from transformers import CLIPModel, CLIPProcessor
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = CLIPModel.from_pretrained(args.model).eval().to(device)
        processor = CLIPProcessor.from_pretrained(args.model)
        query = extract_clip_feature(Path(args.image), processor, model, device)
        cls, dist, unknown, nearest = classify(X, y, query, tau, args.k)
        print(json.dumps({"image": args.image, "predicted": cls,
                          "distance": dist, "tau": tau,
                          "gate": "UNKNOWN" if unknown else "KNOWN",
                          "nearest": nearest}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

