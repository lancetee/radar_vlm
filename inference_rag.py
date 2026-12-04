#!/usr/bin/env python3
"""End-to-end RAG + k-NN open-set demo (no visual weights or model_vlm.py changes)."""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))
from open_set.feature_bank import extract_clip_feature
from open_set.knn_gate import load_bank, fit_threshold, classify
from rag.retrieve import retrieve, retrieve_text
from open_set.describe_unknown import describe_unknown

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--bank", default=str(ROOT / "open_set" / "bank.npz"))
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--model", default=str(ROOT / "model" / "vision_model" / "clip-vit-base-patch16"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    X, y = load_bank(args.bank)
    fit = fit_threshold(X, y, args.k)
    tau = args.tau if args.tau is not None else fit["tau"]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.model).eval().to(device)
    processor = CLIPProcessor.from_pretrained(args.model)
    query = extract_clip_feature(Path(args.image), processor, model, device)
    cls, dist, unknown, nearest = classify(X, y, query, tau, args.k)

    result = {"image": args.image, "predicted_mod_type": cls if not unknown else None,
              "gate": "UNKNOWN" if unknown else "KNOWN", "kNN_distance": dist,
              "tau": tau, "nearest_bank_samples": nearest, "rag": []}
    if not unknown:
        result["rag"] = retrieve(cls, top_k=args.top_k)

    if unknown:
        unknown_result = describe_unknown(cls)
        unknown_result["description_rag"] = retrieve_text(
            unknown_result["desc"], top_k=args.top_k
        )
        result["unknown_description"] = unknown_result
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

