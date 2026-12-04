#!/usr/bin/env python3
"""Build an open-set k-NN feature bank from CLIP ViT patch-token features.

This project uses CLIP ViT-B/16. The exact feature extraction point is:
  CLIPModel.vision_model(pixel_values) -> outputs.last_hidden_state
  shape (B, 197, 768): 1 CLS token + 196 patch tokens (224/16)^2

We discard CLS and pool patch tokens 1: (mean pooling) to a 768-D vector:
  (B, 197, 768) -> (B, 768).
This happens before VisionProj 768->LLM_hidden_size and does not alter model_vlm.py.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]

def infer_class(path: Path):
    name = path.stem.upper()
    token = name.split("_")[0].split("-")[0]
    mapping = {"NOISE": "NS", "GWN": "GWN", "FFC": "FA", "FSW": "FS", "MFW": "MFW", "STEPCHIRP": "MFW"}
    return mapping.get(token, token)

def load_samples(input_path: Path, csv_path=None, train_types=None):
    allowed = set(train_types or [])
    samples = []
    if csv_path:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cls = row["class"].strip().upper()
                path = input_path / row["fname"].strip()
                if path.exists() and (not allowed or cls in allowed):
                    samples.append((path, cls))
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".npy"}
        for path in sorted(input_path.rglob("*")) if input_path.is_dir() else [input_path]:
            if path.suffix.lower() not in exts:
                continue
            cls = infer_class(path)
            if not allowed or cls in allowed:
                samples.append((path, cls))
    return samples

def extract_clip_feature(image_path, processor, vision_model, device, pool="mean"):
    if str(image_path).endswith(".npy"):
        arr = np.load(image_path)
        arr = np.clip(arr, 0, 255)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.moveaxis(arr, 0, -1)
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=2)
        arr = arr.astype(np.uint8) if arr.max() > 1 else (arr * 255).astype(np.uint8)
        image = Image.fromarray(arr)
    else:
        image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
    with torch.no_grad():
        outputs = vision_model.vision_model(pixel_values=pixel_values)
        hidden = outputs.last_hidden_state  # (B, 197, 768)
        patches = hidden[:, 1:, :]          # (B, 196, 768)
        if pool == "cls":
            vec = hidden[:, 0, :]
        else:
            vec = patches.mean(dim=1)
        vec = torch.nn.functional.normalize(vec.float(), p=2, dim=-1)
    return vec.squeeze(0).cpu().numpy().astype("float32")

def build_bank(input_path, csv_path=None, model_path=None, train_types=None,
               pool="mean", out_npz=None, out_types=None, device=None):
    model_path = model_path or str(ROOT / "model" / "vision_model" / "clip-vit-base-patch16")
    if not os.path.isdir(model_path):
        raise SystemExit(f"Local CLIP model not found: {model_path}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_path).eval().to(device)
    processor = CLIPProcessor.from_pretrained(model_path)

    samples = load_samples(input_path, csv_path, train_types)
    if not samples:
        raise SystemExit("No matching images found")

    features, labels, paths = [], [], []
    for path, cls in samples:
        vec = extract_clip_feature(path, processor, model, device, pool)
        features.append(vec)
        labels.append(cls)
        paths.append(str(path))

    X = np.stack(features).astype("float32")
    y = np.asarray(labels)
    unique = sorted(set(labels))
    out_npz = Path(out_npz or (ROOT / "open_set" / "bank.npz"))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, features=X, labels=y, paths=np.asarray(paths),
             pool=np.asarray(pool), hidden_size=np.asarray(X.shape[1]),
             model_path=np.asarray(model_path))

    out_types = Path(out_types or (ROOT / "open_set" / "train_types.json"))
    with open(out_types, "w", encoding="utf-8") as f:
        json.dump({"train_types": unique}, f, ensure_ascii=False, indent=2)

    counts = {c: int(np.sum(y == c)) for c in unique}
    print(json.dumps({"feature_shape": list(X.shape), "pool": pool,
                      "pool_source": "CLIP vision_model.last_hidden_state[:,1:,:] mean" if pool == "mean" else "CLS[:,0,:]",
                      "known_classes": counts, "bank": str(out_npz),
                      "train_types": str(out_types)}, ensure_ascii=False, indent=2))
    print("[sample]", paths[0], labels[0], "768-D normalized vector")
    return out_npz

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--train-types", default=None,
                    help="Comma-separated list, or JSON file from prompts setup")
    ap.add_argument("--pool", choices=["mean", "cls"], default="mean")
    ap.add_argument("--model", default=str(ROOT / "model" / "vision_model" / "clip-vit-base-patch16"))
    ap.add_argument("--out", default=str(ROOT / "open_set" / "bank.npz"))
    ap.add_argument("--out-types", default=str(ROOT / "open_set" / "train_types.json"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    train_types = None
    if args.train_types:
        if Path(args.train_types).is_file():
            obj = json.loads(Path(args.train_types).read_text(encoding="utf-8"))
            train_types = obj.get("train_types", [])
        else:
            train_types = [x.strip().upper() for x in args.train_types.split(",") if x.strip()]

    build_bank(Path(args.input), args.csv, args.model, train_types, args.pool,
               args.out, args.out_types, args.device)

if __name__ == "__main__":
    main()

