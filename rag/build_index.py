#!/usr/bin/env python3
"""Encode rag/data/chunks.jsonl and build a FAISS CPU index."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(ROOT / "rag" / "data" / "chunks.jsonl"))
    ap.add_argument("--out-index", default=str(ROOT / "rag" / "index.faiss"))
    ap.add_argument("--out-pkl", default=str(ROOT / "rag" / "chunks.pkl"))
    ap.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--fallback-model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    rows = []
    with open(args.chunks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"No chunks found in {args.chunks}; run build_corpus.py first")

    texts = [r["text"] for r in rows]
    model_name_used = None
    try:
        from sentence_transformers import SentenceTransformer
        model_name_used = args.model
        try:
            model = SentenceTransformer(model_name_used)
        except Exception:
            model_name_used = args.fallback_model
            try:
                model = SentenceTransformer(model_name_used)
            except Exception:
                model = None
        if model is None:
            raise RuntimeError("offline sentence-transformer unavailable")
        emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True,
                           convert_to_numpy=True).astype("float32")
        index_kind = "sentence-transformer"
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000)
        emb = vectorizer.fit_transform(texts).astype("float32").toarray()
        model_name_used = "offline-tfidf-char_wb-3-5"
        index_kind = "tfidf-numpy-fallback"
    try:
        if index_kind == "sentence-transformer":
            import faiss
            index = faiss.IndexFlatIP(emb.shape[1])
            index.add(emb)
            faiss.write_index(index, args.out_index)
            index_kind = "faiss"
        else:
            raise RuntimeError("numpy fallback")
    except Exception:
        np.save(args.out_index + ".npy", emb)
        index_kind = "numpy-fallback"
        Path(args.out_index).write_text("numpy fallback: embeddings are stored in index.faiss.npy\n", encoding="utf-8")

    Path(args.out_pkl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_pkl, "wb") as f:
        pickle.dump({"chunks": rows, "embedding_model": model_name_used,
                     "embedding_dim": emb.shape[1], "index_kind": index_kind}, f)
    print(json.dumps({"chunks": len(rows), "dimension": emb.shape[1],
                      "embedding_model": model_name_used, "index_kind": index_kind,
                      "index": args.out_index, "chunks_pkl": args.out_pkl}, indent=2))
    print("[sample]", rows[0]["mod_type"] if rows else "none", rows[0]["text"][:180] if rows else "")

if __name__ == "__main__":
    main()

