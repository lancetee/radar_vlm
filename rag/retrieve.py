#!/usr/bin/env python3
"""Retrieve public radar passages for a modulation type."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def _load():
    pkl = ROOT / "rag" / "chunks.pkl"
    with open(pkl, "rb") as f:
        meta = pickle.load(f)
    return meta

def retrieve_text(query_text, top_k=3, pkl_path=None, index_path=None, model_name=None):
    """Semantic retrieval from a textual unknown-modulation description."""
    return _retrieve(query_text, top_k, pkl_path, index_path, model_name, type_filter=None)


def _retrieve(query_text, top_k=3, pkl_path=None, index_path=None, model_name=None, type_filter=None):
    pkl_path = Path(pkl_path or (ROOT / "rag" / "chunks.pkl"))
    index_path = Path(index_path or (ROOT / "rag" / "index.faiss"))
    with open(pkl_path, "rb") as f:
        meta = pickle.load(f)
    rows = meta["chunks"]
    model_name = model_name or meta["embedding_model"]
    if meta.get("embedding_model", "").startswith("offline-tfidf"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [r["text"] for r in rows]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000)
        emb = vectorizer.fit_transform(texts).astype("float32").toarray()
        q = vectorizer.transform([query_text]).astype("float32").toarray()
        qembed = (emb @ q.T).ravel()
        offline_mode = True
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        q = model.encode([query_text], normalize_embeddings=True,
                         convert_to_numpy=True).astype("float32")
        offline_mode = False
    candidates = list(range(len(rows)))
    if type_filter:
        mod_norm = type_filter.upper()
        filtered = [i for i, r in enumerate(rows)
                    if mod_norm in (r["mod_type"].upper(), "GENERAL")]
        if filtered:
            candidates = filtered
    try:
        import faiss
        index = faiss.read_index(str(index_path))
        scores, ids = index.search(q, min(top_k * 5, len(rows)))
        ranked = [(float(scores[0][j]), int(ids[0][j]))
                  for j in range(len(ids[0])) if ids[0][j] >= 0]
        chosen = [(s, i) for s, i in ranked if i in set(candidates)][:top_k]
    except Exception:
        emb = np.load(str(index_path) + ".npy")
        if offline_mode:
            sims = qembed
        else:
            sims = (emb @ q.T).ravel()
        ranked = sorted(((float(sims[i]), i) for i in candidates), reverse=True)
        chosen = ranked[:top_k]
    return [{**rows[i], "score": score} for score, i in chosen]


def retrieve(mod_type, top_k=3, pkl_path=None, index_path=None, model_name=None):
    query = f"{mod_type} radar modulation waveform characteristic and recognition"
    return _retrieve(query, top_k, pkl_path, index_path, model_name, type_filter=mod_type)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mod_type", nargs="?", default="LFM")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()
    out = retrieve(args.mod_type, args.top_k)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

