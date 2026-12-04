# RAG Corpus and Retrieval

## Rebuild

```bash
python rag/build_corpus.py
python rag/build_index.py
python rag/retrieve.py LFM --top-k 3
```

- `rag/build_corpus.py`: downloads public sources listed in `SOURCES.md`, PDF/HTML cleans, and chunks to ~300 characters with 50-character overlap.
- `rag/build_index.py`: encodes chunks with `BAAI/bge-small-zh-v1.5` and writes `rag/index.faiss` plus `rag/chunks.pkl`.
- `rag/retrieve.py`: cosine/FAISS retrieval filtered first by modulation type, with general passages available as fallback.

## Change embedding

```bash
python rag/build_index.py --model sentence-transformers/all-MiniLM-L6-v2
```

For the primary model, default fallback is `sentence-transformers/all-MiniLM-L6-v2`. In fully offline environments, the builder automatically falls back to character n-gram TF-IDF + NumPy cosine search. In that mode, embeddings are stored in `rag/index.faiss.npy` and `rag/index.faiss` contains a fallback marker.

## Add a source

Add a public URL and license entry to `SOURCES.md`. Pass a JSON list to the corpus builder only when the source is confirmed downloadable and non-paywalled:

```json
[{"url":"https://example.org/public.pdf","kind":"pdf"}]
```

```bash
python rag/build_corpus.py --sources sources.json
python rag/build_index.py
```

Do not add unknown-license, login-only, or paywall content.

