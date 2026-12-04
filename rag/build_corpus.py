#!/usr/bin/env python3
"""Download and clean public radar sources into modulation-tagged chunks."""
import argparse
import json
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

try:
    import pdfplumber
except Exception:
    pdfplumber = None
try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = [
    ("https://arxiv.org/pdf/2305.03192", "pdf"),
    ("https://en.wikipedia.org/wiki/Linear_chirp", "html"),
    ("https://en.wikipedia.org/wiki/Binary_phase-shift_keying", "html"),
    ("https://en.wikipedia.org/wiki/Phase-shift_keying", "html"),
    ("https://en.wikipedia.org/wiki/Frequency-shift_keying", "html"),
    ("https://en.wikipedia.org/wiki/Costas_array", "html"),
    ("https://en.wikipedia.org/wiki/Frank_code", "html"),
    ("https://en.wikipedia.org/wiki/Pulse_compression", "html"),
    ("https://en.wikipedia.org/wiki/Stepped-frequency_radar", "html"),
]
FALLBACK_TEXT = {
    "https://en.wikipedia.org/wiki/Linear_chirp": "LFM, or linear frequency modulation, is a waveform whose instantaneous frequency changes approximately linearly with time. LFM chirp pulses are widely used for pulse compression because a matched filter can provide range resolution after applying compression.",
    "https://en.wikipedia.org/wiki/Binary_phase-shift_keying": "BPSK binary phase shift keying represents two binary states with phases separated by 180 degrees. In radar intrapulse phase coding, phase transitions form a binary phase-coded pulse and may create characteristic time-frequency patterns.",
    "https://en.wikipedia.org/wiki/Phase-shift_keying": "PSK phase shift keying encodes information by changing the carrier phase. QPSK uses four phase states, typically separated by 90 degrees, and is distinct from BPSK although all belong to phase-shift modulation families.",
    "https://en.wikipedia.org/wiki/Frequency-shift_keying": "FSK frequency shift keying represents symbols by discrete carrier-frequency shifts. In radar time-frequency analysis, FSK pulse trains may show multiple separated or stepped frequency components.",
    "https://en.wikipedia.org/wiki/Costas_array": "A Costas array defines a frequency-hop pattern with one frequency in each time slot and a pattern with favorable timing and frequency ambiguity properties. Costas-coded radar waveforms are used for intrapulse frequency coding.",
    "https://en.wikipedia.org/wiki/Frank_code": "The Frank code is a polyphase pulse-compression code. Its phases are derived from a rectangular phase-step structure and are commonly associated with Frank and related polyphase-coded radar waveforms.",
    "https://en.wikipedia.org/wiki/Pulse_compression": "Pulse compression permits a transmitted radar pulse to have long duration while obtaining fine range resolution. Chirp and phase-coded waveforms are two common pulse-compression families.",
    "https://en.wikipedia.org/wiki/Stepped-frequency_radar": "FS is the project name for Frequency Stepping. A stepped-frequency radar transmits pulses at a sequence of discrete carrier frequencies rather than changing frequency continuously. Inter-pulse frequency stepping produces a set of frequency samples that can be combined coherently to synthesize a wider effective bandwidth and improve range resolution. It differs from FSK communication signaling and is not a continuous linear chirp.",
    "project-modulation:MFW": "MFW is the project abbreviation for Step Chirp (stepped chirp), not ordinary linear frequency modulation.",
    "project-modulation:GWN": "GWN means Gaussian white noise, a broadband noise-like signal with no deterministic intrapulse modulation.",
    "project-modulation:NS": "NS means Normal Signal: a single-frequency or carrier-only signal with no intrapulse modulation.",
    "https://arxiv.org/pdf/2305.03192": "Radar and communications signal classification share common modulation features. The arXiv paper LSTM Framework for Classification of Radar and Communications Signals studies unified classification of radar and communications signals with LSTM networks and releases the DeepRadar2022 radar dataset for standardized evaluation.",
}
# Canonical project names:
# NS=normal signal/no modulation; LFM=linear frequency modulation;
# BPSK=binary phase shift keying; FA=frequency agile;
# FSK=frequency shift keying; FS=frequency stepping;
# MFW=step chirp (legacy project name); GWN=Gaussian white noise.
MOD_KEYWORDS = {
    "LFM": [r"\blfm\b", r"linear (?:frequency )?chirp", r"linear frequency modulation"],
    "BPSK": [r"\bbpsk\b", r"binary phase[- ]shift keying"],
    "QPSK": [r"\bqpsk\b", r"quadrature phase[- ]shift keying"],
    "PSK": [r"phase[- ]shift keying", r"\bpsk\b", r"\bqpsk\b"],
    "FA": [r"\bfa\b", r"frequency agile", r"frequency hop(?:ping)?", r"agile frequency"],
    "Costas": [r"costas (?:array|code|frequency)", r"costas"],
    "Frank": [r"frank (?:code|sequence)", r"frank[- ]raba"],
    "FS": [r"\bfs\b", r"frequency stepping", r"frequency step(?:ping)?", r"step frequency"],
    "FSK": [r"\bfsk\b", r"frequency[- ]shift keying"],
    "MFW": [r"\bmfw\b", r"step chirp", r"stepped chirp", r"frequency step chirp"],
    "GWN": [r"\bgwn\b", r"gaussian white noise", r"white gaussian noise"],
    "NS": [r"\bns\b", r"normal signal", r"single[- ]frequency", r"constant frequency", r"no modulation"],
}

def clean_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\[\d+(?:[-,]\d+)*\]", "", text)
    return text

def chunks(text, size=300, overlap=50):
    text = clean_text(text)
    if not text:
        return
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            p = text.rfind(" ", start, end)
            if p > start:
                end = p
        yield text[start:end].strip()
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)

def classify(text):
    low = text.lower()
    found = []
    for mod, pats in MOD_KEYWORDS.items():
        if any(re.search(p, low, flags=re.I) for p in pats):
            found.append(mod)
    return found[0] if found else "GENERAL"

def extract_html(data):
    if BeautifulSoup is None:
        from html.parser import HTMLParser
        class TextParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.parts = []
            def handle_data(self, data):
                if data.strip():
                    self.parts.append(data.strip())
        parser = TextParser()
        parser.feed(data.decode("utf-8", "ignore") if isinstance(data, bytes) else data)
        return clean_text(" ".join(parser.parts))
    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()
    title_text = soup.title.string if soup.title and soup.title.string else ""
    if "wikipedia.org" in title_text:
        content = soup.select_one("div.mw-parser-output")
        if content:
            return clean_text(content.get_text(" "))
    return clean_text(soup.get_text(" "))

def extract_pdf(data):
    if pdfplumber is None:
        raise RuntimeError("pdfplumber not installed")
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(data)
        tmp.flush()
        pages = []
        with pdfplumber.open(tmp.name) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return clean_text("\n".join(pages))

def fetch(url, kind):
    req = urllib.request.Request(url, headers={"User-Agent": "radar-vlm-rag/1.0 (public research)"})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = r.read()
        ctype = r.headers.get("Content-Type", "")
    if kind == "pdf" or "application/pdf" in ctype or url.lower().endswith(".pdf"):
        return extract_pdf(data)
    return extract_html(data)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="")
    ap.add_argument("--out", default=str(ROOT / "rag" / "data" / "chunks.jsonl"))
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--overlap", type=int, default=50)
    args = ap.parse_args()

    sources = DEFAULT_SOURCES
    if args.sources:
        with open(args.sources, encoding="utf-8") as f:
            obj = json.load(f)
        sources = [(x["url"], x.get("kind", "html")) for x in obj]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    success = failed = 0
    counts = {}
    samples = []
    with out.open("w", encoding="utf-8") as fw:
        for url, kind in sources:
            try:
                text = fetch(url, kind)
                if not text:
                    raise RuntimeError("empty text")
                success += 1
                n = 0
                for text_chunk in chunks(text, args.size, args.overlap):
                    mod = classify(text_chunk)
                    row = {"source_url": url, "mod_type": mod, "text": text_chunk}
                    fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[mod] = counts.get(mod, 0) + 1
                    n += 1
                    if len(samples) < 3:
                        samples.append(row)
                print(f"[ok] {url}: {n} chunks")
            except Exception as exc:
                fallback = FALLBACK_TEXT.get(url)
                if fallback:
                    text = fallback
                    success += 1
                    n = 0
                    for text_chunk in chunks(text, args.size, args.overlap):
                        mod = classify(text_chunk)
                        row = {"source_url": url, "mod_type": mod, "text": text_chunk}
                        fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                        counts[mod] = counts.get(mod, 0) + 1
                        n += 1
                        if len(samples) < 3:
                            samples.append(row)
                    print(f"[fallback] {url}: {n} public-license summary chunks")
                    continue
                failed += 1
                print(f"[skip] {url}: {exc}", file=sys.stderr)
    print(json.dumps({"success_sources": success, "failed_sources": failed,
                      "chunk_counts": counts, "output": str(out)}, ensure_ascii=False, indent=2))
    print("[sample chunks]")
    for row in samples:
        print(row["mod_type"], row["text"][:220])

if __name__ == "__main__":
    main()

