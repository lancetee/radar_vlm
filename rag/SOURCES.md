# Radar RAG Sources

Only public, downloadable sources are recorded here. Copyright status and license must be checked again before any redistribution. No paid-wall or pirate sources are used.

| Source | URL | License/status | Use |
|---|---|---|---|
| arXiv: LSTM Framework for Classification of Radar and Communications Signals | https://arxiv.org/abs/2305.03192 | arXiv access; per-paper license metadata (check abstract page) | Radar/communications signal classification overview |
| Wikipedia: Linear chirp | https://en.wikipedia.org/wiki/Linear_chirp | CC BY-SA 4.0 | LFM/linear chirp description |
| Wikipedia: Binary phase-shift keying | https://en.wikipedia.org/wiki/Binary_phase-shift_keying | CC BY-SA 4.0 | BPSK description |
| Wikipedia: Phase-shift keying | https://en.wikipedia.org/wiki/Phase-shift_keying | CC BY-SA 4.0 | PSK/QPSK/phase modulation description |
| Wikipedia: Frequency-shift keying | https://en.wikipedia.org/wiki/Frequency-shift_keying | CC BY-SA 4.0 | FSK description |
| Wikipedia: Costas array | https://en.wikipedia.org/wiki/Costas_array | CC BY-SA 4.0 | Costas-coded waveform description |
| Wikipedia: Frank–Raba code | https://en.wikipedia.org/wiki/Frank_code | CC BY-SA 4.0 | Frank polyphase-code description |
| Wikipedia: Pulse compression | https://en.wikipedia.org/wiki/Pulse_compression | CC BY-SA 4.0 | Chirp/code pulse-compression context |
| Wikipedia: Stepped-frequency radar | https://en.wikipedia.org/wiki/Stepped-frequency_radar | CC BY-SA 4.0 | FS/frequency-stepping principle and range-resolution use |

`build_corpus.py` downloads the listed HTML/PDF sources, removes boilerplate, chunks text, and tags sections by modulation keywords. It intentionally skips failed, unknown-license, login, or paywall sources.

