"""文本塔：调制语义 → 句向量。

优先用 HuggingFace 的 distilbert-base-uncased（中文会被切字，够用；若要中文优先可换 bert-base-chinese，
改 __init__ 里一行即可）。无 transformers 环境时回退到 data.dataset.WhitespaceTokenizer 的 tiny 桩，
保证 demo 可跑——此时只是形状正确，没有语义，别拿去评指标。
"""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import WhitespaceTokenizer
from ..config_utils import load_cfg


class _TinyTextTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.vocab_size = cfg.get("vocab_size", 8192)
        self.proj_dim = cfg["proj_dim"]
        self.max_len = cfg["max_len"]
        self.emb = nn.Embedding(self.vocab_size, 128, padding_idx=0)
        self.encoder = nn.Sequential(
            nn.Linear(128, 256), nn.GELU(),
            nn.Linear(256, self.proj_dim),
        )
        self.head = nn.Linear(self.proj_dim, self.proj_dim, bias=False)

    def forward(self, ids, mask=None):
        x = self.emb(ids)                      # (B, L, 128)
        x = self.encoder(x)                    # (B, L, proj)
        if mask is not None:
            mask = mask.unsqueeze(-1).float()
            x = x * mask
            sent = x.sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        else:
            sent = x.mean(dim=1)
        return self.head(sent)


class TextTower(nn.Module):
    def __init__(self, cfg, tokenizer=None):
        super().__init__()
        tc = cfg["model"]["text"]
        self.name = tc["name"]
        self.proj_dim = tc["proj_dim"]
        self.max_len = tc["max_len"]
        self._hf = None
        self._tiny = None
        self._ext_tokenizer = tokenizer

        if self.name == "distilbert":
            try:
                from transformers import DistilBertModel, DistilBertTokenizerFast
                tok = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
                self._hf_tok = tok
                self._hf = DistilBertModel.from_pretrained("distilbert-base-uncased")
                self.vocab_size = tok.vocab_size
                self.head = nn.Linear(self._hf.config.dim, self.proj_dim, bias=False)
            except Exception as e:
                print(f"[warn] distilbert 加载失败({e})，回退 tiny 文本塔；仅用于冒烟。")
                self.name = "tiny"
                self._tiny = _TinyTextTower({**tc, "vocab_size": 8192})
                self.vocab_size = self._tiny.vocab_size
        else:
            self._tiny = _TinyTextTower({**tc, "vocab_size": 8192})
            self.vocab_size = self._tiny.vocab_size

    @property
    def tokenizer(self):
        if self._ext_tokenizer is not None:
            return self._ext_tokenizer
        if self._hf is not None:
            return self._hf_tok
        return None

    def _encode_hf(self, ids, mask):
        # ids/mask 已由外部 tokenizer 编码（DataLoader 里走 hf 路径）
        out = self._hf(input_ids=ids, attention_mask=mask)
        last = out.last_hidden_state
        mm = mask.unsqueeze(-1).float()
        sent = (last * mm).sum(dim=1) / (mm.sum(dim=1) + 1e-8)
        return self.head(sent)

    def forward(self, ids, mask=None):
        if self._hf is not None:
            return self._encode_hf(ids, mask)
        return self._tiny(ids, mask)

    def hf_collate(self, texts: List[str], device=None):
        """训练脚本里把「原始字符串 batch」直接转 hf 张量，省得在 Dataset 里绑死 tokenizer。"""
        assert self._hf is not None, "hf 文本塔未启用"
        enc = self._hf_tok(texts, padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt")
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)
