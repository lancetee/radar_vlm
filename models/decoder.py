"""判据生成解码（ITG 头）：视觉向量 → 「判定为…因为…」的句子。

设计取舍（24G 单卡）：
  · 不挂 7B LLM，而是 4 层 TransformerDecoder + 共享词表嵌入。
  · 输入是视觉向量经 cross-attention 注入，所以生成内容被约束在「看图说话」。
  · 训练：teacher forcing；推理：greedy + 拒识门控。

你后面想升级成 LLaVA 式（视觉塔 + LLM），只需把本文件换成：
    class LLaVADecoder(nn.Module):
        def forward(self, img_feat, token_ids, ...):
            return self.llm(inputs_embeds=self.mapper(img_feat), ...)
其余 train.py / eval_gen.py 接口保持不变。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalSelfAttn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.register_buffer("mask", torch.tril(torch.ones(2048, 2048)))

    def forward(self, x):
        B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        m = self.mask[:L, :L][None, None, :, :].to(q)
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.masked_fill(m == 0, float("-inf"))
        out = (att.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, L, -1)
        return self.proj(out)


class _CrossAttn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, dim * 2, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        B, L, _ = x.shape
        N = ctx.shape[1]
        q = self.q(x).reshape(B, L, self.heads, -1).permute(0, 2, 1, 3)
        kv = self.kv(ctx).reshape(B, N, 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.softmax(dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, L, -1)
        return self.proj(out)


class CriterionDecoder(nn.Module):
    def __init__(self, vocab_size, dim=256, layers=4, heads=8, max_len=40):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, dim))
        self.visual_gate = nn.Linear(dim, dim, bias=False)
        self.cross = nn.ModuleList([_CrossAttn(dim, heads) for _ in range(layers)])
        self.self_attn = nn.ModuleList([_CausalSelfAttn(dim, heads) for _ in range(layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(),
                         nn.Linear(dim * 4, dim)) for _ in range(layers)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(self, tgt_ids, tgt_mask, img_feat):
        """训练：teacher forcing。img_feat (B, D) → 广播成上下文供 cross-attn。"""
        B, L = tgt_ids.shape
        x = self.tok_emb(tgt_ids) + self.pos_emb[:, :L]
        ctx = self.visual_gate(img_feat).unsqueeze(1)   # (B,1,D) 作为视觉上下文
        for sa, ca, ff in zip(self.self_attn, self.cross, self.ffns):
            x = x + sa(x)
            x = x + ca(x, ctx)
            x = x + ff(x)
        x = self.ln(x)
        return self.head(x)                             # (B, L, V)

    @torch.no_grad()
    def generate(self, img_feat, bos_id, eos_id, max_len=None, gate_score=None, gate_tau=0.25):
        """greedy 解码；返回 (ids, 是否拒识)。
        gate_score：外部传入的图文相似度，低于 gate_tau 直接输出 <unk> 占位（拒识）。
        """
        if gate_score is not None and gate_score < gate_tau:
            return [bos_id], True
        max_len = max_len or self.max_len
        ids = [bos_id]
        for _ in range(max_len - 1):
            t = torch.tensor([ids], dtype=torch.long, device=img_feat.device)
            m = torch.ones_like(t, dtype=torch.bool)
            logits = self.forward(t, m, img_feat)[0, -1]
            nid = int(logits.argmax())
            if nid == eos_id:
                break
            ids.append(nid)
        return ids, False
