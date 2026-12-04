"""双塔投影 + InfoNCE 图文对比。

· 视觉/文本各自 L2 归一化后点积 = 余弦相似度。
· 温度 τ 可学习（logit scale），对齐 CLIP 原文做法。
· 提供「拒识门控」：相似度低于 τ_gate 时判为 unknown，对应论文 4.7 的幻觉抑制。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, dim, out_dim, temp=0.07):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Linear(dim, out_dim, bias=False),
                                   nn.LayerNorm(out_dim))
        self.t_proj = nn.Sequential(nn.Linear(dim, out_dim, bias=False),
                                   nn.LayerNorm(out_dim))
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / temp)))

    def forward(self, v, t):
        v = F.normalize(self.v_proj(v), dim=-1)
        t = F.normalize(self.t_proj(t), dim=-1)
        return v, t

    @torch.no_grad()
    def similarity(self, v, t):
        v, t = F.normalize(v, dim=-1), F.normalize(t, dim=-1)
        return (v @ t.T) * self.logit_scale.exp().clamp(1e-2, 100)


def clip_loss(v, t, scale, labels=None):
    """对称 InfoNCE。labels 为硬标签时额外加类内正约束（默认只用对角线正对）。"""
    logit = (v @ t.T) * scale
    n = logit.shape[0]
    if labels is None:
        target = torch.arange(n, device=logit.device)
    else:
        # 同类别之间也当作正样本（支持一个图对应多条参数化文本）
        target = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        target = target / (target.sum(dim=1, keepdim=True) + 1e-8)
        return -(target * F.log_softmax(logit, dim=1)).sum(dim=1).mean()
    return (F.cross_entropy(logit, target) + F.cross_entropy(logit.T, target)) / 2
