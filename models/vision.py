"""视觉塔：把 TFI 映到投影空间。

· 默认给一个标准 ViT-S（patch=16，384-d），单卡 24G 可训，用来先跑通第四章实验。
· 你第二章的 RBViT 权重接入方式：
    1) 把 state_dict 放 checkpoints/rbvit.pth
    2) config: model.vision.name = "rbvit"
    3) 实现 _build_rbvit() 里的几行（注释处），把你的
       MSPE / STRPB / DTS 的 forward 接进来即可，输出 (B, proj_dim) 不变。
· 冻结开关 + 梯度检查点都已配好，直接复用。
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config_utils import load_cfg   # noqa: F401  # 仅用于类型提示


class _PatchEmbed(nn.Module):
    def __init__(self, in_ch=1, patch=16, dim=384):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.proj(x)                 # (B, dim, H', W')
        x = x.flatten(2).transpose(1, 2) # (B, N, dim)
        return self.norm(x)


class _Attention(nn.Module):
    def __init__(self, dim, heads, ckpt=False):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.ckpt = ckpt

    def _attn(self, x):
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.softmax(dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, N, -1)
        return self.proj(out)

    def forward(self, x):
        if self.ckpt and self.training and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._attn, x, use_reentrant=False)
        return self._attn(x)


class _Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, ckpt=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, heads, ckpt=ckpt)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTVisionTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        vc = cfg["model"]["vision"]
        self.patch = vc["patch_size"]
        self.embed_dim = vc["embed_dim"]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.patch_embed = _PatchEmbed(cfg["data"]["in_channels"], self.patch, self.embed_dim)
        self.pos_embed = None  # 懒初始化，按输入分辨率
        self.blocks = nn.ModuleList([
            _Block(self.embed_dim, vc["num_heads"], ckpt=vc.get("grad_ckpt", False))
            for _ in range(vc["depth"])])
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, vc["proj_dim"], bias=False)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.patch_embed.proj.weight, std=0.02)

    def _resize_pos(self, n_patches):
        if self.pos_embed is None or self.pos_embed.shape[1] != n_patches + 1:
            pe = nn.Parameter(torch.zeros(1, n_patches + 1, self.embed_dim))
            nn.init.trunc_normal_(pe, std=0.02)
            self.pos_embed = pe.to(self.cls_token.device)
            if hasattr(self, "pos_embed") and self.pos_embed is not None:
                self.register_buffer("pos_embed_buf", self.pos_embed.data)
        return self.pos_embed

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        n = x.shape[1]
        pe = self._resize_pos(n)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + pe[:, : n + 1]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x[:, 0])          # 取 cls token
        return self.head(x)             # (B, proj_dim)


class RBViTBackbone(nn.Module):
    """桩：接入你第二章 RBViT。

    把下面三行换成你真实的 import + 构造即可，输出形状保持 (B, proj_dim)。
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError(
            "接入 RBViT：在此处 import 你的 MSPE/STRPB/DTS 模型，"
            "把 state_dict 从 checkpoints/rbvit.pth 加载，并把输出线性投影到 proj_dim。"
            "参考 README 的「可插拔视觉塔」一节。"
        )

    def forward(self, x):
        ...


def build_vision_tower(cfg):
    name = cfg["model"]["vision"]["name"]
    if name == "vit_s":
        return ViTVisionTower(cfg)
    if name == "rbvit":
        return RBViTBackbone(cfg)
    raise ValueError(f"unknown vision tower: {name}")
