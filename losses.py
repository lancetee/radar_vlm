"""联合损失。

loss = λ_itc · InfoNCE(图, 正文本)   ← 让「看图」对齐「语义」
     + λ_itg · CE(生成判据, 目标句)  ← 让模型「给理由」
     + 门控惩罚：生成时若图文相似度过低仍强行解码，加一个软约束
                 （可选，默认关，避免和两个头抢梯度）

阶段策略（train.py 里实现）：
  epoch < freeze_epochs : 只训 ITC（视觉塔也冻结更稳）
  epoch >= freeze_epochs: 联合 ITC + ITG
"""
import torch
import torch.nn.functional as F

from .models.projector import clip_loss


def itc_loss(v_feat, t_feat, logit_scale, cls_ids=None):
    """v_feat/t_feat 已是投影后的单位向量。"""
    return clip_loss(v_feat, t_feat, logit_scale, labels=cls_ids)


def itg_loss(logits, tgt_ids, tgt_mask):
    """只对在 tgt_mask 内的 token 算 CE，忽略 pad。"""
    V = logits.shape[-1]
    loss = F.cross_entropy(logits.reshape(-1, V), tgt_ids.reshape(-1),
                          reduction="none")
    loss = loss.reshape_as(tgt_mask).masked_fill(~tgt_mask, 0.0)
    denom = tgt_mask.sum() + 1e-8
    return loss.sum() / denom


class JointLoss:
    def __init__(self, cfg):
        lc = cfg["train"]["loss"]
        self.w_itc = lc["itc"]
        self.w_itg = lc["itg"]
        self.tau = lc["temperature"]

    def __call__(self, v, t_pos, t_neg, decoder_logits, tgt, tgt_mask,
                 logit_scale, cls_ids=None, step_itc_only=False):
        stats = {}
        if self.w_itc > 0:
            lp = itc_loss(v, t_pos, logit_scale, cls_ids)
            # 难负样本：额外把 (v, t_neg) 拉远 —— 用负向对比实现
            neg_sim = (F.normalize(v, dim=-1) @ F.normalize(t_neg, dim=-1).T)
            ln = F.logsigmoid(-neg_sim.diag()).mean()   # 对角线必须不相似
            stats["itc"] = lp
            stats["itc_hardneg"] = -ln
            loss = self.w_itc * (lp - 0.5 * ln)
        else:
            loss = 0.0
            stats["itc"] = loss.new_tensor(0.0)
            stats["itc_hardneg"] = loss.new_tensor(0.0)

        if (not step_itc_only) and self.w_itg > 0 and decoder_logits is not None:
            lg = itg_loss(decoder_logits, tgt, tgt_mask)
            stats["itg"] = lg
            loss = loss + self.w_itg * lg
        else:
            stats["itg"] = loss.new_tensor(0.0) if isinstance(loss, torch.Tensor) else 0.0

        stats["total"] = loss if isinstance(loss, torch.Tensor) else loss.new_tensor(loss)
        return stats
