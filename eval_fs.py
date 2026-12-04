"""少样本 / 零样本评测（对应论文 4.4 节）。

做法（无需额外训练，纯检索式，最干净地证明「语义先验的泛化」）：
  · 把 test 集按类别取 K 张图做支持集（few-shot），其余做查询集。
  · 支持集图 → 视觉向量；每类用该类「参数化正文本」N_prompt 条 → 文本向量。
  · 查询图的类别 = argmax_c  sim( v_query, mean( t_support_c ) )。
  · 零样本：支持集文本直接用 prompts.KB 生成的语义句（不占用任何图像），
    即纯文本先验给的类别中心。

输出：每个 shot 数 × 每个 SNR 桶的 macro-F1 / ACC，可直接抄进论文表。
"""
import os
import json
import argparse

import torch
import numpy as np

from config_utils import load_cfg
from data.dataset import make_loaders, WhitespaceTokenizer
from models.vision import build_vision_tower
from models.text import TextTower
from models.projector import ProjectionHead
from data.prompts import KB, CLASS_NAMES, build_positive_prompt, sample_params


def _l2(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)


@torch.no_grad()
def encode_all(vision, text, proj, loader, device, tokenizer, amp_dtype):
    vision.eval(); text.eval(); proj.eval()
    feats, cls_ids, snrs = [], [], []
    for batch in loader:
        imgs = batch["image"].to(device)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            v = _l2(proj.v_proj(vision(imgs)))
        feats.append(v.cpu())
        cls_ids.append(batch["cls_id"])
        snrs.append(batch["snr"])
    return torch.cat(feats), torch.cat(cls_ids), torch.cat(snrs)


def class_center(text, proj, cls_name, n_prompts, tokenizer, device, amp_dtype):
    txts = [build_positive_prompt(cls_name, sample_params(cls_name)) for _ in range(n_prompts)]
    if hasattr(text, "_hf") and text._hf is not None:
        enc = text._hf_tok(txts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        ids = enc["input_ids"].to(device); m = enc["attention_mask"].to(device)
    else:
        toks = [tokenizer.encode(t)[:64] for t in txts]
        maxl = max(len(t) for t in toks)
        ids = torch.zeros(len(toks), maxl, dtype=torch.long)
        m = torch.zeros_like(ids)
        for i, t in enumerate(toks):
            ids[i, :len(t)] = torch.tensor(t, dtype=torch.long)
            m[i, :len(t)] = 1
        ids, m = ids.to(device), m.to(device)
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
        t = _l2(proj.t_proj(text(ids, m)))
    return t.mean(dim=0)   # (D,)


def macro_f1(pred, true, n_cls):
    f1s = []
    for c in range(n_cls):
        tp = ((pred == c) & (true == c)).sum()
        fp = ((pred == c) & (true != c)).sum()
        fn = ((pred != c) & (true == c)).sum()
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1s.append(2 * p * r / (p + r + 1e-8))
    return float(np.mean(f1s))


def run(cfg, ckpt_path, shots=(1, 5, 10), snr_bins=(-10, -6, 0, 10),
        n_prompts=8, toy=False, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
        cfg["train"]["amp"], torch.float32)
    tok = WhitespaceTokenizer()
    _, _, test_dl, idx2cls = make_loaders(cfg, tok, toy=toy)
    n_cls = cfg["data"]["num_classes"]

    vision = build_vision_tower(cfg).to(device)
    text = TextTower(cfg, tokenizer=tok).to(device)
    proj = ProjectionHead(cfg["model"]["vision"]["proj_dim"],
                         cfg["model"]["vision"]["proj_dim"]).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    vision.load_state_dict(sd["vision"]); text.load_state_dict(sd["text"]); proj.load_state_dict(sd["proj"])

    feats, cls_ids, snrs = encode_all(vision, text, proj, test_dl, device, tok, amp_dtype)
    # 统一为 torch 张量，便于 bool / 切片索引
    feats = torch.as_tensor(feats, device=device)
    cls_ids = torch.as_tensor(cls_ids, device=device).long()
    snrs = torch.as_tensor(snrs, device=device).float()

    # 预计算每类文本中心（= 零样本基线）
    centers = torch.stack([class_center(text, proj, c, n_prompts, tok, device, amp_dtype)
                           for c in CLASS_NAMES[:n_cls]])
    centers = _l2(centers)

    rows = []
    for K in shots:
        for lo, hi in zip(snr_bins[:-1], snr_bins[1:]):
            mask = (snrs >= lo) & (snrs < hi)
            if mask.sum() < n_cls * K:
                continue
            idx = torch.where(mask)[0]
            # 每类取 K 个支持样本（若不足则全取）
            sup_idx = []
            cls_ids_idx = cls_ids[idx]
            for c in range(n_cls):
                ci = idx[(cls_ids_idx == c).nonzero(as_tuple=True)[0]]
                sup_idx.append(ci[:K])
            if len(sup_idx) == 0:
                continue
            sup_idx = torch.cat(sup_idx)
            # 支持集中心：用「图向量」做 few-shot，用「文本中心」做 zero-shot
            img_center = _l2(feats[sup_idx]).reshape(n_cls, -1, feats.shape[-1]).mean(dim=1)
            qmask = mask.clone()
            qmask[sup_idx] = False
            qf = feats[qmask]; qt = cls_ids[qmask]

            # few-shot（图中心）
            sim_fs = qf @ img_center.T
            pred_fs = sim_fs.argmax(dim=1)
            # zero-shot（文本中心）
            sim_zs = qf @ centers.T
            pred_zs = sim_zs.argmax(dim=1)

            rows.append({
                "shot": K, "snr_lo": lo, "snr_hi": hi,
                "n_query": int(query.sum()),
                "fs_acc": float((pred_fs == qt).float().mean()),
                "fs_macro_f1": macro_f1(pred_fs, qt, n_cls),
                "zs_acc": float((pred_zs == qt).float().mean()),
                "zs_macro_f1": macro_f1(pred_zs, qt, n_cls),
            })
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config or os.path.join(args.run_dir, "config_snapshot.json"))
    rows = run(cfg, os.path.join(args.run_dir, "best.pt"), shots=args.shots, toy=args.toy)
    print(f"{'shot':>5} {'SNR':>10} {'n_q':>6} {'FS_acc':>8} {'FS_F1':>8} {'ZS_acc':>8} {'ZS_F1':>8}")
    for r in rows:
        print(f"{r['shot']:>5} {r['snr_lo']:>4}~{r['snr_hi']:<5} {r['n_query']:>6} "
              f"{r['fs_acc']:>8.3f} {r['fs_macro_f1']:>8.3f} "
              f"{r['zs_acc']:>8.3f} {r['zs_macro_f1']:>8.3f}")
    with open(os.path.join(args.run_dir, "fewshot.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
