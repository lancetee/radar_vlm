"""RadarMod-CLIP 训练入口。

流程：
  1) 建双塔（视觉 / 文本）+ 投影 + 判据解码头
  2) stage 0（epoch < freeze_epochs）：冻结视觉塔，只暖 ITC + 投影 + 文本塔
  3) stage 1：联合 ITC + ITG，视觉塔解冻（若配置允许）
  4) 每 epoch 在 val 上算 i2t/t2i top-1 与生成 token-acc，存 best.pt

用法：
  torchrun --nproc_per_node=1 train.py --config configs/default.yaml --output runs/exp0
"""
import os
import json
import argparse
import time
from datetime import datetime

import torch
import torch.amp

from config_utils import load_cfg
from data.dataset import make_loaders, WhitespaceTokenizer
from models.vision import build_vision_tower
from models.text import TextTower
from models.projector import ProjectionHead
from models.decoder import CriterionDecoder
from losses import JointLoss


def build_optim(models, cfg, epoch0=False):
    ps = []
    for m in models:
        ps += list(m.parameters())
    opt = torch.optim.AdamW(ps, lr=cfg["train"]["lr"],
                           weight_decay=cfg["train"]["weight_decay"])
    total = cfg["train"]["epochs"]
    warm = cfg["train"]["warmup_epochs"]

    def lr_lambda(e):
        if e < warm:
            return (e + 1) / max(warm, 1)
        return 0.5 * (1 + torch.cos(torch.pi * (e - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


@torch.no_grad()
def evaluate(vision, text, proj, decoder, loader, device, tokenizer, gate_tau, amp_dtype):
    vision.eval(); text.eval(); proj.eval(); decoder.eval()
    i2t_hit, t2i_hit, n = 0, 0, 0
    gen_tok_acc, gen_n = 0, 0
    scale = proj.logit_scale.exp().clamp(1e-2, 100)
    bos = getattr(tokenizer, "bos_id", 1)
    eos = getattr(tokenizer, "eos_id", 2)

    for batch in loader:
        imgs = batch["image"].to(device)
        tpos_ids, tpos_m = batch["text_pos"].to(device), batch["text_pos_mask"].to(device)
        tgt, tgt_m = batch["tgt_criterion"].to(device), batch["tgt_mask"].to(device)
        B = imgs.shape[0]
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            v = vision(imgs)
            t = text(tpos_ids, tpos_m)
            v_p, t_p = proj(v, t)
            sim = (v_p @ t_p.T) * scale
        # i2t: 图找对应文本（对角线为正）
        i2t_hit += (sim.argmax(dim=1) == torch.arange(B, device=device)).sum().item()
        t2i_hit += (sim.T.argmax(dim=1) == torch.arange(B, device=device)).sum().item()
        n += B
        # 生成：teacher-forced token 准确率
        if decoder is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = decoder(tgt[:, :-1], tgt_m[:, :-1], v.detach())
            pred = logits.argmax(dim=-1)
            m = tgt_m[:, 1:]
            gen_tok_acc += ((pred == tgt[:, 1:]) * m).sum().item()
            gen_n += m.sum().item()

    return {
        "i2t_top1": i2t_hit / max(n, 1),
        "t2i_top1": t2i_hit / max(n, 1),
        "gen_tok_acc": gen_tok_acc / max(gen_n, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--output", default="runs/exp0")
    ap.add_argument("--toy", action="store_true", help="无真实数据时跑随机 TFI 冒烟")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "config_snapshot.json"), "w") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_mode = cfg["train"]["amp"]
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp_mode, torch.float32)

    # tokenizer：hf 可用就用 hf；否则 tiny（toy 模式）
    tok = WhitespaceTokenizer(vocab_size=8192)
    use_hf = (cfg["model"]["text"]["name"] == "distilbert") and (not args.toy)
    if use_hf:
        try:
            from transformers import DistilBertTokenizerFast  # noqa
            tok = None  # TextTower 内部自己建 hf tokenizer
        except Exception:
            use_hf = False
            print("[warn] hf 不可用，改用 tiny tokenizer（仅冒烟）")

    train_dl, val_dl, test_dl, idx2cls = make_loaders(cfg, tok, toy=args.toy)

    vision = build_vision_tower(cfg).to(device)
    text = TextTower(cfg, tokenizer=tok if tok is not None else None).to(device)
    proj = ProjectionHead(cfg["model"]["vision"]["proj_dim"],
                         cfg["model"]["vision"]["proj_dim"],
                         temp=cfg["train"]["loss"]["temperature"]).to(device)

    decoder = None
    if cfg["train"]["loss"]["itg"] > 0:
        vsz = text.vocab_size
        decoder = CriterionDecoder(
            vocab_size=vsz,
            dim=cfg["model"]["decoder"]["hidden_dim"],
            layers=cfg["model"]["decoder"]["num_layers"],
            heads=cfg["model"]["decoder"]["num_heads"],
            max_len=cfg["model"]["decoder"]["max_gen_len"],
        ).to(device)

    jl = JointLoss(cfg)
    models = [vision, text, proj] + ([decoder] if decoder else [])
    opt, sched = build_optim(models, cfg)

    freeze_epochs = cfg["model"]["vision"]["freeze_epochs"]
    best = 0.0
    history = []

    for epoch in range(cfg["train"]["epochs"]):
        vision.train(); text.train(); proj.train()
        if decoder: decoder.train()
        itc_only = epoch < freeze_epochs
        if itc_only:
            for p in vision.parameters():
                p.requires_grad_(False)
        else:
            if cfg["model"]["vision"].get("grad_ckpt", False):
                pass
            for p in vision.parameters():
                p.requires_grad_(True)

        running = {}
        t0 = time.time()
        for step, batch in enumerate(train_dl):
            imgs = batch["image"].to(device)
            cls_ids = batch["cls_id"].to(device)
            tgt, tgt_m = batch["tgt_criterion"].to(device), batch["tgt_mask"].to(device)

            # 文本编码：hf 路径用字符串更省事，这里统一走 token 张量（hf 也支持）
            tpos_ids, tpos_m = batch["text_pos"].to(device), batch["text_pos_mask"].to(device)
            tneg_ids, tneg_m = batch["text_neg"].to(device), batch["text_neg_mask"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                v = vision(imgs)
                tp = text(tpos_ids, tpos_m)
                tn = text(tneg_ids, tneg_m)
                v_p, tp_p = proj(v, tp)
                dlogits = None
                if decoder is not None and not itc_only:
                    dlogits = decoder(tgt[:, :-1], tgt_m[:, :-1], v)
                st = jl(v_p, tp_p, tn if False else tp_p, dlogits,
                       tgt[:, 1:], tgt_m[:, 1:], proj.logit_scale,
                       cls_ids=cls_ids, step_itc_only=itc_only)

            loss = st["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for m in models for p in m.parameters()], 5.0)
            opt.step()

            for k, vv in st.items():
                running[k] = running.get(k, 0.0) + (vv.item() if torch.is_tensor(vv) else vv)
        sched.step()

        vmetrics = evaluate(vision, text, proj, decoder, val_dl, device,
                           text.tokenizer if hasattr(text, "tokenizer") else tok,
                           cfg["model"]["decoder"]["gate_tau"], amp_dtype)
        ep = {k: v / len(train_dl) for k, v in running.items()}
        ep.update({f"val_{k}": v for k, v in vmetrics.items()})
        ep["epoch"] = epoch
        ep["lr"] = opt.param_groups[0]["lr"]
        ep["stage"] = "itc_only" if itc_only else "joint"
        history.append(ep)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ep={epoch:03d} "
              f"stage={ep['stage']} " + " ".join(f"{k}={v:.4f}" for k, v in ep.items()
                                                if isinstance(v, float)))

        score = vmetrics["i2t_top1"] + vmetrics["gen_tok_acc"]
        if score > best:
            best = score
            torch.save({
                "vision": vision.state_dict(), "text": text.state_dict(),
                "proj": proj.state_dict(),
                "decoder": decoder.state_dict() if decoder else None,
                "config": cfg, "idx2cls": idx2cls,
            }, os.path.join(args.output, "best.pt"))
        torch.save(history, os.path.join(args.output, "history.pt"))

    print("done. best joint score =", best)


if __name__ == "__main__":
    main()
