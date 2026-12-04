"""判据生成评测（对应论文 4.5/4.7）。

指标（论文里建议双轨报）：
  1) 句级「形态命中」：生成句里是否出现该类的标志性形态词（如"分段线性扫频"/"台阶"）。
     ——这是可自动算的硬指标，避免 BLEU 在中文短句上失真。
  2) 拒识准确率：对「低图文相似度 / 混入噪声图」样本，模型应输出拒识而非胡编。
  3) 样例打印：方便你直接挑图放论文。

criterion-mode 参数：
  morpho  : 只看形态词命中（默认，推荐）
  token   : teacher-forced token-acc（训练期指标，已含在 val_gen_tok_acc）
"""
import os
import argparse

import torch
import torch.amp

from config_utils import load_cfg
from data.dataset import make_loaders, WhitespaceTokenizer
from models.vision import build_vision_tower
from models.text import TextTower
from models.projector import ProjectionHead
from models.decoder import CriterionDecoder
import torch as _t
from data.prompts import KB, CLASS_NAMES

# 每个类的「形态关键词」：生成句里出现任一个即判形态命中
MORPHO_KEYS = {
    "NS": ["水平亮线", "单一频率", "频率恒定"],
    "LFM": ["倾斜亮带", "线性扫", "斜率恒定"],
    "BPSK": ["相位跳变", "码元切换", "毛刺"],
    "FA": ["随机跳变", "垂直短竖", "驻留极短"],
    "FSK": ["离散频点", "方波式", "周期性切换"],
    "FS": ["台阶", "等间隔抬升", "每级内频率恒定"],
    "SC": ["分段线性", "锯齿状", "段间载频跳变", "段内"],
    "GWN": ["颗粒状", "云雾", "无稳定亮线", "随机铺开"],
}


def morpho_hit(gen_text, cls):
    keys = MORPHO_KEYS.get(cls, [])
    return any(k in gen_text for k in keys)


@torch.no_grad()
def run(cfg, ckpt_path, split="test", n_examples=8, gate_tau=0.25, toy=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg["train"]["amp"], torch.float32)
    tok = WhitespaceTokenizer()
    _, _, test_dl, idx2cls = make_loaders(cfg, tok, toy=toy)

    vision = build_vision_tower(cfg).to(device)
    text = TextTower(cfg, tokenizer=tok).to(device)
    proj = ProjectionHead(cfg["model"]["vision"]["proj_dim"],
                         cfg["model"]["vision"]["proj_dim"]).to(device)
    decoder = CriterionDecoder(
        vocab_size=text.vocab_size,
        dim=cfg["model"]["decoder"]["hidden_dim"],
        layers=cfg["model"]["decoder"]["num_layers"],
        heads=cfg["model"]["decoder"]["num_heads"],
        max_len=cfg["model"]["decoder"]["max_gen_len"],
    ).to(device)

    sd = torch.load(ckpt_path, map_location=device)
    vision.load_state_dict(sd["vision"])
    text.load_state_dict(sd["text"])
    proj.load_state_dict(sd["proj"])
    decoder.load_state_dict(sd["decoder"])

    vision.eval(); text.eval(); proj.eval(); decoder.eval()
    inv = {v: k for k, v in idx2cls.items()} if isinstance(idx2cls, dict) else None
    inv = {i: c for i, c in enumerate(CLASS_NAMES)} if inv is None else inv

    hits, tot = 0, 0
    reject_right, reject_tot = 0, 0
    printed = 0
    scale = proj.logit_scale.exp().clamp(1e-2, 100)

    for batch in test_dl:
        imgs = batch["image"].to(device)
        tpos_ids = batch["text_pos"].to(device)
        tpos_m = batch["text_pos_mask"].to(device)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            v = vision(imgs)
            tp = text(tpos_ids, tpos_m)
            vp, tp_p = proj(v, tp)
            sim = (vp @ tp_p.T).diag() * scale
        B = imgs.shape[0]
        for i in range(B):
            cls_id = int(batch["cls_id"][i])
            cls = inv[cls_id]
            ids, rejected = decoder.generate(vp[i:i+1].to(_t.float), bos_id, eos_id,
                                           gate_score=float(sim[i]), gate_tau=gate_tau)
            txt = " ".join(str(int(x)) for x in ids)
            ok = morpho_hit(txt, cls)
            hits += ok; tot += 1
            if float(sim[i]) < gate_tau:
                reject_tot += 1
                reject_right += rejected
            if printed < n_examples:
                print(f"[GT={cls} sim={float(sim[i]):.3f} reject={rejected} hit={ok}] {txt}")
                printed += 1
    print("\n===== 判据生成评测 =====")
    print(f"形态关键词命中率 : {hits}/{tot} = {hits/max(tot,1):.3f}")
    print(f"拒识触发次数     : {reject_tot}")
    if reject_tot:
        print(f"拒识时确实低相似度占比 : {reject_right}/{reject_tot} = {reject_right/max(reject_tot,1):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-examples", type=int, default=8)
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()
    cfg_path = os.path.join(args.run_dir, "config_snapshot.json")
    run(load_cfg(cfg_path), os.path.join(args.run_dir, "best.pt"),
        split=args.split, n_examples=args.n_examples, toy=args.toy)
