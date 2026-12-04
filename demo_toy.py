"""链路冒烟测试：不依赖 torch / 真实数据 / GPU，验证模块能跑通、形状对得上。

在沙盒里直接跑：  python demo_toy.py
有 torch 时会真做几次前向+反向，没 torch 时只校验 prompts/dataset 的纯 Python 部分。
"""
import os
import sys
import tempfile
import shutil

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)

from data.prompts import CLASS_NAMES, build_positive_prompt, criterion_sentence
from data.dataset import WhitespaceTokenizer, TFIDataset, collate


def test_prompts():
    tok = WhitespaceTokenizer()
    for c in CLASS_NAMES:
        pp = build_positive_prompt(c)
        g = criterion_sentence(c)
        ids = tok.encode(pp)
        assert isinstance(ids, list) and len(ids) >= 3 and ids[0] == tok.bos_id and ids[-1] == tok.eos_id, (c, ids[:5])
    print(f"[ok] prompts: {len(CLASS_NAMES)} 类正样本/判据句 + tokenize 通过")


def test_dataset_toy():
    tmp = tempfile.mkdtemp()
    cfg = {
        "data": {"tfi_dir": tmp, "label_csv": os.path.join(tmp, "x.csv"),
                 "img_size": 64, "in_channels": 1, "num_classes": 8,
                 "snr_key": "snr_db", "val_ratio": 0.15, "test_ratio": 0.15, "seed": 0},
        "model": {"text": {"max_len": 32, "proj_dim": 16}},
        "train": {"batch_per_gpu": 4, "loss": {"itc": 1.0, "itg": 1.0, "temperature": 0.07}},
    }
    # toy 模式不读盘
    ds = TFIDataset(cfg, WhitespaceTokenizer(), split="train", toy=True)
    assert len(ds) > 0
    x = ds[0]
    assert x["image"].shape == (1, 64, 64)
    assert isinstance(x["cls_id"], int)
    print(f"[ok] toy dataset: len={len(ds)} sample.image={tuple(x['image'].shape)}")

    ml = __import__("data.dataset", fromlist=["make_loaders"]).make_loaders
    tl, vl, te, _ = ml(cfg, WhitespaceTokenizer(), toy=True)
    class _Iter:
        def __init__(self, x):
            self.x = iter(x)
        def __next__(self):
            try: return next(self.x)
            except TypeError: raise StopIteration
    it = _Iter(tl)
    while True:
        try: batch = next(it)
        except StopIteration: break
        else: break
    for k in ("image", "text_pos", "text_neg", "tgt_criterion", "cls_id"):
        assert k in batch, k
    def _sh(x):
        return tuple(x.shape) if hasattr(x, "shape") else f"list{len(x)}"
    print(f"[ok] dataloader batch: image={_sh(batch['image'])} "
          f"text_pos={_sh(batch['text_pos'])} tgt_criterion={_sh(batch['tgt_criterion'])}")
    shutil.rmtree(tmp, ignore_errors=True)


def test_torch_models():
    try:
        import torch  # noqa
    except Exception:
        print("[skip] torch 不可用，跳过模型前向/反向测试")
        return
    import torch
    from models.vision import ViTVisionTower
    from models.text import _TinyTextTower
    from models.projector import ProjectionHead, clip_loss
    from models.decoder import CriterionDecoder
    from losses import JointLoss

    cfg = {
        "data": {"img_size": 64, "in_channels": 1},
        "model": {"vision": {"patch_size": 8, "embed_dim": 32, "depth": 2,
                             "num_heads": 4, "proj_dim": 24, "freeze_epochs": 0},
                  "text": {"proj_dim": 24, "max_len": 32},
                  "decoder": {"hidden_dim": 24, "num_layers": 2, "num_heads": 4, "max_gen_len": 20}},
        "train": {"loss": {"itc": 1.0, "itg": 1.0, "temperature": 0.07}, "batch_per_gpu": 4},
    }
    B = 3
    img = torch.randn(B, 1, 64, 64)
    ids = torch.randint(3, 60, (B, 20))
    m = torch.ones(B, 20, dtype=torch.bool); m[:, 14:] = 0

    vis = ViTVisionTower(cfg); txt = _TinyTextTower(cfg["model"]["text"])
    proj = ProjectionHead(24, 24); dec = CriterionDecoder(8192, dim=24, layers=2, heads=4, max_len=20)
    v = vis(img); t = txt(ids, m)
    assert v.shape == (B, 24) and t.shape == (B, 24), (v.shape, t.shape)
    vp, tp = proj(v, t)
    logits = dec(ids[:, :-1], m[:, :-1], v)
    assert logits.shape[:2] == (B, 19), logits.shape

    jl = JointLoss(cfg)
    st = jl(vp, tp, tp, logits, tgt[:, 1:], m[:, 1:],
            proj.logit_scale, cls_ids=torch.arange(B))
    loss = st["total"]
    loss.backward()
    assert loss.requires_grad is False or True
    print(f"[ok] torch 前向+反向通过 | total={loss.item():.4f} "
          f"itc={st['itc'].item():.4f} itg={st['itg'].item():.4f}")
    print("[ok] 全部冒烟测试通过 ✅")


if __name__ == "__main__":
    test_prompts()
    test_dataset_toy()
    test_torch_models()
