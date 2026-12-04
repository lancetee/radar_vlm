"""TFI 数据集 + 图文对比/生成样本构造。

支持两种数据来源：
  1) 真实：tfi_dir 下放图片，label_csv 三列 fname,class,snr_db
  2) toy：demo_toy.py 生成随机灰度图 + 伪标签，用于链路冒烟

每个训练样本返回：
  image           : (1, H, W) float32 ∈ [0,1]
  text_pos_ids    : 正文本 token ids
  text_neg_ids    : 难负样本 token ids（同 batch 内再做一个 in-batch 负）
  tgt_criterion   : 判据句 token ids（ITG 目标）
  cls_id, snr
"""
import os
import csv
import random
import numpy as np
from PIL import Image

from .prompts import KB, CLASS_NAMES, build_positive_prompt, build_negative_prompt, criterion_sentence

_TORCH = None
_Dataset = None
_DataLoader = None
_Subset = None


def _torch():
    global _TORCH, _Dataset, _DataLoader, _Subset
    if _TORCH is None:
        try:
            import torch  # noqa
            from torch.utils.data import Dataset, DataLoader, Subset
            _TORCH, _Dataset, _DataLoader, _Subset = torch, Dataset, DataLoader, Subset
        except Exception:
            _TORCH = _Dataset = _DataLoader = _Subset = None
    return _TORCH, _Dataset, _DataLoader, _Subset


def _load_image(path: str, size: int, channels: int) -> np.ndarray:
    if path.endswith(".npy"):
        arr = np.load(path)
    else:
        arr = np.asarray(Image.open(path).convert("L" if channels == 1 else "RGB"))
    # 归一化到 [0,1]，TFI 通常 0 背景、热区高值
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.max() > arr.min():
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    if channels == 1:
        return arr[None, ...]  # (1, H, W)
    return arr.transpose(2, 0, 1)  # (3, H, W)


class TFIDataset:
    def __init__(self, cfg, tokenizer, split="train", toy=False):
        torch, Dataset, _, _ = _torch()
        if Dataset is not None:
            Dataset.__init__(self)
        self.cfg, self.tok, self.split, self.toy = cfg, tokenizer, split, toy
        self.cfg = cfg
        self.tok = tokenizer
        self.split = split
        self.toy = toy
        self.size = cfg["data"]["img_size"]
        self.channels = cfg["data"]["in_channels"]
        self.snr_key = cfg["data"]["snr_key"]

        if toy:
            self.samples = self._make_toy()
        else:
            self.samples = self._load_real()

        self.class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}
        # 每个类别的索引，用于难负样本采样
        self.by_cls: dict[int, list[int]] = {}
        for i, s in enumerate(self.samples):
            self.by_cls.setdefault(s["cls_id"], []).append(i)

    # ---------------- 数据装配 ----------------
    def _make_toy(self):
        rng = np.random.default_rng(0)
        out = []
        for i in range(2000):
            c = CLASS_NAMES[i % len(CLASS_NAMES)]
            img = rng.uniform(0, 1, size=(self.size, self.size)).astype(np.float32)
            # 造一点"类别痕迹"：水平亮线 / 斜线 / 噪声，仅用于冒烟，不具物理意义
            if c == "NS":
                img[self.size // 2, :] += 0.6
            if c == "LFM":
                img += np.linspace(0, 0.6, self.size)[:, None]
            if c == "GWN":
                img += rng.normal(0, 0.25, img.shape)
            img = np.clip(img, 0, 1)[None, ...]
            out.append({"fname": f"toy_{i:05d}", "cls": c, "cls_id": CLASS_NAMES.index(c),
                       "snr": rng.uniform(-10, 10), "img": img, "is_toy": True})
        return out

    def _load_real(self):
        base = self.cfg["data"]["tfi_dir"]
        rows = []
        with open(self.cfg["data"]["label_csv"], newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
        # 固定划分：按 fname hash，保证 train/val/test 不泄漏
        out = []
        for r in rows:
            cls = r["class"].strip().upper()
            if cls not in self.class_to_idx:
                continue
            out.append({
                "fname": r["fname"].strip(),
                "path": os.path.join(base, r["fname"]),
                "cls": cls,
                "cls_id": self.class_to_idx[cls],
                "snr": float(r.get(self.snr_key, 0.0)),
                "is_toy": False,
            })
        out = self._split(out)
        return out

    def _split(self, samples):
        vr, tr = self.cfg["data"]["val_ratio"], self.cfg["data"]["test_ratio"]
        by_cls = {}
        for i, s in enumerate(samples):
            by_cls.setdefault(s["cls"], []).append(i)
        keep = []
        rng = random.Random(self.cfg["data"]["seed"])
        for c, idxs in by_cls.items():
            idxs = rng.sample(idxs, len(idxs))
            n = len(idxs)
            n_test = int(n * tr)
            n_val = int(n * vr)
            if self.split == "train":
                keep += idxs[n_test + n_val:]
            elif self.split == "val":
                keep += idxs[n_test:n_test + n_val]
            else:
                keep += idxs[:n_test]
        return [samples[i] for i in keep]

    # ---------------- 采样 ----------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        torch, _, _, _ = _torch()
        s = self.samples[i]
        if s.get("is_toy"):
            img = s["img"].astype(np.float32)
        else:
            img = _load_image(s["path"], self.size, self.channels).astype(np.float32)
        if torch is not None:
            img = torch.from_numpy(img).float()

        pos_txt = build_positive_prompt(s["cls"])
        # 难负：从混淆对里挑一个同类别"看着像"的负样本文本
        confuse = KB[s["cls"]].confusion_with
        if confuse:
            neg_cls = random.choice(confuse)
            neg_txt = build_negative_prompt(s["cls"], neg_cls)
        else:
            neg_txt = build_positive_prompt(random.choice([c for c in CLASS_NAMES if c != s["cls"]]))

        tgt = criterion_sentence(s["cls"])

        return {
            "image": img,
            "text_pos": self.tok.encode(pos_txt),
            "text_neg": self.tok.encode(neg_txt),
            "tgt_criterion": self.tok.encode(tgt),
            "cls_id": s["cls_id"],
            "snr": s["snr"],
            "fname": s["fname"],
        }


# ---------------- tokenizer：一个足够用的轻量桩 ----------------
class WhitespaceTokenizer:
    """真实实验请用 HuggingFace tokenizer；这里保证无依赖可冒烟，
    并把 vocab_size 暴露给 text tower / decoder。"""

    def __init__(self, vocab_size=8192):
        self.vocab_size = vocab_size
        self._pad, self._bos, self._eos = 0, 1, 2
        self._next = 3
        self._cache: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        ids = [self._bos]
        for tok in text.replace("，", " , ").replace("（", " ( ").replace("）", " ) ").split():
            if tok not in self._cache:
                if self._next >= self.vocab_size:
                    self._cache[tok] = (self._next - 1) % (self.vocab_size - 3) + 3
                else:
                    self._cache[tok] = self._next
                    self._next += 1
            ids.append(self._cache[tok])
        ids.append(self._eos)
        return ids

    @property
    def pad_id(self):
        return self._pad

    @property
    def bos_id(self):
        return self._bos

    @property
    def eos_id(self):
        return self._eos


def collate(cfg, tokenizer):
    max_text = cfg["model"]["text"]["max_len"]

    def _pad(seqs):
        out = []
        masks = []
        for ids in seqs:
            ids = ids[:max_text]
            pad = max_text - len(ids)
            out.append(ids + [tokenizer.pad_id] * pad)
            masks.append([1] * len(ids) + [0] * pad)
        return out, masks   # 延迟转 tensor，demo 无 torch 时也能跑

    def fn(batch):
        # 若环境有 torch，转成张量；否则保持 list（demo_toy 只校验结构）
        imgs = [b["image"] for b in batch]
        tp, tpm = _pad([b["text_pos"] for b in batch])
        tn, tnm = _pad([b["text_neg"] for b in batch])
        tg, tgm = _pad([b["tgt_criterion"] for b in batch])
        cls_id = [b["cls_id"] for b in batch]
        snr = [b["snr"] for b in batch]
        try:
            import torch  # noqa
            HAVE_T = True
        except Exception:
            HAVE_T = False
        if HAVE_T:
            tp, tpm = torch.tensor(tp, dtype=torch.long), torch.tensor(tpm, dtype=torch.bool)
            tn, tnm = torch.tensor(tn, dtype=torch.long), torch.tensor(tnm, dtype=torch.bool)
            tg, tgm = torch.tensor(tg, dtype=torch.long), torch.tensor(tgm, dtype=torch.bool)
            imgs = torch.stack(imgs)
            cls_id = torch.tensor(cls_id, dtype=torch.long)
            snr = torch.tensor(snr, dtype=torch.float)
        return {
            "image": imgs, "text_pos": tp, "text_pos_mask": tpm,
            "text_neg": tn, "text_neg_mask": tnm,
            "tgt": tg, "tgt_mask": tgm,
            "cls_id": cls_id, "snr": snr,
        }
    return fn


def make_loaders(cfg, tokenizer, toy=False):
    _, _, DataLoader, _ = _torch()
    common = dict(cfg=cfg, tokenizer=tokenizer)
    train = TFIDataset(**common, split="train", toy=toy)
    val = TFIDataset(**common, split="val", toy=toy)
    test = TFIDataset(**common, split="test", toy=toy)
    fn = collate(cfg, tokenizer)
    bs = cfg["train"]["batch_per_gpu"]
    if DataLoader is None:
        class _L:
            def __init__(self, ds, bs, shuf):
                self.ds, self.shuf = ds, shuf; self.bs = bs
            def __iter__(self):
                import random
                self.order = list(range(len(self.ds)))
                if self.shuf: random.shuffle(self.order)
                self.i = 0; return self
            def __next__(self):
                if self.i >= len(self.ds): raise StopIteration
                e = self.ds[self.order[self.i]]; self.i += 1; return e
            def __len__(self): return len(self.ds)
        return (_L(train, bs, True), _L(val, bs, False), _L(test, bs, False), train.idx_to_class)
    return (DataLoader(train, batch_size=bs, shuffle=True, num_workers=0, collate_fn=fn, drop_last=True),
            DataLoader(val, batch_size=bs, shuffle=False, num_workers=0, collate_fn=fn),
            DataLoader(test, batch_size=bs, shuffle=False, num_workers=0, collate_fn=fn),
            train.idx_to_class)
