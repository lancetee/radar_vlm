"""调制语义知识库：把「类别」翻译成带物理结构的文本。

这是第四章区别于「自然图像 CLIP 换皮」的关键：
  · definition      时频形态描述（视觉塔要对齐的目标）
  · key_params      可解析参数字典，训练时随机采样值域 → 海量弱监督图文对
  · confusion_with  易混淆对 → 难负样本，直接驱动对比学习

所有中文都会在 DataLoader 里按 tokenizer 编码；这里保留中英双语便于你写论文例句。
"""
import random
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

CLASS_NAMES = ["NS", "LFM", "BPSK", "FA", "FSK", "FS", "SC", "GWN"]

# 每个类别可采样的参数区间（按你论文信号模型口径，可自行校准）
PARAM_RANGES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "NS":   {"fc": (2e9, 10e9), "bw": (0.0, 1e6), "Tp_us": (5, 200)},
    "LFM":  {"fc": (2e9, 10e9), "bw": (5e6, 200e6), "mu_MHz_us": (0.1, 20.0), "Tp_us": (5, 200)},
    "BPSK": {"fc": (2e9, 10e9), "baud_kbps": (10, 5000), "Tp_us": (5, 200)},
    "FA":   {"fc_lo": (2e9, 6e9), "fc_hi": (6e9, 10e9), "hop_us": (0.2, 5.0), "Tp_us": (5, 200)},
    "FSK":  {"fc": (2e9, 10e9), "f_dev_khz": (50, 5000), "sym_us": (0.5, 10.0), "M": (2, 4)},
    "FS":   {"fc": (2e9, 10e9), "step_khz": (100, 20000), "n_steps": (4, 64), "Tp_us": (10, 500)},
    "SC":   {"fc": (2e9, 10e9), "step_khz": (100, 20000), "mu_MHz_us": (0.1, 10.0), "n_steps": (4, 32)},
    "GWN":  {"bw": (10e6, 500e6)},
}


@dataclass
class ModalityPrompt:
    cls: str
    definition_zh: str
    definition_en: str
    tfi_morphology: str           # 时频图上「该长什么样」——对比学习的锚
    key_params: List[str]
    confusion_with: List[str] = field(default_factory=list)
    anti_pattern: str = ""        # 判据生成时用来区分混淆对的描述


KB: Dict[str, ModalityPrompt] = {
    "NS": ModalityPrompt(
        "NS", "未调制单频信号", "unmodulated continuous-wave tone",
        "时频图上是一条平行于时间轴、宽度恒定的水平亮线，能量集中在单一频率",
        ["fc", "bw", "Tp_us"], ["LFM"],
        anti_pattern="无频率扫描斜率，整段频率恒定不变"),
    "LFM": ModalityPrompt(
        "LFM", "线性调频信号", "linear frequency modulation",
        "时频图上是一条连续、斜率恒定的倾斜亮带，频率随时间线性扫过带宽",
        ["fc", "bw", "mu_MHz_us", "Tp_us"], ["SC", "FS"],
        anti_pattern="扫描斜率连续且全程无载频跳变台阶"),
    "BPSK": ModalityPrompt(
        "BPSK", "二相编码信号", "binary phase shift keying",
        "时频图上频率基本持平，但在码元切换时刻出现密集的瞬时相位跳变导致的能量毛刺",
        ["fc", "baud_kbps", "Tp_us"], ["FSK"],
        anti_pattern="频率不跳变，只在时间轴出现离散相位突变纹理"),
    "FA": ModalityPrompt(
        "FA", "频率捷变信号", "frequency agile hopping",
        "时频图上呈离散、随机跳变的垂直短竖线段，跳变间隔远短于脉宽",
        ["fc_lo", "fc_hi", "hop_us", "Tp_us"], ["FSK", "FS"],
        anti_pattern="跳变无规律且跳间驻留极短，不像分段的台阶"),
    "FSK": ModalityPrompt(
        "FSK", "频移键控信号", "frequency shift keying",
        "时频图上在几个离散频点之间按符号周期做方波式跳变，跳变沿整齐",
        ["fc", "f_dev_khz", "sym_us", "M"], ["FA", "FS"],
        anti_pattern="仅在有限个频点间周期性切换，非宽带连续扫描"),
    "FS": ModalityPrompt(
        "FS", "频率步进信号", "frequency stepping",
        "时频图上是一级一级等间隔抬升（或下降）的台阶，每级内频率恒定",
        ["fc", "step_khz", "n_steps", "Tp_us"], ["SC", "FA"],
        anti_pattern="每级台阶内频率完全平直，阶间载频等间隔跳变"),
    "SC": ModalityPrompt(
        "SC", "分段线性调频（步进 chirp）", "step chirp",
        "时频图上每一段都是小斜率的倾斜亮带，段与段之间载频跳变，呈锯齿状上升",
        ["fc", "step_khz", "mu_MHz_us", "n_steps"], ["LFM", "FS"],
        anti_pattern="段内存在线性扫描、段间有载频跳变台阶，兼具扫频与步进两层结构"),
    "GWN": ModalityPrompt(
        "GWN", "高斯白噪声类信号", "noise-like waveform",
        "时频图上呈满带宽的颗粒状云雾纹理，无稳定亮线、无周期结构",
        ["bw"], ["LFM"],
        anti_pattern="能量在整个带宽随机铺开，没有任何可追踪的条纹或台阶"),
}


def _fmt(v: float, unit: str) -> str:
    if abs(v) >= 1e9:
        return f"{v/1e9:.2f} GHz"
    if abs(v) >= 1e6:
        return f"{v/1e6:.2f} MHz"
    if abs(v) >= 1e3:
        return f"{v/1e3:.2f} k{unit}"
    return f"{v:.2f} {unit}"


def sample_params(cls: str) -> Dict[str, str]:
    """按区间随机采样一组可读参数字典（弱监督图文对的文本侧）。"""
    rng = PARAM_RANGES.get(cls, {})
    out: Dict[str, str] = {"cls": cls}
    for k, (lo, hi) in rng.items():
        v = random.uniform(lo, hi)
        if k in ("fc", "fc_lo", "fc_hi"):
            out[k] = _fmt(v, "Hz")
        elif k in ("bw", "f_dev_khz", "step_khz"):
            out[k] = _fmt(v, "Hz") if v >= 1e3 else f"{v:.1f} Hz"
        elif k == "mu_MHz_us":
            out[k] = f"{v:.2f} MHz/us"
        elif k == "baud_kbps":
            out[k] = f"{v:.0f} kBd"
        elif k == "hop_us":
            out[k] = f"{v:.2f} us"
        elif k == "sym_us":
            out[k] = f"{v:.2f} us"
        elif k == "Tp_us":
            out[k] = f"{v:.0f} us"
        elif k == "n_steps":
            out[k] = f"{int(v)}"
        elif k == "M":
            out[k] = f"{int(v)}FSK"
        else:
            out[k] = f"{v:.2f}"
    return out


def build_positive_prompt(cls: str, p: Dict[str, str] | None = None) -> str:
    """正样本文本：定义 + 时频形态 + 参数。这是对比学习的「锚句」。"""
    if p is None:
        p = sample_params(cls)
    kb = KB[cls]
    kv = "，".join(f"{k}={v}" for k, v in p.items() if k != "cls")
    return (f"该信号为{kb.definition_zh}（{kb.definition_en}）。"
            f"其{kb.tfi_morphology}。"
            f"关键参数：{kv}。")


def build_negative_prompt(cls: str, confuse_with: str,
                         p: Dict[str, str] | None = None) -> str:
    """难负样本：用混淆对的形态描述 + 本类参数，制造「看着像但不是」。

    这是让模型在 LFM/SC/FS 这类近邻类上真正拉开距离的关键。
    """
    kb = KB[cls]
    if p is None:
        p = sample_params(cls)
    kv = "，".join(f"{k}={v}" for k, v in p.items() if k != "cls")
    return (f"该信号看似{kb.definition_zh}，{kb.tfi_morphology}，"
            f"但关键区别是：{KB[confuse_with].anti_pattern}。"
            f"参数：{kv}。故不是{KB[confuse_with].definition_zh}。")


def criterion_sentence(cls: str, p: Dict[str, str] | None = None) -> str:
    """生成判据的目标句：训练时 ITG 解码头要输出这种「给理由」的话。"""
    if p is None:
        p = sample_params(cls)
    kb = KB[cls]
    return (f"判定为{kb.definition_zh}（{kb.definition_en}）。"
            f"依据：{kb.tfi_morphology}；{kb.anti_pattern}。"
            f"参数佐证：{p.get('fc','')}，{p.get('bw','')}。")


if __name__ == "__main__":
    for c in CLASS_NAMES:
        print("POS |", build_positive_prompt(c))
        if KB[c].confusion_with:
            print("NEG |", build_negative_prompt(c, KB[c].confusion_with[0]))
        print("GEN |", criterion_sentence(c), "\n")
