#!/usr/bin/env python3
"""Describe an unknown radar modulation family without numerical CV parameters.

This module intentionally does not estimate center frequency, bandwidth, pulse
width, slope, or hopping interval. It only asks for/returns a category-level
candidate: UNKNOWN, an informational description, and a nearest known family.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAMILY_ALIASES = {
    "LFM": "LFM-like",
    "BPSK": "PSK-like",
    "QPSK": "PSK-like",
    "PSK": "PSK-like",
    "FA": "frequency-hopping-like",
    "FS": "frequency-stepped-like",
    "FSK": "FSK-like",
    "NS": "normal-single-frequency-like",
    "GWN": "gaussian-white-noise-like",
    "SC": "polyphase-coded-like",
    "MFW": "step-chirp-like",
}


def nearest_family(nearest_class):
    cls = str(nearest_class).strip().upper()
    return FAMILY_ALIASES.get(cls, f"{cls}-like")


def fallback_description(nearest_class):
    cls = str(nearest_class).strip().upper()
    family = nearest_family(cls)
    return f"疑似未训练的{family}调制子类，图像形态与已知类别 {cls} 的调制族较接近。"


def generate_description(nearest_class, model=None, tokenizer=None, device=None, prompt=None):
    """Optionally use MiniMind text/vision branch; never returns parameter numbers."""
    family = nearest_family(nearest_class)
    base_prompt = prompt or (
        "请只用类别级文字描述以下未知雷达调制："
        "不要猜中心频率、带宽、脉宽、斜率或跳频数值。"
        f"它与已知类别 {nearest_class} 接近，疑似调制族是 {family}。"
        "请输出一句自然语言描述。"
    )

    if model is not None and tokenizer is not None:
        try:
            import torch
            messages = [{"role": "user", "content": base_prompt}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device or "cpu")
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                                     eos_token_id=tokenizer.eos_token_id,
                                     pad_token_id=tokenizer.pad_token_id)
            output = tokenizer.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            numeric = re.compile(r"(?:\d+(?:\.\d+)?)")
            if output.strip():
                # Remove accidental numeric guesses while preserving the family description.
                output = numeric.sub("约", output).strip()
                if len(output) > 180:
                    output = output[:180]
                return output
        except Exception:
            pass
    return fallback_description(nearest_class)


def describe_unknown(nearest_class, model=None, tokenizer=None, device=None):
    description = generate_description(nearest_class, model, tokenizer, device)
    result = {
        "type": "UNKNOWN",
        "desc": description,
        "nearest": nearest_family(nearest_class),
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nearest", required=True)
    ap.add_argument("--prompt", default=None)
    args = ap.parse_args()
    print(json.dumps(describe_unknown(args.nearest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

