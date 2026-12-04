"""配置读取小工具：支持 python 直接 import 而不依赖 yaml 库（沙盒无 yaml 也能跑 demo）。

若环境有 pyyaml，优先用 yaml；否则吃一个 fallback 的简易 parser（只够读本工程扁平+两层配置）。
"""
import os
import re
import json


def _simple_load(path):
    """极简 yaml-ish 解析：支持 `k: v`、`a.b: c` 与列表 `[1,2]`。仅用于 demo/toy。"""
    out: dict = {}
    cur = out
    stack = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = re.match(r"^(\s*)([^:#]+?)\s*:\s*(.*)$", line)
            if not m or not m.group(3) and ":" not in line:
                continue
            indent, key, val = len(m.group(1)) // 2, m.group(2).strip(), m.group(3).strip()
            # 标量类型推断
            if val.startswith("[") and val.endswith("]"):
                v = json.loads(val.replace("'", '"'))
            elif val.lower() in ("true", "false", "null"):
                v = {"true": True, "false": False, "null": None}[val.lower()]
            else:
                try:
                    v = int(val)
                except ValueError:
                    try:
                        v = float(val)
                    except ValueError:
                        v = val.strip("\"'")
            # 缩进层级（demo 配置只用 0/1 级，够用）
            out[key] = v
    return out


def load_cfg(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    try:
        import yaml  # noqa
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        return _simple_load(path)
