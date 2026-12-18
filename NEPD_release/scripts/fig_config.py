"""Load a figure config: the short config, merged over the defaults file it names, then --set overrides.

    python scripts/<figure script>.py configs/fig1_cartpole.yaml [--set panel_d.n=32 checkpoint=final]

A figure config may name a file of defaults (plot styling, labels, rarely changed numerical settings):

    defaults: defaults/fig1_cartpole.yaml      # relative to the config's own folder

Keys in the config override the defaults; nested sections are merged key by key, lists are replaced whole.
"""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def merge(base, over):
    """dict `over` merged recursively onto dict `base` (key order of `base` kept, new keys appended)"""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_cfg(path):
    path = Path(path)
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    if cfg.get("defaults"):
        cfg = merge(read_cfg(path.parent / cfg.pop("defaults")), cfg)
    cfg.pop("defaults", None)
    return cfg


def load_cfg(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. panel_d.n=32 checkpoint=final")
    a = ap.parse_args(argv)
    cfg = read_cfg(a.config)
    for kv in a.set:
        key, val = kv.split("=", 1)
        *path, last = key.split(".")
        d = cfg
        for k in path:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    return cfg


def rel(p):
    """path relative to the repository root when inside it (keeps machine-specific paths out of saved results)"""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)
