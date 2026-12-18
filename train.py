"""python train.py configs/train/cartpole.yaml [--set train.lr=1e-3 rollout.batch=16 train.wandb_mode=online ...]"""

import argparse

import yaml

from nepd.trainer import train

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.epochs=10")
a = p.parse_args()
with open(a.config) as fh:
    cfg = yaml.safe_load(fh)
for kv in a.set:
    key, val = kv.split("=", 1)
    *path, last = key.split(".")
    d = cfg
    for k in path:
        d = d.setdefault(k, {})
    d[last] = yaml.safe_load(val)
train(cfg)
