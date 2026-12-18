"""Shared helpers for the paper figures and the Floquet analysis (any state dimension).

Uses only this repo API:
    nepd.build.load(path, device) -> (_, ctrl, cl, ck)
    nepd.closed_loop.rollout(cl, x0, dt, steps, None, grad=False) -> (T+1, B, n)
    cl.step(x).u
Gain retuning sets attributes on the controller (e.g. ctrl.pump_scale for R_pp). The attribute names are given in the
yaml (scale_attrs), so an R_ll scale only needs the matching attribute in controller.py.
"""

import contextlib
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ----------------------------------------------------------------------------- config helpers
def num(v):
    """float, or a string such as '0.3*pi' / '-pi'."""
    if isinstance(v, str):
        return float(eval(v, {"__builtins__": {}}, {"pi": math.pi}))
    return float(v)


def nums(seq):
    return [num(v) for v in seq]


def rpath(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


from fig_config import load_cfg, rel  # noqa: E402,F401  (config + defaults file + --set overrides)


def resolve_checkpoint(cfg):
    if cfg.get("checkpoint_path"):
        p = rpath(cfg["checkpoint_path"])
    else:
        ck = cfg["checkpoint"]
        tag = f"ep{int(ck):05d}" if str(ck).isdigit() else str(ck)
        p = rpath(cfg.get("runs_dir", "runs")) / cfg["run"] / f"{tag}.pth"
    if not p.exists():
        avail = sorted(x.name for x in p.parent.glob("*.pth")) if p.parent.exists() else []
        raise FileNotFoundError(f"{p} not found. Available there: {avail or 'nothing'}")
    return p


# ----------------------------------------------------------------------------- NEPD wrapper
class Nepd:
    """Trained NEPD checkpoint, any state dimension. All torch use is confined to this class.

    scale_attrs maps a short key ('p', 'l', ...) to a controller attribute name that multiplies a damping block,
    e.g. {'p': 'pump_scale', 'l': 'rll_scale'}. simulate(..., scales={'p': 2.0}) sets it for that call only.
    double=True runs the model in float64 (recommended for the Floquet finite differences).
    """

    def __init__(self, ckpt_path, device="cpu", scale_attrs=None, double=False):
        import torch

        if double:
            torch.set_default_dtype(torch.float64)  # so tensors created inside the controller are float64 too
        from nepd.build import load
        from nepd.closed_loop import rollout

        self.torch, self._rollout, self.device = torch, rollout, device
        _, self.ctrl, self.cl, self.ck = load(str(ckpt_path), device)
        self.dtype = torch.float64 if double else torch.float32
        if double:
            self.cl.double()
            self.ctrl.double()
        self.cl.eval()
        self.cfg, self.epoch = self.ck["cfg"], self.ck.get("epoch")
        self.scale_attrs = dict(scale_attrs or {"p": "pump_scale"})

    @contextlib.contextmanager
    def scaled(self, scales):
        """temporarily set damping scales, e.g. {'p': 2.0, 'l': 1.0}; restores the old values afterwards"""
        scales = dict(scales or {})
        old = {}
        try:
            for key, val in scales.items():
                attr = self.scale_attrs.get(key)
                if attr is None or not hasattr(self.ctrl, attr):
                    if abs(float(val) - 1.0) < 1e-12:
                        continue
                    raise RuntimeError(
                        f"scale '{key}'={val} requested but the controller has no attribute "
                        f"'{attr}'. Add it to controller.py next to pump_scale (multiply the corresponding damping "
                        f"block by it), or fix scale_attrs in the yaml."
                    )
                old[attr] = getattr(self.ctrl, attr)
                setattr(self.ctrl, attr, float(val))
            yield
        finally:
            for attr, val in old.items():
                setattr(self.ctrl, attr, val)

    def simulate(self, x0, t_max=None, dt=0.01, scales=None, with_u=False, steps=None):
        """x0 (B,n) -> t (T+1,), X (T+1,B,n), u (T+1,B,m) or None. Fixed-step RK4 from the repo's rollout.
        Give either t_max or steps (steps with dt = T/steps hits a time T exactly)."""
        torch = self.torch
        x0 = np.atleast_2d(np.asarray(x0, dtype=float))
        steps = int(steps) if steps is not None else int(round(t_max / dt))
        x0t = torch.tensor(x0, dtype=self.dtype, device=self.device)
        with self.scaled(scales):
            st = self._rollout(self.cl, x0t, dt, steps, None, grad=False)  # (T+1, B, n)
            u = None
            if with_u:
                with torch.enable_grad():
                    out = self.cl.step(st.reshape(-1, st.shape[-1]).clone())
                u = out.u.detach().reshape(st.shape[0], st.shape[1], -1).cpu().numpy().astype(float)
        return np.arange(steps + 1) * dt, st.detach().cpu().numpy().astype(float), u

    def step_attrs(self, X, names, scales=None):
        """evaluate cl.step at states X (N,n) and return {name: (N,k) array or None} for the requested attributes"""
        torch = self.torch
        with self.scaled(scales), torch.enable_grad():
            out = self.cl.step(torch.tensor(np.atleast_2d(X), dtype=self.dtype, device=self.device))
        res = {}
        for nm in names:
            v = getattr(out, nm, None) if nm else None
            res[nm] = None if v is None else v.detach().reshape(len(np.atleast_2d(X)), -1).cpu().numpy().astype(float)
        return res

    def residual(self, X, scales=None):
        """matching residual eta at states X (N,n), if the closed-loop step exposes it (attribute 'eta');
        returns (N, n-m) array or None"""
        torch = self.torch
        with self.scaled(scales), torch.enable_grad():
            out = self.cl.step(torch.tensor(np.atleast_2d(X), dtype=self.dtype, device=self.device))
        eta = getattr(out, "eta", None)
        if eta is None:
            return None
        return eta.detach().reshape(len(np.atleast_2d(X)), -1).cpu().numpy().astype(float)
