"""Oscillator energies H_p(x_p). Each exposes Hp_star (buffer) and j12_nominal(x_p)."""

import torch
import torch.nn as nn

from .nets import Head


class Oscillator(nn.Module):
    def __init__(self, Hp_star, xp_eq=(0.0, 0.0)):
        super().__init__()
        self.register_buffer("Hp_star", torch.tensor(float(Hp_star)))
        self.register_buffer("xp_eq", torch.tensor(xp_eq, dtype=torch.float32))

    def j12_nominal(self, xp):
        return torch.ones_like(xp[:, :1])


class LearnedQuadratic(Oscillator):
    """H_p = 1/2 M_p ||e||^2,  M_p = softplus(NN(.)) + floor.
    mechanical=False: M_p(e), j12_nominal = 1.   mechanical=True: M_p(e_0) only, j12_nominal = 1/M_p,
    so that j12 dH_p/de_1 = e_1 exactly (kinematic row)."""

    def __init__(
        self,
        Hp_star,
        xp_eq=(0.0, 0.0),
        scale=(1.0, 1.0),
        h_dim=64,
        depth=2,
        floor=0.0,
        init=None,
        mechanical=False,
        const=False,
    ):
        super().__init__(Hp_star, xp_eq)
        self.mechanical = mechanical
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.head = Head(1 if mechanical else 2, 1, h_dim, depth, positive=True, floor=floor, const=const)
        self.head.init(**(init or {}))

    def M_p(self, xp):
        en = (xp - self.xp_eq) / self.scale
        return self.head(en[:, :1] if self.mechanical else en)

    def forward(self, xp):
        return 0.5 * self.M_p(xp) * ((xp - self.xp_eq) ** 2).sum(1, keepdim=True)

    def j12_nominal(self, xp):
        return 1.0 / self.M_p(xp) if self.mechanical else torch.ones_like(xp[:, :1])


class Radial(Oscillator):
    """H_p = ||x_p - x_p,eq||  (induction motor: Phi = ||psi|| - beta*)."""

    def forward(self, xp):
        return (xp - self.xp_eq).norm(dim=1, keepdim=True)
