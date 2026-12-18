"""Inverted pendulum on a cart, cart (pivot) acceleration as input -- Yi et al. (2020) Sec. 6.1, Eq. (33):
theta'' = sin(theta) - cos(theta) u,  x = (theta, omega), no regulated partition."""

import math

import torch

from ..closed_loop import Plant


class CartPole(Plant):
    n, state_names = 2, ("theta", "omega")

    def __init__(self):
        super().__init__()
        self.x_eq = [0.0, 0.0]

    def f(self, x):
        return torch.cat([x[:, 1:2], torch.sin(x[:, 0:1])], 1)

    def g(self, x):
        return torch.cat([torch.zeros_like(x[:, :1]), -torch.cos(x[:, :1])], 1)[:, :, None]

    def g_perp(self, x):
        return x.new_tensor([[1.0, 0.0]]).expand(x.shape[0], 1, 2)

    def sample_ic(self, B, ic, osc):
        """theta0 = +/- U(lo, hi), omega0 = 0."""
        lo, hi = ic["theta_range"]
        th = lo + (hi - lo) * torch.rand(B, 1, device=osc.Hp_star.device)
        th = th * (2.0 * (torch.rand_like(th) > 0.5) - 1.0)
        return torch.cat([th, torch.zeros_like(th)], 1)

    def eval_ic(self, osc):
        return osc.Hp_star.new_tensor([[0.2 * math.pi, 0.0]])
