"""Induction motor, Yi et al. (2020) Sec. 5.  x = (psi_1, psi_2, omega), u = stator currents (2).
psi_i' = -R psi_i -/+ omega psi_j + R u_i,  omega' = psi_1 u_2 - psi_2 u_1."""

import torch

from ..closed_loop import Plant


class InductionMotor(Plant):
    n, state_names = 3, ("psi_1", "psi_2", "omega")

    def __init__(self, R_res=1.0, omega_star=5.0):
        super().__init__()
        self.R, self.omega_star = R_res, omega_star
        self.x_eq = [0.0, 0.0, omega_star]

    def f(self, x):
        p1, p2, w = x.split(1, 1)
        return torch.cat([-self.R * p1 - w * p2, -self.R * p2 + w * p1, torch.zeros_like(w)], 1)

    def g(self, x):
        p1, p2, _ = x.split(1, 1)
        R, z = torch.full_like(p1, self.R), torch.zeros_like(p1)
        return torch.stack([torch.cat([R, z], 1), torch.cat([z, R], 1), torch.cat([-p2, p1], 1)], 1)

    def g_perp(self, x):
        p1, p2, _ = x.split(1, 1)
        row = torch.cat([p2, -p1, torch.full_like(p1, self.R)], 1)
        return (row / row.norm(dim=1, keepdim=True))[:, None, :]

    def sample_ic(self, B, ic, osc):
        """psi0 ~ U(-psi_max, psi_max)^2, omega0 ~ omega* + U(-omega_dev, omega_dev)."""
        dev = osc.Hp_star.device
        psi = (2 * torch.rand(B, 2, device=dev) - 1) * ic["psi_max"]
        w = self.omega_star + (2 * torch.rand(B, 1, device=dev) - 1) * ic["omega_dev"]
        return torch.cat([psi, w], 1)

    def eval_ic(self, osc):
        return osc.Hp_star.new_tensor([[0.5, 0.5, self.omega_star - 1.5]])
