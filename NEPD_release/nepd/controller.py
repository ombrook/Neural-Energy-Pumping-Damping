"""NEPD controller: x -> (H_d, J_d, R_d) in partitioned port-Hamiltonian form, x = (x_p, x_l), x_p in R^2.

structure: free (original NEPD)
  H_l  = 1/2 sum_i m_i(e_l) e_li^2,                     R_ll = diag(r(e_l))
  J_pp = j12 [[0, 1], [-1, 0]], j12 = j12_nominal(x_p) * {1 + z (affine) | j12_sign * softplus(z)/ln2 (softplus)}
  J_pl = S V^T (S = unit tangent of the H_p level set, so grad(H_p)^T J_pl = 0),  J_ll learned skew

structure: mechanical (kinematic rows exact by construction; x_l = (rho, rho_dot) or empty)
  H_l  = 1/2 m_r(rho) rho^2 + 1/2 m_d(rho) rho_dot^2,  R_ll = diag(0, r_2(e_l))
  J_pp = j12_nominal(x_p) [[0, 1], [-1, 0]]  (theta' = omega exact),  J_pl = 0
  J_ll = [[0, 1/m_d], [-1/m_d, 0]]  (rho' = rho_dot exact)
  Requires pumping = kinematic. Only the dynamic (actuated) rows are left to approximate matching.

constant: list of heads (Rpp, J, Hl, Rll, or all) replaced by learnable constants -- the scalar-gain ablation.

Common: H_d = H_p + H_l, Phi = H_p - H_p*, R_pp = Phi Q(x) with Q from `pumping` (kinematic | isotropic | diagonal).
"""

import math
from collections import namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nets import Head

PH = namedtuple("PH", "H J R aux")


class NEPDController(nn.Module):
    def __init__(
        self,
        osc,
        x_eq,
        state_scale=None,
        h_dim=64,
        depth=2,
        pumping="diagonal",
        j12="affine",
        floors=None,
        init=None,
        structure="free",
        constant=(),
        j12_sign=1.0,
    ):
        super().__init__()
        n = len(x_eq)
        nl = n - 2
        self.osc, self.nl, self.pumping, self.j12 = osc, nl, pumping, j12
        self.j12_sign = float(j12_sign)  # sigma in j12 = sigma*softplus(z)/ln2 (softplus only)
        self.mech = structure == "mechanical"
        if self.mech:
            assert pumping == "kinematic" and nl in (0, 2), "mechanical needs kinematic pumping, x_l = (rho, rho_dot)"
        self.register_buffer("x_eq", torch.tensor(x_eq, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(state_scale or [1.0] * n, dtype=torch.float32))
        d = lambda k: depth.get(k, 2) if isinstance(depth, dict) else depth
        fl = {"Rpp": 0.0, "Rll": 0.0, "Hl": 1e-4, **(floors or {})}

        cst = lambda k: k in constant or "all" in constant
        self.heads = nn.ModuleDict(
            {"Rpp": Head(n, 2 if pumping == "diagonal" else 1, h_dim, d("Rpp"), True, fl["Rpp"], cst("Rpp"))}
        )
        if not self.mech:
            self.heads["J"] = Head(n, 1 + nl + nl * (nl - 1) // 2, h_dim, d("J"), const=cst("J"))
        if nl:
            self.heads["Hl"] = Head(1 if self.mech else nl, nl, h_dim, d("Hl"), True, fl["Hl"], cst("Hl"))
            self.heads["Rll"] = Head(nl, 1 if self.mech else nl, h_dim, d("Rll"), True, fl["Rll"], cst("Rll"))
        for k, head in self.heads.items():
            head.init(**(init or {}).get(k, {}))
        self.pump_scale, self.damp_scale = 1.0, 1.0  # post-training scaling of R_pp and R_ll (evaluation only)

    def forward(self, x):
        xp, xl = x[:, :2], x[:, 2:]
        xn = (x - self.x_eq) / self.scale

        Hp = self.osc(xp)
        Phi = Hp - self.osc.Hp_star
        k = self.heads["Rpp"](xn)
        q = {"kinematic": torch.cat([torch.zeros_like(k), k], 1), "isotropic": k.expand(-1, 2)}.get(self.pumping, k)
        R, H, aux = [self.pump_scale * q * Phi], Hp, dict(Hp=Hp, Phi=Phi, K_pp=k)

        nom = self.osc.j12_nominal(xp)
        if self.mech:
            j12 = nom
        else:
            jo = self.heads["J"](xn)
            z = jo[:, :1]
            j12 = nom * (1.0 + z if self.j12 == "affine" else self.j12_sign * F.softplus(z) / math.log(2.0))
        o = torch.zeros_like(j12)
        J = torch.stack([torch.cat([o, j12], 1), torch.cat([-j12, o], 1)], 1)

        if self.nl:
            nl, B = self.nl, x.shape[0]
            el = xl - self.x_eq[2:]
            eln = el / self.scale[2:]
            m = self.heads["Hl"](eln[:, :1] if self.mech else eln)
            Hl = 0.5 * (m * el**2).sum(1, keepdim=True)
            H = H + Hl
            if self.mech:
                r = torch.cat([torch.zeros_like(Hl), self.heads["Rll"](eln)], 1)
                Jpl = x.new_zeros(B, 2, nl)
                inv_md = 1.0 / m[:, 1]
                Jll = x.new_zeros(B, nl, nl)
                Jll[:, 0, 1], Jll[:, 1, 0] = inv_md, -inv_md
            else:
                r = self.heads["Rll"](eln)
                dHp = torch.autograd.grad(Hp.sum(), xp, create_graph=True)[0]
                S = torch.stack([-dHp[:, 1], dHp[:, 0]], 1) / dHp.norm(dim=1, keepdim=True).clamp(min=1e-6)
                Jpl = S[:, :, None] * jo[:, None, 1 : 1 + nl]
                Jll = x.new_zeros(B, nl, nl)
                iu = torch.triu_indices(nl, nl, 1)
                Jll[:, iu[0], iu[1]] = jo[:, 1 + nl :]
                Jll = Jll - Jll.mT
            R.append(self.damp_scale * r)
            J = torch.cat([torch.cat([J, Jpl], 2), torch.cat([-Jpl.mT, Jll], 2)], 1)
            aux.update(Hl=Hl, m=m, R_ll=r)
        return PH(H, J, torch.diag_embed(torch.cat(R, 1)), aux)
