"""Plant interface, IDA-PBC closed loop and truncated-BPTT rollout.

r = F_d - f,  F_d = (J_d - R_d) grad H_d
u = (g^T g)^-1 g^T r          (least squares, no saturation)
eta = g_perp r                (g_perp rows orthonormal -> ||eta|| = ||xdot - F_d||)
xdot = f + g u = F_d - (I - g g^+) r
eta = eta_pump + eta_cons,  eta_pump = g_perp [-R_pp grad H_p; 0]  (price of pumping), eta_cons = the rest (avoidable)
"""

from collections import namedtuple

import torch
import torch.nn as nn
from torchdiffeq import odeint

Step = namedtuple("Step", "dxdt eta u ph dH")


def bmv(A, v):
    return (A @ v[..., None]).squeeze(-1)


class Plant(nn.Module):
    """Control-affine plant xdot = f(x) + g(x) u.  Subclasses set n, state_names, x_eq and implement f, g, g_perp,
    sample_ic(B, ic_cfg, osc) and eval_ic(osc)."""

    n, state_names = None, None

    def f(self, x):
        raise NotImplementedError

    def g(self, x):
        raise NotImplementedError

    def g_perp(self, x):
        raise NotImplementedError


class ClosedLoop(nn.Module):
    def __init__(self, plant, ctrl, dx_max=1e4):
        super().__init__()
        self.plant, self.ctrl, self.dx_max = plant, ctrl, dx_max

    def step(self, x):
        if not x.requires_grad:
            x = x.requires_grad_(True)
        ph = self.ctrl(x)
        dH = torch.autograd.grad(ph.H.sum(), x, create_graph=True)[0]
        f, G = self.plant.f(x), self.plant.g(x)
        r = bmv(ph.J - ph.R, dH) - f
        # u = torch.linalg.solve(G.mT @ G, G.mT @ r[..., None]).squeeze(-1)

        if G.shape[-1] == 1:  # single input (cartpole): GᵀG is a scalar
            Gv = G[..., 0]  # (B, n)
            u = ((Gv * r).sum(-1) / (Gv * Gv).sum(-1)).unsqueeze(-1)  # (B, 1)
        else:  # multi-input plants (e.g. induction motor): unchanged
            u = torch.linalg.solve(G.mT @ G, G.mT @ r[..., None]).squeeze(-1)

        dxdt = (f + bmv(G, u)).clamp(-self.dx_max, self.dx_max)  # numerical guard only
        return Step(dxdt, bmv(self.plant.g_perp(x), r), u, ph, dH)

    def forward(self, t, x):
        return self.step(x).dxdt


def eta_split(cl, x, st):
    """(eta_pump, eta_cons) for a Step st evaluated at x."""
    pf = torch.zeros_like(st.dH)
    pf[:, :2] = -bmv(st.ph.R[:, :2, :2], st.dH[:, :2])
    pump = bmv(cl.plant.g_perp(x), pf)
    return pump, st.eta - pump


def rollout(cl, x0, dt, steps, seg_steps=None, grad=True):
    """RK4 rollout, (steps+1, B, n). Gradient path truncated every seg_steps steps (None -> full BPTT)."""
    seg, out, left = seg_steps or steps, [], steps
    if not grad:
        seg = min(seg, 50)  # no gradient needed: free each segment's autograd graph
    x = x0.detach().requires_grad_(True)
    while left > 0:
        k = min(seg, left)
        ts = torch.arange(k + 1, device=x.device, dtype=x.dtype) * dt
        with torch.enable_grad():
            xs = odeint(cl, x, ts, method="rk4", options={"step_size": dt})
        left -= k
        xs = xs if grad else xs.detach()
        out.append(xs if left == 0 else xs[:-1])
        x = xs[-1].detach().requires_grad_(True)
    return torch.cat(out, 0)
