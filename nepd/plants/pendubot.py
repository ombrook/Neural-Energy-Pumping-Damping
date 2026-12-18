"""Pendubot under the VHC q_a = phi0 + k (theta - theta0) + rho, in chi = (theta, omega, rho, rho_dot).
All physical and VHC parameters are defined ONCE, in the PendubotSpec presets below.

M(theta) = [[p2, p2 + p3 cos th], [p2 + p3 cos th, p1 + p2 + 2 p3 cos th]]  (rows: unactuated theta, actuated q_a)
Reduced dynamics (rho = 0): alpha(th) th'' + k^2 p3 sin(th) th'^2 + gamma(th) = 0,  alpha = p2 + k (p2 + p3 cos th)
H_p = mu(th) omega^2 + 2 G(th),  mu = (|alpha(th0)| / |alpha(th)|)^(2k),  G(th) = int_th0^th gamma mu / alpha
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..closed_loop import Plant
from ..energies import Oscillator


@dataclass(frozen=True)
class PendubotSpec:
    p1: float
    p2: float
    p3: float
    p4: float
    p5: float
    phi0: float
    theta0: float
    k: float
    amp: float  # target orbit half-amplitude in theta -> defines H_p* and the period
    g: float = 9.81

    def __post_init__(self):
        assert self.p1 * self.p2 > self.p3**2, "det M(theta) must be > 0"
        th = np.linspace(self.theta0 - self.amp, self.theta0 + self.amp, 2001)
        a = self.alpha(th)
        assert np.all(a > 0) or np.all(a < 0), "alpha(theta) changes sign on the orbit (singular reduced dynamics)"

    # formulas shared by numpy (L=np) and torch (L=torch)
    def alpha(self, th, L=np):
        return self.p2 + self.k * (self.p2 + self.p3 * L.cos(th))

    def gamma(self, th, L=np):
        return self.g * self.p5 * L.cos(th + self.phi0 + self.k * (th - self.theta0))

    def mu(self, th, L=np):
        return (abs(self.alpha(self.theta0)) / L.abs(self.alpha(th, L))) ** (2.0 * self.k)

    def period(self, dt=1e-4, t_max=20.0):
        """Period of the target orbit: RK4 on the reduced dynamics from the turning point (theta0 + amp, 0)."""
        f = lambda z: np.array(
            [z[1], -(self.k**2 * self.p3 * math.sin(z[0]) * z[1] ** 2 + self.gamma(z[0])) / self.alpha(z[0])]
        )
        z, t = np.array([self.theta0 + self.amp, 0.0]), 0.0
        while t < t_max:
            k1 = f(z)
            k2 = f(z + dt / 2 * k1)
            k3 = f(z + dt / 2 * k2)
            k4 = f(z + dt * k3)
            zn = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if t > 10 * dt and z[1] > 0 >= zn[1]:
                return t + dt * z[1] / (z[1] - zn[1])
            z, t = zn, t + dt
        raise RuntimeError("no closed orbit found")


LAB_DOWNUP = PendubotSpec(
    p1=0.026181,
    p2=0.00159807,
    p3=0.00309039,
    p4=0.090288,
    p5=0.00908937,
    phi0=-math.pi / 2,
    theta0=math.pi,
    k=-1.5,
    amp=0.4,
)
# Freidovich et al. (2008), Case 1.  amp: TODO confirm the orbit amplitude you want to use.
FREIDOVICH_C1 = PendubotSpec(
    p1=0.0799, p2=0.0244, p3=0.0295, p4=0.42126, p5=0.1063, phi0=-math.pi / 2, theta0=0.0, k=0.5, amp=0.5
)
PRESETS = {"LAB_DOWNUP": LAB_DOWNUP, "FREIDOVICH_C1": FREIDOVICH_C1}


class VHCEnergy(Oscillator):
    """Analytic reduced-dynamics energy; G by Simpson quadrature. j12_nominal = 1/(2 mu) makes theta' = omega exact."""

    def __init__(self, spec, n_quad=40):
        super().__init__(0.0, (spec.theta0, 0.0))
        self.spec = spec
        t = torch.linspace(0.0, 1.0, n_quad + 1, dtype=torch.float64)
        w = torch.ones(n_quad + 1, dtype=torch.float64)
        w[1:-1:2], w[2:-1:2] = 4.0, 2.0
        self.register_buffer("_t", t)
        self.register_buffer("_w", w / (3.0 * n_quad))
        tp = torch.tensor([[spec.theta0 + spec.amp, 0.0]], dtype=torch.float64)
        self.Hp_star.fill_(self.forward(tp).item())
        self._t, self._w = self._t.float(), self._w.float()

    def forward(self, xp):
        s, th, om = self.spec, xp[:, :1], xp[:, 1:2]
        d = th - s.theta0
        nodes = s.theta0 + d * self._t.view(1, -1)
        G = d * (s.gamma(nodes, torch) / s.alpha(nodes, torch) * s.mu(nodes, torch) * self._w).sum(1, keepdim=True)
        return s.mu(th, torch) * om**2 + 2.0 * G

    def j12_nominal(self, xp):
        return 0.5 / self.spec.mu(xp[:, :1], torch)


class PendubotVHC(Plant):
    n, state_names = 4, ("theta", "omega", "rho", "rho_dot")

    def __init__(self, preset="LAB_DOWNUP"):
        super().__init__()
        self.spec = PRESETS[preset]
        self.x_eq = [self.spec.theta0, 0.0, 0.0, 0.0]

    def _M(self, th):
        s, c = self.spec, torch.cos(th)
        M11, M12, M22 = torch.full_like(th, s.p2), s.p2 + s.p3 * c, s.p1 + s.p2 + 2.0 * s.p3 * c
        return M11, M12, M22, M11 * M22 - M12**2

    def f(self, x):
        s = self.spec
        th, om, rho, rd = x.split(1, 1)
        M11, M12, M22, det = self._M(th)
        qa, va = s.phi0 + s.k * (th - s.theta0) + rho, s.k * om + rd
        sn = torch.sin(th)
        H1 = s.p3 * sn * va**2 + s.g * s.p5 * torch.cos(qa + th)
        H2 = -s.p3 * sn * (om**2 + 2.0 * om * va) + s.g * s.p4 * torch.cos(qa) + s.g * s.p5 * torch.cos(qa + th)
        a_u = (-M22 * H1 + M12 * H2) / det
        a_a = (M12 * H1 - M11 * H2) / det
        return torch.cat([om, a_u, rd, a_a - s.k * a_u], 1)

    def g(self, x):
        th = x[:, :1]
        _, M12, _, det = self._M(th)
        z = torch.zeros_like(th)
        return torch.cat([z, -M12 / det, z, self.spec.alpha(th, torch) / det], 1)[:, :, None]

    def g_perp(self, x):
        th = x[:, :1]
        _, M12, _, _ = self._M(th)
        a = self.spec.alpha(th, torch)
        nrm = torch.sqrt(a**2 + M12**2)
        z, o = torch.zeros_like(th), torch.ones_like(th)
        rows = [torch.cat([o, z, z, z], 1), torch.cat([z, z, o, z], 1), torch.cat([z, a / nrm, z, M12 / nrm], 1)]
        return torch.stack(rows, 1)

    def sample_ic(self, B, ic, osc):
        """Energy E = ratio * H_p*, ratio ~ U(e_ratio); theta about theta0; omega from inverting H_p;
        rho, rho_dot uniform."""
        s, dev = self.spec, osc.Hp_star.device
        U = lambda lo, hi: lo + (hi - lo) * torch.rand(B, 1, device=dev)
        th = s.theta0 + U(-1, 1) * ic["theta_frac"] * s.amp
        twoG = osc(torch.cat([th, torch.zeros_like(th)], 1))
        E = torch.maximum(U(*ic["e_ratio"]) * osc.Hp_star, twoG + 0.05 * osc.Hp_star)
        om = torch.sign(U(-1, 1)) * torch.sqrt(((E - twoG) / s.mu(th, torch)).clamp(min=1e-6))
        return torch.cat([th, om, U(-1, 1) * ic["rho_max"], U(-1, 1) * ic["rho_dot_max"]], 1)

    def eval_ic(self, osc):
        s = self.spec
        return osc.Hp_star.new_tensor([[s.theta0 + s.amp - 0.1, float(osc.Hp_star.sqrt()), 0.05, -1.5]])
