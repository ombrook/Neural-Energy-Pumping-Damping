"""Figure 1 (cartpole) with the control input saturated, |u| <= u_max, in every simulation.

    python scripts/fig1_cartpole.py configs/fig1_cartpole.yaml [--set input_clip.u_max=5 checkpoint=final]

Same yaml and panels as cartpole_plotting.py. The only change is in the dynamics:
    xdot = f(x) + g(x) clip(u, -u_max, u_max)        (u = the cart-acceleration input of the 2-state model)
applied to every NEPD rollout and, with input_clip.analytic: true, to the analytical controller. Panel (c) shows the
applied (clipped) input. The matching residual eta is a property of the controller and does not change.
Clipped simulations use their own cache folder (figure_cache/umax<value>).
Also prints how large the *requested* input got on the panel-(d) trajectories.
"""

import sys

import cartpole_plotting as base
import numpy as np

ANALYTIC = True


def saturated_loop(cl, u_max):
    """ClosedLoop with the input clipped inside the dynamics; step() returns the applied (clipped) u."""
    import torch

    from nepd.closed_loop import bmv

    class SatLoop(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cl, self.plant, self.ctrl, self.u_max = cl, cl.plant, cl.ctrl, float(u_max)

        def step(self, x):
            st = self.cl.step(x)  # controller as usual: requested u, eta, ...
            u = st.u.clamp(-self.u_max, self.u_max)
            dxdt = (self.plant.f(x) + bmv(self.plant.g(x), u)).clamp(-self.cl.dx_max, self.cl.dx_max)
            return st._replace(dxdt=dxdt, u=u)

        def forward(self, t, x):
            return self.step(x).dxdt

    return SatLoop()


class NepdClip(base.Nepd):
    """cartpole_plotting.Nepd with the closed loop replaced by its saturated version (when u_max is set)"""

    u_max = None

    def __init__(self, ckpt_path, device="cpu"):
        super().__init__(ckpt_path, device)
        self.cl_free = self.cl
        if self.u_max is not None:
            self.cl = saturated_loop(self.cl, self.u_max)

    def u_requested(self, X, chunk=4096):
        """input the controller asks for (before clipping) at states X (N, 2)"""
        torch, out = self.torch, []
        for i in range(0, len(X), chunk):
            xc = torch.tensor(np.asarray(X[i : i + chunk], dtype=float), dtype=torch.float32, device=self.device)
            with torch.enable_grad():
                out.append(self.cl_free.step(xc.requires_grad_(True)).u.detach().cpu().numpy())
        return np.concatenate(out).astype(float)[:, 0]


_analytic_u = base.analytic_u


def analytic_u_clipped(theta, omega, theta_star, g1, g2):
    u = _analytic_u(theta, omega, theta_star, g1, g2)
    return u if (NepdClip.u_max is None or not ANALYTIC) else float(np.clip(u, -NepdClip.u_max, NepdClip.u_max))


_panel_d_data = base.panel_d_data


def panel_d_data(model, cfg, ck_path):
    t, ics, X = _panel_d_data(model, cfg, ck_path)
    if NepdClip.u_max is not None and hasattr(model, "u_requested"):
        ur = np.abs(model.u_requested(X.reshape(-1, 2))).reshape(X.shape[:2])  # (T+1, B)
        with np.errstate(invalid="ignore"):
            over = ur > NepdClip.u_max
            mx = np.nanmax(ur, 0)
        print(
            f"[clip] panel (d): requested |u| exceeds {NepdClip.u_max:g} "
            f"on {int(over.any(0).sum())}/{X.shape[1]} trajectories "
            f"({100 * over.mean():.2f}% of all samples); largest requested |u| = {np.nanmax(mx):.3g}, "
            f"median over trajectories of max requested |u| = {np.nanmedian(mx):.3g}"
        )
    return t, ics, X


def main(argv=None):
    global ANALYTIC
    argv = list(sys.argv[1:] if argv is None else argv)
    cfg = base.load_cfg(argv)
    ic = cfg.get("input_clip") or {}
    NepdClip.u_max = None if ic.get("u_max") is None else float(ic["u_max"])
    ANALYTIC = bool(ic.get("analytic", True))
    extra = []
    if NepdClip.u_max is not None:
        tag = f"umax{NepdClip.u_max:g}"
        extra = [f"cache_dir={cfg.get('cache_dir', 'figure_cache')}/{tag}"]
        print(f"[clip] |u| <= {NepdClip.u_max:g} in every simulation (analytical controller clipped too: {ANALYTIC})")
    else:
        print("[clip] input_clip.u_max is null: no saturation (same as cartpole_plotting.py)")
    if extra:
        argv = argv + extra if "--set" in argv else argv + ["--set"] + extra
    base.Nepd, base.analytic_u, base.panel_d_data = NepdClip, analytic_u_clipped, panel_d_data
    base.main(argv)


if __name__ == "__main__":
    main()
