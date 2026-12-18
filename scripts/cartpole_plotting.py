"""Cartpole figure (2x2) for the L4DC paper.

    python scripts/cartpole_plotting.py configs/fig1_cartpole.yaml [--set panel_d.n=32 checkpoint=final]

(a) learned H_p contours + one trajectory per controller      (b) Phi/|H_p*| vs time      (c) u vs time
(d) NEPD from edge ICs outside the training range (trajectories are cached to disk, see panel_d in the yaml).

Paths in the yaml are relative to the project root (the folder holding scripts/, nepd/, runs/, configs/).
Analytical controller: Yi et al. (2020), Prop. 6 (almost-global design), no network.
NEPD curves at different "pump_scale" reuse the same weights with R_pp multiplied after training.
"""

import contextlib
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from scipy.integrate import solve_ivp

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
        p = rpath(cfg["runs_dir"]) / cfg["run"] / f"{tag}.pth"
    if not p.exists():
        avail = sorted(x.name for x in p.parent.glob("*.pth")) if p.parent.exists() else []
        raise FileNotFoundError(
            f"{p} not found. Available there: {avail or 'nothing'} "
            "(epoch checkpoints need train.save_every in the training yaml)"
        )
    return p


# ----------------------------------------------------------------------------- NEPD (torch) wrapper
class Nepd:
    """Trained NEPD checkpoint. All torch use is confined to this class."""

    def __init__(self, ckpt_path, device="cpu"):
        import torch

        from nepd.build import load
        from nepd.closed_loop import rollout

        self.torch, self._rollout, self.device = torch, rollout, device
        _, self.ctrl, self.cl, self.ck = load(str(ckpt_path), device)
        self.cl.eval()
        self.cfg, self.epoch = self.ck["cfg"], self.ck.get("epoch")
        self.Hp_star = float(self.ctrl.osc.Hp_star)

    def Hp(self, theta, omega):
        """learned H_p on arrays of any (matching) shape"""
        torch = self.torch
        xp = torch.tensor(np.stack([np.ravel(theta), np.ravel(omega)], 1), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self.ctrl.osc(xp).squeeze(1).cpu().numpy().astype(float).reshape(np.shape(theta))

    def eta(self, X, chunk=4096):
        """matching residual eta = g_perp (F_d - f) at states X (N, n) -> (N, n_perp); independent of pump_scale"""
        torch, out = self.torch, []
        for i in range(0, len(X), chunk):
            xc = torch.tensor(np.asarray(X[i : i + chunk], dtype=float), dtype=torch.float32, device=self.device)
            with torch.enable_grad():
                out.append(self.cl.step(xc.requires_grad_(True)).eta.detach().cpu().numpy())
        return np.concatenate(out).astype(float)

    def simulate(self, x0, t_max, dt, pump_scale=1.0, with_u=False):
        """x0 (B,2) -> t (T+1,), X (T+1,B,2), u (T+1,B) or None. RK4, fixed step dt."""
        torch, ctrl = self.torch, self.ctrl
        has = hasattr(ctrl, "pump_scale")
        if not has and abs(pump_scale - 1.0) > 1e-12:
            raise RuntimeError(
                "this controller has no pump_scale attribute (controller_noPostMultiR.py?); "
                "use controller.py to evaluate R_pp x kappa"
            )
        steps = int(round(t_max / dt))
        x0t = torch.tensor(np.asarray(x0, dtype=float).reshape(-1, 2), dtype=torch.float32, device=self.device)
        if has:
            ctrl.pump_scale = float(pump_scale)
        try:
            st = self._rollout(self.cl, x0t, dt, steps, None, grad=False)  # (T+1, B, 2)
            u = None
            if with_u:
                with torch.enable_grad():
                    u = self.cl.step(st.reshape(-1, 2).clone()).u.detach().reshape(st.shape[0], st.shape[1])
                u = u.cpu().numpy().astype(float)
        finally:
            if has:
                ctrl.pump_scale = 1.0
        return np.arange(steps + 1) * dt, st.cpu().numpy().astype(float), u


# ----------------------------------------------------------------------------- analytical controller
def wrap_to_pi(theta):
    return np.pi - np.mod(np.pi - theta, 2 * np.pi)


def hp_analytic(theta, omega):
    return -((np.cos(theta) - 0.5) ** 2) + 0.5 * omega**2


def analytic_u(theta, omega, theta_star, g1, g2):
    """Yi et al. (2020) Prop. 6:  u = 2 sin(th) + omega P cos(th),  P = (3/2 cos th + omega^2/2 - 3/4) Q"""
    thw = wrap_to_pi(theta)
    Hs = -((np.cos(theta_star) - 0.5) ** 2)
    Q = g1 * (hp_analytic(thw, omega) - Hs) if abs(thw) < np.pi / 3 else g2
    P = (1.5 * np.cos(thw) + 0.5 * omega**2 - 0.75) * Q
    return 2 * np.sin(thw) + omega * P * np.cos(thw)


def sim_analytic(x0, t, theta_star, g1, g2):
    """-> X (T+1,2), u (T+1,), H_p (T+1,), H_p* ;  same plant: omega' = sin(th) - u cos(th)"""

    def rhs(_, x):
        return [x[1], np.sin(x[0]) - analytic_u(x[0], x[1], theta_star, g1, g2) * np.cos(x[0])]

    sol = solve_ivp(rhs, [t[0], t[-1]], x0, t_eval=t, method="RK45", rtol=1e-9, atol=1e-9, max_step=0.02)
    X = np.full((len(t), 2), np.nan)
    X[: sol.y.shape[1]] = sol.y.T
    u = np.array([analytic_u(a, b, theta_star, g1, g2) for a, b in X])
    return X, u, hp_analytic(wrap_to_pi(X[:, 0]), X[:, 1]), -((np.cos(theta_star) - 0.5) ** 2)


# ----------------------------------------------------------------------------- panel (d) trajectories
def edge_points(n, th, om):
    """n points equally spaced round the box. If the theta range is a full turn, theta = -pi and +pi are the same
    state, so the right-hand edge is skipped."""
    w, h = th[1] - th[0], om[1] - om[0]
    edges = [("b", w), ("r", h), ("t", w), ("l", h)]
    if abs(w - 2 * math.pi) < 1e-6:
        edges = [e for e in edges if e[0] != "r"]
    total = sum(length for _, length in edges)
    pts = []
    for s in (np.arange(n) + 0.5) * total / n:  # arc length round the box
        i = 0
        while s >= edges[i][1]:  # find the edge this point lies on; s becomes the distance along it
            s -= edges[i][1]
            i += 1
        point_on = {
            "b": (th[0] + s, om[0]),  # bottom: left to right
            "r": (th[1], om[0] + s),  # right: bottom to top
            "t": (th[1] - s, om[1]),  # top: right to left
            "l": (th[0], om[1] - s),  # left: top to bottom
        }
        pts.append(point_on[edges[i][0]])
    return np.array(pts).reshape(-1, 2)


def inner_ics(model, n, fracs):
    """n points inside the target orbit (H_p < H_p*): rings at the given fractions of the orbit radius along rays"""
    if n <= 0:
        return np.zeros((0, 2))
    per, pts, r = int(math.ceil(n / len(fracs))), [], np.linspace(0.0, 6.0, 1200)
    for j, f in enumerate(fracs):
        for i in range(per):
            if len(pts) >= n:
                break
            phi = 2 * math.pi * (i + 0.5 * j + 0.25) / per  # offset rings; stays off the omega = 0 axis
            d = np.array([math.cos(phi), math.sin(phi)])
            h = model.Hp(r * d[0], r * d[1])
            k = int(np.argmax(h >= model.Hp_star))
            pts.append(f * (r[k] if h[k] >= model.Hp_star else r[-1]) * d)
    return np.array(pts)


def make_ics(model, n, n_inner, fracs, th, om, mode, seed):
    if mode == "random":
        r = np.random.default_rng(seed)
        outer = np.stack([r.uniform(*th, n), r.uniform(*om, n)], 1)
    else:
        outer = edge_points(n, th, om)
    return np.concatenate([outer, inner_ics(model, n_inner, fracs)], 0)


def panel_d_data(model, cfg, ck_path):
    sd = cfg["panel_d"]
    th, om = nums(sd["region"]["theta"]), nums(sd["region"]["omega"])
    n, mode, seed = int(sd["n"]), sd.get("mode", "perimeter"), int(sd.get("seed", 0))
    n_in, fracs = int(sd.get("n_inner", 0)), [float(f) for f in sd.get("inner_fracs", [0.35, 0.7])]
    t_max, dt, kappa = num(sd["t_max"]), num(cfg["sim"]["dt"]), float(sd.get("pump_scale", 1.0))
    stat = ck_path.stat()
    key = dict(
        ckpt=str(ck_path.resolve()),
        size=stat.st_size,
        mtime=stat.st_mtime_ns,
        th=th,
        om=om,
        n=n,
        n_in=n_in,
        fracs=fracs,
        ver=2,
        mode=mode,
        seed=seed,
        t_max=t_max,
        dt=dt,
        kappa=kappa,
    )
    h = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
    f = rpath(cfg["cache_dir"]) / f"panel_d_{ck_path.stem}_n{n}+{n_in}_{h}.npz"
    if sd.get("use_cache", True) and not sd.get("resimulate", False) and f.exists():
        z = np.load(f)
        print(f"[panel d] loaded {z['traj'].shape[1]} cached trajectories <- {f}")
        return z["t"], z["ics"], z["traj"]
    ics = make_ics(model, n, n_in, fracs, th, om, mode, seed)
    print(f"[panel d] simulating {len(ics)} trajectories ({mode}), t_max {t_max}, pump_scale {kappa} ...")
    t, X, _ = model.simulate(ics, t_max, dt, kappa)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, t=t, ics=ics, traj=X, meta=json.dumps(key))
    print(f"[panel d] saved -> {f}")
    return t, ics, X


# ----------------------------------------------------------------------------- plotting helpers
def wrap_xy(theta, omega):
    """wrap theta to (-pi, pi]; break the line where it jumps"""
    th = wrap_to_pi(np.asarray(theta, dtype=float))
    with np.errstate(invalid="ignore"):
        jump = np.where(np.abs(np.diff(th)) > np.pi)[0]
    return np.insert(th, jump + 1, np.nan), np.insert(np.asarray(omega, dtype=float), jump + 1, np.nan)


def cut_nonfinite(th, om):
    bad = ~(np.isfinite(th) & np.isfinite(om))
    if bad.any():
        k = int(np.argmax(bad))
        th, om = th.copy(), om.copy()
        th[k:] = om[k:] = np.nan
    return th, om


def muted_cmap(name, strength, n=256):
    """colormap blended towards white (strength 1 = full colour); avoids alpha seams between contour bands"""
    c = plt.get_cmap(name)(np.linspace(0, 1, n))
    c[:, :3] = strength * c[:, :3] + (1 - strength)
    return ListedColormap(c)


def rasterize(cs):
    with contextlib.suppress(Exception):
        cs.set_rasterized(True)
    for c in getattr(cs, "collections", []):  # matplotlib < 3.8
        c.set_rasterized(True)


def halo(lw, st, ls="-"):
    if not st.get("halo", False) or ls not in ("-", "solid"):
        return []
    return [pe.Stroke(linewidth=lw + st["halo_extra"], foreground=st["halo_color"]), pe.Normal()]


def draw_field(fig, ax, model, xlim, ylim, pc, st, label, orbit_z=3):
    """coloured H_p (filled contours + thin level lines), bold black target orbit H_p = H_p*, optional colourbar"""
    g = int(pc.get("grid", 300))
    TH, OM = np.meshgrid(np.linspace(*xlim, g), np.linspace(*ylim, g))
    H = model.Hp(TH, OM)
    vmax = float(pc["vmax"]) if pc.get("vmax") else float(H.max())
    cs = ax.contourf(
        TH,
        OM,
        np.minimum(H, vmax),
        levels=np.linspace(0, vmax, int(st["n_fill"]) + 1),
        cmap=muted_cmap(st["cmap"], st["fill_strength"]),
        norm=PowerNorm(float(pc.get("gamma", 1.0)), vmin=0, vmax=vmax),
        zorder=0,
    )
    rasterize(cs)
    if int(pc.get("n_lines", 6)) > 0:
        ax.contour(
            TH,
            OM,
            H,
            levels=np.linspace(0, vmax, int(pc["n_lines"]) + 2)[1:-1],
            colors="white",
            linewidths=st["contour_lw"],
            alpha=st["contour_alpha"],
            zorder=1,
        )
    ax.contour(TH, OM, H, levels=[model.Hp_star], colors="k", linewidths=st["orbit_lw"], zorder=orbit_z)
    if pc.get("colorbar", True):
        cb = fig.colorbar(cs, ax=ax, pad=0.015, fraction=0.04, aspect=25)
        cb.locator = MaxNLocator(nbins=5, steps=[1, 2, 5, 10])
        cb.update_ticks()
        cb.set_label(label, fontsize=st["label_fontsize"])
        cb.ax.tick_params(labelsize=st["tick_fontsize"] - 1, length=2)
        cb.outline.set_linewidth(0.5)


def train_boxes(ax, rng, half_h, st):
    """training ICs: theta0 in +/-[lo, hi], omega0 = 0. Drawn as small faded-white blocks with an edge;
    the block height (+/- half_h, data units) is only there to make the segment visible."""
    for sgn in (1.0, -1.0):
        a, b = sorted((sgn * rng[0], sgn * rng[1]))
        ax.add_patch(
            Rectangle(
                (a, -half_h),
                b - a,
                2 * half_h,
                facecolor=st["box_fill"],
                alpha=None,
                edgecolor=st["box_edge"],
                lw=st["box_lw"],
                hatch=st.get("box_hatch"),
                zorder=4,
            )
        )


def pi_ticks(ax, lim):
    names = {-math.pi: r"$-\pi$", -math.pi / 2: r"$-\pi/2$", 0.0: "0", math.pi / 2: r"$\pi/2$", math.pi: r"$\pi$"}
    keep = [t for t in names if lim[0] - 1e-9 <= t <= lim[1] + 1e-9]
    ax.set_xticks(keep)
    ax.set_xticklabels([names[t] for t in keep])


def shared_legend(fig, handles, labels, lc):
    kw = dict(ncol=int(lc.get("ncol", 3)), frameon=False, handlelength=2.4, columnspacing=1.6, handletextpad=0.6)
    try:
        fig.legend(handles, labels, loc=lc.get("loc", "outside upper center"), **kw)
    except ValueError:  # matplotlib < 3.7: no 'outside' locations
        fig.legend(handles, labels, loc="upper center", **kw)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    cfg = load_cfg(argv)
    st, lab = cfg["style"], cfg["labels"]
    plt.rcParams.update(
        {
            "font.family": st.get("font_family", "serif"),
            "mathtext.fontset": st.get("mathtext_fontset", "cm"),
            "text.usetex": bool(st.get("usetex", False)),
            "font.size": st["tick_fontsize"],
            "axes.labelsize": st["label_fontsize"],
            "axes.titlesize": st["title_fontsize"],
            "xtick.labelsize": st["tick_fontsize"],
            "ytick.labelsize": st["tick_fontsize"],
            "legend.fontsize": st["legend_fontsize"],
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.5,
        }
    )

    ck_path = resolve_checkpoint(cfg)
    model = Nepd(ck_path, cfg.get("device", "cpu"))
    print(f"[fig] checkpoint {ck_path} (epoch {model.epoch}), H_p* = {model.Hp_star:.4f}")
    theta_star = (
        num(cfg["theta_star"]) if cfg.get("theta_star") is not None else float(model.cfg["loss"]["peak_target"])
    )
    train_rng = nums(cfg["train_theta_range"]) if cfg.get("train_theta_range") else nums(model.cfg["ic"]["theta_range"])
    dt = num(cfg["sim"]["dt"])

    # ---- data for (a)-(c): the same IC for every controller
    x0, t_max = nums(cfg["abc"]["x0"]), num(cfg["abc"]["t_max"])
    runs = []
    for r in cfg["nepd_runs"]:
        t, X, u = model.simulate([x0], t_max, dt, float(r["pump_scale"]), with_u=True)
        runs.append(
            dict(
                id=r.get("id", r["label"]),
                label=r["label"],
                color=r["color"],
                ls=r.get("ls", "-"),
                lw=r.get("lw", st["lw"]),
                z=r.get("zorder", 5),
                analytic=False,
                X=X[:, 0],
                u=u[:, 0],
                Hp=model.Hp(X[:, 0, 0], X[:, 0, 1]),
            )
        )
    an = cfg["analytic"]
    if an.get("enabled", True):
        Xa, ua, _, _ = sim_analytic(x0, t, theta_star, float(an["gamma1"]), float(an["gamma2"]))
        runs.append(
            dict(
                id=an.get("id", "analytic"),
                label=an["label"],
                color=an["color"],
                ls=an.get("ls", ":"),
                lw=an.get("lw", st["lw"]),
                z=an.get("zorder", 4),
                analytic=True,
                X=Xa,
                u=ua,
                Hp=None,
            )
        )
    t_d, ics, Xd = panel_d_data(model, cfg, ck_path)

    # ---- figure
    fig, axs = plt.subplots(2, 2, figsize=st["figsize"], constrained_layout=True)
    aA, aB, aC, aD = axs.ravel()

    # (a) learned H_p and trajectories from one IC (optionally a shorter window than (b), (c))
    pa = cfg["panel_a"]
    xl, yl = nums(pa["xlim"]), nums(pa["ylim"])
    draw_field(fig, aA, model, xl, yl, pa, st, lab["Hp"])
    for sgn in (1, -1):
        aA.axvline(sgn * theta_star, color=st["thetastar_color"], ls="--", lw=st["thetastar_lw"], zorder=2)
    train_boxes(aA, train_rng, float(pa.get("train_box_h", 0.05)), st)
    ma = t <= num(pa.get("t_max", t[-1]))
    for r in runs:
        if pa.get("show") and r["id"] not in pa["show"]:
            continue
        x, y = wrap_xy(r["X"][ma, 0], r["X"][ma, 1])
        aA.plot(x, y, color=r["color"], ls=r["ls"], lw=r["lw"], zorder=r["z"], path_effects=halo(r["lw"], st, r["ls"]))
    aA.plot(x0[0], x0[1], "o", mfc=st["dot_fill"], mec=st["dot_edge"], mew=0.8, ms=st["dot_ms"] + 1, zorder=8)
    aA.set(xlim=xl, ylim=yl, xlabel=lab["theta"], ylabel=lab["omega"])

    # (b) H_p(t) with the target level, (c) input
    for ax, key, pc, ylab in ((aB, "Hp", cfg["panel_b"], lab["Hp"]), (aC, "u", cfg["panel_c"], lab["u"])):
        for r in runs:
            if r[key] is None or (pc.get("show") and r["id"] not in pc["show"]):
                continue
            ax.plot(t, r[key], color=r["color"], ls=r["ls"], lw=r["lw"], zorder=r["z"])
        if key == "Hp":
            ax.axhline(model.Hp_star, color="k", ls="--", lw=st["zero_lw"], zorder=2)
            ax.annotate(
                lab["Hp_star"],
                (t[-1], model.Hp_star),
                xytext=(-2, 3),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=st["tick_fontsize"] + 1,
            )
        ax.set(xlabel=lab["time"], ylabel=ylab, xlim=(0, t[-1]))
        if pc.get("ylim"):
            ax.set_ylim(nums(pc["ylim"]))
        ax.grid(True, lw=0.3, alpha=0.5)
        if st.get("despine", True):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

    # (d) convergence from outside (and inside) the training range
    pd_ = cfg["panel_d"]
    xl_d = nums(pd_["xlim"]) if pd_.get("xlim") else nums(pd_["region"]["theta"])
    yl_d = nums(pd_["ylim"]) if pd_.get("ylim") else nums(pd_["region"]["omega"])
    draw_field(fig, aD, model, xl_d, yl_d, pd_, st, lab["Hp"], orbit_z=7)  # orbit on top of the trajectories
    train_boxes(aD, train_rng, float(pd_.get("train_box_h", 0.08)), st)
    phi_d = (model.Hp(Xd[..., 0], Xd[..., 1]) - model.Hp_star) / abs(model.Hp_star)  # (T+1, B)
    trim_tol = float(pd_.get("trim_tol", 0.03))
    for i in range(Xd.shape[1]):
        th_i, om_i = cut_nonfinite(Xd[:, i, 0], Xd[:, i, 1])
        if pd_.get("trim_at_convergence", True):  # stop drawing once within trim_tol of the orbit
            hit = np.where(np.abs(phi_d[:, i]) < trim_tol)[0]
            if len(hit):
                th_i, om_i = th_i[: hit[0] + 1], om_i[: hit[0] + 1]
        x, y = wrap_xy(th_i, om_i)
        aD.plot(x, y, color=st["traj_color"], lw=st["traj_lw"], alpha=st["traj_alpha"], zorder=5)
        aD.plot(
            ics[i, 0],
            ics[i, 1],
            "o",
            mfc=st["dot_fill"],
            mec=st["dot_edge"],
            mew=0.7,
            ms=st["dot_ms"],
            zorder=6,
            clip_on=False,
        )
    aD.set(xlim=xl_d, ylim=yl_d, xlabel=lab["theta"], ylabel=lab["omega"])
    if pd_.get("pi_ticks", True):
        pi_ticks(aD, xl_d)

    # one shared legend above the grid
    lc = cfg["legend"]
    if lc.get("shared", True):
        hs = [Line2D([], [], color=r["color"], ls=r["ls"], lw=r["lw"]) for r in runs]
        ls_ = [r["label"] for r in runs]
        hs += [
            Line2D([], [], color="k", lw=st["orbit_lw"]),
            Line2D([], [], color=st["thetastar_color"], ls="--", lw=st["thetastar_lw"]),
            Patch(facecolor="#dcdcdc", edgecolor="#8a8a8a", lw=0.6, hatch=st.get("box_hatch")),
        ]
        ls_ += [lab["target_orbit"], lab["theta_star"], lab["train_ics"]]
        shared_legend(fig, hs, ls_, lc)

    # convergence summary for the text (tail of each panel-(d) trajectory)
    k = max(1, int(0.1 * len(t_d)))
    with np.errstate(invalid="ignore"):
        tail = np.abs(phi_d[-k:]).mean(0)
    tol = float(pd_.get("converge_tol", 0.05))
    print(
        f"[panel d] {int((tail < tol).sum())}/{Xd.shape[1]} trajectories end with mean |Phi|/|H_p*| < {tol} "
        f"over the last 10% (worst: {np.nanmax(tail):.3g}, non-finite: {int(np.isnan(tail).sum())})"
    )

    for ax, ttl in zip((aA, aB, aC, aD), cfg["panel_titles"], strict=False):
        ax.set_title(ttl, loc="left", fontweight="bold")

    sv = cfg["save"]
    out = rpath(sv["dir"])
    out.mkdir(parents=True, exist_ok=True)
    name = sv["name"] + (f"_{ck_path.stem}" if sv.get("append_checkpoint_tag") else "")
    for ext in sv["formats"]:
        fig.savefig(out / f"{name}.{ext}", dpi=sv["dpi"], bbox_inches="tight", pad_inches=0.03)
        print(f"[fig] saved {out / f'{name}.{ext}'}")


if __name__ == "__main__":
    main()
