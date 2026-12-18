"""Pendubot figure (2x2) for the L4DC paper.

    python scripts/pendubot_plotting.py configs/fig3_pendubot.yaml [--set checkpoint=final groups.outside.n=32]

(a) omega-theta portrait: analytic H_p, target orbit, training footprint,
    trajectories from inside / outside the training set
(b) the VHC states rho(t), rho_dot(t) of the same trajectories
(c) matching residual |eta| (weighted as in the loss) against distance to the target orbit; dashed: on-manifold level
(d) H_p(t) of every sampled IC against the target H_p*
Rollouts, H_p(t) and residuals are cached (cache_dir) and reused while the checkpoint and settings are unchanged.
Helpers (field plot, legend, config/checkpoint resolution) come from cartpole_plotting.py.
"""

import hashlib
import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cartpole_plotting import draw_field, load_cfg, num, nums, resolve_checkpoint, rpath, shared_legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ----------------------------------------------------------------------------- NEPD (torch) wrapper
class PendubotNepd:
    """Trained NEPD Pendubot checkpoint. All torch use is confined to this class."""

    def __init__(self, ckpt_path, device="cpu", double=False):
        import torch

        from nepd.build import load
        from nepd.closed_loop import rollout

        self.torch, self._rollout, self.device = torch, rollout, device
        self.plant, self.ctrl, self.cl, self.ck = load(str(ckpt_path), device)
        self.cl.eval()
        if double:
            self.cl.double()
        self.dtype = next(self.cl.parameters()).dtype
        self.cfg, self.epoch, self.spec = self.ck["cfg"], self.ck.get("epoch"), self.plant.spec
        self.Hp_star = float(self.ctrl.osc.Hp_star)
        self.scale = self.ctrl.scale.cpu().numpy().astype(float)

    def Hp(self, theta, omega, chunk=50000):
        """analytic H_p on arrays of any (matching) shape"""
        torch = self.torch
        th, om = np.ravel(theta), np.ravel(omega)
        out = np.empty(len(th))
        with torch.no_grad():
            for i in range(0, len(th), chunk):
                xp = torch.tensor(
                    np.stack([th[i : i + chunk], om[i : i + chunk]], 1), dtype=self.dtype, device=self.device
                )
                out[i : i + chunk] = self.ctrl.osc(xp).squeeze(1).cpu().numpy()
        return out.reshape(np.shape(theta))

    def simulate(self, X0, t_max, dt):
        """X0 (B,4) -> t (T+1,), X (T+1,B,4); RK4, fixed step dt"""
        torch = self.torch
        steps = int(round(t_max / dt))
        x0 = torch.tensor(np.asarray(X0, float), dtype=self.dtype, device=self.device)
        S = self._rollout(self.cl, x0, dt, steps, None, grad=False)
        return np.arange(steps + 1) * dt, S.cpu().numpy().astype(float)

    def eta(self, X, chunk=4096):
        """raw matching residual rows eta = g_perp (F_d - f) at states X (N,4) -> (N,3)"""
        torch, out = self.torch, []
        for i in range(0, len(X), chunk):
            xc = torch.tensor(X[i : i + chunk], dtype=self.dtype, device=self.device).requires_grad_(True)
            with torch.enable_grad():
                out.append(self.cl.step(xc).eta.detach().cpu().numpy())
        return np.concatenate(out).astype(float)


# ----------------------------------------------------------------------------- numpy helpers (no torch)
def orbit_samples(spec, n, dt=1e-4):
    """n points (theta, omega) equally spaced in time round the target orbit: reduced dynamics from the turning point,
    which lies exactly on the level set H_p = H_p*"""
    f = lambda z: np.array(
        [z[1], -(spec.k**2 * spec.p3 * math.sin(z[0]) * z[1] ** 2 + spec.gamma(z[0])) / spec.alpha(z[0])]
    )
    N = int(round(spec.period() / dt))
    h = spec.period() / N
    z, pts = np.array([spec.theta0 + spec.amp, 0.0]), []
    for _ in range(N):
        pts.append(z.copy())
        k1 = f(z)
        k2 = f(z + h / 2 * k1)
        k3 = f(z + h / 2 * k2)
        k4 = f(z + h * k3)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(pts)[np.linspace(0, N, n, endpoint=False).astype(int)]


def sample_ics(model, n, ic, rng):
    """same recipe as PendubotVHC.sample_ic; e_ratio may be one [lo, hi] or a list of ranges"""
    s = model.spec
    U = lambda lo, hi: lo + (hi - lo) * rng.random((n, 1))
    th = s.theta0 + U(-1, 1) * ic["theta_frac"] * s.amp
    twoG = model.Hp(th[:, 0], np.zeros(n))[:, None]
    ranges = ic["e_ratio"] if isinstance(ic["e_ratio"][0], (list, tuple)) else [ic["e_ratio"]]
    r = np.array(ranges, float)[rng.integers(len(ranges), size=n)]
    ratio = r[:, :1] + (r[:, 1:] - r[:, :1]) * rng.random((n, 1))
    E = np.maximum(ratio * model.Hp_star, twoG + 0.05 * model.Hp_star)
    om = np.sign(U(-1, 1)) * np.sqrt(np.clip((E - twoG) / s.mu(th, np), 1e-6, None))
    return np.concatenate([th, om, U(-1, 1) * ic["rho_max"], U(-1, 1) * ic["rho_dot_max"]], 1)


def binned(d, e, nb):
    """median and quartiles of e in log-spaced bins of d (0.5-99.5 percentile range, >= 20 points per bin)"""
    ok = np.isfinite(d) & np.isfinite(e) & (d > 0)
    d, e = d[ok], e[ok]
    edges = np.logspace(np.log10(np.percentile(d, 0.5)), np.log10(np.percentile(d, 99.5)), nb + 1)
    k = np.digitize(d, edges) - 1
    rows = [
        (np.sqrt(edges[i] * edges[i + 1]), np.median(e[k == i]), *np.percentile(e[k == i], [25, 75]))
        for i in range(nb)
        if (k == i).sum() >= 20
    ]
    return np.array(rows).T


def pad(lo, hi, f=0.08):
    return [lo - f * (hi - lo), hi + f * (hi - lo)]


# ----------------------------------------------------------------------------- data (simulate once, cache)
def build_data(model, cfg, ck_path):
    sc, groups = cfg["sim"], cfg["groups"]
    T = model.spec.period()
    dt = num(sc["dt"]) if sc.get("dt") else float(model.cfg["rollout"]["dt"])
    t_max, stride, seed = float(sc["n_periods"]) * T, int(sc.get("eta_stride", 2)), int(sc.get("seed", 0))
    stat = ck_path.stat()
    key = dict(
        precision=str(cfg.get("precision", "float32")),
        ckpt=str(ck_path.resolve()),
        size=stat.st_size,
        mtime=stat.st_mtime_ns,
        dt=dt,
        t_max=t_max,
        stride=stride,
        seed=seed,
        train_ic=model.cfg["ic"],
        groups={g: dict(n=v["n"], sample=v.get("sample")) for g, v in groups.items()},
    )
    h = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
    f = rpath(cfg["cache_dir"]) / f"pendubot_{ck_path.stem}_{h}.npz"
    if f.exists() and not sc.get("resimulate", False):
        z = np.load(f)
        print(f"[data] loaded cache {f}")
        return {k: z[k] for k in ("t", "X", "Hp", "eta", "group", "ics")} | dict(stride=stride, T=T)
    ics, grp = [], []
    for gi, v in enumerate(groups.values()):
        ics.append(sample_ics(model, int(v["n"]), v.get("sample") or model.cfg["ic"], np.random.default_rng(seed + gi)))
        grp += [gi] * int(v["n"])
    ics, grp = np.concatenate(ics), np.array(grp)
    print(f"[data] simulating {len(ics)} trajectories for {t_max:.1f} s (dt {dt}) ...")
    t, X = model.simulate(ics, t_max, dt)
    Hp = model.Hp(X[..., 0], X[..., 1])
    print("[data] evaluating the matching residual ...")
    eta = model.eta(X[::stride].reshape(-1, 4)).reshape(len(X[::stride]), X.shape[1], 3)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, t=t, X=X.astype(np.float32), Hp=Hp, eta=eta.astype(np.float32), group=grp, ics=ics)
    print(f"[data] saved {f}")
    return dict(t=t, X=X, Hp=Hp, eta=eta, group=grp, ics=ics, stride=stride, T=T)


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
        }
    )

    ck_path = resolve_checkpoint(cfg)
    model = PendubotNepd(ck_path, cfg.get("device", "cpu"), cfg.get("precision", "float32") == "float64")
    return render(cfg, st, lab, model, ck_path)


def render(cfg, st, lab, model, ck_path):
    spec, Hs = model.spec, model.Hp_star
    print(f"[fig] checkpoint {ck_path} (epoch {model.epoch}), H_p* = {Hs:.5g}")
    D = build_data(model, cfg, ck_path)
    t, X, Hp, eta, grp, stride, T = D["t"], D["X"], D["Hp"], D["eta"], D["group"], D["stride"], D["T"]
    names, gcfg = list(cfg["groups"]), cfg["groups"]
    col = {i: gcfg[g]["color"] for i, g in enumerate(names)}

    w = np.array(cfg.get("eta_weights") or model.cfg["loss"].get("eta_weights") or [1.0, 1.0, 1.0])
    eta_w = np.maximum(np.linalg.norm(eta * w, axis=-1), 1e-12)  # (Ts, B)
    xs = X[::stride]
    rho_n = np.linalg.norm(xs[..., 2:] / model.scale[2:], axis=-1)
    dist = np.abs(Hp[::stride] - Hs) / Hs + rho_n  # distance to the target orbit

    dist_full = np.abs(Hp - Hs) / Hs + np.linalg.norm(X[..., 2:] / model.scale[2:], axis=-1)

    orb = orbit_samples(spec, int(cfg["panel_c"].get("floor_points", 400)))
    eta_orb = model.eta(np.concatenate([orb, np.zeros((len(orb), 2))], 1))
    eta_orb_w = np.maximum(np.linalg.norm(eta_orb * w, axis=-1), 1e-12)
    floor = float(np.median(eta_orb_w))

    shown, first = [], 0  # trajectories drawn in (a), (b)
    for g in names:
        n = int(gcfg[g]["n"])
        shown += [first + j for j in range(min(int(gcfg[g].get("n_show", 6)), n))]
        first += n
    hl = cfg.get("highlight") or {}
    hi = None
    if hl:
        gi = names.index(hl["group"])
        hi = sum(int(gcfg[g]["n"]) for g in names[:gi]) + int(hl.get("index", 0))

    fig = plt.figure(figsize=st["figsize"], constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    aA = fig.add_subplot(gs[0, 0])
    gb = gs[0, 1].subgridspec(2, 1, hspace=0.08)
    aB1 = fig.add_subplot(gb[0])
    aB2 = fig.add_subplot(gb[1], sharex=aB1)
    gc = gs[1, 0].subgridspec(1, 2, width_ratios=[1, 14], wspace=0.03)
    aC0 = fig.add_subplot(gc[0])  # the d = 0 strip (points on the orbit)
    aC = fig.add_subplot(gc[1], sharey=aC0)
    aD = fig.add_subplot(gs[1, 1])

    def line(ax, x, y, i, alpha=None, **kw):
        ish = i == hi
        ax.plot(
            x,
            y,
            color=col[grp[i]],
            lw=st["traj_lw_hi"] if ish else st["traj_lw"],
            alpha=1.0 if ish else (st["traj_alpha"] if alpha is None else alpha),
            zorder=7 if ish else 5,
            **kw,
        )

    # (a) omega-theta portrait
    pa = cfg["panel_a"]
    na = int(round(float(pa.get("n_periods", 3.0)) * T / (t[1] - t[0])))
    th_s, om_s = X[: na + 1][:, shown, 0], X[: na + 1][:, shown, 1]
    xl = nums(pa["xlim"]) if pa.get("xlim") else pad(min(th_s.min(), orb[:, 0].min()), max(th_s.max(), orb[:, 0].max()))
    yl = nums(pa["ylim"]) if pa.get("ylim") else pad(min(om_s.min(), orb[:, 1].min()), max(om_s.max(), orb[:, 1].max()))
    draw_field(fig, aA, model, xl, yl, pa, st, lab["Hp"])
    g_ = int(pa.get("grid", 300))
    TH, OM = np.meshgrid(np.linspace(*xl, g_), np.linspace(*yl, g_))
    tic = model.cfg["ic"]
    lo_r, hi_r = (min(np.ravel(tic["e_ratio"])), max(np.ravel(tic["e_ratio"])))
    Hg = model.Hp(TH, OM)
    foot = np.minimum.reduce(
        [
            (tic["theta_frac"] * spec.amp - np.abs(TH - spec.theta0)) / (tic["theta_frac"] * spec.amp),
            Hg / Hs - lo_r,
            hi_r - Hg / Hs,
        ]
    )  # > 0 inside the training footprint
    aA.contourf(TH, OM, foot, levels=[0.0, 1e9], colors=[st["box_fill"]], zorder=2)
    aA.contour(TH, OM, foot, levels=[0.0], colors=[st["box_edge"]], linewidths=st["box_lw"], zorder=2)
    trim = float(pa.get("trim_tol", 0.03))
    for i in shown:
        hit = np.where(dist_full[: na + 1, i] < trim)[0]  # stop drawing once on the orbit
        e = hit[0] + 1 if len(hit) else na + 1
        line(aA, X[:e, i, 0], X[:e, i, 1], i)
        aA.plot(
            X[0, i, 0],
            X[0, i, 1],
            "o",
            mfc=st["dot_fill"],
            mec=st["dot_edge"],
            mew=0.6,
            ms=st["dot_ms"] + (1.5 if i == hi else 0),
            zorder=8,
        )
    aA.set(xlim=xl, ylim=yl, xlabel=lab["theta"], ylabel=lab["omega"])

    # (b) VHC states
    nd = cfg["panel_d"].get("n_periods")
    t_end_d = min(t[-1], float(nd) * T) if nd else t[-1]
    npb = cfg["panel_b"].get("n_periods")
    t_end_b = min(t[-1], float(npb) * T) if npb else t_end_d  # null -> same horizon as (d)
    nb_ = int(round(t_end_b / (t[1] - t[0])))
    for ax, k, yl_ in ((aB1, 2, lab["rho"]), (aB2, 3, lab["rho_dot"])):
        for i in shown:
            line(ax, t[: nb_ + 1], X[: nb_ + 1, i, k], i)
        ax.axhline(0.0, color="k", lw=st["zero_lw"], zorder=2)
        ax.set_ylabel(yl_)
        ax.grid(True, lw=0.3, alpha=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    aB2.set(xlabel=lab["time"], xlim=(0, t[nb_]))
    aB1.tick_params(labelbottom=False)

    # (c) residual against distance
    pc = cfg["panel_c"]
    ss = int(pc.get("scatter_stride", 3))
    for gi in range(len(names)):
        m = grp == gi
        aC.scatter(
            dist[::ss][:, m].ravel(),
            eta_w[::ss][:, m].ravel(),
            s=st["scatter_s"],
            c=col[gi],
            alpha=st["scatter_alpha"],
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
    xc, med, *_ = binned(dist.ravel(), eta_w.ravel(), int(pc.get("n_bins", 30)))
    aC.plot(xc, med, color="k", lw=st["median_lw"], zorder=5)
    aC.axhline(floor, color="0.25", ls="--", lw=0.7, zorder=2)  # on-orbit level carried across
    jit = np.random.default_rng(0).uniform(-0.4, 0.4, len(eta_orb_w))
    aC0.scatter(jit, eta_orb_w, s=4, c="0.25", alpha=0.55, linewidths=0, zorder=3)
    aC0.hlines(floor, -0.5, 0.5, color="k", lw=1.6, zorder=4)
    aC0.set(xlim=(-0.6, 0.6), xticks=[0], xticklabels=[lab["zero"]], ylabel=lab["eta"])
    aC.tick_params(labelleft=False)
    aC0.spines["right"].set_visible(False)
    hc = [
        Line2D([], [], color="k", lw=st["median_lw"]),
        Line2D([], [], color="0.25", ls="--", lw=0.8, marker="o", ms=2.5),
    ]
    aC.legend(hc, [lab["median"], lab["on_orbit"]], loc="upper left", frameon=False, handlelength=2.2)
    aC.set(xscale="log", yscale="log", xlabel=lab["dist"])
    aC.set_xlim(nums(pc["xlim"]) if pc.get("xlim") else (xc.min() / 5, np.nanmax(dist) * 2))
    if pc.get("ylim"):
        aC.set_ylim(nums(pc["ylim"]))
    aC.set_ylim(bottom=max(np.percentile(eta_orb_w, 2) / 3, 1e-12))
    aC.grid(True, which="major", lw=0.3, alpha=0.5)

    # (d) H_p(t) of every sampled IC
    for i in sorted(range(X.shape[1]), key=lambda j: (j == hi, grp[j] == 0)):  # outside first, training on top
        line(aD, t, Hp[:, i], i, alpha=cfg["panel_d"].get("alpha", 0.4))
    aD.axhline(Hs, color="k", ls="--", lw=st["zero_lw"], zorder=6)
    aD.annotate(
        lab["Hp_star"],
        (t[-1], Hs),
        xytext=(-2, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=st["tick_fontsize"] + 1,
    )
    aD.set(xlabel=lab["time"], ylabel=lab["Hp"], xlim=(0, t_end_d))
    if cfg["panel_d"].get("ylim"):
        aD.set_ylim(nums(cfg["panel_d"]["ylim"]))
    aD.grid(True, lw=0.3, alpha=0.5)
    for sp in ("top", "right"):
        aD.spines[sp].set_visible(False)
    for ax in (aC, aC0):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # shared legend
    hs = [Line2D([], [], color=gcfg[g]["color"], lw=st["traj_lw_hi"]) for g in names]
    ls_ = [gcfg[g]["label"] for g in names]
    hs += [Line2D([], [], color="k", lw=st["orbit_lw"]), Patch(facecolor="#dcdcdc", edgecolor="#8a8a8a", lw=0.6)]
    ls_ += [lab["target_orbit"], lab["train_region"]]
    shared_legend(fig, hs, ls_, cfg["legend"])
    for ax, ttl in zip((aA, aB1, aC0, aD), cfg["panel_titles"], strict=False):
        ax.set_title(ttl, loc="left", fontweight="bold")

    # numbers for the text
    tol, tail = float(cfg.get("converge_tol", 0.05)), slice(int(0.9 * len(t)), None)
    d_tail = (np.abs(Hp - Hs) / Hs + np.linalg.norm(X[..., 2:] / model.scale[2:], axis=-1))[tail].mean(0)
    for g in names:
        m = grp == gi
        print(f"[summary] {g}: {int((d_tail[m] < tol).sum())}/{int(m.sum())} end within distance {tol} of the orbit")
    print(
        f"[summary] raw median |eta| per row [theta-kin, rho-kin, dynamic] = "
        f"{np.round(np.median(np.abs(eta.reshape(-1, 3)), 0), 8).tolist()}  (kinematic rows should be ~float precision)"
    )
    big = med > 10 * floor
    if big.sum() >= 3:
        print(
            f"[summary] log-log slope of the median |eta| against distance (bins well above the on-orbit level): "
            f"{np.polyfit(np.log10(xc[big]), np.log10(med[big]), 1)[0]:.2f}  (1 = |eta| proportional to distance)"
        )
    near = dist < tol
    near_median = np.median(eta_w[near]) if near.any() else float("nan")
    print(
        f"[summary] on-manifold weighted |eta| (median over the orbit) = {floor:.3e}; "
        f"median over points with distance < {tol}: {near_median:.3e}"
    )

    sv = cfg["save"]
    out = rpath(sv["dir"])
    out.mkdir(parents=True, exist_ok=True)
    name = sv["name"] + (f"_{ck_path.stem}" if sv.get("append_checkpoint_tag") else "")
    for ext in sv["formats"]:
        fig.savefig(out / f"{name}.{ext}", dpi=sv["dpi"], bbox_inches="tight", pad_inches=0.03)
        print(f"[fig] saved {out / f'{name}.{ext}'}")


if __name__ == "__main__":
    main(sys.argv[1:])
