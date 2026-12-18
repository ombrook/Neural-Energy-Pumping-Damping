"""Induction motor figure (1x3) for the L4DC paper.

    python scripts/fig2_induction_motor.py configs/fig2_induction_motor.yaml [--set checkpoint=final]

(a) flux plane: NEPD from ICs inside and outside the training range, target circle |psi| = beta*
(b) speed vs time for the same ICs, training band shaded; one IC highlighted with the analytical controller
(c) learned speed law on the target circle: omega' as a function of omega with |psi| = beta*, i.e. how the learned
    regulator (H_l, R_l and the coupling, as realised through u) pulls the speed to omega*, against the analytical
    law of Yi et al. Shaded: spread over the flux angle. If the closed-loop step exposes the target vector field
    (attribute name in panel_c.target_attr), the target law is drawn too; the gap is the matching residual.
Analytical controller: Yi et al. (2020), Prop. 4, eq. (28), whose closed loop has the EPD form (Remark 11).
Gain retuning (kappa_p, kappa_l) is reported through the Floquet table (scripts/floquet.py), not in this figure.
"""

import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from nepd_eval import Nepd, load_cfg, num, nums, resolve_checkpoint, rpath
from scipy.integrate import solve_ivp

JMAT = np.array([[0.0, -1.0], [1.0, 0.0]])


# ----------------------------------------------------------------------------- analytical controller
def analytic_u(x, beta, omega_star, k):
    """Yi et al. (2020) eq. (28): u = [beta* I - (k/beta*)(omega - omega*) J] psi/|psi|"""
    psi, w = x[:2], x[2]
    return (beta * np.eye(2) - (k / beta) * (w - omega_star) * JMAT) @ psi / np.linalg.norm(psi)


def sim_analytic(x0, t, R, beta, omega_star, k):
    """same plant: psi' = -R psi + omega J psi + R u,  omega' = u^T J psi"""

    def rhs(_, x):
        u = analytic_u(x, beta, omega_star, k)
        psi = x[:2]
        return np.r_[-R * psi + x[2] * JMAT @ psi + R * u, u @ JMAT @ psi]

    sol = solve_ivp(rhs, [t[0], t[-1]], x0, t_eval=t, method="RK45", rtol=1e-10, atol=1e-10, max_step=0.01)
    X = np.full((len(t), 3), np.nan)
    X[: sol.y.shape[1]] = sol.y.T
    return X


# ----------------------------------------------------------------------------- initial conditions
def make_ics(ic, psi_max, w_star, w_dev):
    """Evenly spread ICs. Inside the training range: n_train points on a ring of radius r_train (< psi_max), with
    omega_0 spread over the training band. Outside: rings of the given radii (all beyond the training box), with
    angles offset between rings and omega_0 spread over omega_out, interleaved so speed is not tied to angle."""

    def ring(r, n, offset):
        a = 2 * np.pi * (np.arange(n) + offset) / n
        return np.stack([r * np.cos(a), r * np.sin(a)], 1)

    if ic.get("mode", "rings") == "random":
        return random_ics(ic, psi_max, w_star, w_dev)
    n_tr = int(ic["n_train"])
    inner = ring(float(ic["r_train"]), n_tr, 0.125)
    w_in = np.linspace(w_star - 0.9 * w_dev, w_star + 0.9 * w_dev, n_tr)
    radii, per = nums(ic["radii_out"]), int(ic["per_ring"])
    outer = np.concatenate([ring(r, per, 0.5 * j) for j, r in enumerate(radii)], 0)
    n_out = len(outer)
    w_out = np.linspace(*nums(ic["omega_out"]), n_out)
    stride = next(k for k in range(max(2, n_out // 3), n_out) if np.gcd(k, n_out) == 1) if n_out > 2 else 1
    w_out = w_out[(np.arange(n_out) * stride) % n_out]
    return np.concatenate([np.c_[inner, w_in], np.c_[outer, w_out]], 0)


def random_ics(ic, psi_max, w_star, w_dev):
    """Random ICs with a minimum spacing in the flux plane (so they spread out without clumping).
    Inside: uniform in the training box (|psi| >= psi_min), omega_0 uniform in the training band.
    Outside: uniform over the annulus r_out[0] <= |psi| <= r_out[1] (r_out[0] > sqrt(2) psi_max keeps every point
    outside the training box), omega_0 uniform over omega_out."""
    rng = np.random.default_rng(int(ic.get("seed", 0)))
    d_min, psi_min = float(ic.get("min_spacing", 0.8)), float(ic.get("psi_min", 0.2))
    pts = []

    def far(p, d):
        return all(np.hypot(*(p - q[:2])) >= d for q in pts)

    def draw(n, sampler, d):
        got, tries = 0, 0
        while got < n:
            x = sampler()
            tries += 1
            if far(x[:2], d) or tries > 5000:  # give up on spacing rather than loop forever
                pts.append(x)
                got, tries = got + 1, 0

    def inside():
        while True:
            p = rng.uniform(-psi_max, psi_max, 2)
            if np.hypot(*p) >= psi_min:
                return np.r_[p, rng.uniform(w_star - w_dev, w_star + w_dev)]

    def outside():
        r0, r1 = nums(ic["r_out"])
        r, a = np.sqrt(rng.uniform(r0**2, r1**2)), rng.uniform(0, 2 * np.pi)
        return np.r_[r * np.cos(a), r * np.sin(a), rng.uniform(*nums(ic["omega_out"]))]

    draw(int(ic["n_train"]), inside, 0.5 * psi_max)
    draw(int(ic["n_out"]), outside, d_min)
    return np.array(pts)


def many_data(model, cfg, ck_path, ics, dt, t_max):
    key = dict(
        ckpt=str(ck_path.resolve()),
        mtime=ck_path.stat().st_mtime_ns,
        ics=ics.round(10).tolist(),
        dt=dt,
        t_max=t_max,
        ver=1,
    )
    h = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
    f = rpath(cfg["cache_dir"]) / f"im_many_{ck_path.stem}_{h}.npz"
    if cfg["ics"].get("use_cache", True) and f.exists():
        z = np.load(f)
        print(f"[ics] loaded cached trajectories <- {f}")
        return z["t"], z["X"]
    t, X, _ = model.simulate(ics, t_max, dt)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, t=t, X=X)
    return t, X


# ----------------------------------------------------------------------------- speed law on the target circle
def speed_law(model, beta, w_grid, n_ang, target_attr):
    """omega' on |psi| = beta (any radius) for each omega in w_grid and n_ang flux angles.
    realised: u from the trained controller, omega' = u^T J psi (plant).  target: from the step attribute, if any."""
    a = 2 * np.pi * np.arange(n_ang) / n_ang
    W, A = np.meshgrid(w_grid, a, indexing="ij")  # (n_w, n_ang)
    X = np.stack([beta * np.cos(A), beta * np.sin(A), W], -1).reshape(-1, 3)
    out = model.step_attrs(X, ["u", target_attr])
    u = out["u"]
    wdot = np.einsum("ni,ij,nj->n", u, JMAT, X[:, :2]).reshape(W.shape)
    tgt = out[target_attr]
    wdot_t = None if tgt is None else tgt[:, 2].reshape(W.shape)
    return wdot, wdot_t


# ----------------------------------------------------------------------------- main
def main(argv=None):
    cfg = load_cfg(argv)
    st, lab = cfg["style"], cfg["labels"]
    plt.rcParams.update(
        {
            "font.family": st.get("font_family", "serif"),
            "mathtext.fontset": st.get("mathtext_fontset", "cm"),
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
    model = Nepd(ck_path, cfg.get("device", "cpu"), cfg.get("scale_attrs"), double=bool(cfg.get("double", False)))
    mc = model.cfg
    beta = float(mc["controller"]["hp"]["Hp_star"])
    w_star = float(mc["plant"]["omega_star"])
    R = float(mc["plant"].get("R_res", 1.0))
    psi_max, w_dev = float(mc["ic"]["psi_max"]), float(mc["ic"]["omega_dev"])
    dt = num(cfg["sim"]["dt"])
    an = cfg["analytic"]
    k_an = float(an["k"])
    print(f"[fig] checkpoint {ck_path} (epoch {model.epoch}); beta* = {beta}, omega* = {w_star}, R = {R}")

    # ---- data
    ics = make_ics(cfg["ics"], psi_max, w_star, w_dev)
    n_tr = int(cfg["ics"]["n_train"])
    t, X = many_data(model, cfg, ck_path, ics, dt, num(cfg["ics"]["t_max"]))
    rad, spd = np.linalg.norm(X[..., :2], axis=-1), X[..., 2]

    hl = cfg["highlight"]
    x0h = np.array(nums(hl["x0"]))
    th, Xh, _ = model.simulate([x0h], num(hl["t_max"]), dt)
    Xa = sim_analytic(x0h, th, R, beta, w_star, k_an) if an.get("enabled", True) else None

    pc = cfg["panel_c"]
    w_grid = np.linspace(*nums(pc["omega_range"]), int(pc.get("n_omega", 201)))
    wdot, wdot_t = speed_law(model, beta, w_grid, int(pc.get("n_angles", 16)), pc.get("target_attr"))

    # ---- figure
    fig, (aA, aB, aC) = plt.subplots(1, 3, figsize=st["figsize"], constrained_layout=True)
    tf, te = st["train_fill"], st["train_edge"]

    # (a) flux plane
    b = psi_max
    aA.add_patch(Rectangle((-b, -b), 2 * b, 2 * b, facecolor=tf, edgecolor=te, lw=0.6, zorder=0))
    for i in range(X.shape[1]):
        aA.plot(X[:, i, 0], X[:, i, 1], color=st["traj_color"], lw=st["traj_lw"], alpha=st["traj_alpha"], zorder=2)
        aA.plot(*ics[i, :2], "o", mfc=st["dot_fill"], mec=st["dot_edge"], mew=0.7, ms=st["dot_ms"], zorder=4)
    aA.add_patch(Circle((0, 0), beta, fill=False, color="k", lw=st["orbit_lw"], zorder=3))
    lim = float(cfg["panel_a"]["lim"])
    aA.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel=lab["psi1"], ylabel=lab["psi2"], aspect="equal")

    # (b) speed
    aB.axhspan(w_star - w_dev, w_star + w_dev, facecolor=tf, edgecolor=te, lw=0.6, zorder=0)
    for i in range(X.shape[1]):
        aB.plot(t, spd[:, i], color=st["traj_color"], lw=st["traj_lw"], alpha=st["traj_alpha"], zorder=2)
    aB.axhline(w_star, color="k", ls="--", lw=st["zero_lw"], zorder=3)
    aB.plot(th, Xh[:, 0, 2], color=hl["color"], ls=hl.get("ls", "-"), lw=hl.get("lw", 1.8), zorder=5)
    if Xa is not None:
        aB.plot(th, Xa[:, 2], color=an["color"], ls=an["ls"], lw=an["lw"], zorder=6)
    aB.set(xlabel=lab["time"], ylabel=lab["omega"], xlim=(0, num(cfg["panel_b"].get("t_max", t[-1]))))
    if cfg["panel_b"].get("ylim"):
        aB.set_ylim(nums(cfg["panel_b"]["ylim"]))

    # (c) speed law on the target circle
    aC.axvspan(w_star - w_dev, w_star + w_dev, facecolor=tf, edgecolor=te, lw=0.6, zorder=0)
    aC.axhline(0, color="k", lw=st["zero_lw"], zorder=1)
    aC.axvline(w_star, color="k", ls="--", lw=st["zero_lw"], zorder=1)
    aC.fill_between(w_grid, wdot.min(1), wdot.max(1), color=hl["color"], alpha=0.25, lw=0, zorder=2)
    aC.plot(w_grid, wdot.mean(1), color=hl["color"], lw=hl.get("lw", 1.8), zorder=4)
    if wdot_t is not None:
        aC.plot(w_grid, wdot_t.mean(1), color=hl["color"], ls="--", lw=1.2, zorder=4)
    if an.get("enabled", True):
        aC.plot(w_grid, -k_an * (w_grid - w_star), color=an["color"], ls=an["ls"], lw=an["lw"], zorder=3)
    aC.set(xlabel=lab["omega"], ylabel=lab["wdot"], xlim=(w_grid[0], w_grid[-1]))
    if pc.get("ylim"):
        aC.set_ylim(nums(pc["ylim"]))

    for ax in (aB, aC):
        ax.grid(True, lw=0.3, alpha=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax, ttl in zip((aA, aB, aC), cfg["panel_titles"], strict=False):
        ax.set_title(ttl, loc="left", fontweight="bold")

    # shared legend
    hs = [
        Line2D([], [], color="k", lw=st["orbit_lw"]),
        Line2D([], [], color="k", ls="--", lw=st["zero_lw"]),
        Patch(facecolor=tf, edgecolor=te, lw=0.6),
        Line2D([], [], color=st["traj_color"], lw=st["traj_lw"] + 0.4),
        Line2D([], [], color=hl["color"], ls=hl.get("ls", "-"), lw=hl.get("lw", 1.8)),
    ]
    ls_ = [lab["target"], lab["omega_star"], lab["train"], lab["many"], hl["label"]]
    if wdot_t is not None:
        hs.append(Line2D([], [], color=hl["color"], ls="--", lw=1.2))
        ls_.append(lab["target_law"])
    if Xa is not None:
        hs.append(Line2D([], [], color=an["color"], ls=an["ls"], lw=an["lw"]))
        ls_.append(an["label"])
    kw = dict(ncol=int(cfg["legend"].get("ncol", 4)), frameon=False, handlelength=2.2, columnspacing=1.4)
    try:
        fig.legend(hs, ls_, loc="outside upper center", **kw)
    except ValueError:
        fig.legend(hs, ls_, loc="upper center", **kw)

    # ---- numbers for the text
    k = max(1, int(0.1 * len(t)))
    with np.errstate(invalid="ignore"):
        e_r = np.abs(rad[-k:] - beta).max(0)
        e_s = np.abs(spd[-k:] - w_star).max(0)
    tol_r, tol_w = float(cfg["summary"]["tol_psi"]), float(cfg["summary"]["tol_omega"])
    ok = (e_r < tol_r) & (e_s < tol_w)
    print(
        f"[summary] converged (last 10%: ||psi|-beta*| < {tol_r}, |omega-omega*| < {tol_w}): "
        f"inside training range {int(ok[:n_tr].sum())}/{n_tr}, outside {int(ok[n_tr:].sum())}/{len(ok) - n_tr}"
    )
    if ok.any():
        print(
            f"[summary] steady errors over converged ICs: max ||psi|-beta*| = {np.nanmax(e_r[ok]):.3e}, "
            f"max |omega-omega*| = {np.nanmax(e_s[ok]):.3e}"
        )
    kh = max(1, int(0.1 * len(th)))
    print(
        f"[summary] highlighted IC, steady |omega-omega*|: NEPD {np.abs(Xh[-kh:, 0, 2] - w_star).max():.3e}"
        + (f", analytical {np.nanmax(np.abs(Xa[-kh:, 2] - w_star)):.3e}" if Xa is not None else "")
    )
    i0 = int(np.argmin(np.abs(w_grid - w_star)))
    slope = np.gradient(wdot.mean(1), w_grid)[i0]
    print(
        f"[summary] speed law: omega' at omega* = {wdot.mean(1)[i0]:.3e} (spread over angle "
        f"{np.ptp(wdot[i0]):.1e}); local gain -d(omega')/d(omega) = {-slope:.3f} (analytical: {k_an})"
    )

    sv = cfg["save"]
    out = rpath(sv["dir"])
    out.mkdir(parents=True, exist_ok=True)
    for ext in sv["formats"]:
        fig.savefig(out / f"{sv['name']}.{ext}", dpi=sv["dpi"], bbox_inches="tight", pad_inches=0.03)
        print(f"[fig] saved {out / (sv['name'] + '.' + ext)}")


if __name__ == "__main__":
    main()
