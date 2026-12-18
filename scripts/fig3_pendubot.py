"""Pendubot figure (1x3) and statistics for the L4DC paper (Fig. 3). Points in (c) are coloured by time.

    python scripts/fig3_pendubot.py configs/fig3_pendubot.yaml [--set checkpoint=final groups.outside.n=32]

(a) two stacked strips on a shared time axis: H_p and rho, each with its training band shaded
(b) matching residual |eta| on the manifold rho = rho_dot = 0 over the (theta, omega) plane, log colour scale,
    with H_p contours, the training footprint (outline) and the target orbit
(c) matching residual |eta| against distance d to the target orbit, points coloured by time (colour bar),
    on-orbit strip, slope-1 reference, y clipped

Statistics printed and saved to <save.dir>/<save.name>_stats.json:
  - nontrivial Floquet multipliers of the realised closed loop (monodromy matrix by central differences, float64)
  - holding-input check: |u - u_hold| on the target orbit, u_hold the unique input keeping rho_dot' = 0 on the manifold
  - on-orbit |eta| (median, max) and per-row raw |eta|
  - log-log slope of the median |eta| against d
  - per group: ICs outside the training ranges, converged count, settling time

Simulation, caching and the NEPD wrapper are reused from pendubot_plotting.py;
plotting helpers from cartpole_plotting.py.
"""

import json
import pickle
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cartpole_plotting import load_cfg, nums, rel, resolve_checkpoint, rpath, shared_legend
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pendubot_plotting import PendubotNepd, binned, build_data, orbit_samples, pad


# ----------------------------------------------------------------------------- statistics
def floquet(model, n_steps=4000, eps=1e-6):
    """Nontrivial Floquet multipliers of the realised orbit.

    Matching is exact on the target orbit, so the realised orbit is the target orbit itself: start at the turning
    point (theta0 + amp, 0, 0, 0), integrate exactly one target period T with dt = T / n_steps, and build the
    monodromy matrix by central differences (perturbations scaled by state_scale). One eigenvalue is the trivial
    multiplier 1 (along the flow); the remaining three are returned, sorted by modulus."""
    s = model.spec
    T = s.period()
    x0 = np.array([s.theta0 + s.amp, 0.0, 0.0, 0.0])
    h = eps * model.scale
    X0 = [x0]
    for i in range(4):
        e = np.zeros(4)
        e[i] = h[i]
        X0 += [x0 + e, x0 - e]
    _, X = model.simulate(np.array(X0), T, T / n_steps)
    xT = X[-1]
    closure = float(np.linalg.norm((xT[0] - x0) / model.scale))  # should be ~0 if the orbit is invariant
    M = np.stack([(xT[1 + 2 * i] - xT[2 + 2 * i]) / (2 * h[i]) for i in range(4)], 1)
    mu = np.linalg.eigvals(M)
    k = int(np.argmin(np.abs(mu - 1.0)))
    trivial = mu[k]
    nontriv = np.delete(mu, k)
    nontriv = nontriv[np.argsort(-np.abs(nontriv))]
    return dict(period=T, closure=closure, trivial=complex(trivial), mu=[complex(m) for m in nontriv])


def holding_input(model, orb):
    """u from the trained controller against the unique holding input on the target orbit (rho = rho_dot = 0).
    The holding input keeps rho_dot' = f_4 + g_4 u = 0, so u_hold = -f_4 / g_4."""
    torch = model.torch
    x = torch.tensor(
        np.concatenate([orb, np.zeros((len(orb), 2))], 1), dtype=model.dtype, device=model.device
    ).requires_grad_(True)
    with torch.enable_grad():
        u = model.cl.step(x).u.detach()[:, 0]
    with torch.no_grad():
        f, g = model.plant.f(x), model.plant.g(x)
        u_hold = -f[:, 3] / g[:, 3, 0]
    u, u_hold = u.cpu().numpy().astype(float), u_hold.cpu().numpy().astype(float)
    err = np.abs(u - u_hold)
    return dict(
        max_abs=float(err.max()),
        max_rel=float(err.max() / np.abs(u_hold).max()),
        u_hold_range=[float(u_hold.min()), float(u_hold.max())],
    )


def outside_counts(model, ics, tic):
    """for each IC, which training range it lies outside of"""
    s, Hs = model.spec, model.Hp_star
    lo, hi = min(np.ravel(tic["e_ratio"])), max(np.ravel(tic["e_ratio"]))
    r = model.Hp(ics[:, 0], ics[:, 1]) / Hs
    out = dict(
        theta=np.abs(ics[:, 0] - s.theta0) > tic["theta_frac"] * s.amp,
        Hp=(r < lo) | (r > hi),
        rho=np.abs(ics[:, 2]) > tic["rho_max"],
        rho_dot=np.abs(ics[:, 3]) > tic["rho_dot_max"],
    )
    out["any"] = np.logical_or.reduce(list(out.values()))
    return out


def settling_times(t, dist, tol):
    """first time after which the distance to the orbit stays below tol (nan if never)"""
    above = dist >= tol  # (T, B)
    last = np.where(above.any(0), above.shape[0] - 1 - np.argmax(above[::-1], 0), -1)
    ts = np.full(dist.shape[1], np.nan)
    ok = last < dist.shape[0] - 1
    ts[ok] = t[last[ok] + 1]
    return ts


def cached(cfg, ck_path, tag, params, fn):
    """result of fn() cached as a pickle in cache_dir, keyed by the checkpoint file and params; set
    cfg[tag]["recompute"] = true to force recomputation"""
    import hashlib

    stat = ck_path.stat()
    key = dict(ckpt=str(ck_path.resolve()), size=stat.st_size, mtime=stat.st_mtime_ns, tag=tag, params=params)
    h = hashlib.md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:8]
    f = rpath(cfg["cache_dir"]) / f"pendubot_{tag}_{ck_path.stem}_{h}.pkl"
    if f.exists() and not (cfg.get(tag) or {}).get("recompute", False):
        print(f"[{tag}] loaded cache {f}")
        with open(f, "rb") as fh:
            return pickle.load(fh)
    out = fn()
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "wb") as fh:
        pickle.dump(out, fh)
    print(f"[{tag}] saved cache {f}")
    return out


# ----------------------------------------------------------------------------- main
def main(argv=None):
    cfg = load_cfg(argv)
    st = cfg["style"]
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
    fq = cfg.get("floquet") or {}
    model64 = (
        model
        if model.dtype == model.torch.float64
        else PendubotNepd(ck_path, cfg.get("device", "cpu"), True)
        if fq.get("float64", True)
        else model
    )
    return render(cfg, model, model64, ck_path)


def render(cfg, model, model64, ck_path):
    st, lab = cfg["style"], cfg["labels"]
    spec, Hs = model.spec, model.Hp_star
    print(f"[fig] checkpoint {ck_path} (epoch {model.epoch}), H_p* = {Hs:.5g}")
    D = build_data(model, cfg, ck_path)
    t, X, Hp, eta, grp, stride, T = D["t"], D["X"], D["Hp"], D["eta"], D["group"], D["stride"], D["T"]
    names, gcfg = list(cfg["groups"]), cfg["groups"]
    col = {i: gcfg[g]["color"] for i, g in enumerate(names)}
    tic = model.cfg["ic"]

    # residual and distance
    w = np.array(cfg.get("eta_weights") or model.cfg["loss"].get("eta_weights") or [1.0, 1.0, 1.0])
    eta_w = np.linalg.norm(eta * w, axis=-1)  # (Ts, B)
    dist = np.abs(Hp[::stride] - Hs) / Hs + np.linalg.norm(X[::stride][..., 2:] / model.scale[2:], axis=-1)
    dist_full = np.abs(Hp - Hs) / Hs + np.linalg.norm(X[..., 2:] / model.scale[2:], axis=-1)
    orb = orbit_samples(spec, int(cfg["panel_c"].get("floor_points", 400)))
    eta_orb = model.eta(np.concatenate([orb, np.zeros((len(orb), 2))], 1))
    eta_orb_w = np.linalg.norm(eta_orb * w, axis=-1)

    # trajectories drawn in (a), (b)
    shown, first = [], 0
    for g in names:
        n = int(gcfg[g]["n"])
        shown += [first + j for j in range(min(int(gcfg[g].get("n_show", 3)), n))]
        first += n
    hl = cfg.get("highlight") or {}
    hi = None
    if hl:
        gi = names.index(hl["group"])
        hi = sum(int(gcfg[g]["n"]) for g in names[:gi]) + int(hl.get("index", 0))
        if hi not in shown:
            shown.append(hi)

    # layout: one row, (a) H_p and rho strips, (b) residual map, (c) on-orbit strip + residual vs distance
    fig = plt.figure(figsize=st["figsize"], constrained_layout=True)
    fig.get_layout_engine().set(wspace=float(st.get("wspace", 0.02)))  # extra gap between panels
    gs = fig.add_gridspec(1, 3, width_ratios=st.get("width_ratios", [1.0, 0.8, 1.1]))
    gb = gs[0].subgridspec(2, 1, hspace=0.08)
    aB = [fig.add_subplot(gb[0])]
    aB.append(fig.add_subplot(gb[1], sharex=aB[0]))
    aA = fig.add_subplot(gs[1])
    aC = fig.add_subplot(gs[2])

    def line(ax, x, y, i, alpha=None):
        ish = i == hi
        ax.plot(
            x,
            y,
            color=col[grp[i]],
            lw=st["traj_lw_hi"] if ish else st["traj_lw"],
            alpha=1.0 if ish else (st["traj_alpha"] if alpha is None else alpha),
            zorder=7 if ish else 5,
        )

    # (b) matching residual on the manifold rho = rho_dot = 0, over the (theta, omega) plane
    pa = cfg["panel_a"]
    xl = nums(pa["xlim"]) if pa.get("xlim") else pad(orb[:, 0].min(), orb[:, 0].max(), 0.35)
    yl = nums(pa["ylim"]) if pa.get("ylim") else pad(orb[:, 1].min(), orb[:, 1].max(), 0.35)
    g_ = int(pa.get("grid", 150))
    TH, OM = np.meshgrid(np.linspace(*xl, g_), np.linspace(*yl, g_))
    Xg = np.stack([TH.ravel(), OM.ravel(), np.zeros(TH.size), np.zeros(TH.size)], 1)
    Eg = cached(
        cfg,
        ck_path,
        "panel_a",
        dict(xl=xl, yl=yl, grid=g_, w=w.tolist(), dtype=str(model.dtype)),
        lambda: np.linalg.norm(model.eta(Xg) * w, axis=-1).reshape(TH.shape),
    )
    vmin = float(pa.get("vmin", 1e-3))
    vmax = float(pa["vmax"]) if pa.get("vmax") else float(Eg.max())
    im = aA.pcolormesh(
        TH,
        OM,
        np.clip(Eg, vmin, vmax),
        cmap=st.get("eta_cmap", "magma"),
        shading="auto",
        norm=matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax),
        rasterized=True,
        zorder=1,
    )
    Hg = model.Hp(TH, OM)
    aA.contour(
        TH,
        OM,
        Hg,
        levels=int(pa.get("n_lines", 8)),
        colors="0.6",
        linewidths=st["contour_lw"],
        alpha=st["contour_alpha"],
        zorder=2,
    )
    if pa.get("show_footprint", True):  # training region, outline only
        lo_r, hi_r = min(np.ravel(tic["e_ratio"])), max(np.ravel(tic["e_ratio"]))
        foot = np.minimum.reduce(
            [
                (tic["theta_frac"] * spec.amp - np.abs(TH - spec.theta0)) / (tic["theta_frac"] * spec.amp),
                Hg / Hs - lo_r,
                hi_r - Hg / Hs,
            ]
        )
        aA.contour(TH, OM, foot, levels=[0.0], colors=[st["box_edge"]], linewidths=st["box_lw"], zorder=3)
    oc = np.vstack([orb, orb[:1]])  # close the curve
    dash = pa.get("orbit_dashes")  # [on, off] in points; null -> solid
    aA.plot(
        oc[:, 0],
        oc[:, 1],
        color=st.get("orbit_color_a", "c"),
        lw=float(pa.get("orbit_lw", st["traj_lw"])),
        alpha=float(pa.get("orbit_alpha", 1.0)),
        zorder=4,
        **({"dashes": nums(dash)} if dash else {}),
    )
    if pa.get("show_highlight", False) and hi is not None:
        na = int(round(float(pa.get("n_periods", 3.0)) * T / (t[1] - t[0])))
        aA.plot(X[: na + 1, hi, 0], X[: na + 1, hi, 1], color=col[grp[hi]], lw=st["traj_lw"], zorder=5)
    aA.set(xlim=xl, ylim=yl, xlabel=lab["theta"], ylabel=lab["omega"])
    if pa.get("colorbar", True):
        cb = fig.colorbar(im, ax=aA, pad=0.02, fraction=0.06)
        cb.ax.set_title(lab["eta"], fontsize=st["tick_fontsize"], pad=3)  # on top, clear of (c)'s y-label
        cb.ax.tick_params(labelsize=st["tick_fontsize"] - 1)

    # (a) H_p and rho strips with training bands
    pb = cfg["panel_b"]
    t_end = min(t[-1], float(pb.get("t_max") or t[-1]))
    nb = int(round(t_end / (t[1] - t[0])))
    drawn = range(X.shape[1]) if pb.get("all_ics", True) else shown
    order = sorted(drawn, key=lambda j: (j == hi, grp[j] == 0))  # outside first, highlight on top
    lo_r, hi_r = min(np.ravel(tic["e_ratio"])), max(np.ravel(tic["e_ratio"]))
    strips = [
        (Hp, (lo_r * Hs, hi_r * Hs), Hs, lab["Hp"], pb.get("ylim_Hp")),
        (X[..., 2], (-tic["rho_max"], tic["rho_max"]), 0.0, lab["rho"], pb.get("ylim_rho")),
    ]
    for ax, (y, (blo, bhi), ref, yl_, ylim) in zip(aB, strips, strict=False):
        if pb.get("band_on_top", False):  # translucent, above the trajectories
            ax.axhspan(
                blo,
                bhi,
                facecolor=to_rgba(st["band_fill"], float(pb.get("band_alpha", 0.3))),
                edgecolor=st["band_edge"],
                lw=0.5,
                zorder=8,
            )
        else:
            ax.axhspan(blo, bhi, color=st["band_fill"], ec=st["band_edge"], lw=0.5, zorder=1)
        for i in order:
            line(ax, t[: nb + 1], y[: nb + 1, i], i, alpha=pb.get("alpha", 0.35) if i not in shown else None)
        ax.axhline(ref, color="k", ls="--", lw=st["zero_lw"], zorder=9)
        ax.set_ylabel(yl_)
        if ylim:
            ax.set_ylim(nums(ylim))
        ax.grid(True, lw=0.3, alpha=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    aB[0].tick_params(labelbottom=False)
    aB[1].set(xlabel=lab["time"], xlim=(0, t[nb]))

    # (c) residual against distance
    pc = cfg["panel_c"]
    ymin = float(pc.get("ymin", 1e-9))
    clip = lambda v: np.maximum(v, ymin * 1.3)  # values below the axis sit on its edge
    ss = int(pc.get("scatter_stride", 3))
    ts = t[::stride][: len(dist)][::ss]  # time of each residual sample
    tt = np.broadcast_to(ts[:, None], dist[::ss].shape).ravel()
    xs, ys = dist[::ss].ravel(), clip(eta_w[::ss].ravel())
    o = np.argsort(tt) if pc.get("late_on_top", True) else np.argsort(-tt)
    tmax = float(pc["time_vmax"]) if pc.get("time_vmax") else float(tt.max())
    tnorm = (
        matplotlib.colors.LogNorm(vmin=float(pc.get("time_vmin", 0.05)), vmax=tmax)
        if pc.get("time_log", False)
        else matplotlib.colors.Normalize(vmin=0.0, vmax=tmax)
    )
    sc = aC.scatter(
        xs[o],
        ys[o],
        s=st["scatter_s"],
        c=np.clip(tt[o], tnorm.vmin, None),
        cmap=pc.get("time_cmap", "viridis"),
        norm=tnorm,
        alpha=float(pc.get("time_alpha", 0.5)),
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    cax = aC.inset_axes(
        nums(pc.get("time_cbar_box", [0.52, 0.10, 0.42, 0.045]))
    )  # horizontal bar inside (c), empty corner
    cbt = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="max" if tmax < tt.max() else "neither")
    cax.set_zorder(8)  # bar over the on-orbit line (6), line over the dots (3)
    cbt.solids.set(alpha=1.0)
    cbt.set_label(lab.get("time", "time [s]"), fontsize=st["tick_fontsize"] - 1, labelpad=1)
    cbt.ax.tick_params(
        labelsize=st["tick_fontsize"] - 2,
        length=float(pc.get("time_cbar_tick_len", 2)),
        pad=1,
        direction=pc.get("time_cbar_tick_dir", "out"),
    )
    tk = pc.get("time_cbar_ticks", None)  # null -> matplotlib default
    if tk == "middle":  # one tick, mid-range
        tk = [0.5 * (tnorm.vmin + tnorm.vmax)] if not pc.get("time_log", False) else [np.sqrt(tnorm.vmin * tnorm.vmax)]
    if tk is not None:
        cbt.set_ticks(nums(tk))
        cbt.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        cbt.ax.minorticks_off()
    xc, med, *_ = binned(dist.ravel(), eta_w.ravel(), int(pc.get("n_bins", 30)))
    aC.plot(xc, med, color="k", lw=st["median_lw"], zorder=5)
    floor = float(np.median(eta_orb_w))
    yo = max(floor, ymin * 1.3)  # median residual on the orbit
    aC.axhline(yo, color="k", ls=pc.get("on_orbit_ls", ":"), lw=float(pc.get("on_orbit_lw", 1.2)), zorder=6)
    above = med > 10 * max(floor, ymin)  # bins clear of the on-orbit level
    if pc.get("slope_ref", True) and above.sum() >= 2:  # slope-1 guide through a mid bin
        xa, ma = xc[above], med[above]
        k = len(xa) // 2
        xr = np.array([xa[0], xa[-1]])
        aC.plot(xr, ma[k] * xr / xa[k] * float(pc.get("slope_ref_offset", 0.1)), color="0.35", ls=":", lw=0.9, zorder=4)
    aC.set_ylabel(lab["eta"])
    hc = [
        Line2D([], [], color="k", lw=st["median_lw"]),
        Line2D([], [], color="k", ls=pc.get("on_orbit_ls", ":"), lw=float(pc.get("on_orbit_lw", 1.2))),
    ]
    lc = [lab["median"], lab["on_orbit"]]
    if pc.get("slope_ref", True):
        hc.append(Line2D([], [], color="0.35", ls=":", lw=0.9))
        lc.append(lab["slope_ref"])
    legc = aC.legend(hc, lc, loc="upper left", frameon=False, handlelength=2.0, fontsize=st["legend_fontsize"] - 1)
    legc.set_in_layout(False)  # keep the legend from squeezing (c)
    aC.set(xscale="log", yscale="log", xlabel=lab["dist"])
    aC.set_xlim(nums(pc["xlim"]) if pc.get("xlim") else (xc.min() / 5, np.nanmax(dist) * 2))
    aC.set_ylim(bottom=ymin, top=float(pc["ymax"]) if pc.get("ymax") else None)
    aC.grid(True, which="major", lw=0.3, alpha=0.5)
    for sp in ("top", "right"):
        aC.spines[sp].set_visible(False)

    # legend and titles
    hs = [Line2D([], [], color=gcfg[g]["color"], lw=st["traj_lw_hi"]) for g in names]
    ls_ = [gcfg[g]["label"] for g in names]
    odash = cfg["panel_a"].get("orbit_dashes")  # legend handle matches the dashed orbit in (b)
    on_top = cfg["panel_b"].get("band_on_top", False)
    band_fc = to_rgba(st["band_fill"], float(cfg["panel_b"].get("band_alpha", 0.3))) if on_top else st["band_fill"]
    lo_ = cfg.get("legend_orbit") or {}  # legend-only handle: two clear dashes
    hs += [
        Line2D(
            [],
            [],
            color=st.get("orbit_color_a", "c"),
            lw=float(lo_.get("lw", 1.8)),
            alpha=float(cfg["panel_a"].get("orbit_alpha", 1.0)),
            **({"dashes": nums(lo_.get("dashes", [2.8, 2.8]))} if odash else {}),
        ),
        Patch(facecolor=band_fc, edgecolor=st["band_edge"], lw=0.6),
    ]
    ls_ += [lab["target_orbit"], lab["train_region"]]
    shared_legend(fig, hs, ls_, cfg["legend"])
    for ax, ttl in zip((aB[0], aA, aC), cfg["panel_titles"], strict=False):
        ax.set_title(ttl, loc="left", fontweight="bold")

    # ------------------------------------------------------------------ statistics
    stats = dict(checkpoint=rel(ck_path), epoch=model.epoch, Hp_star=Hs)
    fqc = cfg.get("floquet") or {}
    fq_par = dict(n_steps=int(fqc.get("n_steps", 4000)), eps=float(fqc.get("eps", 1e-6)), dtype=str(model64.dtype))
    fq = cached(cfg, ck_path, "floquet", fq_par, lambda: floquet(model64, fq_par["n_steps"], fq_par["eps"]))
    stats["floquet"] = dict(
        period=fq["period"],
        closure=fq["closure"],
        trivial=[fq["trivial"].real, fq["trivial"].imag],
        mu=[[m.real, m.imag] for m in fq["mu"]],
        abs_mu=[abs(m) for m in fq["mu"]],
    )
    print(f"[floquet] period {fq['period']:.4f} s, closure {fq['closure']:.2e}, trivial {fq['trivial']:.6f}")
    print(
        f"[floquet] nontrivial multipliers {np.round(fq['mu'], 5).tolist()}, "
        f"|mu| {np.round(stats['floquet']['abs_mu'], 5).tolist()}"
    )

    hold = cached(
        cfg, ck_path, "floquet", dict(fq_par, kind="hold", n_orb=len(orb)), lambda: holding_input(model64, orb)
    )
    stats["holding_input"] = hold
    print(
        f"[hold] max |u - u_hold| on the orbit = {hold['max_abs']:.2e} "
        f"(relative to max |u_hold|: {hold['max_rel']:.2e})"
    )

    stats["eta_on_orbit"] = dict(
        median=floor, max=float(eta_orb_w.max()), row_median=np.median(np.abs(eta_orb), 0).tolist()
    )
    stats["eta_row_median_all"] = np.median(np.abs(eta.reshape(-1, 3)), 0).tolist()
    print(f"[eta] on-orbit weighted |eta|: median {floor:.2e}, max {eta_orb_w.max():.2e}")
    big = med > 10 * max(floor, 1e-12)
    if big.sum() >= 3:
        stats["eta_slope"] = float(np.polyfit(np.log10(xc[big]), np.log10(med[big]), 1)[0])
        print(f"[eta] log-log slope of median |eta| against d: {stats['eta_slope']:.2f} (1 = proportional)")

    tol = float(cfg.get("converge_tol", 0.05))
    tail = slice(int(0.9 * len(t)), None)
    d_tail = dist_full[tail].mean(0)
    t_set = settling_times(t, dist_full, tol)
    oc = outside_counts(model, D["ics"], tic)
    stats["groups"] = {}
    for gi, g in enumerate(names):
        m = grp == gi
        ts = t_set[m]
        gs_ = dict(
            n=int(m.sum()),
            converged=int((d_tail[m] < tol).sum()),
            outside={k: int(v[m].sum()) for k, v in oc.items()},
            settle_median=float(np.nanmedian(ts)) if np.isfinite(ts).any() else None,
            settle_max=float(np.nanmax(ts)) if np.isfinite(ts).any() else None,
        )
        stats["groups"][g] = gs_
        print(
            f"[group] {g}: {gs_['converged']}/{gs_['n']} converged (d < {tol}); outside training {gs_['outside']}; "
            f"settling time median {gs_['settle_median']} s, max {gs_['settle_max']} s"
        )

    # save
    sv = cfg["save"]
    out = rpath(sv["dir"])
    out.mkdir(parents=True, exist_ok=True)
    name = sv["name"] + (f"_{ck_path.stem}" if sv.get("append_checkpoint_tag") else "")
    for ext in sv["formats"]:
        fig.savefig(out / f"{name}.{ext}", dpi=sv["dpi"], bbox_inches="tight", pad_inches=0.03)
        print(f"[fig] saved {out / f'{name}.{ext}'}")
    with open(out / f"{name}_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(f"[stats] saved {out / f'{name}_stats.json'}")
    return fig, stats


if __name__ == "__main__":
    main(sys.argv[1:])
