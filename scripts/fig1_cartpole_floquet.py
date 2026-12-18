"""Numbers for the cart-pole results (Sec. 4.1): Floquet multipliers, steady amplitude error, residual on the orbit.

    python scripts/fig1_cartpole_floquet.py configs/fig1_cartpole.yaml [--set floquet.t_burn=80 checkpoint=final]

1. Floquet multipliers of the closed-loop limit cycle (per nepd_runs pump_scale). Shooting + Newton on (x0, T) with the
   phase condition x0[k] = c finds the periodic orbit of the *actual* closed loop (inexact matching included); the
   monodromy matrix M = d phi_T / d x0 comes from batched central differences. One multiplier is trivial
   (= 1, eigenvector F(x0)); the largest |mu| of the others decides local stability (< 1: exponentially orbitally
   stable). Checks: |M F - F|/|F| and det M vs exp(oint div F dt).  Float64.
2. On the realised orbit (the Newton solution): matching residual |eta| (RMS, max, and RMS relative to RMS |theta_dot|),
   max |Phi|/|H_p*| (how close the orbit lies to the learned level set), and the orbit's own amplitude error.
3. Steady amplitude error over ALL out-of-training trajectories of panel (d) (same cached trajectories as the figure):
   A_i = max |theta| over the last `amp_tail_s` seconds (default: two orbit periods); error_i = (A_i - theta*) / theta*;
   reported as mean (signed and absolute), std and max, plus how many trajectories converged.
4. Check that trajectories from the TRAINING distribution (theta0 = +/-U(range), omega0 = 0) all converge.
The realised orbit is saved to <cache_dir>/floquet_orbit_<run>_<ckpt>_a<alpha>.npz for scripts/plot_eta_cartpole.py.
Config: run / checkpoint / nepd_runs / abc.x0 / panel_d / sim.dt from the figure yaml; options in its `floquet:` block.
"""

import json
import sys

import numpy as np
from cartpole_plotting import load_cfg, num, nums, rel, resolve_checkpoint, rpath, wrap_to_pi

DEFAULTS = dict(
    x0=None,
    pump_scales=None,
    t_burn=60.0,
    burn_dt=0.02,
    steps=1200,
    eps=1e-6,
    tol=1e-10,
    max_iter=12,
    section=dict(index=0, value=0.0, direction="up"),
    n_train_check=64,
    amp_tail_s=None,
    seed=0,
)


# ----------------------------------------------------------------------------- orbit + monodromy (no torch)
def crossings(S, k, c, up):
    """indices i (and fractions a) where component k of the sampled path S crosses c between sample i and i+1"""
    s = S[:, k] - c
    cond = ((s[:-1] < 0) & (s[1:] >= 0)) if up else ((s[:-1] > 0) & (s[1:] <= 0))
    idx = np.where(cond)[0]
    return idx, -s[idx] / (s[idx + 1] - s[idx])


def analyse(flow, vec, div, x0, p, log=print):
    """flow(X0 (B,n), T, N) -> states (N+1, B, n), RK4 with step T/N
    vec(X (B,n)) -> F;  div(S (m,n)) -> div F per row"""
    k, c, up = p["section"]["index"], p["section"]["value"], p["section"]["direction"] == "up"
    # 1. burn-in towards the orbit; initial guess (x0, T) from the last two section crossings
    nb = int(round(p["t_burn"] / p["burn_dt"]))
    S = flow(np.asarray(x0, float)[None], p["t_burn"], nb)[:, 0]
    idx, a = crossings(S, k, c, up)
    if len(idx) < 3:
        raise RuntimeError(
            "fewer than 3 section crossings in the burn-in: the path is not on a periodic orbit yet, "
            "or the section is wrong (check floquet.x0 / t_burn / section)"
        )
    x = S[idx[-1]] + a[-1] * (S[idx[-1] + 1] - S[idx[-1]])
    T = (idx[-1] + a[-1] - idx[-2] - a[-2]) * p["t_burn"] / nb
    n, N, eps = len(x), int(p["steps"]), p["eps"]
    # 2. Newton on (x0, T):  phi_T(x0) - x0 = 0  and  x0[k] = c
    for it in range(p["max_iter"]):
        S = flow(np.vstack([x, x + eps * np.eye(n), x - eps * np.eye(n)]), T, N)  # base, +eps e_j, -eps e_j
        M = ((S[-1, 1 : n + 1] - S[-1, n + 1 :]) / (2 * eps)).T  # M[:, j] = d phi / d x0_j
        R = np.concatenate([S[-1, 0] - x, [x[k] - c]])
        log(f"  Newton {it}: |R|_inf = {np.abs(R).max():.2e}   T = {T:.8f}")
        if np.abs(R).max() < p["tol"]:
            break
        J = np.zeros((n + 1, n + 1))
        J[:n, :n], J[:n, n], J[n, k] = M - np.eye(n), vec(S[-1, :1])[0], 1.0
        dz = np.linalg.solve(J, -R)
        x, T = x + dz[:n], T + dz[n]
    else:
        log("  WARNING: Newton did not reach tol; results below use the last iterate")
    # 3. multipliers and checks
    mu = np.linalg.eigvals(M)
    i = int(np.argmin(np.abs(mu - 1.0)))
    rest = np.delete(mu, i)
    big = rest[int(np.argmax(np.abs(rest)))] if len(rest) else None
    F0 = vec(x[None])[0]
    dv = div(S[:, 0])
    integral = (T / N) * (dv.sum() - 0.5 * (dv[0] + dv[-1]))
    return dict(
        T=float(T),
        x0=x.tolist(),
        multipliers=[[float(m.real), float(m.imag)] for m in mu],
        trivial=[float(mu[i].real), float(mu[i].imag)],
        mu_max=None if big is None else [float(big.real), float(big.imag)],
        abs_mu_max=None if big is None else float(abs(big)),
        exponent=None if big is None else float(np.log(abs(big)) / T),
        trivial_residual=float(np.linalg.norm(M @ F0 - F0) / np.linalg.norm(F0)),
        det_M=float(np.linalg.det(M)),
        exp_int_div=float(np.exp(integral)),
        orbit=S[:, 0].copy(),
    )  # (N+1, n) nodes over one period


# ----------------------------------------------------------------------------- the paragraph's numbers (no torch)
def amplitude_errors(t, X, theta_star, tail_s):
    """X (T+1, B, 2): peak |theta| over the last tail_s seconds and its signed relative error [%] to theta_star"""
    m = t >= t[-1] - tail_s
    A = np.abs(wrap_to_pi(X[m][..., 0])).max(0)
    return A, 100.0 * (A - theta_star) / theta_star


def converged_mask(Hp_traj, Hs, tol):
    """tail mean |Phi|/|H_p*| < tol over the last 10% of each trajectory (False if non-finite)"""
    phi = np.abs(Hp_traj - Hs) / abs(Hs)
    with np.errstate(invalid="ignore"):
        return phi[-max(1, int(0.1 * len(phi))) :].mean(0) < tol


def orbit_residual(orbit, eta):
    """matching residual on the realised orbit (nodes[:-1] = one period); eta (N+1, n_perp)"""
    e, om = np.linalg.norm(eta[:-1], axis=1), orbit[:-1, 1]
    rms = lambda v: float(np.sqrt(np.mean(v**2)))
    return dict(
        eta_rms=rms(e),
        eta_max=float(e.max()),
        eta_rms_over_omega_rms_pct=100 * rms(e) / rms(om),
        eta_max_over_omega_max_pct=100 * float(e.max()) / float(np.abs(om).max()),
    )


# ----------------------------------------------------------------------------- main (torch)
def main(argv=None):
    cfg = load_cfg(argv)
    p = {**DEFAULTS, **(cfg.get("floquet") or {})}
    p["section"] = {**DEFAULTS["section"], **p["section"]}
    ck = resolve_checkpoint(cfg)
    import torch
    from cartpole_plotting import Nepd, panel_d_data

    from nepd.build import load
    from nepd.closed_loop import rollout

    _, ctrl, cl, ckd = load(str(ck), cfg.get("device", "cpu"))
    cl.double()
    dev = next(cl.parameters()).device
    Hs = float(ctrl.osc.Hp_star)
    theta_star = (
        num(cfg["theta_star"]) if cfg.get("theta_star") is not None else float(ckd["cfg"]["loss"]["peak_target"])
    )

    def tt(X):
        return torch.tensor(np.asarray(X, float), dtype=torch.float64, device=dev)

    def flow(X0, T, N):
        return rollout(cl, tt(X0), T / N, N, None, grad=False).cpu().numpy()

    def vec(X):
        with torch.enable_grad():
            return cl.step(tt(X).requires_grad_(True)).dxdt.detach().cpu().numpy()

    def eta_fn(X):
        with torch.enable_grad():
            return cl.step(tt(X).requires_grad_(True)).eta.detach().cpu().numpy()

    def Hp_fn(X):
        with torch.no_grad():
            return ctrl.osc(tt(X)[:, :2]).squeeze(1).cpu().numpy()

    def div(S):
        with torch.enable_grad():
            x = tt(S).requires_grad_(True)
            F = cl.step(x).dxdt
            tr = sum(torch.autograd.grad(F[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(x.shape[1]))
        return tr.detach().cpu().numpy()

    x0 = nums(p["x0"] if p["x0"] is not None else cfg["abc"]["x0"])
    scales = p["pump_scales"] or [r["pump_scale"] for r in cfg.get("nepd_runs", [{"pump_scale": 1.0}])]
    results, cache = {}, rpath(cfg.get("cache_dir", "figure_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    for a in scales:
        if hasattr(ctrl, "pump_scale"):
            ctrl.pump_scale = float(a)
        elif abs(a - 1.0) > 1e-12:
            raise RuntimeError("controller has no pump_scale attribute; use controller.py")
        print(f"[floquet] {ck.parent.name}/{ck.stem}, pump_scale {a}")
        r = analyse(flow, vec, div, x0, p)
        orbit = r.pop("orbit")
        np.savez(
            cache / f"floquet_orbit_{ck.parent.name}_{ck.stem}_a{float(a):g}.npz", orbit=orbit, T=r["T"], alpha=float(a)
        )
        # realised orbit: matching residual, closeness to the learned level set, own amplitude error
        r.update(orbit_residual(orbit, eta_fn(orbit)))
        r["phi_orbit_max_pct"] = float(100 * np.abs(Hp_fn(orbit) - Hs).max() / abs(Hs))
        r["orbit_amplitude"] = float(np.abs(wrap_to_pi(orbit[:, 0])).max())
        r["orbit_amp_err_pct"] = float(100 * (r["orbit_amplitude"] - theta_star) / theta_star)
        results[str(a)] = r
        print(f"  period T = {r['T']:.6f} s, orbit point x0 = {np.round(r['x0'], 6).tolist()}")
        print("  multipliers: " + ", ".join(f"{m[0]:.6g}{m[1]:+.3g}j" for m in r["multipliers"]))
        if r["mu_max"] is not None:
            print(
                f"  largest nontrivial |mu| = {r['abs_mu_max']:.6g}  "
                f"(exponent ln|mu|/T = {r['exponent']:.4g} 1/s)  ->  "
                f"{'stable' if r['abs_mu_max'] < 1 else 'UNSTABLE'}"
            )
        print(
            f"  checks: |M F - F|/|F| = {r['trivial_residual']:.2e};  det M = {r['det_M']:.8g} vs exp(int div) = "
            f"{r['exp_int_div']:.8g}"
        )
        print(
            f"  realised orbit: |eta| RMS = {r['eta_rms']:.3e}, max = {r['eta_max']:.3e}; RMS|eta| / RMS|theta_dot| = "
            f"{r['eta_rms_over_omega_rms_pct']:.3g}%  (max/max = {r['eta_max_over_omega_max_pct']:.3g}%)"
        )
        print(
            f"  realised orbit vs learned level set: max |Phi|/|H_p*| = {r['phi_orbit_max_pct']:.3g}%;  "
            f"orbit amplitude {r['orbit_amplitude']:.5f} vs theta* {theta_star:.5f} "
            f"-> error {r['orbit_amp_err_pct']:+.3g}%"
        )

    # steady amplitude error over all out-of-training trajectories (panel d), and the training-range check
    extra = {}
    nepd = Nepd(ck, cfg.get("device", "cpu"))
    pd_, dt = cfg["panel_d"], num(cfg["sim"]["dt"])
    tol = float(pd_.get("converge_tol", 0.05))
    Tref = next((r["T"] for a, r in results.items() if abs(float(a) - float(pd_.get("pump_scale", 1.0))) < 1e-12), None)
    t_d, ics, Xd = panel_d_data(nepd, cfg, ck)
    tail_s = float(p["amp_tail_s"]) if p["amp_tail_s"] else (2 * Tref if Tref else 0.25 * t_d[-1])
    A, err = amplitude_errors(t_d, Xd, theta_star, tail_s)
    ok = converged_mask(nepd.Hp(Xd[..., 0], Xd[..., 1]), Hs, tol)
    fin = np.isfinite(err)
    print(
        f"[amplitude] out-of-training trajectories (panel d, n = {len(err)}, tail {tail_s:.2f} s, "
        f"theta* = {theta_star:.4f}):"
    )
    print(
        f"  mean |error| = {np.abs(err[fin]).mean():.3g}%   mean signed error = {err[fin].mean():+.3g}%   "
        f"std = {err[fin].std():.3g}%   max |error| = {np.abs(err[fin]).max():.3g}%"
    )
    print(
        f"  converged (tail |Phi|/|H_p*| < {tol}): {int(ok.sum())}/{len(ok)};  mean |error| over converged only = "
        f"{np.abs(err[ok & fin]).mean() if (ok & fin).any() else float('nan'):.3g}%;  non-finite: {int((~fin).sum())}"
    )
    extra["amplitude_out_of_training"] = dict(
        n=int(len(err)),
        tail_s=tail_s,
        theta_star=theta_star,
        mean_abs_err_pct=float(np.abs(err[fin]).mean()),
        mean_signed_err_pct=float(err[fin].mean()),
        std_pct=float(err[fin].std()),
        max_abs_err_pct=float(np.abs(err[fin]).max()),
        converged=int(ok.sum()),
        per_trajectory_err_pct=err.tolist(),
    )
    if p["n_train_check"]:
        rng = np.random.default_rng(int(p["seed"]))
        lo, hi = ckd["cfg"]["ic"]["theta_range"]
        th0 = rng.uniform(lo, hi, int(p["n_train_check"])) * rng.choice([-1.0, 1.0], int(p["n_train_check"]))
        t_c, Xc, _ = nepd.simulate(np.stack([th0, np.zeros_like(th0)], 1), num(pd_["t_max"]), dt, 1.0)
        okc = converged_mask(nepd.Hp(Xc[..., 0], Xc[..., 1]), Hs, tol)
        Ac, errc = amplitude_errors(t_c, Xc, theta_star, tail_s)
        print(
            f"[training range] {int(okc.sum())}/{len(okc)} trajectories "
            f"from theta0 = +/-U({lo:.3f}, {hi:.3f}), omega0 = 0 "
            f"converge (tol {tol}); mean |amplitude error| = {np.abs(errc[np.isfinite(errc)]).mean():.3g}%"
        )
        extra["training_range"] = dict(
            n=int(len(okc)),
            converged=int(okc.sum()),
            tol=tol,
            mean_abs_amp_err_pct=float(np.abs(errc[np.isfinite(errc)]).mean()),
        )
    out = rpath(cfg["save"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if ck.stem == "best_val" else f"_{ck.stem}"
    f = out / f"{cfg['save']['name']}{tag}_floquet.json"
    with open(f, "w") as fh:
        json.dump(dict(checkpoint=rel(ck), x0_burn_in=x0, params=p, results=results, **extra), fh, indent=2)
    print(f"[floquet] saved {f}")


if __name__ == "__main__":
    main(sys.argv[1:])
