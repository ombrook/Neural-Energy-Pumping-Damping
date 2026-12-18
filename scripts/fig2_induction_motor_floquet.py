"""Numbers for the induction-motor results (Sec. 4.2): Floquet multipliers, steady-state errors, residual on the orbit.

    python scripts/fig2_induction_motor_floquet.py configs/fig2_induction_motor.yaml [--set floquet.t_burn=60]

Mirrors scripts/fig1_cartpole_floquet.py (same shooting + Newton + monodromy routine, copied below), for the trained
closed loop as learned (pump_scale = damp_scale = 1 unless floquet.scales says otherwise).
1. Floquet multipliers of the closed-loop limit cycle. Shooting + Newton on (x0, T) with the phase condition
   psi_2(x0) = 0 (flux crossing the psi_1 axis, once per revolution) finds the periodic orbit of the actual closed loop;
   the monodromy M = d phi_T / d x0 comes from batched central differences. One multiplier is trivial (= 1); the other
   two decide local stability (all |mu| < 1: exponentially orbitally stable). Checks: |M F - F|/|F| and
   det M vs exp(oint div F dt). Float64.
2. On the realised orbit: matching residual |eta| (RMS and max, and RMS |eta| relative to RMS |x_dot|; the step's
   g_perp has orthonormal rows, so |eta| = |x_dot - F_d|), and the orbit's steady errors max | |psi| - beta* | and
   max |omega - omega*|.
3. Steady-state errors over the many-IC trajectories of the main figure (same cached trajectories): tail max of
   | |psi| - beta* | and |omega - omega*| per trajectory, split inside / outside the training range, plus how many
   converged (both below summary.tol_psi / tol_omega).
4. Check that trajectories from the TRAINING distribution (psi0 ~ U([-psi_max, psi_max]^2), omega0 ~ U(omega* +/- dev))
   all converge.
Saves a json with everything to <save.dir>/<save.name>_floquet.json.
"""

import json
import sys

import numpy as np
from fig2_induction_motor import make_ics, many_data
from nepd_eval import Nepd, load_cfg, num, nums, rel, resolve_checkpoint, rpath

DEFAULTS = dict(
    x0=[0.3, 0.2, 3.5],
    scales=[[1.0, 1.0]],
    t_burn=40.0,
    burn_dt=0.01,
    steps=1000,
    eps=1e-6,
    tol=1e-10,
    max_iter=12,
    section=dict(index=1, value=0.0, direction="up"),
    n_train_check=64,
    tail_frac=0.1,
    seed=0,
)


# ----------------------------------------------------------------------------- orbit + monodromy
# (copied unchanged from scripts/fig1_cartpole_floquet.py)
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


def main(argv=None):
    cfg = load_cfg(argv)
    p = {**DEFAULTS, **(cfg.get("floquet") or {})}
    p["section"] = {**DEFAULTS["section"], **p["section"]}
    ck = resolve_checkpoint(cfg)
    model = Nepd(ck, cfg.get("device", "cpu"), {"p": "pump_scale", "l": "damp_scale"}, double=True)
    import torch

    from nepd.closed_loop import rollout

    cl, ctrl = model.cl, model.ctrl
    mc = model.cfg
    beta, w_star = float(mc["controller"]["hp"]["Hp_star"]), float(mc["plant"]["omega_star"])
    psi_max, w_dev = float(mc["ic"]["psi_max"]), float(mc["ic"]["omega_dev"])
    dev = next(cl.parameters()).device

    def tt(X):
        return torch.tensor(np.asarray(X, float), dtype=torch.float64, device=dev)

    def flow(X0, T, N):
        return rollout(cl, tt(X0), T / N, N, None, grad=False).detach().cpu().numpy()

    def vec(X):
        with torch.enable_grad():
            return cl.step(tt(X).requires_grad_(True)).dxdt.detach().cpu().numpy()

    def eta_fn(X):
        with torch.enable_grad():
            return cl.step(tt(X).requires_grad_(True)).eta.detach().cpu().numpy()

    def div(S):
        with torch.enable_grad():
            x = tt(S).requires_grad_(True)
            F = cl.step(x).dxdt
            tr = sum(torch.autograd.grad(F[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(x.shape[1]))
        return tr.detach().cpu().numpy()

    rms = lambda v: float(np.sqrt(np.mean(np.asarray(v) ** 2)))
    results = {}
    for kp, kl in p["scales"]:
        ctrl.pump_scale, ctrl.damp_scale = float(kp), float(kl)
        tag = f"kp{float(kp):g}_kl{float(kl):g}"
        print(f"[floquet] {ck.parent.name}/{ck.stem}, pump_scale {kp}, damp_scale {kl}")
        r = analyse(flow, vec, div, nums(p["x0"]), p)
        orbit = r.pop("orbit")  # (N+1, 3) over one period
        e = np.linalg.norm(eta_fn(orbit[:-1]), axis=1)
        xd = np.linalg.norm(vec(orbit[:-1]), axis=1)
        rad = np.linalg.norm(orbit[:-1, :2], axis=1)
        r.update(
            eta_rms=rms(e),
            eta_max=float(e.max()),
            eta_rms_over_xdot_rms_pct=100 * rms(e) / rms(xd),
            orbit_psi_err_max=float(np.abs(rad - beta).max()),
            orbit_omega_err_max=float(np.abs(orbit[:-1, 2] - w_star).max()),
            orbit_omega_mean=float(orbit[:-1, 2].mean()),
        )
        results[tag] = r
        nontriv = [m for m in r["multipliers"] if abs(complex(*m) - complex(*r["trivial"])) > 1e-14]
        print(f"  period T = {r['T']:.6f} s (2 pi / omega* = {2 * np.pi / w_star:.6f} s)")
        print("  multipliers: " + ", ".join(f"{m[0]:.6g}{m[1]:+.3g}j" for m in r["multipliers"]))
        print(
            "  nontrivial |mu|: "
            + ", ".join(f"{abs(complex(*m)):.6g}" for m in nontriv)
            + f"  ->  {'stable' if r['abs_mu_max'] < 1 else 'UNSTABLE'}"
        )
        print(
            f"  checks: |M F - F|/|F| = {r['trivial_residual']:.2e};  det M = {r['det_M']:.8g} vs exp(int div) = "
            f"{r['exp_int_div']:.8g}"
        )
        print(
            f"  realised orbit: |eta| RMS = {r['eta_rms']:.3e}, max = {r['eta_max']:.3e}; "
            f"RMS|eta| / RMS|x_dot| = {r['eta_rms_over_xdot_rms_pct']:.3g}%"
        )
        print(
            f"  realised orbit steady errors: max ||psi|-beta*| = {r['orbit_psi_err_max']:.3e}, "
            f"max |omega-omega*| = {r['orbit_omega_err_max']:.3e} (mean omega {r['orbit_omega_mean']:.6f})"
        )
    ctrl.pump_scale, ctrl.damp_scale = 1.0, 1.0

    # steady-state errors over the many-IC trajectories of the main figure
    extra = {}
    sm = cfg.get("summary", {})
    tol_r, tol_w = float(sm.get("tol_psi", 1e-2)), float(sm.get("tol_omega", 1e-2))

    def tail_errors(t, X):
        k = max(1, int(p["tail_frac"] * len(t)))
        with np.errstate(invalid="ignore"):
            er = np.abs(np.linalg.norm(X[-k:, :, :2], axis=-1) - beta).max(0)
            ew = np.abs(X[-k:, :, 2] - w_star).max(0)
        return er, ew, (er < tol_r) & (ew < tol_w)

    ics = make_ics(cfg["ics"], psi_max, w_star, w_dev)
    n_tr = int(cfg["ics"]["n_train"])
    t, X = many_data(model, cfg, ck, ics, num(cfg["sim"]["dt"]), num(cfg["ics"]["t_max"]))
    er, ew, ok = tail_errors(t, X)
    for name, sl in (("inside training range", slice(0, n_tr)), ("outside training range", slice(n_tr, None))):
        o = ok[sl]
        print(
            f"[steady state] {name}: converged {int(o.sum())}/{len(o)}; over converged: "
            f"max ||psi|-beta*| = {np.nanmax(er[sl][o]) if o.any() else np.nan:.3e}, "
            f"max |omega-omega*| = {np.nanmax(ew[sl][o]) if o.any() else np.nan:.3e}"
        )
        extra[name.replace(" ", "_")] = dict(
            n=int(len(o)),
            converged=int(o.sum()),
            psi_err_max=float(np.nanmax(er[sl][o])) if o.any() else None,
            omega_err_max=float(np.nanmax(ew[sl][o])) if o.any() else None,
        )

    if p["n_train_check"]:
        rng = np.random.default_rng(int(p["seed"]))
        n = int(p["n_train_check"])
        x0s = np.c_[rng.uniform(-psi_max, psi_max, (n, 2)), rng.uniform(w_star - w_dev, w_star + w_dev, n)]
        x0s = x0s[np.linalg.norm(x0s[:, :2], axis=1) > 0.05]
        tc, Xc, _ = model.simulate(x0s, num(cfg["ics"]["t_max"]), num(cfg["sim"]["dt"]))
        erc, ewc, okc = tail_errors(tc, Xc)
        print(
            f"[training range] {int(okc.sum())}/{len(okc)} trajectories from the training distribution converge "
            f"(tol {tol_r}, {tol_w}); max steady ||psi|-beta*| = {np.nanmax(erc):.3e}, "
            f"max |omega-omega*| = {np.nanmax(ewc):.3e}"
        )
        extra["training_range"] = dict(
            n=int(len(okc)),
            converged=int(okc.sum()),
            psi_err_max=float(np.nanmax(erc)),
            omega_err_max=float(np.nanmax(ewc)),
        )

    out = rpath(cfg["save"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if ck.stem == "best_val" else f"_{ck.stem}"
    f = out / f"{cfg['save']['name']}{tag}_floquet.json"
    with open(f, "w") as fh:
        json.dump(dict(checkpoint=rel(ck), params=p, results=results, **extra), fh, indent=2)
    print(f"[floquet] saved {f}")


if __name__ == "__main__":
    main(sys.argv[1:])
