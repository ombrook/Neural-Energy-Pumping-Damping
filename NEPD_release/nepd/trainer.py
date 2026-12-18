"""Training loop: rollout -> loss -> step, wandb logging, eval-rollout plots, checkpoints.

L = lambda_eta * mean ||W eta||^2                      (all rollout points, or eta_points random samples)
  + lambda_p   * { mean |Phi| / H_p*   (orbit: phi)    (tail window)
                 | mean (max|x_p0 - x_eq0| - peak_target)^2   (orbit: peak) }
  + lambda_l   * mean ||w_l (x_l - x_l,eq)||           (tail window; w_l from loss.l_weights: list,
                                                        'scale' = 1/state_scale, or null = unweighted)
Logged every epoch on the training batch, and every val_every epochs on a fixed validation set (val/...):
  eta/rms_total, eta/rms_pump, eta/rms_cons   (eta = eta_pump + eta_cons, see closed_loop.eta_split), per-row rms.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from .build import build
from .closed_loop import eta_split, rollout


def horizon(cfg, plant):
    r = cfg["rollout"]
    t_max = r["n_periods"] * plant.spec.period() if "n_periods" in r else r["t_max"]
    return t_max, int(round(t_max / r["dt"]))


def l_weights(L, ctrl):
    lw = L.get("l_weights")
    if lw is None:
        return 1.0
    return 1.0 / ctrl.scale[2:] if lw == "scale" else ctrl.scale.new_tensor(lw)


def losses(cl, states, cfg, all_points=False):
    L, T, B, n = cfg["loss"], *states.shape
    ctrl, x_eq = cl.ctrl, cl.ctrl.x_eq
    flat = states.reshape(-1, n)
    if L.get("eta_points") and not all_points:  # random (time, trajectory) samples
        ti = torch.randint(0, T, (max(1, L["eta_points"] // B), B), device=states.device)
        flat = states[ti, torch.arange(B, device=states.device).expand_as(ti)].reshape(-1, n)
    st = cl.step(flat)
    w = flat.new_tensor(L["eta_weights"]) if L.get("eta_weights") else 1.0
    l_eta = ((st.eta * w) ** 2).mean()

    tail = states[int((1.0 - L["window_frac"]) * T) :]
    if L.get("orbit", "phi") == "peak":
        peak = (tail[..., 0] - x_eq[0]).abs().max(0)[0]
        l_p = ((peak - L["peak_target"]) ** 2).mean()
    else:
        Hs = ctrl.osc.Hp_star
        l_p = (ctrl.osc(tail.reshape(-1, n)[:, :2]) - Hs).abs().mean() / Hs
    l_l = (
        ((tail[..., 2:] - x_eq[2:]) * l_weights(L, ctrl)).norm(dim=-1).mean()
        if n > 2
        else torch.zeros((), device=states.device)
    )
    total = L["lambda_eta"] * l_eta + L["lambda_p"] * l_p + L.get("lambda_l", 0.0) * l_l

    with torch.no_grad():
        a = st.ph.aux
        pump, cons = eta_split(cl, flat, st)
        rms = lambda v: v.pow(2).sum(1).mean().sqrt().item()
        Phi0 = (ctrl.osc(states[0, :, :2]) - ctrl.osc.Hp_star).abs().mean()
        PhiT = (ctrl.osc(states[-1, :, :2]) - ctrl.osc.Hp_star).abs().mean()
        log = {
            "loss/total": total.item(),
            "loss/eta": l_eta.item(),
            "loss/p": l_p.item(),
            "loss/l": l_l.item(),
            "diag/Phi_ratio": (PhiT / (Phi0 + 1e-9)).item(),
            "diag/K_pp": a["K_pp"].mean().item(),
            "diag/u_abs_mean": st.u.abs().mean().item(),
            "diag/u_abs_max": st.u.abs().max().item(),
            "eta/rms_total": rms(st.eta),
            "eta/rms_pump": rms(pump),
            "eta/rms_cons": rms(cons),
            **{f"eta/rms_row{i}": st.eta[:, i].pow(2).mean().sqrt().item() for i in range(st.eta.shape[1])},
            **{f"diag/eta_{i}": (st.eta[:, i] ** 2).mean().item() for i in range(st.eta.shape[1])},
        }
        if n > 2:
            log.update({f"diag/m_{i}": a["m"][:, i].mean().item() for i in range(n - 2)})
            log.update({f"diag/R_ll_{i}": a["R_ll"][:, i].mean().item() for i in range(n - 2)})
    return total, log


def plot_eval(cl, plant, x0, cfg, dt, steps, epoch, out_dir):
    st = rollout(cl, x0, dt, steps, cfg["rollout"].get("seg_steps"), grad=False)[:, 0]
    with torch.enable_grad():
        u = cl.step(st.clone()).u.detach()
    with torch.no_grad():
        Hp = cl.ctrl.osc(st[:, :2]).squeeze(1)
    t, X, nm = np.arange(len(st)) * dt, st.cpu().numpy(), plant.state_names
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    ax[0].plot(X[:, 0], X[:, 1], lw=0.8)
    ax[0].plot(X[0, 0], X[0, 1], "o", c="crimson")
    ax[0].set(xlabel=nm[0], ylabel=nm[1], title="x_p phase portrait")
    ax[1].plot(t, Hp.cpu().numpy(), lw=0.8)
    ax[1].axhline(cl.ctrl.osc.Hp_star.item(), c="r", ls="--")
    ax[1].set(xlabel="t [s]", title="H_p  (dashed: H_p*)")
    for i in range(2, X.shape[1]):
        ax[2].plot(t, X[:, i], label=nm[i])
    ax[2].set(xlabel="t [s]", title="x_l" if X.shape[1] > 2 else "x_p")
    if X.shape[1] == 2:
        ax[2].plot(t, X[:, 0], label=nm[0])
        if cfg["loss"].get("orbit") == "peak":
            [ax[2].axhline(s * cfg["loss"]["peak_target"], c="r", ls="--") for s in (-1, 1)]
    ax[2].legend(fontsize=8)
    ax[3].plot(t, u.cpu().numpy(), lw=0.8)
    ax[3].set(xlabel="t [s]", title="u")
    for a in ax:
        a.grid(True)
    fig.suptitle(f"epoch {epoch}")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"epoch_{epoch:05d}.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def train(cfg):
    tc = cfg["train"]
    torch.manual_seed(tc.get("seed", 0))
    np.random.seed(tc.get("seed", 0))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    plant, ctrl, cl = build(cfg, device)
    t_max, steps = horizon(cfg, plant)
    dt = t_max / steps
    cfg["derived"] = {"Hp_star": ctrl.osc.Hp_star.item(), "t_max": t_max, "steps": steps}
    print(f"[{cfg['name']}] device {device} | H_p* {ctrl.osc.Hp_star.item():.6f} | {steps} steps x {dt:.4f} s")

    opt = torch.optim.AdamW(ctrl.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 1e-4))
    wu, gm = tc.get("warmup_epochs", 0), tc["gamma"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / wu if e < wu else gm ** (e - wu))
    out = os.path.join(tc.get("save_dir", "runs"), cfg["name"])
    start, best = 0, float("inf")
    if tc.get("resume"):
        ck = torch.load(tc["resume"], map_location=device, weights_only=False)
        ctrl.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best_loss"]

    def save(tag, epoch):
        os.makedirs(out, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "best_loss": best,
                "cfg": cfg,
                "model": ctrl.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
            },
            os.path.join(out, f"{tag}.pth"),
        )

    wandb.init(
        project=tc["wandb_project"],
        name=cfg["name"],
        config=cfg,
        mode=tc.get("wandb_mode", "online"),
        group=tc.get("wandb_group"),
    )
    x_eval = plant.eval_ic(ctrl.osc) if tc.get("eval_x0") is None else torch.tensor([tc["eval_x0"]], device=device)
    val_n, val_every, best_val = tc.get("val_n", 64), tc.get("val_every", tc["plot_every"]), float("inf")
    if val_n:  # fixed validation ICs, global RNG left untouched
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
            torch.manual_seed(tc.get("val_seed", 1234))
            x_val = plant.sample_ic(val_n, cfg["ic"], ctrl.osc)

    for epoch in range(start, tc["epochs"]):
        opt.zero_grad()
        x0 = plant.sample_ic(cfg["rollout"]["batch"], cfg["ic"], ctrl.osc)
        states = rollout(cl, x0, dt, steps, cfg["rollout"].get("seg_steps"))
        total, log = losses(cl, states, cfg)
        if not torch.isfinite(total):
            print(f"ep {epoch:05d} | non-finite loss, step skipped")
            sched.step()
            continue
        total.backward()
        log["train/grad_norm"] = torch.nn.utils.clip_grad_norm_(ctrl.parameters(), tc["grad_clip"]).item()
        opt.step()
        sched.step()
        log.update({"epoch": epoch, "train/lr": opt.param_groups[0]["lr"]})

        if epoch % tc["log_every"] == 0:
            print(
                f"ep {epoch:05d} | tot {log['loss/total']:.4f} | eta {log['loss/eta']:.3e} | p {log['loss/p']:.4f}"
                f" | l {log['loss/l']:.4f} | Phi_T/Phi_0 {log['diag/Phi_ratio']:.3f} | GN {log['train/grad_norm']:.3f}"
            )
        if epoch % tc["plot_every"] == 0:
            path = plot_eval(cl, plant, x_eval, cfg, dt, int(round(tc.get("eval_mult", 1.0) * steps)), epoch, out)
            log["eval/rollout"] = wandb.Image(path)
        if val_n and epoch % val_every == 0:
            sv = rollout(cl, x_val, dt, steps, None, grad=False)
            lv, logv = losses(cl, sv, cfg, all_points=True)
            log.update({"val/" + k: v for k, v in logv.items()})
            if lv.item() < best_val:
                best_val = lv.item()
                save("best_val", epoch)
            print(
                f"   val | tot {lv.item():.4f} | p {logv['loss/p']:.4f} | l {logv['loss/l']:.4f} | eta rms "
                f"pump {logv['eta/rms_pump']:.3e} cons {logv['eta/rms_cons']:.3e}"
            )
        wandb.log(log)  # one wandb step per epoch
        if log["loss/total"] < best:
            best = log["loss/total"]
            save("best", epoch)
        if tc.get("save_every") and epoch % tc["save_every"] == 0:
            save(f"ep{epoch:05d}", epoch)
    save("final", tc["epochs"] - 1)
    wandb.finish()
    print(f"done, best training loss {best:.6f}" + (f", best validation loss {best_val:.6f}" if val_n else ""))
