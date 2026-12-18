"""Reproduce the figures and the numbers quoted in the text of

    O. M. Brook, A. Wynn, U. Fasel, "Neural Energy Pumping-Damping: Underactuated Orbital Stabilisation
    with Approximate Matching", arXiv:2612.03669 (2026).

from the trained controllers in runs/<name>/best_val.pth. No training is done.

    python reproduce_paper.py                      # all three examples
    python reproduce_paper.py --only cartpole im   # a subset: cartpole | im | pendubot
    python reproduce_paper.py --summary            # only print the table from results already computed

Each step runs one script in scripts/ with the figure's config in configs/. Figures and numbers are written to
figures/; simulated trajectories are cached in figure_cache/ (delete that folder to re-simulate everything).

  Paper item                       Script                                     Config
  Fig. 1 (cart-pole), Sec. 4.1     scripts/fig1_cartpole.py                   configs/fig1_cartpole.yaml
    numbers in Sec. 4.1            scripts/fig1_cartpole_floquet.py           configs/fig1_cartpole.yaml
  Fig. 2 (induction motor), 4.2    scripts/fig2_induction_motor.py            configs/fig2_induction_motor.yaml
    numbers in Sec. 4.2            scripts/fig2_induction_motor_floquet.py    configs/fig2_induction_motor.yaml
  Fig. 3 (Pendubot), Sec. 4.3      scripts/fig3_pendubot.py                   configs/fig3_pendubot.yaml
    numbers in Sec. 4.3            (computed by the same script)

The trained controllers come from (python train.py <config>):
  cart-pole        configs/train/cartpole.yaml          -> runs/cartpole/
  induction motor  configs/train/induction_motor.yaml   -> runs/induction_motor/
  Pendubot         configs/train/pendubot.yaml          -> runs/pendubot/
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"

STEPS = {
    "cartpole": [
        (
            "Sec. 4.1 numbers -> figures/fig1_cartpole_floquet.json",
            "scripts/fig1_cartpole_floquet.py",
            "configs/fig1_cartpole.yaml",
        ),
        ("Fig. 1 -> figures/fig1_cartpole.{pdf,png}", "scripts/fig1_cartpole.py", "configs/fig1_cartpole.yaml"),
    ],
    "im": [
        (
            "Fig. 2 -> figures/fig2_induction_motor.{pdf,png}",
            "scripts/fig2_induction_motor.py",
            "configs/fig2_induction_motor.yaml",
        ),
        (
            "Sec. 4.2 numbers -> figures/fig2_induction_motor_floquet.json",
            "scripts/fig2_induction_motor_floquet.py",
            "configs/fig2_induction_motor.yaml",
        ),
    ],
    "pendubot": [
        (
            "Fig. 3 and Sec. 4.3 numbers -> figures/fig3_pendubot.{pdf,png} and fig3_pendubot_stats.json",
            "scripts/fig3_pendubot.py",
            "configs/fig3_pendubot.yaml",
        ),
    ],
}

RESULTS = {
    "cartpole": FIG / "fig1_cartpole_floquet.json",
    "im": FIG / "fig2_induction_motor_floquet.json",
    "pendubot": FIG / "fig3_pendubot_stats.json",
}


def run(examples):
    for ex in examples:
        for what, script, cfg in STEPS[ex]:
            print(f"\n=== [{ex}] {what}\n    python {script} {cfg}", flush=True)
            t0 = time.time()
            subprocess.run([sys.executable, script, cfg], cwd=ROOT, check=True)
            print(f"    done in {time.time() - t0:.0f} s", flush=True)


def _nontrivial(mults, trivial):
    """multipliers as complex numbers, without the trivial one (the multiplier closest to the reported trivial one)"""
    m = [complex(*z) for z in mults]
    t = complex(*trivial)
    m.pop(min(range(len(m)), key=lambda i: abs(m[i] - t)))
    return m


def _fmt(z):
    z = complex(z)
    return f"{z.real:.3g}" if abs(z.imag) < 1e-12 else f"{z.real:.3g} {'+' if z.imag >= 0 else '-'} {abs(z.imag):.3g}i"


def summary(examples):
    rows = []
    for ex in examples:
        f = RESULTS[ex]
        if not f.exists():
            rows.append((ex, "(not computed yet)", "", str(f.relative_to(ROOT))))
            continue
        with open(f) as fh:
            d = json.load(fh)
        if ex == "cartpole":
            r1, r2 = d["results"]["1.0"], d["results"]["2.0"]
            rows += [
                ("cart-pole", "nontrivial Floquet multiplier, alpha_pp = 1", "0.056", _fmt(r1["abs_mu_max"])),
                ("cart-pole", "nontrivial Floquet multiplier, alpha_pp = 2", "0.0031", _fmt(r2["abs_mu_max"])),
                ("cart-pole", "RMS matching residual on the orbit", "1.6e-3", f"{r1['eta_rms']:.3g}"),
                ("cart-pole", "  as % of RMS angular velocity", "0.3 %", f"{r1['eta_rms_over_omega_rms_pct']:.2g} %"),
                (
                    "cart-pole",
                    "amplitude error, 15 ICs outside training",
                    "0.16 %",
                    f"{d['amplitude_out_of_training']['mean_abs_err_pct']:.3g} %",
                ),
            ]
        elif ex == "im":
            r = d["results"]["kp1_kl1"]
            mus = sorted(_nontrivial(r["multipliers"], r["trivial"]), key=abs)
            w_star = 5.0
            rows += [
                ("induction motor", "nontrivial Floquet multipliers", "2.1e-7, 0.143", ", ".join(_fmt(m) for m in mus)),
                ("induction motor", "RMS matching residual on the orbit", "1.46e-3", f"{r['eta_rms']:.3g}"),
                (
                    "induction motor",
                    "relative error in omega* on the orbit",
                    "0.004 %",
                    f"{100 * r['orbit_omega_err_max'] / w_star:.2g} %",
                ),
            ]
        elif ex == "pendubot":
            mus = [complex(*z) for z in d["floquet"]["mu"]]
            rows += [
                (
                    "Pendubot",
                    "nontrivial Floquet multipliers",
                    "0.054 +/- 0.114i, 1.8e-5",
                    ", ".join(_fmt(m) for m in mus),
                ),
                ("Pendubot", "log-log slope of |eta| against d", "0.97", f"{d['eta_slope']:.3g}"),
                ("Pendubot", "median |eta| on the orbit (float32)", "~1e-7", f"{d['eta_on_orbit']['median']:.2g}"),
            ]
    w = [max(len(r[i]) for r in rows) for i in range(4)]
    head = ("example", "quantity", "paper", "reproduced")
    w = [max(w[i], len(head[i])) for i in range(4)]
    line = "  ".join(f"{{:<{x}}}" for x in w)
    print("\n" + line.format(*head))
    print(line.format(*("-" * x for x in w)))
    for r in rows:
        print(line.format(*r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(STEPS), default=list(STEPS), help="which examples to run")
    ap.add_argument("--summary", action="store_true", help="only print the comparison table, run nothing")
    a = ap.parse_args()
    if not a.summary:
        run(a.only)
    summary(a.only)


if __name__ == "__main__":
    main()
