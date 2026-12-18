# Neural Energy Pumping-Damping (NEPD)

Code for

> O. M. Brook, A. Wynn, U. Fasel, *Neural Energy Pumping-Damping: Underactuated Orbital Stabilisation with
> Approximate Matching*, arXiv:2612.03669, 2026.

## Install

Python 3.11; the tested package versions are pinned in `requirements.txt`. No GPU is needed.

```bash
pip install -r requirements.txt
```

## Reproduce the paper

The trained controllers are included in `runs/<example>/best_val.pth`, so no training is needed:

```bash
python reproduce_paper.py                  # Figs. 1-3 and the numbers quoted in Sec. 4 (about 7 min on 4 CPU cores)
python reproduce_paper.py --only cartpole  # one example: cartpole | im | pendubot
python reproduce_paper.py --summary        # print the paper-vs-reproduced table from results already computed
```

Figures and numbers are written to `figures/`. At the end a table compares the reproduced numbers with those in
the paper.

| Paper | Trained controller | Script | Config |
|---|---|---|---|
| Fig. 1, cart-pole | `runs/cartpole` | `scripts/fig1_cartpole.py` | `configs/fig1_cartpole.yaml` |
| Sec. 4.1 numbers | | `scripts/fig1_cartpole_floquet.py` | `configs/fig1_cartpole.yaml` |
| Fig. 2, induction motor | `runs/induction_motor` | `scripts/fig2_induction_motor.py` | `configs/fig2_induction_motor.yaml` |
| Sec. 4.2 numbers | | `scripts/fig2_induction_motor_floquet.py` | `configs/fig2_induction_motor.yaml` |
| Fig. 3 and Sec. 4.3 numbers, Pendubot | `runs/pendubot` | `scripts/fig3_pendubot.py` | `configs/fig3_pendubot.yaml` |

## Try other test conditions

Each figure config (`configs/fig*.yaml`) lists the settings that define the experiment: initial conditions,
simulation length, the post-training gain scale alpha, input saturation, Floquet settings. Plot styling and rarely
changed settings are in `configs/defaults/`. Edit a value in the config, or override it on the command line:

```bash
python scripts/fig1_cartpole.py configs/fig1_cartpole.yaml --set input_clip.u_max=null save.name=fig1_no_clip
python scripts/fig3_pendubot.py configs/fig3_pendubot.yaml --set groups.outside.n=16 save.name=fig3_test
```

Change `save.name` so the paper figures are not overwritten.

## Train a controller

```bash
python train.py configs/train/cartpole.yaml   # or induction_motor.yaml, pendubot.yaml
```

Checkpoints are written to `runs/<name>/` (this overwrites the included controller of the same name; change `name`
in the config to keep it). Logging to Weights & Biases is off by default; set `train.wandb_mode` to `online` or
`offline` to turn it on (e.g. `--set train.wandb_mode=online`).

## Layout

```
nepd/              the method: networks, NEPD controller, closed loop and rollout, training loop, plants
configs/train/     training configs, one per example
configs/fig*.yaml  figure configs, one per figure
configs/defaults/  plot styling and rarely changed settings for the figure configs
scripts/           figure and Floquet-analysis scripts (fig1_*, fig2_*, fig3_*) and their shared helpers
runs/              trained controllers used in the paper
```

## Code style

The code is formatted and linted with [ruff](https://docs.astral.sh/ruff/) (settings in `pyproject.toml`):

```bash
pip install ruff
ruff format --check . && ruff check .
```

## Citation

```bibtex
@article{brook2026nepd,
  title   = {Neural Energy Pumping-Damping: Underactuated Orbital Stabilisation with Approximate Matching},
  author  = {Brook, O. M. and Wynn, A. and Fasel, U.},
  journal = {arXiv preprint arXiv:2612.03669},
  year    = {2026}
}
```

## Licence

[CC BY 4.0](LICENSE)
