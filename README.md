# Uncertainty-Aware Return Conditioning for Decision Transformers

ECE1508 (Reinforcement Learning) course project — Huiyu (Sophie) Sun, Yutao Fu, Armin Hooman.

**Research question:** Can disagreement between independently trained Decision Transformer (DT) models guide the selection of a more realistic return target and improve performance on unfamiliar states?

Full proposal: [`docs/proposal.pdf`](docs/proposal.pdf)

## Method in brief

1. Train **M = 3** DT models on offline trajectories with different seeds and bootstrap samples. Each model minimizes
   `L_DT = E ||f_θ(h_t, G_t) − a_t||²`, where `h_t` is the recent state/action history and `G_t` is the return-to-go.
2. At each step, compute the ensemble's mean action `ā_t` and its disagreement
   `u_t = (1/M) Σ_m ||f_θm(h_t, G_t^base) − ā_t||²`.
3. Normalize `u_t` → `ũ_t` using held-out trajectories, then lower the return target:
   `G_t^new = clip(G_t^base − λ ũ_t, G_min, G_max)`.
   - Uncertainty is computed with `G_t^base`, which avoids a circular calculation.
   - `G_t^new` conditions the next action, and observed rewards update `G_t^base`.
   - `λ = 0` gives back the fixed-target ensemble.

## Experiments

- **Environments:** Hopper, HalfCheetah (public offline datasets + Gymnasium/MuJoCo, used for evaluation only)
- **Baselines:** behavior cloning (BC), filtered BC, standard DT, fixed-target ensemble DT, constant-return-reduction control
- **Sweeps:** dataset fraction (coverage), requested return, λ; ≥ 3 training seeds per main experiment
- **Metrics:** mean episodic return, lower-quartile return, variance across seeds, compute cost; on held-out data, how well `u_t` correlates with action-prediction error

## Timeline

| Weeks | Milestone |
|---|---|
| 1–2 | Reproduce DT and cloning baselines |
| 3–4 | Train and calibrate the ensemble |
| 5–6 | Evaluate and run ablations |
| 7–8 | Analyze results, write the report |

## Layout

```
src/udt/    library code (models, data, ensemble, evaluation)
scripts/    entry points (train / eval / sweep)
configs/    experiment configs
results/    trained checkpoints for evaluation
docs/       proposal and report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

After installing the dependencies, download the datasets from the repository root:

```powershell
minari download mujoco/hopper/medium-v0
minari download mujoco/halfcheetah/medium-v0
```

The trained checkpoints are included in `results/`. For example, to evaluate
the Hopper fixed-target ensemble on the main benchmark seeds:

```powershell
$seeds = 47..56
python -m scripts.train_dt --load-ensemble results/dt_bootstrap_seed0_steps200000.pt results/dt_bootstrap_seed1_steps200000.pt results/dt_bootstrap_seed2_steps200000.pt --target-return 3650 --eval-seeds @seeds
```

Use the corresponding checkpoint prefix and calibration values below.
Each ensemble uses checkpoints for training seeds 0, 1, and 2.

| Environment | Coverage | Checkpoint prefix | Initial RTG | P95 scale | Constant reduction |
|---|---:|---|---:|---:|---:|
| Hopper | 100% | `dt_bootstrap` | 3650 | 0.047014 | 166.75 |
| Hopper | 25% | `dt_coverage25_bootstrap` | 3650 | 0.151229 | 126.07 |
| HalfCheetah | 100% | `halfcheetah_dt_bootstrap` | 13750 | 0.108713 | 65.80 |
| HalfCheetah | 25% | `halfcheetah_dt_coverage25_bootstrap` | 13750 | 0.739816 | 297.06 |

- **HalfCheetah:** Add `--dataset mujoco/halfcheetah/medium-v0`.
- **25% coverage:** Add `--train-fraction 0.25 --subset-seed 42`.
- **Constant:** Add `--constant-rtg-reduction` with the value above.
- **Adaptive:** Add `--rtg-lambda 1000 --disagreement-scale` with the P95 value above.
- **Evaluation seeds:** Use `47..56` for Table 2 and `87..126` for Table 4.

For single-model evaluation, use `--load-checkpoint` with `scripts.train_bc`
for BC or Filtered BC, and with `scripts.train_dt` for Vanilla DT. Evaluate
each training seed separately and average the three mean returns.