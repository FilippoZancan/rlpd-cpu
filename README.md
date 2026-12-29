# rlpd-cpu

A small, CPU-friendly re-implementation of **RLPD** ([Ball, Smith, Kostrikov, Levine, 2023, *Efficient Online Reinforcement Learning with Offline Data*](https://arxiv.org/abs/2302.02948)) built to answer two questions:

1. **Quantity.** How much does each extra offline transition improve online learning? What does the curve of "return vs. amount of offline data" look like?
2. **Quality.** With data from a weak, a medium and an expert agent, how much of each do you need to reach the same result? In other words, what is the exchange rate between data quality and data quantity?

It runs on a laptop: no GPU, no mujoco-py, no D4RL install needed.

## What is different from the paper (and why)

All of RLPD's ingredients are kept. Only the expensive knobs are turned down.

| | Paper | Here (default) | Why |
|---|---|---|---|
| Symmetric sampling (50% offline / 50% online per batch) | yes | yes | |
| LayerNorm in the critics | yes | yes | |
| Critic ensemble, min over a random subset of 2 for the target | 10 critics | **2 critics** | cost grows linearly with ensemble size |
| Update-to-data ratio (critic updates per env step) | 20 | **2** | cost grows linearly with UTD |
| Networks | 2 × 256 | 2 × 256 | `--hidden 128 128` is ~3× faster again |
| Online steps | 250k–1M | **100k** | the gap between data sizes and tiers shows up early |
| Datasets | D4RL (gym 0.23, mujoco-py) | **Minari** (gymnasium, `mujoco`) | pip-installs anywhere; `--backend d4rl` still works |
| Main metric | final return | **area under the learning curve (AUC)** | less noisy for short runs, and it rewards learning fast |

Measured speed on one CPU core: about 90 environment steps per second at UTD 2 with 2 × 256 networks, so a 100k-step run takes **about 20 to 25 minutes**. The sweep runs one experiment per core.

Absolute scores will be below the paper's. The comparisons between data sizes and tiers are what this is for.

## Setup

Use a fresh environment (the old `rl2026` env pins `numpy<2` and gym 0.23 for D4RL, which clashes with this).

```bash
conda create -n rlpd-cpu python=3.11 -y
conda activate rlpd-cpu
git clone https://github.com/FilippoZancan/rlpd-cpu.git
cd rlpd-cpu
pip install -r requirements.txt
python -m pytest tests -q        # 7 passed, about 10 s
```

Datasets download automatically from the Hugging Face hub the first time they are used (to `~/.minari/datasets`). Each halfcheetah tier has 1M transitions from 1,000 episodes, collected by policies trained with TQC:

| tier | Minari id |
|---|---|
| `simple` (alias `random`): weak agent | `mujoco/halfcheetah/simple-v0` |
| `medium`: mid agent | `mujoco/halfcheetah/medium-v0` |
| `expert`: expert agent | `mujoco/halfcheetah/expert-v0` |

## Run it

**1. Pipeline check** (about 5 minutes, downloads the medium dataset):

```bash
python scripts/sweep.py --preset smoke --launch local
python scripts/analyze.py --results_dir results/sweep
```

**2. Quick first look** (50k steps; 3 tiers × sizes {0, 10k, 100k, full} × 3 seeds = 30 runs, about 2 to 3 hours on 4 cores):

```bash
python scripts/sweep.py --preset quick --launch local --results_dir results/quick
python scripts/analyze.py --results_dir results/quick
```

**3. Default grid** (100k steps; 3 tiers × sizes {0, 1k, 10k, 100k, full} × 3 seeds = 39 runs, about 4 to 5 hours on 4 cores, 2 to 3 on 8):

```bash
python scripts/sweep.py --launch local
python scripts/analyze.py --results_dir results/sweep
```

The run with 0 offline data is plain online SAC with the same settings. It is shared by all tiers, so it runs only once per seed.

Run long sweeps inside `tmux` or `screen`. They are resumable: re-run the same command and finished runs are skipped. While a sweep runs, `python scripts/analyze.py --include_unfinished` shows partial results.

Useful options:

```bash
python scripts/sweep.py                                # only print the commands
python scripts/sweep.py --workers 6                    # runs at once (default: cores - 1)
python scripts/sweep.py --sizes 0 500 2000 5000 20000 50000 full   # denser curve for Q1
python scripts/sweep.py --qualities medium             # Q1 only
python scripts/sweep.py --utd 5 --num_qs 4             # closer to the paper, slower
python scripts/sweep.py --hidden 128 128               # faster; unknown flags are passed to train.py
python scripts/sweep.py --subset_mode episodes         # subsets of whole episodes instead of random transitions

# a mix of tiers: n_offline is the total, split equally (here 100k simple + 100k medium + 100k expert)
python scripts/sweep.py --qualities simple+medium+expert --sizes 300000 --launch local --results_dir results/full

# another offline share per batch (default 0.5). Run names don't include the share, so give each
# share its own folder, then compare them with the 50% runs you already have
python scripts/sweep.py --qualities simple medium --sizes 10000 100000 --offline_ratio 0.3 --launch local --results_dir results/share30
python scripts/sweep.py --qualities simple medium --sizes 10000 100000 --offline_ratio 0.7 --launch local --results_dir results/share70
python scripts/compare_shares.py results/share30 results/full results/share70

# a single run
python scripts/train.py --quality expert --n_offline 10000 --seed 0 --max_steps 100000
```

### Using the original D4RL datasets

`--backend d4rl` reads `halfcheetah-{random,medium,expert}-v2` instead (the sweep maps `simple` to `random`). It needs the old stack: Python ≤ 3.10, gym 0.23.1, mujoco-py 2.1 with MuJoCo 2.1 in `~/.mujoco`, and d4rl, plus the packages in `requirements.txt` except `gymnasium`/`minari`. Only worth it if you need numbers that are comparable to papers.

## What you get

`scripts/analyze.py` writes to `<results_dir>/analysis/`:

* `summary.md`: start here. All the tables below with short explanations.
* `scaling.png`: AUC and final score vs. offline transitions (log scale), one line per tier, with the no-offline-data baseline.
* `learning_curves.png`: score over online steps, one panel per tier, one line per data size.
* `fits.csv` (Q1): `AUC = a + b·log10(n)` per tier. `b` is the gain from 10× more data.
* `marginal_value.csv` (Q1): gain from each step up in size, per 1k transitions and per 10× more data. This is the "how much is one more transition worth" table, and it shows the diminishing returns.
* `by_config.csv` (Q1): includes `auc_gain_per_1k_transitions`, the average gain per transition over the no-data baseline.
* `exchange_rates.csv` (Q2): for several target scores, how many transitions of each tier are needed to reach it (interpolated in log n), and the ratio to expert data ("one expert transition is worth X simple transitions").
* `steps_to_threshold.csv`: online steps until a score is first reached, per configuration.

Scores are D4RL-normalized (0 = random policy, 100 = D4RL expert). The same reference returns are used for Minari's HalfCheetah-v5, which has the same reward scale, so treat the normalization as approximate.

## How subsets are drawn

`--n_offline N` takes exactly N transitions from the tier's dataset, uniformly at random (`--subset_mode transitions`) or as whole episodes (`--subset_mode episodes`). Subsets are **nested**: with the same seed, the 10k subset is part of the 100k subset, so the difference between two sizes is only "more data", not "different data". The subset seed is the run seed unless you pass `--data_seed`, so seed-to-seed spread includes which transitions were drawn.

## Layout

```
rlpd_cpu/
  agent.py      RLPD/SAC in pure JAX + optax: ensemble critics, random-subset min target, UTD via lax.scan
  networks.py   MLPs (with LayerNorm), tanh-Gaussian actor
  replay.py     replay buffers and symmetric sampling
  data.py       Minari / D4RL / generated datasets, envs, nested subsets, normalized scores
  metrics.py    AUC, log fits, data-needed interpolation, steps-to-threshold
scripts/
  train.py      one run
  sweep.py      the grid, in parallel, resumable
  analyze.py    tables, plots, summary.md
  compare_shares.py  compares offline shares (--offline_ratio) across results folders
tests/          unit tests + an end-to-end check of the analysis on a fake sweep
```

`--backend generated` uses random-policy data collected on the fly. It needs no download and exists for tests.
