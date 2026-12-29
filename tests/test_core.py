import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rlpd_cpu import data as D  # noqa: E402
from rlpd_cpu.metrics import auc, data_needed, fit_log_linear, steps_to_threshold  # noqa: E402
from rlpd_cpu.replay import ReplayBuffer, sample_update_batches  # noqa: E402


def fake_episodes(n_eps=10, length=100, obs_dim=3, act_dim=2):
    rng = np.random.default_rng(0)
    eps = []
    for i in range(n_eps):
        eps.append({
            "observations": rng.normal(size=(length, obs_dim)).astype(np.float32),
            "actions": rng.uniform(-1, 1, size=(length, act_dim)).astype(np.float32),
            "rewards": np.full(length, float(i), np.float32),  # reward encodes the episode id
            "next_observations": rng.normal(size=(length, obs_dim)).astype(np.float32),
            "masks": np.ones(length, np.float32),
        })
    return eps


@pytest.mark.parametrize("mode", ["transitions", "episodes"])
def test_subsample_exact_size_and_nested(mode):
    eps = fake_episodes()
    small = D.subsample(eps, 150, mode, seed=3)
    big = D.subsample(eps, 600, mode, seed=3)
    assert len(small["rewards"]) == 150 and len(big["rewards"]) == 600
    # nested: the small subset is the start of the big one
    np.testing.assert_array_equal(small["observations"], big["observations"][:150])
    assert len(D.subsample(eps, None, mode)["rewards"]) == 1000
    assert len(D.subsample(eps, 10**9, mode)["rewards"]) == 1000


def test_episode_mode_keeps_whole_episodes():
    eps = fake_episodes()
    sub = D.subsample(eps, 250, "episodes", seed=0)
    ids, counts = np.unique(sub["rewards"], return_counts=True)
    assert sorted(counts.tolist()) == [50, 100, 100]


def test_symmetric_sampling_shapes_and_ratio():
    rng = np.random.default_rng(0)
    on, off = ReplayBuffer(3, 2, 100), ReplayBuffer(3, 2, 100)
    for _ in range(50):
        on.add(np.zeros(3), np.zeros(2), 0.0, np.zeros(3), 1.0)
        off.add(np.zeros(3), np.zeros(2), 1.0, np.zeros(3), 1.0)
    b = sample_update_batches(on, off, utd=3, batch_size=8, offline_ratio=0.5, rng=rng)
    assert b["observations"].shape == (3, 8, 3) and b["rewards"].shape == (3, 8)
    assert b["rewards"].mean() == 0.5  # half of every batch is offline (reward 1)
    b0 = sample_update_batches(on, None, utd=2, batch_size=8, offline_ratio=0.5, rng=rng)
    assert b0["rewards"].shape == (2, 8) and b0["rewards"].sum() == 0


def test_agent_update_runs():
    from rlpd_cpu.agent import RLPDAgent, RLPDConfig
    agent = RLPDAgent(3, 2, RLPDConfig(hidden_dims=(32, 32), num_qs=3, num_min_qs=2), seed=0)
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(3, 2, 100)
    for _ in range(100):
        buf.add(rng.normal(size=3), rng.uniform(-1, 1, 2), rng.normal(), rng.normal(size=3), 1.0)
    for _ in range(3):
        info = agent.update(sample_update_batches(buf, buf, 2, 16, 0.5, rng))
    assert all(np.isfinite(float(v)) for v in info.values())
    a = agent.sample_action(np.zeros(3))
    assert a.shape == (2,) and np.all(np.abs(a) <= 1)
    assert np.all(np.abs(agent.eval_action(np.zeros(3))) <= 1)


def test_metrics():
    assert auc([0, 10], [0, 10]) == pytest.approx(5.0)
    assert steps_to_threshold([0, 5, 10], [1, 3, 5], 3) == 5
    assert np.isnan(steps_to_threshold([0, 5], [1, 2], 3))
    fit = fit_log_linear([0, 10, 100, 1000], [99, 1, 2, 3])  # n=0 ignored
    assert fit["b_per_decade"] == pytest.approx(1.0) and fit["r2"] == pytest.approx(1.0)
    sizes, vals = [1000, 10000, 100000], [10, 20, 30]
    assert data_needed(sizes, vals, 20) == pytest.approx(10000)
    assert data_needed(sizes, vals, 25) == pytest.approx(10 ** 4.5)
    assert np.isnan(data_needed(sizes, vals, 31))
    assert data_needed(sizes, vals, 5, baseline=6) == 0.0
    assert data_needed(sizes, vals, 8, baseline=6) == pytest.approx(500)


def test_analyze_end_to_end(tmp_path):
    """Fake a 3-tier sweep and check the analysis runs and finds the planted effect."""
    steps = np.arange(0, 50001, 5000)
    sizes = {"none": [0], "simple": [1000, 10000, 100000], "medium": [1000, 10000, 100000],
             "expert": [1000, 10000, 100000]}
    quality_gain = {"none": 0, "simple": 2, "medium": 5, "expert": 10}
    for q, ns in sizes.items():
        for n in ns:
            for seed in range(2):
                name = f"x_halfcheetah_{q}_n{n}_s{seed}"
                d = tmp_path / name
                d.mkdir()
                level = 20 + quality_gain[q] * np.log10(max(n, 1)) + seed
                curve = level * (1 - np.exp(-steps / 15000))
                with open(d / "eval.csv", "w") as f:
                    f.write("step,return_mean,return_std,normalized\n")
                    for s, v in zip(steps, curve):
                        f.write(f"{s},{v * 100},0,{v}\n")
                json.dump({"run_name": name, "env": "halfcheetah", "quality": q, "n_offline": n,
                           "n_offline_actual": n, "seed": seed}, open(d / "config.json", "w"))
                json.dump({}, open(d / "final.json", "w"))
    subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "analyze.py"),
                           "--results_dir", str(tmp_path)])
    out = tmp_path / "analysis"
    for f in ("summary.md", "scaling.png", "learning_curves.png", "exchange_rates.csv", "fits.csv"):
        assert (out / f).exists(), f
    import pandas as pd
    fits = pd.read_csv(out / "fits.csv").set_index("quality")
    assert fits.loc["expert", "b_per_decade"] > fits.loc["medium", "b_per_decade"] > fits.loc["simple", "b_per_decade"]
    exch = pd.read_csv(out / "exchange_rates.csv")
    reached = exch.dropna(subset=["n_medium", "n_expert"])
    assert len(reached) and (reached["n_medium"] >= reached["n_expert"]).all()


def test_mixed_tiers_split_equally(monkeypatch):
    sizes = {"simple": 2000, "medium": 3000, "expert": 4000}

    def fake_load(backend, env_name, quality, seed=0):
        eps = fake_episodes(n_eps=sizes[quality] // 100)
        for e in eps:
            e["rewards"][:] = {"simple": 1, "medium": 2, "expert": 3}[quality]
        return eps

    monkeypatch.setattr(D, "load_episodes", fake_load)
    trans, info = D.load_subset("minari", "halfcheetah", "simple+medium+expert", 1500, seed=0)
    assert info["n_offline_actual"] == 1500
    assert {v["tier"]: v["n"] for v in info["tiers"]} == {"simple": 500, "medium": 500, "expert": 500}
    assert sorted(np.unique(trans["rewards"]).tolist()) == [1, 2, 3]
    full, info = D.load_subset("minari", "halfcheetah", "simple+expert", None)
    assert info["n_offline_actual"] == 6000


def test_compare_shares(tmp_path):
    """Three folders, one per share: datasets are matched, the planted winner is found."""
    steps = np.arange(0, 100001, 5000)
    level = {("simple", 0.3): 50, ("simple", 0.5): 60, ("simple", 0.7): 70,
             ("medium", 0.3): 40, ("medium", 0.5): 30, ("medium", 0.7): 20}
    for share in (0.3, 0.5, 0.7):
        tiers = [("simple", 10000), ("medium", 10000)]
        if share == 0.5:  # the full grid also holds the baseline and sizes no other folder has
            tiers += [("none", 0), ("medium", 1000)]
        for q, n in tiers:
            for seed in range(3):
                name = f"x_halfcheetah_{q}_n{n}_s{seed}"
                d = tmp_path / f"share{share}" / name
                d.mkdir(parents=True)
                v = level.get((q, share), 25) + seed
                with open(d / "eval.csv", "w") as f:
                    f.write("step,return_mean,return_std,normalized\n")
                    f.writelines(f"{s},{v * 100},0,{v}\n" for s in steps)
                json.dump({"run_name": name, "env": "halfcheetah", "quality": q, "n_offline": n, "seed": seed,
                           "offline_ratio": share, "max_steps": 100000, "utd": 2, "num_qs": 2},
                          open(d / "config.json", "w"))
                json.dump({}, open(d / "final.json", "w"))
    out = tmp_path / "out"
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "compare_shares.py"),
           *(str(tmp_path / f"share{s}") for s in (0.3, 0.5, 0.7)), "--out", str(out)]
    subprocess.check_call(cmd)
    import pandas as pd
    df = pd.read_csv(out / "shares.csv")
    assert len(df) == 6 and set(df["n_offline"]) == {10000}  # medium-1k has no other share
    best = df.loc[df.groupby("quality")["auc_mean"].idxmax()].set_index("quality")["offline_share"]
    assert best["simple"] == 0.7 and best["medium"] == 0.3
    row = df[(df["quality"] == "simple") & (df["offline_share"] == 0.7)].iloc[0]
    assert row["auc_diff_vs_50"] == pytest.approx(10) and row["seeds_better_than_50"] == 3
    for f in ("summary.md", "shares.png", "learning_curves.png"):
        assert (out / f).exists(), f

    # Runs with other settings must not be mixed in.
    p = tmp_path / "share0.7" / "x_halfcheetah_simple_n10000_s0" / "config.json"
    cfg = json.load(open(p))
    json.dump({**cfg, "max_steps": 200000}, open(p, "w"))
    assert subprocess.call(cmd) != 0
