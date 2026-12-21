"""Offline datasets, environments and data subsets.

Three backends:

* ``minari``    (default) Farama Minari datasets, which use gymnasium + the
                 modern ``mujoco`` package. Pip-installable on any Python >= 3.9
                 and any OS, no mujoco-py. Tiers for halfcheetah/hopper/walker2d:
                 ``simple`` (a weak policy), ``medium`` and ``expert``.
                 ``random`` is accepted as an alias of ``simple``.
* ``d4rl``       The original D4RL v2 datasets (needs gym 0.23, mujoco-py,
                 Python <= 3.10). Tiers: random, medium, expert, medium-replay,
                 medium-expert.
* ``generated``  Random-policy data collected on the fly. No download, only for
                 smoke tests and CI.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np

# D4RL reference returns, used to report normalised scores (0 = random, 100 = expert).
# Minari halfcheetah uses HalfCheetah-v5, whose returns are on the same scale, so
# the same constants are a good approximation there.
REF_SCORES = {
    "halfcheetah": (-280.178953, 12135.0),
    "hopper": (-20.272305, 3234.3),
    "walker2d": (1.629008, 4592.3),
}

GYMNASIUM_IDS = {"halfcheetah": "HalfCheetah-v5", "hopper": "Hopper-v5", "walker2d": "Walker2d-v5"}
MINARI_ALIASES = {"random": "simple"}
GENERATED_FULL_SIZE = 200_000

Episode = Dict[str, np.ndarray]


def normalized_score(env_name: str, ret):
    if env_name not in REF_SCORES:
        return np.full_like(np.asarray(ret, dtype=float), np.nan)
    lo, hi = REF_SCORES[env_name]
    return 100.0 * (np.asarray(ret, dtype=float) - lo) / (hi - lo)


def minari_id(env_name: str, quality: str) -> str:
    return f"mujoco/{env_name}/{MINARI_ALIASES.get(quality, quality)}-v0"


def d4rl_id(env_name: str, quality: str) -> str:
    return f"{env_name}-{quality}-v2"


# ----------------------------------------------------------------- envs


class GymnasiumAPI:
    """Wraps an old-gym (<0.26) env so it speaks the gymnasium API."""

    def __init__(self, env):
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.env.seed(seed)
            self.action_space.seed(seed)
        return self.env.reset(), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        truncated = bool(info.get("TimeLimit.truncated", False))
        return obs, reward, done and not truncated, truncated, info

    def close(self):
        self.env.close()


def make_env(backend: str, env_name: str, quality: Optional[str] = None):
    if quality and "+" in quality:  # every tier of a mix uses the same env
        quality = tiers_of(quality)[0]
    if backend == "minari":
        import minari
        q = quality if quality not in (None, "none") else "medium"
        return minari.load_dataset(minari_id(env_name, q), download=True).recover_environment()
    if backend == "d4rl":
        import gym
        import d4rl  # noqa: F401  (registers the envs)
        q = quality if quality not in (None, "none") else "medium"
        return GymnasiumAPI(gym.make(d4rl_id(env_name, q)))
    if backend == "generated":
        import gymnasium as gym
        return gym.make(GYMNASIUM_IDS[env_name])
    raise ValueError(f"unknown backend {backend}")


# ------------------------------------------------------------- datasets


def _episode(obs, actions, rewards, next_obs, terminals) -> Episode:
    return {
        "observations": np.asarray(obs, np.float32),
        "actions": np.asarray(actions, np.float32),
        "rewards": np.asarray(rewards, np.float32),
        "next_observations": np.asarray(next_obs, np.float32),
        "masks": 1.0 - np.asarray(terminals, np.float32),
    }


def download(backend: str, env_name: str, quality: str):
    """Fetch a dataset once (called by the sweep before starting parallel runs)."""
    if backend == "minari":
        import minari
        minari.load_dataset(minari_id(env_name, quality), download=True)
    elif backend == "d4rl":
        make_env(backend, env_name, quality).env.get_dataset()


def load_episodes(backend: str, env_name: str, quality: str, seed: int = 0) -> List[Episode]:
    if backend == "minari":
        import minari
        ds = minari.load_dataset(minari_id(env_name, quality), download=True)
        eps = []
        for ep in ds.iterate_episodes():
            o = np.asarray(ep.observations)
            eps.append(_episode(o[:-1], ep.actions, ep.rewards, o[1:], ep.terminations))
        return eps

    if backend == "d4rl":
        raw = make_env(backend, env_name, quality).env.get_dataset()
        obs, act, rew = raw["observations"], raw["actions"], raw["rewards"]
        term = raw["terminals"].astype(bool)
        timeout = raw.get("timeouts", np.zeros_like(term)).astype(bool)
        n = len(rew)
        if "next_observations" in raw:
            nxt, keep = raw["next_observations"], np.ones(n, bool)
        else:
            # Successor = next row. The last step of a time-limited episode has
            # no stored successor (the next row is a reset), so drop it, as
            # d4rl.qlearning_dataset does. Terminal steps keep any successor
            # because their mask is 0.
            nxt = np.concatenate([obs[1:], obs[-1:]])
            keep = term | ~(timeout | (np.arange(n) == n - 1))
        ends = np.flatnonzero(term | timeout)
        bounds = np.split(np.arange(n), ends + 1)
        eps = []
        for idx in bounds:
            idx = idx[keep[idx]]
            if len(idx):
                eps.append(_episode(obs[idx], act[idx], rew[idx], nxt[idx], term[idx]))
        return eps

    if backend == "generated":
        if quality not in ("random", "simple"):
            raise ValueError("the generated backend only has random data")
        return collect_random_episodes(env_name, GENERATED_FULL_SIZE, seed=12345)

    raise ValueError(f"unknown backend {backend}")


def collect_random_episodes(env_name: str, n_steps: int, seed: int = 0) -> List[Episode]:
    import gymnasium as gym
    env = gym.make(GYMNASIUM_IDS[env_name])
    env.action_space.seed(seed)
    eps, buf = [], {k: [] for k in ("o", "a", "r", "n", "d")}
    o, _ = env.reset(seed=seed)
    for _ in range(n_steps):
        a = env.action_space.sample()
        n, r, term, trunc, _ = env.step(a)
        for k, v in zip("oarnd", (o, a, r, n, term)):
            buf[k].append(v)
        o = n
        if term or trunc:
            eps.append(_episode(buf["o"], buf["a"], buf["r"], buf["n"], buf["d"]))
            buf = {k: [] for k in buf}
            o, _ = env.reset()
    if buf["o"]:
        eps.append(_episode(buf["o"], buf["a"], buf["r"], buf["n"], buf["d"]))
    env.close()
    return eps


# -------------------------------------------------------------- subsets


def total_transitions(episodes: List[Episode]) -> int:
    return int(sum(len(e["rewards"]) for e in episodes))


def subsample(episodes: List[Episode], n: Optional[int], mode: str = "transitions",
              seed: int = 0) -> Dict[str, np.ndarray]:
    """Pick exactly ``n`` transitions (all of them if n is None or too large).

    Subsets are nested: with the same seed, the 10k subset is contained in the
    100k subset, so differences between sizes are not blurred by which
    transitions happened to be drawn.

    mode="transitions": uniform random transitions.
    mode="episodes":    whole random episodes; the last one is cut to hit n.
    """
    rng = np.random.default_rng(seed)
    total = total_transitions(episodes)
    if n is None or n >= total:
        n = total
    if mode == "transitions":
        flat = {k: np.concatenate([e[k] for e in episodes]) for k in episodes[0]}
        idx = rng.permutation(total)[:n]
        return {k: v[idx] for k, v in flat.items()}
    if mode == "episodes":
        order = rng.permutation(len(episodes))
        parts, have = [], 0
        for i in order:
            if have >= n:
                break
            ep = episodes[i]
            take = min(len(ep["rewards"]), n - have)
            parts.append({k: v[:take] for k, v in ep.items()})
            have += take
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    raise ValueError(f"unknown subset mode {mode}")


def tiers_of(quality: str) -> List[str]:
    """'simple+medium+expert' -> ['simple', 'medium', 'expert']."""
    return [q for q in quality.split("+") if q]


def load_subset(backend: str, env_name: str, quality: str, n: Optional[int],
                mode: str = "transitions", seed: int = 0) -> Tuple[Dict[str, np.ndarray], dict]:
    """Offline transitions for one tier, or a mix of tiers written 'a+b+c'.

    For a mix, ``n`` is the total and is split equally between the tiers
    (n=300000 with three tiers = 100k of each); n=None takes every tier in full.
    Each tier's subset is nested across sizes, as in ``subsample``.
    """
    tiers = tiers_of(quality)
    per_tier = None if n is None else n // len(tiers)
    parts, info = [], {"tiers": []}
    for i, q in enumerate(tiers):
        episodes = load_episodes(backend, env_name, q, seed=seed)
        take = per_tier if (per_tier is None or i < len(tiers) - 1) else n - per_tier * (len(tiers) - 1)
        trans = subsample(episodes, take, mode, seed=seed)
        parts.append(trans)
        info["tiers"].append({"tier": q, "n": int(len(trans["rewards"])),
                              "dataset_total": total_transitions(episodes),
                              "dataset_mean_episode_return": float(np.mean([e["rewards"].sum() for e in episodes]))})
        del episodes
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t = info["tiers"]
    info["n_offline_actual"] = int(len(out["rewards"]))
    info["dataset_total"] = int(sum(x["dataset_total"] for x in t))
    # Weighted by how many transitions each tier contributes.
    info["dataset_mean_episode_return"] = float(
        sum(x["dataset_mean_episode_return"] * x["n"] for x in t) / max(1, info["n_offline_actual"]))
    return out, info
