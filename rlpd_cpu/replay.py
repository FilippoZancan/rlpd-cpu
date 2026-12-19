"""Numpy replay buffers and RLPD's symmetric sampling."""
from typing import Dict, Optional

import numpy as np

KEYS = ("observations", "actions", "rewards", "next_observations", "masks")


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int):
        self.capacity = capacity
        self.data = {
            "observations": np.zeros((capacity, obs_dim), np.float32),
            "actions": np.zeros((capacity, act_dim), np.float32),
            "rewards": np.zeros((capacity,), np.float32),
            "next_observations": np.zeros((capacity, obs_dim), np.float32),
            "masks": np.zeros((capacity,), np.float32),
        }
        self.size = 0
        self._ptr = 0

    @classmethod
    def from_transitions(cls, transitions: Dict[str, np.ndarray]) -> "ReplayBuffer":
        n = len(transitions["rewards"])
        buf = cls(transitions["observations"].shape[1], transitions["actions"].shape[1], n)
        for k in KEYS:
            buf.data[k][:] = transitions[k]
        buf.size = n
        return buf

    def add(self, obs, action, reward, next_obs, mask):
        i = self._ptr
        self.data["observations"][i] = obs
        self.data["actions"][i] = action
        self.data["rewards"][i] = reward
        self.data["next_observations"][i] = next_obs
        self.data["masks"][i] = mask
        self._ptr = (self._ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=n)
        return {k: v[idx] for k, v in self.data.items()}


def sample_update_batches(online: ReplayBuffer, offline: Optional[ReplayBuffer], utd: int,
                          batch_size: int, offline_ratio: float,
                          rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Returns arrays shaped (utd, batch_size, ...).

    With offline data, each minibatch holds `offline_ratio` offline transitions
    and the rest online ones (RLPD's symmetric sampling uses 0.5). Without
    offline data it is plain SAC sampling from the online buffer.
    """
    if offline is None or offline.size == 0 or offline_ratio <= 0:
        b = online.sample(utd * batch_size, rng)
        return {k: v.reshape(utd, batch_size, *v.shape[1:]) for k, v in b.items()}
    n_off = int(round(batch_size * offline_ratio))
    n_on = batch_size - n_off
    on = online.sample(utd * n_on, rng)
    off = offline.sample(utd * n_off, rng)
    return {
        k: np.concatenate([on[k].reshape(utd, n_on, *on[k].shape[1:]),
                           off[k].reshape(utd, n_off, *off[k].shape[1:])], axis=1)
        for k in KEYS
    }
