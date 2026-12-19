"""Tiny pure-JAX networks (no flax), so the only deep-learning deps are jax + optax.

Parameters are plain pytrees (lists of dicts), which keeps them easy to vmap
for the critic ensemble.
"""
from typing import Sequence

import jax
import jax.numpy as jnp

_orthogonal = jax.nn.initializers.orthogonal


def init_mlp(key, sizes: Sequence[int], layer_norm: bool = False, out_scale: float = 1.0):
    """sizes = [in, h1, ..., out]. Hidden layers: Dense -> (LayerNorm) -> ReLU."""
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (k, n_in, n_out) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        is_last = i == len(sizes) - 2
        scale = out_scale if is_last else jnp.sqrt(2.0)
        layer = {
            "w": _orthogonal(scale)(k, (n_in, n_out), jnp.float32),
            "b": jnp.zeros((n_out,), jnp.float32),
        }
        if layer_norm and not is_last:
            layer["ln_scale"] = jnp.ones((n_out,), jnp.float32)
            layer["ln_bias"] = jnp.zeros((n_out,), jnp.float32)
        params.append(layer)
    return params


def _layer_norm(x, scale, bias, eps=1e-6):
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * scale + bias


def apply_mlp(params, x):
    for layer in params[:-1]:
        x = x @ layer["w"] + layer["b"]
        if "ln_scale" in layer:
            x = _layer_norm(x, layer["ln_scale"], layer["ln_bias"])
        x = jax.nn.relu(x)
    last = params[-1]
    return x @ last["w"] + last["b"]


# ---------------------------------------------------------------- actor

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def init_actor(key, obs_dim: int, act_dim: int, hidden: Sequence[int]):
    # One MLP whose output holds [mean, log_std].
    return init_mlp(key, [obs_dim, *hidden, 2 * act_dim], out_scale=1e-2)


def actor_dist(params, obs):
    out = apply_mlp(params, obs)
    mean, log_std = jnp.split(out, 2, axis=-1)
    log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
    return mean, log_std


def sample_tanh_gaussian(key, mean, log_std):
    """Reparameterised sample of tanh(N(mean, std)) and its log-probability."""
    std = jnp.exp(log_std)
    u = mean + std * jax.random.normal(key, mean.shape)
    logp_u = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi)).sum(-1)
    # log|d tanh(u)/du| = log(1 - tanh(u)^2), written in a numerically stable form.
    log_det = (2.0 * (jnp.log(2.0) - u - jax.nn.softplus(-2.0 * u))).sum(-1)
    return jnp.tanh(u), logp_u - log_det


# --------------------------------------------------------------- critics


def init_critic_ensemble(key, obs_dim: int, act_dim: int, hidden: Sequence[int],
                         num_qs: int, layer_norm: bool):
    keys = jax.random.split(key, num_qs)
    return jax.vmap(lambda k: init_mlp(k, [obs_dim + act_dim, *hidden, 1], layer_norm))(keys)


def apply_critic_ensemble(params, obs, act):
    """Returns Q-values with shape (num_qs, batch)."""
    x = jnp.concatenate([obs, act], axis=-1)
    return jax.vmap(lambda p: apply_mlp(p, x)[..., 0])(params)
