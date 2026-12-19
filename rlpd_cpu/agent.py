"""RLPD (Ball et al., 2023) = SAC + symmetric sampling + LayerNorm critics +
critic ensemble with random-subset min targets + high update-to-data ratio.

This version keeps every ingredient but exposes the knobs that make it cheap
on a CPU: ensemble size (num_qs), UTD ratio and network width.
"""
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from rlpd_cpu import networks as nets


@dataclass
class RLPDConfig:
    hidden_dims: Tuple[int, ...] = (256, 256)
    num_qs: int = 2              # paper: 10
    num_min_qs: int = 2          # size of the random subset the target takes the min over (paper: 2)
    critic_layer_norm: bool = True
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temp_lr: float = 3e-4
    discount: float = 0.99
    tau: float = 0.005
    init_temperature: float = 1.0
    target_entropy: Optional[float] = None   # default: -act_dim / 2, as in RLPD
    backup_entropy: bool = True

    def to_dict(self):
        return asdict(self)


class RLPDAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: RLPDConfig, seed: int = 0):
        if cfg.num_min_qs > cfg.num_qs:
            raise ValueError("num_min_qs must be <= num_qs")
        self.cfg = cfg
        self.obs_dim, self.act_dim = obs_dim, act_dim
        target_entropy = cfg.target_entropy if cfg.target_entropy is not None else -act_dim / 2.0

        k_actor, k_critic, k_rng = jax.random.split(jax.random.PRNGKey(seed), 3)
        actor = nets.init_actor(k_actor, obs_dim, act_dim, cfg.hidden_dims)
        critic = nets.init_critic_ensemble(k_critic, obs_dim, act_dim, cfg.hidden_dims,
                                           cfg.num_qs, cfg.critic_layer_norm)
        log_temp = jnp.asarray(np.log(cfg.init_temperature), jnp.float32)

        actor_opt = optax.adam(cfg.actor_lr)
        critic_opt = optax.adam(cfg.critic_lr)
        temp_opt = optax.adam(cfg.temp_lr)

        self.state = {
            "actor": actor, "critic": critic, "target_critic": critic, "log_temp": log_temp,
            "actor_opt": actor_opt.init(actor), "critic_opt": critic_opt.init(critic),
            "temp_opt": temp_opt.init(log_temp), "rng": k_rng,
        }

        # ------------------------------------------------------------ losses
        def critic_loss(critic_params, target_params, actor_params, log_temp, batch, key):
            k_act, k_subset = jax.random.split(key)
            mean, log_std = nets.actor_dist(actor_params, batch["next_observations"])
            next_a, next_logp = nets.sample_tanh_gaussian(k_act, mean, log_std)
            next_qs = nets.apply_critic_ensemble(target_params, batch["next_observations"], next_a)
            # RLPD: min over a random subset of the target ensemble.
            idx = jax.random.choice(k_subset, cfg.num_qs, (cfg.num_min_qs,), replace=False)
            next_q = next_qs[idx].min(0)
            if cfg.backup_entropy:
                next_q = next_q - jnp.exp(log_temp) * next_logp
            target = batch["rewards"] + cfg.discount * batch["masks"] * next_q
            target = jax.lax.stop_gradient(target)
            qs = nets.apply_critic_ensemble(critic_params, batch["observations"], batch["actions"])
            loss = ((qs - target[None]) ** 2).mean()
            return loss, qs.mean()

        def actor_loss(actor_params, critic_params, log_temp, batch, key):
            mean, log_std = nets.actor_dist(actor_params, batch["observations"])
            a, logp = nets.sample_tanh_gaussian(key, mean, log_std)
            q = nets.apply_critic_ensemble(critic_params, batch["observations"], a).mean(0)
            loss = (jnp.exp(log_temp) * logp - q).mean()
            return loss, -logp.mean()

        def temp_loss(log_temp, entropy):
            return jnp.exp(log_temp) * (entropy - target_entropy)

        # ------------------------------------------------------------ update
        def update(state, batches):
            """batches: dict of arrays shaped (utd, batch, ...).

            Runs `utd` critic updates (one per minibatch), then one actor and
            one temperature update on the last minibatch, like RLPD.
            """
            def critic_step(carry, batch):
                critic, target, opt_state, rng = carry
                rng, key = jax.random.split(rng)
                (loss, q), grads = jax.value_and_grad(critic_loss, has_aux=True)(
                    critic, target, state["actor"], state["log_temp"], batch, key)
                updates, opt_state = critic_opt.update(grads, opt_state, critic)
                critic = optax.apply_updates(critic, updates)
                target = optax.incremental_update(critic, target, cfg.tau)
                return (critic, target, opt_state, rng), (loss, q)

            carry = (state["critic"], state["target_critic"], state["critic_opt"], state["rng"])
            (critic, target, critic_opt_state, rng), (c_losses, qs) = jax.lax.scan(
                critic_step, carry, batches)

            last = jax.tree_util.tree_map(lambda x: x[-1], batches)
            rng, key = jax.random.split(rng)
            (a_loss, entropy), a_grads = jax.value_and_grad(actor_loss, has_aux=True)(
                state["actor"], critic, state["log_temp"], last, key)
            a_updates, actor_opt_state = actor_opt.update(a_grads, state["actor_opt"], state["actor"])
            actor = optax.apply_updates(state["actor"], a_updates)

            t_loss, t_grad = jax.value_and_grad(temp_loss)(state["log_temp"], entropy)
            t_updates, temp_opt_state = temp_opt.update(t_grad, state["temp_opt"], state["log_temp"])
            log_temp = optax.apply_updates(state["log_temp"], t_updates)

            new_state = {
                "actor": actor, "critic": critic, "target_critic": target, "log_temp": log_temp,
                "actor_opt": actor_opt_state, "critic_opt": critic_opt_state,
                "temp_opt": temp_opt_state, "rng": rng,
            }
            info = {"critic_loss": c_losses.mean(), "q": qs.mean(), "actor_loss": a_loss,
                    "entropy": entropy, "temperature": jnp.exp(log_temp)}
            return new_state, info

        def sample_actions(actor_params, obs, key):
            mean, log_std = nets.actor_dist(actor_params, obs)
            a, _ = nets.sample_tanh_gaussian(key, mean, log_std)
            return a

        def eval_actions(actor_params, obs):
            mean, _ = nets.actor_dist(actor_params, obs)
            return jnp.tanh(mean)

        self._update = jax.jit(update)
        self._sample = jax.jit(sample_actions)
        self._eval = jax.jit(eval_actions)

    # ---------------------------------------------------------------- API
    def update(self, batches):
        self.state, info = self._update(self.state, batches)
        return info

    def sample_action(self, obs):
        self.state["rng"], key = jax.random.split(self.state["rng"])
        return np.asarray(self._sample(self.state["actor"], jnp.asarray(obs, jnp.float32), key))

    def eval_action(self, obs):
        return np.asarray(self._eval(self.state["actor"], jnp.asarray(obs, jnp.float32)))
