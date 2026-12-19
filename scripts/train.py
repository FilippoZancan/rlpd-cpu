"""One RLPD run: online RL on an env, with a chosen amount of offline data.

Example:
    python scripts/train.py --env halfcheetah --quality medium --n_offline 10000 --seed 0

Writes results/<run_name>/{config.json, eval.csv, train.csv, final.json}.
final.json is written last, so its presence marks a finished run.
"""
import argparse
import json
import os
import sys
import time

if "--single_thread" in sys.argv:  # must happen before jax is imported
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from rlpd_cpu import data as D  # noqa: E402
from rlpd_cpu.agent import RLPDAgent, RLPDConfig  # noqa: E402
from rlpd_cpu.metrics import auc  # noqa: E402
from rlpd_cpu.replay import ReplayBuffer, sample_update_batches  # noqa: E402


def parse_size(s: str):
    return None if s in ("full", "all", "-1") else int(float(s))


def run_name(backend, env, quality, n_offline, seed):
    if n_offline == 0:
        quality = "none"
    size = "full" if n_offline is None else str(n_offline)
    return f"{backend}_{env}_{quality}_n{size}_s{seed}"


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="minari", choices=["minari", "d4rl", "generated"])
    p.add_argument("--env", default="halfcheetah")
    p.add_argument("--quality", default="medium", help="simple|random|medium|expert (d4rl: also medium-replay, medium-expert)")
    p.add_argument("--n_offline", type=parse_size, default=None,
                   help="offline transitions to use: an integer, 0 for none (plain SAC), or 'full'")
    p.add_argument("--subset_mode", default="transitions", choices=["transitions", "episodes"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_seed", type=int, default=None, help="seed for picking the subset (default: --seed)")
    p.add_argument("--max_steps", type=int, default=100_000, help="online environment steps")
    p.add_argument("--start_steps", type=int, default=5_000, help="random-action steps before updates start")
    p.add_argument("--utd", type=int, default=2, help="critic updates per env step (paper: 20)")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--offline_ratio", type=float, default=0.5, help="share of each batch from offline data")
    p.add_argument("--num_qs", type=int, default=2, help="critic ensemble size (paper: 10)")
    p.add_argument("--num_min_qs", type=int, default=2)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--no_layer_norm", action="store_true")
    p.add_argument("--eval_interval", type=int, default=5_000)
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--log_interval", type=int, default=1_000)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--single_thread", action="store_true", help="pin JAX to one CPU thread (used by the sweep)")
    return p.parse_args(argv)


def evaluate(agent, env, episodes, seed):
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(agent.eval_action(obs))
            ret += float(r)
            done = term or trunc
        returns.append(ret)
    return float(np.mean(returns)), float(np.std(returns))


def main(argv=None):
    args = get_args(argv)
    data_seed = args.seed if args.data_seed is None else args.data_seed
    use_offline = args.n_offline != 0
    quality = args.quality if use_offline else "none"
    name = run_name(args.backend, args.env, args.quality, args.n_offline, args.seed)
    out = os.path.join(args.results_dir, name)
    os.makedirs(out, exist_ok=True)
    for f in ("final.json", "eval.csv", "train.csv"):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))

    # ----------------------------------------------------------- data/env
    offline, offline_info = None, {}
    if use_offline:
        episodes = D.load_episodes(args.backend, args.env, args.quality, seed=data_seed)
        trans = D.subsample(episodes, args.n_offline, args.subset_mode, seed=data_seed)
        offline = ReplayBuffer.from_transitions(trans)
        ds_return, _ = D.dataset_stats(trans, episodes)
        offline_info = {"n_offline_actual": int(offline.size),
                        "dataset_total": D.total_transitions(episodes),
                        "dataset_mean_episode_return": ds_return}
        del episodes
    env = D.make_env(args.backend, args.env, args.quality)
    eval_env = D.make_env(args.backend, args.env, args.quality)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))

    cfg = RLPDConfig(hidden_dims=tuple(args.hidden), num_qs=args.num_qs, num_min_qs=args.num_min_qs,
                     critic_layer_norm=not args.no_layer_norm)
    agent = RLPDAgent(obs_dim, act_dim, cfg, seed=args.seed)
    online = ReplayBuffer(obs_dim, act_dim, args.max_steps)
    rng = np.random.default_rng(args.seed)

    config = {**vars(args), "quality": quality, "data_seed": data_seed, "run_name": name,
              "agent": cfg.to_dict(), "obs_dim": obs_dim, "act_dim": act_dim, **offline_info}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"[{name}] offline={offline_info or 'none'}", flush=True)

    eval_f = open(os.path.join(out, "eval.csv"), "w")
    eval_f.write("step,return_mean,return_std,normalized\n")
    train_f = open(os.path.join(out, "train.csv"), "w")
    train_f.write("step,episode_return\n")

    def log_eval(step):
        m, s = evaluate(agent, eval_env, args.eval_episodes, seed=10_000 + args.seed * 100)
        eval_f.write(f"{step},{m:.3f},{s:.3f},{float(D.normalized_score(args.env, m)):.3f}\n")
        eval_f.flush()
        return m

    # -------------------------------------------------------------- loop
    t0 = time.time()
    env.action_space.seed(args.seed)
    obs, _ = env.reset(seed=args.seed)
    ep_ret, info = 0.0, {}
    evals = [(0, log_eval(0))]
    for step in range(1, args.max_steps + 1):
        if step <= args.start_steps:
            action = env.action_space.sample()
        else:
            action = agent.sample_action(obs)
        next_obs, r, term, trunc, _ = env.step(action)
        online.add(obs, action, r, next_obs, 0.0 if term else 1.0)
        obs, ep_ret = next_obs, ep_ret + float(r)
        if term or trunc:
            train_f.write(f"{step},{ep_ret:.3f}\n")
            obs, _ = env.reset()
            ep_ret = 0.0

        if step >= args.start_steps:
            batches = sample_update_batches(online, offline, args.utd, args.batch_size,
                                            args.offline_ratio, rng)
            info = agent.update(batches)

        if step % args.log_interval == 0:
            sps = step / (time.time() - t0)
            extra = " ".join(f"{k}={float(v):.3g}" for k, v in info.items())
            print(f"[{name}] step {step}/{args.max_steps} {sps:.0f} steps/s {extra}", flush=True)
        if step % args.eval_interval == 0:
            m = log_eval(step)
            evals.append((step, m))
            train_f.flush()
            print(f"[{name}] eval step {step}: return {m:.1f} "
                  f"(normalized {float(D.normalized_score(args.env, m)):.1f})", flush=True)

    eval_f.close()
    train_f.close()
    steps, rets = np.array(evals).T
    final = {
        "run_name": name, "wall_time_s": time.time() - t0,
        "steps_per_s": args.max_steps / (time.time() - t0),
        "auc_return": auc(steps, rets),
        "auc_normalized": auc(steps, D.normalized_score(args.env, rets)),
        "final_return": float(np.mean(rets[-3:])),
    }
    with open(os.path.join(out, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{name}] done: {final}", flush=True)


if __name__ == "__main__":
    main()
