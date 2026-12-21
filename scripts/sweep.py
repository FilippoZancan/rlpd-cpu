"""Grid of runs for the two questions:

  Q1  How does return grow with the amount of offline data?
      -> sizes x one tier (medium)
  Q2  How much simple / medium / expert data gives the same result?
      -> the same sizes for every tier

One run per CPU core, each pinned to a single thread. Resumable: runs with a
final.json are skipped, so re-running the same command picks up where it left off.

Examples:
    python scripts/sweep.py --preset smoke --launch local          # pipeline check, ~5 min
    python scripts/sweep.py --preset quick --launch local          # 50k steps, first look
    python scripts/sweep.py --launch local                         # default grid (100k steps)
    python scripts/sweep.py                                        # only print the commands
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rlpd_cpu import data as D  # noqa: E402

PRESETS = {
    # tiny: checks that downloading, training, logging and analysis all work
    "smoke": dict(sizes=["0", "1000", "full"], qualities=["medium"], seeds=[0], max_steps=3000,
                  extra=["--start_steps", "1000", "--eval_interval", "1000", "--eval_episodes", "1"]),
    # first look: do the curves separate?
    "quick": dict(sizes=["0", "10000", "100000", "full"], qualities=["simple", "medium", "expert"],
                  seeds=[0, 1, 2], max_steps=50_000, extra=[]),
    # the default grid
    "default": dict(sizes=["0", "1000", "10000", "100000", "full"],
                    qualities=["simple", "medium", "expert"], seeds=[0, 1, 2],
                    max_steps=100_000, extra=[]),
}


def build_runs(args):
    """List of (run_name, argv) pairs. Runs with 0 offline data are shared by all tiers."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from train import parse_size, run_name

    runs, seen = [], set()
    for seed in args.seeds:
        for q in args.qualities:
            for s in args.sizes:
                n = parse_size(s)
                name = run_name(args.backend, args.env, q, n, seed)
                if name in seen:
                    continue
                seen.add(name)
                argv = [sys.executable, os.path.join(ROOT, "scripts", "train.py"),
                        "--backend", args.backend, "--env", args.env, "--quality", q,
                        "--n_offline", s, "--seed", str(seed), "--max_steps", str(args.max_steps),
                        "--utd", str(args.utd), "--num_qs", str(args.num_qs),
                        "--results_dir", args.results_dir, "--single_thread", *args.extra]
                runs.append((name, argv))
    return runs


def is_done(run_dir, args):
    """Finished, and with the same settings (so smoke-test runs don't count as full runs)."""
    if not os.path.exists(os.path.join(run_dir, "final.json")):
        return False
    try:
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return False
    return (cfg.get("max_steps") == args.max_steps and cfg.get("utd") == args.utd
            and cfg.get("num_qs") == args.num_qs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="default", choices=list(PRESETS))
    p.add_argument("--backend", default="minari", choices=["minari", "d4rl", "generated"])
    p.add_argument("--env", default="halfcheetah")
    p.add_argument("--qualities", nargs="+", help="override the preset's tiers")
    p.add_argument("--sizes", nargs="+", help="override the preset's sizes (ints, 0, or full)")
    p.add_argument("--seeds", nargs="+", type=int, help="override the preset's seeds")
    p.add_argument("--max_steps", type=int, help="override the preset's online steps")
    p.add_argument("--utd", type=int, default=2)
    p.add_argument("--num_qs", type=int, default=2)
    p.add_argument("--results_dir", default="results/sweep")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="runs at once (default: CPU cores - 1)")
    p.add_argument("--launch", default="print", choices=["print", "local"])
    args, extra = p.parse_known_args()

    preset = PRESETS[args.preset]
    args.qualities = args.qualities or preset["qualities"]
    args.sizes = args.sizes or preset["sizes"]
    args.seeds = args.seeds if args.seeds is not None else preset["seeds"]
    args.max_steps = args.max_steps or preset["max_steps"]
    args.extra = preset["extra"] + extra  # anything unknown is passed on to train.py
    if args.backend == "generated":
        args.qualities = ["random"]
    elif args.backend == "d4rl":  # D4RL calls its weakest tier "random"
        args.qualities = ["+".join("random" if t == "simple" else t for t in D.tiers_of(q))
                          for q in args.qualities]

    runs = build_runs(args)
    todo = [(n, a) for n, a in runs if not is_done(os.path.join(args.results_dir, n), args)]
    print(f"{len(runs)} runs in the grid, {len(runs) - len(todo)} already done, {len(todo)} to go.")

    if args.launch == "print":
        for _, argv in todo:
            print(" ".join(argv[1:]) if argv[0] == sys.executable else " ".join(argv))
        return

    # Download each dataset once, before parallel runs race for it.
    if any("--n_offline" in a and a[a.index("--n_offline") + 1] != "0" for _, a in todo):
        for q in dict.fromkeys(t for q in args.qualities for t in D.tiers_of(q)):
            print(f"Fetching dataset {args.backend}/{args.env}/{q} ...", flush=True)
            D.download(args.backend, args.env, q)

    log_dir = os.path.join(args.results_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}

    def launch(name, argv):
        t0 = time.time()
        with open(os.path.join(log_dir, f"{name}.log"), "w") as log:
            code = subprocess.call(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
        return name, code, time.time() - t0

    t_start, failed = time.time(), []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(launch, n, a) for n, a in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            name, code, dt = fut.result()
            status = "ok" if code == 0 else f"FAILED (exit {code}), see {log_dir}/{name}.log"
            if code:
                failed.append(name)
            elapsed = (time.time() - t_start) / 3600
            print(f"[{i}/{len(todo)}] {name}: {status} in {dt / 60:.1f} min "
                  f"(total {elapsed:.2f} h)", flush=True)
    print(f"Done. {len(failed)} failed." + (f" Failed: {failed}" if failed else ""))
    print(f"Next: python scripts/analyze.py --results_dir {args.results_dir}")


if __name__ == "__main__":
    main()
