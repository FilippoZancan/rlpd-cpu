"""Turn a sweep's results into answers for the two questions.

    python scripts/analyze.py --results_dir results/sweep

Writes to <results_dir>/analysis/:
  summary.md               start here
  scaling.png              score vs amount of offline data, one line per tier
  learning_curves.png      eval score over online steps, one panel per tier
  runs.csv                 one row per run
  by_config.csv            mean / standard error over seeds per (tier, size)
  fits.csv                 Q1: score = a + b*log10(n), per tier
  marginal_value.csv       Q1: gain from each step up in data size
  exchange_rates.csv       Q2: data each tier needs to reach the same score
  steps_to_threshold.csv   online steps until a score is first reached
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlpd_cpu.metrics import auc, data_needed, fit_log_linear, steps_to_threshold  # noqa: E402

TIER_ORDER = ["random", "simple", "medium-replay", "medium", "medium-expert", "expert"]
# Categorical slots 1-3 (validated colour-blind safe as a set), then 4-6.
TIER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
# One distinct hue per data size (fixed order, so a size keeps its colour across panels),
# plus a distinct marker shape per size so lines stay tellable apart in greyscale too.
SIZE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SIZE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
BASELINE_COLOR = "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def fmt_n(n):
    n = float(n)
    if n == 0:
        return "0"
    if n >= 1e6:
        return f"{n / 1e6:g}M"
    if n >= 1e3:
        return f"{n / 1e3:g}k"
    return f"{n:g}"


def load_runs(results_dir, include_unfinished=False):
    rows, curves = [], {}
    for cfg_path in sorted(glob.glob(os.path.join(results_dir, "*", "config.json"))):
        run_dir = os.path.dirname(cfg_path)
        eval_path = os.path.join(run_dir, "eval.csv")
        finished = os.path.exists(os.path.join(run_dir, "final.json"))
        if not os.path.exists(eval_path) or not (finished or include_unfinished):
            continue
        cfg = json.load(open(cfg_path))
        ev = pd.read_csv(eval_path)
        if len(ev) < 2:
            continue
        use_norm = ev["normalized"].notna().all()
        score = ev["normalized"] if use_norm else ev["return_mean"]
        n = 0 if cfg["n_offline"] == 0 else cfg.get("n_offline_actual", cfg["n_offline"])
        rows.append({
            "run": cfg["run_name"], "env": cfg["env"], "quality": cfg["quality"], "n_offline": int(n),
            "seed": cfg["seed"], "finished": finished, "last_step": int(ev["step"].iloc[-1]),
            "auc": auc(ev["step"], score), "final": float(score.iloc[-3:].mean()),
            "dataset_mean_episode_return": cfg.get("dataset_mean_episode_return", np.nan),
            "score_kind": "normalized" if use_norm else "return",
            "offline_ratio": cfg.get("offline_ratio", 0.5), "max_steps": cfg.get("max_steps"),
            "utd": cfg.get("utd"), "num_qs": cfg.get("num_qs"),
        })
        curves[cfg["run_name"]] = (ev["step"].to_numpy(), score.to_numpy())
    return pd.DataFrame(rows), curves


def se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def tiers_in(df):
    qs = [q for q in df["quality"].unique() if q != "none"]
    return sorted(qs, key=lambda q: TIER_ORDER.index(q) if q in TIER_ORDER else 99)


def summarize(runs):
    g = runs.groupby(["quality", "n_offline"])
    out = g.agg(seeds=("seed", "count"), auc_mean=("auc", "mean"), auc_se=("auc", se),
                final_mean=("final", "mean"), final_se=("final", se),
                dataset_mean_episode_return=("dataset_mean_episode_return", "first")).reset_index()
    base = out[out["quality"] == "none"]
    base_auc = float(base["auc_mean"].iloc[0]) if len(base) else np.nan
    out["auc_gain_vs_no_data"] = out["auc_mean"] - base_auc
    with np.errstate(divide="ignore", invalid="ignore"):
        out["auc_gain_per_1k_transitions"] = np.where(
            out["n_offline"] > 0, out["auc_gain_vs_no_data"] / (out["n_offline"] / 1000), np.nan)
    return out, base_auc


def marginal_value(by_cfg, base_auc):
    rows = []
    for q in tiers_in(by_cfg):
        d = by_cfg[by_cfg["quality"] == q].sort_values("n_offline")
        prev_n, prev_auc = 0, base_auc
        for _, r in d.iterrows():
            dn = r["n_offline"] - prev_n
            rows.append({
                "quality": q, "from_n": prev_n, "to_n": r["n_offline"],
                "delta_auc": r["auc_mean"] - prev_auc,
                "delta_auc_per_1k_transitions": (r["auc_mean"] - prev_auc) / (dn / 1000) if dn else np.nan,
                "delta_auc_per_decade": ((r["auc_mean"] - prev_auc) / np.log10(r["n_offline"] / prev_n)
                                         if prev_n > 0 else np.nan),
            })
            prev_n, prev_auc = r["n_offline"], r["auc_mean"]
    return pd.DataFrame(rows)


def exchange_rates(by_cfg, base_auc, targets):
    tiers = tiers_in(by_cfg)
    rows = []
    for t in targets:
        row = {"target_auc": t}
        for q in tiers:
            d = by_cfg[by_cfg["quality"] == q]
            row[f"n_{q}"] = data_needed(d["n_offline"], d["auc_mean"], t,
                                        baseline=None if np.isnan(base_auc) else base_auc)
        ref = "expert" if "expert" in tiers else tiers[-1]
        for q in tiers:
            if q != ref and row[f"n_{ref}"] and np.isfinite(row[f"n_{ref}"]):
                row[f"{q}_per_{ref}_transition"] = row[f"n_{q}"] / row[f"n_{ref}"]
        rows.append(row)
    return pd.DataFrame(rows)


def auto_targets(by_cfg, base_auc):
    best = by_cfg.loc[by_cfg["quality"] != "none", "auc_mean"].max()
    lo = base_auc if np.isfinite(base_auc) else by_cfg["auc_mean"].min()
    return [float(lo + f * (best - lo)) for f in (0.25, 0.5, 0.75, 0.9)]


def steps_table(runs, curves, thresholds):
    rows = []
    for (q, n), d in runs.groupby(["quality", "n_offline"]):
        for thr in thresholds:
            hits = [steps_to_threshold(*curves[r], thr) for r in d["run"]]
            reached = [h for h in hits if np.isfinite(h)]
            rows.append({"quality": q, "n_offline": n, "threshold": thr,
                         "fraction_of_seeds_reaching": len(reached) / len(hits),
                         "mean_steps_when_reached": np.mean(reached) if reached else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _spread_labels(ys, min_gap):
    """Nudge label positions apart so end-of-line labels don't overlap."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


def plot_scaling(by_cfg, base_auc, kind, path, eval_steps=None, eval_episodes=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    unit = "normalized score" if kind == "normalized" else "return"
    if eval_steps is not None and len(eval_steps) >= 3:
        last3 = ", ".join(fmt_n(x) for x in eval_steps[-3:])
        auc_sub = (f"score averaged over all {len(eval_steps)} evaluations, "
                   f"from step 0 to {fmt_n(eval_steps[-1])}")
        final_sub = f"mean score of the evaluations at steps {last3}"
    else:
        auc_sub, final_sub = "score averaged over the whole run", "mean of the last 3 evaluations"
    panels = [("auc", "Learning speed (AUC)", auc_sub),
              ("final", "Final performance", final_sub)]

    sizes = sorted(n for n in by_cfg["n_offline"].unique() if n > 0)
    tiers = tiers_in(by_cfg)
    seeds = int(by_cfg["seeds"].max()) if "seeds" in by_cfg else None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (col, title, sub) in zip(axes, panels):
        _style(ax)
        base = by_cfg[by_cfg["quality"] == "none"]
        ends = []
        if len(base):
            b = float(base[f"{col}_mean"].iloc[0])
            e = float(base[f"{col}_se"].fillna(0).iloc[0])
            # Stop the baseline at the last size so it doesn't run through the labels.
            xs = [sizes[0] / 1.6, sizes[-1] * 1.08] if sizes else [0.5, 2]
            ax.fill_between(xs, b - e, b + e, color=BASELINE_COLOR, alpha=0.15, linewidth=0)
            ax.plot(xs, [b, b], color=BASELINE_COLOR, linestyle="--", linewidth=1.8)
            ends.append(("no offline data", b, BASELINE_COLOR, sizes[-1] if sizes else 1))
        for i, q in enumerate(tiers):
            d = by_cfg[by_cfg["quality"] == q].sort_values("n_offline")
            c = TIER_COLORS[i % len(TIER_COLORS)]
            x, m, e = d["n_offline"].to_numpy(), d[f"{col}_mean"].to_numpy(), d[f"{col}_se"].fillna(0).to_numpy()
            if len(x) > 1:
                ax.fill_between(x, m - e, m + e, color=c, alpha=0.15, linewidth=0)
            else:  # a single size (e.g. a mixed dataset): show its spread as a bar
                ax.errorbar(x, m, yerr=e, color=c, alpha=0.5, linewidth=6, capsize=0)
            ax.plot(x, m, color=c, linewidth=2.5, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5)
            ends.append((q, m[-1], c, x[-1]))

        # Direct labels just right of the largest size, with the value; nudged apart.
        if not sizes:
            ends = []
        lo, hi = ax.get_ylim()
        ys = _spread_labels([e[1] for e in ends], 0.055 * (hi - lo)) if ends else []
        x_lab = sizes[-1] * 1.35 if sizes else 1
        for (name, y, c, x_end), y_lab in zip(ends, ys):
            is_base = name == "no offline data"
            ax.plot([x_end * 1.08, x_lab * 0.96], [y, y_lab], color=c, linewidth=1,
                    linestyle=":" if x_end < sizes[-1] else "-")
            ax.text(x_lab, y_lab, f"{name}  {y:.0f}", va="center", ha="left", fontsize=10,
                    color=TEXT2 if is_base else TEXT, fontweight="normal" if is_base else "bold")

        ax.set_xscale("log")
        if sizes:
            ax.set_xticks(sizes)
            ax.set_xticklabels([fmt_n(n) for n in sizes])
            ax.minorticks_off()
            ax.set_xlim(sizes[0] / 1.6, sizes[-1] * 5)
        ax.set_xlabel("offline transitions added to training (log scale)", color=TEXT2, fontsize=10)
        ax.set_ylabel(unit, color=TEXT2, fontsize=10)
        ax.set_title(f"{title}\n", color=TEXT, fontsize=13, loc="left", fontweight="bold")
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=TEXT2, fontsize=9.5, va="bottom")
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#bdbdbd")

    note = (f"Mean over {seeds} seeds; shaded bands are ±1 standard error. " if seeds else
            "Shaded bands are ±1 standard error. ")
    if eval_episodes:
        note += f"Each evaluation = mean return of {eval_episodes} episodes with the deterministic policy. "
    if kind == "normalized":
        note += "Normalized score: 0 = random policy, 100 = D4RL expert."
    fig.text(0.01, 0.01, note, color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(runs, curves, kind, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tiers = tiers_in(runs) or ["none"]
    fig, axes = plt.subplots(1, len(tiers), figsize=(4.2 * len(tiers), 3.8), sharey=True, squeeze=False)
    base_runs = runs[runs["quality"] == "none"]["run"].tolist()
    all_sizes = sorted(n for n in runs["n_offline"].unique() if n > 0)

    def mean_curve(names):
        arrs = [curves[r] for r in names]
        L = min(len(s) for s, _ in arrs)
        ys = np.stack([y[:L] for _, y in arrs])
        return arrs[0][0][:L], ys.mean(0), (ys.std(0, ddof=1) / np.sqrt(len(ys)) if len(ys) > 1 else 0 * ys[0])

    for ax, q in zip(axes[0], tiers):
        _style(ax)
        if base_runs:
            s, m, e = mean_curve(base_runs)
            ax.plot(s, m, color=BASELINE_COLOR, linestyle="--", linewidth=2, label="0 (none)")
        sizes = sorted(runs.loc[runs["quality"] == q, "n_offline"].unique())
        for j, n in enumerate(sizes):
            s, m, e = mean_curve(runs[(runs["quality"] == q) & (runs["n_offline"] == n)]["run"])
            k = all_sizes.index(n) % len(SIZE_COLORS)
            c = SIZE_COLORS[k]
            ax.fill_between(s, m - e, m + e, color=c, alpha=0.15, linewidth=0)
            ax.plot(s, m, color=c, linewidth=2, marker=SIZE_MARKERS[k], markersize=6,
                    markeredgecolor="white", markeredgewidth=1, label=fmt_n(n))
        ax.set_title(f"{q} data", color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("online environment steps", color=TEXT2)
        ax.legend(title="offline transitions", frameon=False, fontsize=8, title_fontsize=8)
    axes[0][0].set_ylabel("normalized score" if kind == "normalized" else "return", color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- summary


def md_table(df, floatfmt=".1f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("–" if not np.isfinite(v) else
                             (fmt_n(v) if c.startswith("n_") or c in ("from_n", "to_n")
                              else f"{v:.3g}" if "_per_" in c and c.endswith("_transition")
                              else f"{v:{floatfmt}}"))
            elif c in ("n_offline", "from_n", "to_n"):
                cells.append(fmt_n(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results/sweep")
    p.add_argument("--include_unfinished", action="store_true", help="also use runs still in progress")
    p.add_argument("--targets", type=float, nargs="+",
                   help="AUC levels for the exchange-rate table (default: 25/50/75/90%% of the way "
                        "from the no-data baseline to the best result)")
    args = p.parse_args()

    runs, curves = load_runs(args.results_dir, args.include_unfinished)
    if runs.empty:
        sys.exit(f"No runs found in {args.results_dir} (use --include_unfinished for runs in progress).")
    out = os.path.join(args.results_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    kind = runs["score_kind"].iloc[0]

    by_cfg, base_auc = summarize(runs)
    fits = pd.DataFrame([{"quality": q, **fit_log_linear(d["n_offline"], d["auc_mean"])}
                         for q, d in by_cfg.groupby("quality") if q != "none"])
    marg = marginal_value(by_cfg, base_auc)
    targets = args.targets or auto_targets(by_cfg, base_auc)
    exch = exchange_rates(by_cfg, base_auc, targets)
    best_final = by_cfg["final_mean"].max()
    steps = steps_table(runs, curves, [0.5 * best_final, 0.75 * best_final])

    runs.to_csv(os.path.join(out, "runs.csv"), index=False)
    by_cfg.to_csv(os.path.join(out, "by_config.csv"), index=False)
    fits.to_csv(os.path.join(out, "fits.csv"), index=False)
    marg.to_csv(os.path.join(out, "marginal_value.csv"), index=False)
    exch.to_csv(os.path.join(out, "exchange_rates.csv"), index=False)
    steps.to_csv(os.path.join(out, "steps_to_threshold.csv"), index=False)
    any_curve = next(iter(curves.values()))[0]
    cfg0 = json.load(open(os.path.join(args.results_dir, runs["run"].iloc[0], "config.json")))
    plot_scaling(by_cfg, base_auc, kind, os.path.join(out, "scaling.png"),
                 eval_steps=any_curve, eval_episodes=cfg0.get("eval_episodes"))
    plot_curves(runs, curves, kind, os.path.join(out, "learning_curves.png"))

    unit = "D4RL-normalized score (0 = random, 100 = expert)" if kind == "normalized" else "raw return"
    show = by_cfg[["quality", "n_offline", "seeds", "auc_mean", "auc_se", "final_mean", "final_se",
                   "auc_gain_vs_no_data", "auc_gain_per_1k_transitions"]]
    md = [
        f"# Offline data quantity vs quality: {runs['env'].iloc[0]}",
        "",
        f"{len(runs)} runs ({int(runs['finished'].sum())} finished). Scores are in {unit}. "
        "**AUC** is the score averaged over the whole run, which rewards learning fast; "
        "**final** is the mean of the last 3 evaluations. ± is one standard error over seeds.",
        "",
        "![scaling](scaling.png)",
        "",
        "## All configurations",
        "",
        md_table(show, ".2f"),
        "",
        "## Q1: how much does each extra offline transition help?",
        "",
        "Fit of AUC = a + b·log10(n). **b** is the gain from 10× more data; r² says how well a "
        "log curve describes it (diminishing returns per transition if it fits well).",
        "",
        md_table(fits, ".2f") if len(fits) else "_not enough sizes_",
        "",
        "Gain from each step up in size (per 1k transitions and per 10× more data):",
        "",
        md_table(marg, ".3f"),
        "",
        "## Q2: how much data of each tier reaches the same result?",
        "",
        "Offline transitions each tier needs to reach a given AUC, interpolated in log(n) between "
        "the sizes you ran (0 = reached without any offline data, – = not reached even with the "
        "largest size). The `*_per_expert_transition` columns are the exchange rate: how many "
        "transitions of that tier are worth one expert transition.",
        "",
        md_table(exch, ".1f"),
        "",
        "## Online steps until a score is first reached",
        "",
        md_table(steps, ".2f"),
        "",
        "![learning curves](learning_curves.png)",
        "",
        "Caveats: these are short, cheap runs (see README), so absolute numbers sit below the paper's; "
        "compare configurations with each other. With 3 seeds, treat differences smaller than about "
        "two standard errors as noise.",
    ]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"Wrote {out}/summary.md, scaling.png, learning_curves.png and CSVs.")


if __name__ == "__main__":
    main()
