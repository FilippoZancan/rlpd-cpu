"""Compare offline shares: how much of each training batch should be offline data?

Every results folder holds runs with one or more values of --offline_ratio, e.g.

    python scripts/compare_shares.py results/share30 results/full results/share70

Only datasets (tier + size) that were run with at least two shares are compared.
Runs without offline data, if a folder has them, are the baseline.

Writes to results/offline_share/ (change with --out):
  summary.md            start here
  shares.png            score vs offline share, one line per dataset
  learning_curves.png   score over online steps, one panel per dataset
  shares.csv            the numbers behind shares.png
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze import (BASELINE_COLOR, SIZE_COLORS, SIZE_MARKERS, TEXT, TEXT2, TIER_COLORS,  # noqa: E402
                     _spread_labels, _style, fmt_n, load_runs, md_table, se, tiers_in)

SETTINGS = ["env", "max_steps", "last_step", "utd", "num_qs", "score_kind"]


def load_all(dirs, include_unfinished):
    frames, curves = [], {}
    for d in dirs:
        runs, cs = load_runs(d, include_unfinished)
        if runs.empty:
            sys.exit(f"No finished runs found in {d}.")
        runs["run"] = [f"{d}/{r}" for r in runs["run"]]  # names repeat across folders
        curves.update({f"{d}/{k}": v for k, v in cs.items()})
        frames.append(runs)
    return pd.concat(frames, ignore_index=True), curves


def summarize(data):
    rows = []
    for (q, n), d in data.groupby(["quality", "n_offline"]):
        ref = d[d["offline_ratio"] == 0.5].set_index("seed")[["auc", "final"]].add_suffix("_ref")
        for share, g in d.groupby("offline_ratio"):
            row = {"quality": q, "n_offline": n, "offline_share": share, "seeds": len(g),
                   "auc_mean": g["auc"].mean(), "auc_se": se(g["auc"]),
                   "final_mean": g["final"].mean(), "final_se": se(g["final"])}
            # Same seed = same starting network and same offline subset, so compare seed by seed.
            both = g.set_index("seed").join(ref, how="inner")
            if share != 0.5 and len(both):
                for m in ("auc", "final"):
                    diff = both[m] - both[f"{m}_ref"]
                    row[f"{m}_diff_vs_50"], row[f"{m}_diff_se"] = diff.mean(), se(diff)
                row["seeds_better_than_50"] = int((both["auc"] > both["auc_ref"]).sum())
            rows.append(row)
    cols = ["quality", "n_offline", "offline_share", "seeds", "auc_mean", "auc_se", "final_mean", "final_se",
            "auc_diff_vs_50", "auc_diff_se", "final_diff_vs_50", "final_diff_se", "seeds_better_than_50"]
    return pd.DataFrame(rows).reindex(columns=cols)


def datasets_in(df):
    """(tier, size) pairs, weakest tier first, then by size."""
    return [(q, n) for q in tiers_in(df) for n in sorted(df.loc[df["quality"] == q, "n_offline"].unique())]


def plot_shares(table, base, unit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tiers, sizes = tiers_in(table), sorted(table["n_offline"].unique())
    shares = sorted(table["offline_share"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, (col, title, sub) in zip(axes, [
            ("auc", "Learning speed (AUC)", "score averaged over the whole run"),
            ("final", "Final performance", "mean of the last 3 evaluations")]):
        _style(ax)
        ends = []
        if len(base):
            b = base[col].mean()
            ax.axhline(b, color=BASELINE_COLOR, linestyle="--", linewidth=1.8, xmax=0.76)
            ends.append(("no offline data", b))
        for q, n in datasets_in(table):
            d = table[(table["quality"] == q) & (table["n_offline"] == n)].sort_values("offline_share")
            c, k = TIER_COLORS[tiers.index(q) % len(TIER_COLORS)], sizes.index(n)
            x, m, e = d["offline_share"].to_numpy(), d[f"{col}_mean"].to_numpy(), d[f"{col}_se"].fillna(0)
            # Colour = data quality; line and marker shape = data size.
            ax.errorbar(x, m, yerr=e, color=c, linewidth=2.2, linestyle=["--", "-", ":", "-."][k % 4],
                        marker=SIZE_MARKERS[k % len(SIZE_MARKERS)], markersize=8, markeredgecolor="white",
                        elinewidth=1.4)
            ends.append((f"{q} {fmt_n(n)}", m[-1]))
        span = shares[-1] - shares[0]
        ax.set_xlim(shares[0] - 0.08 * span, shares[-1] + 0.42 * span)
        lo, hi = ax.get_ylim()
        for (name, _), y in zip(ends, _spread_labels([y for _, y in ends], 0.055 * (hi - lo))):
            ax.text(shares[-1] + 0.05 * span, y, name, va="center", fontsize=10,
                    color=TEXT2 if name == "no offline data" else TEXT)
        ax.set_xticks(shares)
        ax.set_xticklabels([f"{s:.0%}" for s in shares])
        ax.set_xlabel("share of each training batch that is offline data", color=TEXT2, fontsize=10)
        ax.set_ylabel(unit, color=TEXT2, fontsize=10)
        ax.set_title(f"{title}\n", color=TEXT, fontsize=13, loc="left", fontweight="bold")
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=TEXT2, fontsize=9.5, va="bottom")
    fig.text(0.01, 0.01, "Mean over seeds; bars are ±1 standard error.", color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(data, base, curves, unit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def mean_se(names):
        length = min(len(curves[r][0]) for r in names)
        ys = np.stack([curves[r][1][:length] for r in names])
        e = ys.std(0, ddof=1) / np.sqrt(len(ys)) if len(ys) > 1 else 0 * ys[0]
        return curves[names[0]][0][:length] / 1000, ys.mean(0), e

    panels, shares = datasets_in(data), sorted(data["offline_ratio"].unique())
    ncols = min(2, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 3.8 * nrows), sharey=True, sharex=True,
                             squeeze=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (q, n) in zip(axes.flat, panels):
        _style(ax)
        if len(base):
            x, m, _ = mean_se(base["run"].tolist())
            ax.plot(x, m, color=BASELINE_COLOR, linestyle="--", linewidth=2, label="no offline data")
        for k, share in enumerate(shares):
            d = data[(data["quality"] == q) & (data["n_offline"] == n) & (data["offline_ratio"] == share)]
            if d.empty:
                continue
            x, m, e = mean_se(d["run"].tolist())
            c = SIZE_COLORS[k % len(SIZE_COLORS)]
            ax.fill_between(x, m - e, m + e, color=c, alpha=0.15, linewidth=0)
            ax.plot(x, m, color=c, linewidth=2, marker=SIZE_MARKERS[k % len(SIZE_MARKERS)], markersize=6,
                    markeredgecolor="white", label=f"{share:.0%} offline")
        ax.set_title(f"{q} data, {fmt_n(n)} transitions", color=TEXT, fontsize=11, loc="left")
    axes[0][0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    for ax in axes[-1]:
        ax.set_xlabel("online environment steps (thousands)", color=TEXT2)
    for ax in axes[:, 0]:
        ax.set_ylabel(unit, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dirs", nargs="+")
    p.add_argument("--out", default="results/offline_share")
    p.add_argument("--include_unfinished", action="store_true", help="also use runs still in progress")
    args = p.parse_args()

    runs, curves = load_all([d.rstrip("/\\") for d in args.results_dirs], args.include_unfinished)
    base, data = runs[runs["quality"] == "none"], runs[runs["quality"] != "none"]
    data = data[data.groupby(["quality", "n_offline"])["offline_ratio"].transform("nunique") > 1]
    if data.empty:
        sys.exit("No dataset was run with more than one offline share, so there is nothing to compare.")
    dup = data.duplicated(["quality", "n_offline", "offline_ratio", "seed"], keep=False)
    if dup.any():
        sys.exit("The same run appears twice: " + ", ".join(data.loc[dup, "run"]))
    used = pd.concat([data, base])
    check = [c for c in SETTINGS if not (args.include_unfinished and c == "last_step")]
    mixed = [c for c in check if used[c].nunique(dropna=False) > 1]
    if mixed:
        sys.exit("These runs can't be compared, they differ in: "
                 + "; ".join(f"{c} = {sorted(used[c].unique())}" for c in mixed))

    table = summarize(data)
    os.makedirs(args.out, exist_ok=True)
    unit = "normalized score" if used["score_kind"].iloc[0] == "normalized" else "return"
    table.to_csv(os.path.join(args.out, "shares.csv"), index=False)
    plot_shares(table, base, unit, os.path.join(args.out, "shares.png"))
    plot_curves(data, base, curves, unit, os.path.join(args.out, "learning_curves.png"))

    show = table.copy()
    show["offline_share"] = [f"{s:.0%}" for s in show["offline_share"]]
    show["seeds_better_than_50"] = [
        "–" if pd.isna(b) else f"{int(b)}" for b in show["seeds_better_than_50"]]
    lines = ["# How much of each batch should be offline data?", "",
             f"{len(data)} runs, {int(data['max_steps'].iloc[0]):,} online steps each, in {unit}. **AUC** is the "
             "score averaged over the run, **final** the mean of the last 3 evaluations, ± is one standard error.",
             "", "![shares](shares.png)", "", md_table(show, ".1f"), ""]
    if len(base):
        lines += [f"No offline data: AUC {base['auc'].mean():.1f} ± {se(base['auc']):.1f}, "
                  f"final {base['final'].mean():.1f} ± {se(base['final']):.1f}.", ""]
    lines += ["The `diff_vs_50` columns compare each run with the 50% run of the same seed. With 3 seeds, "
              "treat a difference below about two standard errors as noise.", "",
              "![learning curves](learning_curves.png)"]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {args.out}/summary.md, shares.png, learning_curves.png and shares.csv.")


if __name__ == "__main__":
    main()
