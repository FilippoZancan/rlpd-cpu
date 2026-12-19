"""Metrics for the quantity/quality analysis."""
from typing import Dict, Optional, Sequence

import numpy as np


def auc(steps, values) -> float:
    """Area under the learning curve divided by its length = time-averaged score.

    Less noisy than the final return for short runs, and it rewards learning
    fast, which is exactly what offline data is supposed to buy.
    """
    steps, values = np.asarray(steps, float), np.asarray(values, float)
    if len(steps) < 2:
        return float(values.mean()) if len(values) else float("nan")
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 has only trapz
    return float(trapezoid(values, steps) / (steps[-1] - steps[0]))


def steps_to_threshold(steps, values, threshold) -> float:
    """First eval step at which the score reaches `threshold` (nan if never)."""
    steps, values = np.asarray(steps), np.asarray(values)
    hit = np.flatnonzero(values >= threshold)
    return float(steps[hit[0]]) if len(hit) else float("nan")


def fit_log_linear(sizes, values) -> Dict[str, float]:
    """Least-squares fit of value = a + b * log10(n) over n > 0.

    b is the gain per 10x more offline data.
    """
    sizes, values = np.asarray(sizes, float), np.asarray(values, float)
    ok = (sizes > 0) & np.isfinite(values)
    if ok.sum() < 2:
        return {"a": np.nan, "b_per_decade": np.nan, "r2": np.nan}
    x, y = np.log10(sizes[ok]), values[ok]
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan
    return {"a": float(a), "b_per_decade": float(b), "r2": float(r2)}


def data_needed(sizes: Sequence[float], values: Sequence[float], target: float,
                baseline: Optional[float] = None) -> float:
    """Smallest offline dataset size that reaches `target`, interpolated in log10(n).

    `sizes`/`values` are one tier's mean curve. The curve is made monotone
    (running max), because "how much data do I need to reach X" only makes
    sense for the best you can do with at most n transitions. Returns 0 if
    the no-offline-data baseline already reaches the target, nan if even the
    largest size doesn't.
    """
    if baseline is not None and baseline >= target:
        return 0.0
    sizes, values = np.asarray(sizes, float), np.asarray(values, float)
    order = np.argsort(sizes)
    sizes, values = sizes[order], np.maximum.accumulate(values[order])
    ok = sizes > 0
    sizes, values = sizes[ok], values[ok]
    if len(sizes) == 0 or values[-1] < target:
        return float("nan")
    if values[0] >= target:
        if baseline is None:
            return float(sizes[0])
        # Between 0 (baseline) and the smallest size: interpolate linearly in n.
        frac = (target - baseline) / (values[0] - baseline)
        return float(frac * sizes[0])
    i = int(np.flatnonzero(values >= target)[0])
    x0, x1 = np.log10(sizes[i - 1]), np.log10(sizes[i])
    y0, y1 = values[i - 1], values[i]
    x = x0 + (target - y0) * (x1 - x0) / (y1 - y0) if y1 > y0 else x1
    return float(10 ** x)
