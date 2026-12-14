"""Shared evaluation from step 3 on: profit (paper 3.8-3.9), payoffs (Eq 6), bootstrap (3.10).

Money is in 2022 US$. Revenue and ROI are outcomes: they score decisions, they never make them.
"""
import numpy as np

S_MAIN = 0.5
N_BOOT = 2000
SEED = 42


def profit(budget, revenue, s=S_MAIN):
    """Studio profit per film (Equation 2)."""
    return s * np.asarray(revenue, float) - np.asarray(budget, float)


def portfolio(budget, revenue, hit, funded, s=S_MAIN):
    """Totals for the funded films (Equations 7 and 8)."""
    f = np.asarray(funded, bool)
    b = np.asarray(budget, float)[f]
    total = profit(budget, revenue, s)[f].sum()
    n = int(f.sum())
    return {"n_funded": n, "total_budget": b.sum(), "total_profit": total,
            "portfolio_roi": total / b.sum() if n else np.nan,
            "hit_rate": np.asarray(hit, float)[f].mean() if n else np.nan}


def payoffs(roi, hit, s=S_MAIN):
    """g = mean profit per dollar of hits, l = mean loss per dollar of non-hits, threshold l/(g+l).

    If non-hits do not lose money on average (l <= 0), funding everything is best and there is no
    threshold (paper 3.8).
    """
    per_dollar = s * (1 + np.asarray(roi, float)) - 1
    h = np.asarray(hit, bool)
    g, l = per_dollar[h].mean(), -per_dollar[~h].mean()
    return {"g": g, "l": l, "threshold": l / (g + l) if l > 0 else None}


GRID = np.round(np.arange(0, 1, 0.01), 2)          # thresholds 0.00 ... 0.99 (docs/THRESHOLD_PLAN.md)


def profit_curve(p, film_profit, grid=GRID):
    """Total profit of funding the films with probability p > t, for each t in grid."""
    p, film_profit = np.asarray(p, float), np.asarray(film_profit, float)
    return np.array([film_profit[p > t].sum() for t in grid])


def best_threshold(p, film_profit, grid=GRID):
    """Grid value with the largest total profit; ties -> the middle tied value (lower middle if even)."""
    tot = profit_curve(p, film_profit, grid)
    tied = np.flatnonzero(tot == tot.max())
    return float(grid[tied[(len(tied) - 1) // 2]])


def _ci(x):
    x = x[~np.isnan(x)]
    return tuple(float(v) for v in np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def bootstrap_portfolio(budget, revenue, funded, reference=None, s=S_MAIN, n_boot=N_BOOT, seed=SEED):
    """95% percentile intervals, resampling films with replacement.

    With `reference` (another funding mask), the same resamples are used for both, which gives the
    paired comparison of profit and portfolio ROI (policy minus reference).
    """
    b = np.asarray(budget, float)
    pi = profit(budget, revenue, s)
    idx = np.random.default_rng(seed).integers(0, len(b), size=(n_boot, len(b)))

    def stats(mask):
        m = np.asarray(mask, bool)
        total = np.where(m, pi, 0.0)[idx].sum(axis=1)
        spent = np.where(m, b, 0.0)[idx].sum(axis=1)
        return total, np.divide(total, spent, out=np.full(n_boot, np.nan), where=spent > 0)

    total, roi = stats(funded)
    out = {"total_profit_ci": _ci(total), "portfolio_roi_ci": _ci(roi)}
    if reference is not None:
        total0, roi0 = stats(reference)
        out["profit_diff_ci"] = _ci(total - total0)
        out["roi_diff_ci"] = _ci(roi - roi0)
    return out
