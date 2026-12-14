"""Step 3 - Naive baselines (paper 3.6, 3.9), on the training period only.

Policies: fund every film; fund the largest budgets. The "franchise films only" baseline is not
built: it needs a validated franchise flag (deferred). The 50 percent rule is a model threshold and
comes with the models.

Evaluation uses the same years as the tuning folds (option B): each scoring year 2011-2015 is
decided with information from earlier years only. Validation (2016-2017) and test (2018-2022) rows
are dropped on load; the baselines run on test once, at the final backtest.

Usage:  python -I -X utf8 src/03_baselines.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT, SPLITS  # noqa: E402
from evaluation import S_MAIN, bootstrap_portfolio, payoffs, portfolio  # noqa: E402

SCORE_YEARS = range(2011, 2016)
TOP_SHARES = {"largest 10% budgets": 0.10, "largest 25% budgets": 0.25, "largest 50% budgets": 0.50}
S_RANGE = (0.4, 0.5, 0.6)
CUTS = {"050": 0.5, "100": 1.0, "150": 1.5}
OUT = OUTPUTS / "modeling"
OUT.mkdir(parents=True, exist_ok=True)
B, R = "budget_2022usd", "outcome_revenue_2022usd"

d = pd.read_csv(ROOT / "data/processed/eligible_2005_2022.csv")
d = d[d.year <= SPLITS["train"][1]].reset_index(drop=True)      # validation and test never enter
assert set(d.split) == {"train"}

# funding decisions and no-skill predictions, one scoring year at a time, from earlier years only
parts, cutoffs = [], []
for y in SCORE_YEARS:
    fit, score = d[d.year < y], d[d.year == y].copy()
    score["fund every film"] = True
    for name, share in TOP_SHARES.items():
        cut = fit[B].quantile(1 - share)
        score[name] = score[B] >= cut
        cutoffs.append({"year": y, "policy": name, "budget_cutoff_2022usd_m": cut / 1e6})
    for k in CUTS:
        score[f"base_rate_{k}"] = fit[f"outcome_hit_{k}"].mean()
    parts.append(score)
e = pd.concat(parts, ignore_index=True)
POLICIES = ["fund every film", *TOP_SHARES]


def table(df, fmt=None):
    df = df.copy()
    for c, f in (fmt or {}).items():
        df[c] = df[c].map(f)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)


money = lambda v: f"{v / 1e6:,.0f}"
pct = lambda v: f"{v:.1%}"

# ---- pooled 2011-2015, s = 0.5 ----
rows = []
for name in POLICIES:
    p = portfolio(e[B], e[R], e.outcome_hit_100, e[name])
    o = bootstrap_portfolio(e[B], e[R], e[name], reference=e["fund every film"])
    rows.append({"policy": name, **p,
                 "profit_lo": o["total_profit_ci"][0], "profit_hi": o["total_profit_ci"][1],
                 "roi_lo": o["portfolio_roi_ci"][0], "roi_hi": o["portfolio_roi_ci"][1],
                 "profit_diff_vs_all_lo": o["profit_diff_ci"][0], "profit_diff_vs_all_hi": o["profit_diff_ci"][1],
                 "roi_diff_vs_all_lo": o["roi_diff_ci"][0], "roi_diff_vs_all_hi": o["roi_diff_ci"][1]})
pooled = pd.DataFrame(rows)
pooled.to_csv(OUT / "baselines_dev.csv", index=False)
show = pd.DataFrame({
    "policy": pooled.policy,
    "films funded": pooled.n_funded,
    "hit rate": pooled.hit_rate.map(pct),
    "total profit ($M, 2022)": [f"{money(a)} [{money(l)}, {money(h)}]"
                                for a, l, h in zip(pooled.total_profit, pooled.profit_lo, pooled.profit_hi)],
    "portfolio ROI": [f"{a:.2f} [{l:.2f}, {h:.2f}]"
                      for a, l, h in zip(pooled.portfolio_roi, pooled.roi_lo, pooled.roi_hi)],
    "profit minus fund-all ($M)": ["-" if n == "fund every film" else f"[{money(l)}, {money(h)}]"
                                   for n, l, h in zip(pooled.policy, pooled.profit_diff_vs_all_lo,
                                                      pooled.profit_diff_vs_all_hi)],
    "ROI minus fund-all": ["-" if n == "fund every film" else f"[{l:.2f}, {h:.2f}]"
                           for n, l, h in zip(pooled.policy, pooled.roi_diff_vs_all_lo,
                                              pooled.roi_diff_vs_all_hi)],
})

# ---- by year and by s ----
by_year = pd.DataFrame([{"year": y, "policy": n, **portfolio(g[B], g[R], g.outcome_hit_100, g[n])}
                        for y, g in e.groupby("year") for n in POLICIES])
year_show = pd.DataFrame({"year": list(SCORE_YEARS)} | {
    n: [f"{money(r.total_profit)} ({r.portfolio_roi:.2f})" for r in by_year[by_year.policy == n].itertuples()]
    for n in POLICIES})
s_show = pd.DataFrame({"policy": POLICIES} | {
    f"s = {s}": [f"{money(p['total_profit'])} ({p['portfolio_roi']:.2f})"
                 for p in (portfolio(e[B], e[R], e.outcome_hit_100, e[n], s=s) for n in POLICIES)]
    for s in S_RANGE})

# ---- no-skill predictor: the floor every model has to beat ----
floor = pd.DataFrame([{"hit cutoff": c, "hit rate": e[f"outcome_hit_{k}"].mean(),
                       "AUC": roc_auc_score(e[f"outcome_hit_{k}"], np.zeros(len(e))),   # no ranking ability
                       "PR-AUC": average_precision_score(e[f"outcome_hit_{k}"], np.zeros(len(e))),
                       "Brier": brier_score_loss(e[f"outcome_hit_{k}"], e[f"base_rate_{k}"]),
                       "log loss": log_loss(e[f"outcome_hit_{k}"], e[f"base_rate_{k}"])}
                      for k, c in CUTS.items()])

# ---- payoffs g and l from the whole training period (paper 3.8) ----
pay = []
for label, t in [("all training films", d), ("without ROI > 50 films", d[d.extreme_roi == 0])]:
    for k, c in CUTS.items():
        for s in S_RANGE:
            q = payoffs(t.outcome_roi, t[f"outcome_hit_{k}"], s=s)
            pay.append({"films": label, "hit cutoff": c, "s": s, "g": f"{q['g']:.2f}", "l": f"{q['l']:.2f}",
                        "threshold l/(g+l)": "fund everything" if q["threshold"] is None
                        else f"{q['threshold']:.3f}"})
n_ext = int(d.extreme_roi.sum())

rep = f"""# Baselines (step 3), development years 2011-2015

{len(e):,} films scored. Each year is decided with earlier years only. Validation (2016-2017) and test
(2018-2022) are not used. Money in 2022 US$, studio share s = {S_MAIN} unless stated. Intervals are 95%
bootstrap (2,000 resamples of films; differences are paired).

Profit per film = s x revenue - budget. Portfolio ROI = total profit / total budget funded.

## Policies, pooled
{table(show)}
"Largest X% budgets" funds a film when its budget is at or above the matching percentile of all
earlier years' budgets, so the number funded in a year can differ from X%.

## Total profit $M (portfolio ROI) by year
{table(year_show)}
## Studio share sensitivity: total profit $M (portfolio ROI)
{table(s_show)}
## No-skill predictor (the earlier years' hit rate for every film)
{table(floor, {"hit rate": pct, "AUC": "{:.3f}".format, "PR-AUC": "{:.3f}".format,
               "Brier": "{:.4f}".format, "log loss": "{:.4f}".format})}
## Payoffs from the training period 2005-2015 ({len(d):,} films, {n_ext} with ROI > 50)
g = mean profit per dollar of hits, l = mean loss per dollar of non-hits.
{table(pd.DataFrame(pay))}
## Not built
- Franchise-films-only baseline (paper 3.9): needs a validated franchise flag, which is deferred.
- The 50 percent rule is a threshold on model probabilities, so it comes with the models.
"""
(OUT / "baselines_dev.md").write_text(rep, encoding="utf-8")
print(rep)
