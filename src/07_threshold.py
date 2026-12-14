"""Step 8 - Decision thresholds on 2016-2017 (paper 3.8, docs/THRESHOLD_PLAN.md).

Theoretical threshold l / (g + l) from the 2005-2015 payoffs (main: all films; sensitivity: without
extreme_roi films), the validation-optimal threshold (largest total profit on 2016-2017 over the grid
0.00-0.99, using the out-of-fold Platt probabilities), and 0.5. Fund a film when p > t.
Test rows (2018-2022) are dropped on load.

Usage:  python -I -X utf8 src/07_threshold.py [--cutoff 100]
Writes  outputs/modeling/thresholds_hit{cutoff}.json, threshold_hit{cutoff}.md,
        threshold_curve_hit{cutoff}.csv, figures/threshold_profit_hit{cutoff}.png
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT, SPLITS  # noqa: E402
from evaluation import (GRID, N_BOOT, S_MAIN, SEED, best_threshold, bootstrap_portfolio,  # noqa: E402
                        payoffs, portfolio, profit, profit_curve)
from models import MODELS, NAMES  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"   # CLAUDE.md, 2026-12-12
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
B, R = "budget_2022usd", "outcome_revenue_2022usd"

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", default="100", choices=["050", "100", "150"])
args = ap.parse_args()
TAG, Y = f"hit{args.cutoff}", f"outcome_hit_{args.cutoff}"
S = S_MAIN

sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
d = pd.read_csv(DATA)
d = d[d.split.isin(["train", "validation"])].reset_index(drop=True)     # test rows dropped here
tr = d[d.split == "train"].reset_index(drop=True)
va = d[d.split == "validation"].reset_index(drop=True)
assert len(tr) == 3403 and len(va) == 673
assert tr.year.between(*SPLITS["train"]).all() and va.year.between(*SPLITS["validation"]).all()

# ---------- payoffs from 2005-2015 (Equation 6) ----------
per_dollar = profit(tr[B], tr[R], S) / tr[B]
assert np.allclose(per_dollar, S * (1 + tr.outcome_roi) - 1), "ROI and 2022-dollar money disagree"
pay_main = payoffs(tr.outcome_roi, tr[Y], S)
ext = tr.extreme_roi == 1
pay_noext = payoffs(tr.outcome_roi[~ext], tr[Y][~ext], S)
THEO = {"theoretical": pay_main["threshold"], "theoretical_no_extremes": pay_noext["threshold"]}

# ---------- validation probabilities: out-of-fold calibrated (decided 2026-12-12) ----------
cal = json.loads((OUT / f"calibration_{TAG}.json").read_text(encoding="utf-8"))
assert cal["data_sha256"] == sha
pred = pd.read_csv(OUT / f"calibration_val_predictions_{TAG}.csv")
assert pred.tmdb_id.tolist() == va.tmdb_id.tolist() and (pred[Y].to_numpy() == va[Y].to_numpy()).all()
COLS = {m: f"{m}_oof_{cal['choice'][m]}" for m in MODELS}
P = {m: pred[COLS[m]].to_numpy() for m in MODELS}
y = va[Y].to_numpy()
pi = profit(va[B], va[R], S)                                     # per-film profit if funded, 2022 $
fund_all = np.ones(len(va), bool)

# ---------- thresholds, curves, bootstrap of the validation-optimal threshold ----------
idx = np.random.default_rng(SEED).integers(0, len(va), size=(N_BOOT, len(va)))
thr, curves, boot_t = {}, [], {}
for m in MODELS:
    p = P[m]
    thr[m] = {**THEO, "validation_optimal": best_threshold(p, pi), "conventional": 0.5}
    c = profit_curve(p, pi)
    for t, tot in zip(GRID, c):
        f = p > t
        curves.append({"model": m, "t": t, "n_funded": int(f.sum()), "total_profit": tot,
                       "portfolio_roi": tot / va[B][f].sum() if f.any() else np.nan})
    boot_t[m] = np.array([best_threshold(p[i], pi[i]) for i in idx])
curves = pd.DataFrame(curves)
curves.to_csv(OUT / f"threshold_curve_{TAG}.csv", index=False)

# ---------- validation results per policy ----------
LABEL = {"fund_all": "Fund every film", "theoretical": "Theoretical", "theoretical_no_extremes":
         "Theoretical, no extremes", "validation_optimal": "Validation-optimal", "conventional": "0.5"}
rows = []
for m in MODELS:
    for k in ("fund_all", "theoretical", "theoretical_no_extremes", "validation_optimal", "conventional"):
        t = None if k == "fund_all" else thr[m][k]
        f = fund_all if t is None else P[m] > t
        po = portfolio(va[B], va[R], y, f, S)
        bs = bootstrap_portfolio(va[B], va[R], f, reference=fund_all, s=S)
        rows.append({"model": m, "policy": k, "t": t, **po, "profit_ci": bs["total_profit_ci"],
                     "diff_vs_all_ci": bs["profit_diff_ci"],
                     "diff_vs_all": po["total_profit"] - pi.sum()})
res = pd.DataFrame(rows)

out = {"cutoff": args.cutoff, "s": S, "data_sha256": sha, "plan": "docs/THRESHOLD_PLAN.md",
       "funding_rule": "fund when calibrated p > t",
       "validation_probabilities": {m: COLS[m] for m in MODELS},
       "test_probabilities": "2005-2015 model + all-673 calibrator (calibrators_hit{cutoff}/)",
       "payoffs_main": {**pay_main, "n_films": int(len(tr))},
       "payoffs_no_extremes": {**pay_noext, "n_films": int((~ext).sum()), "n_removed": int(ext.sum())},
       "grid": [float(GRID[0]), float(GRID[-1]), 0.01], "tie_rule": "middle tied grid value (lower middle)",
       "thresholds": thr,
       "validation_optimal_bootstrap": {m: {"p2.5": float(np.percentile(boot_t[m], 2.5)),
                                            "median": float(np.median(boot_t[m])),
                                            "p97.5": float(np.percentile(boot_t[m], 97.5))} for m in MODELS}}
(OUT / f"thresholds_{TAG}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

# ---------- figure: validation profit across thresholds (small multiples) ----------
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#bdbdbd"})
fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.2), dpi=150, sharex=True, sharey=True)
fig.subplots_adjust(left=0.1, right=0.98, top=0.84, bottom=0.12, hspace=0.25, wspace=0.08)
for ax, m in zip(axes.flat, MODELS):
    c = curves[curves.model == m]
    ax.axhline(pi.sum() / 1e9, color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color="#bdbdbd", lw=0.8, zorder=1)
    ax.plot(c.t, c.total_profit / 1e9, color=BLUE, lw=1.5, zorder=3)
    ax.axvline(thr[m]["theoretical"], color=ORANGE, lw=1.2, zorder=2)
    ax.axvline(thr[m]["theoretical_no_extremes"], color=ORANGE, lw=1.2, ls=(0, (3, 2)), zorder=2)
    ax.axvline(0.5, color=GRAY, lw=1.2, ls=(0, (1, 2)), zorder=2)
    tv = thr[m]["validation_optimal"]
    ax.plot([tv], [c.total_profit[np.isclose(c.t, tv)].iloc[0] / 1e9], ls="none", marker="D", ms=7,
            color=AQUA, mec="white", mew=1, zorder=4)
    ax.set_title(NAMES[m], loc="left", fontsize=10, color=INK)
    ax.grid(color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(0, 1)
for ax in axes[1]:
    ax.set_xlabel("Threshold t (fund when calibrated P(hit) > t)")
for ax in axes[:, 0]:
    ax.set_ylabel("Total profit, $ billion (2022)")
from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], color=BLUE, lw=1.5, label="Profit at threshold t"),
           Line2D([], [], color=GRAY, lw=1, ls=(0, (4, 3)), label="Fund every film"),
           Line2D([], [], color=ORANGE, lw=1.2, label=f"Theoretical ({THEO['theoretical']:.3f})"),
           Line2D([], [], color=ORANGE, lw=1.2, ls=(0, (3, 2)),
                  label=f"Theoretical, no extremes ({THEO['theoretical_no_extremes']:.3f})"),
           Line2D([], [], color=GRAY, lw=1.2, ls=(0, (1, 2)), label="0.5"),
           Line2D([], [], ls="none", marker="D", ms=7, color=AQUA, mec="white", label="Validation-optimal")]
fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.09, 0.94), fontsize=8.5)
fig.text(0.1, 0.965, f"Total profit on 2016-2017 validation films (n = {len(va)}) by threshold, s = {S}, "
         f"hit = ROI > {int(args.cutoff) / 100}", fontsize=11, weight="bold", color=INK)
fig.text(0.1, 0.025, "Out-of-fold Platt probabilities. The validation-optimal point is chosen on these same films, "
         "so its profit here is optimistic.", fontsize=8, color=INK2)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / f"threshold_profit_{TAG}.png", facecolor="white")


# ---------- report ----------
def table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)


bn = lambda v: f"{v / 1e9:,.2f}"
pay = pd.DataFrame([
    {"payoffs from 2005-2015": "All films (main)", "films": len(tr), "g": f"{pay_main['g']:.3f}",
     "l": f"{pay_main['l']:.3f}", "threshold l / (g + l)": f"{THEO['theoretical']:.3f}"},
    {"payoffs from 2005-2015": f"Without the {int(ext.sum())} films with ROI > 50 (sensitivity)",
     "films": int((~ext).sum()), "g": f"{pay_noext['g']:.3f}", "l": f"{pay_noext['l']:.3f}",
     "threshold l / (g + l)": f"{THEO['theoretical_no_extremes']:.3f}"}])

tt = pd.DataFrame([{"model": NAMES[m], "theoretical": f"{thr[m]['theoretical']:.3f}",
                    "no extremes": f"{thr[m]['theoretical_no_extremes']:.3f}",
                    "validation-optimal": f"{thr[m]['validation_optimal']:.2f}",
                    "bootstrap 95% range of the validation-optimal": (
                        f"{out['validation_optimal_bootstrap'][m]['p2.5']:.2f} to "
                        f"{out['validation_optimal_bootstrap'][m]['p97.5']:.2f} "
                        f"(median {out['validation_optimal_bootstrap'][m]['median']:.2f})"),
                    "conventional": "0.50"} for m in MODELS])

blocks = []
for m in MODELS:
    r = res[res.model == m]
    blocks.append(f"### {NAMES[m]}\n" + table(pd.DataFrame({
        "policy": [LABEL[k] for k in r.policy],
        "t": ["-" if t is None or pd.isna(t) else (f"{t:.2f}" if k in ("validation_optimal", "conventional") else f"{t:.3f}")
              for t, k in zip(r.t, r.policy)],
        "films funded": r.n_funded, "hit rate": [f"{h:.1%}" for h in r.hit_rate],
        "budget $B": [bn(v) for v in r.total_budget],
        "profit $B [95% CI]": [f"{bn(v)} [{bn(c[0])}, {bn(c[1])}]" for v, c in zip(r.total_profit, r.profit_ci)],
        "portfolio ROI": [f"{v:.3f}" for v in r.portfolio_roi],
        "vs fund every film, $B [95% CI]": ["-" if k == "fund_all" else
                                            f"{bn(v)} [{bn(c[0])}, {bn(c[1])}]"
                                            for k, v, c in zip(r.policy, r.diff_vs_all, r.diff_vs_all_ci)]})))

rep = f"""# Decision thresholds on 2016-2017, hit = ROI > {int(args.cutoff) / 100}, s = {S}

Plan: `docs/THRESHOLD_PLAN.md` (written before any validation profit was computed). Fund a film when its
calibrated P(hit) > t. Validation probabilities are the out-of-fold Platt ones (no film is scored by a
calibrator fitted on it). Money in 2022 dollars; profit of a funded film = {S} x revenue - budget.
Data sha256 matches the frozen file. Test films (2018-2022) were not read.

## Payoffs and the theoretical threshold (Equation 6)
{table(pay)}
g = mean profit per dollar of hits; l = mean loss per dollar of non-hits (plain means over films).
Both theoretical thresholds are the same for every model.

## Thresholds per model
{table(tt)}
Validation-optimal = the grid value (0.00-0.99, step 0.01) with the largest total profit on 2016-2017;
ties go to the middle tied value. The bootstrap range rechooses it on 2,000 resamples of the 673
films and shows how much it would move with other films.

## Results on 2016-2017
Fund every film: {len(va)} films, profit ${bn(pi.sum())}B. Intervals: 2,000 bootstrap resamples of films
(paired for the difference against funding every film). **The validation-optimal rows are optimistic:**
that threshold was chosen to maximize exactly this profit.

{chr(10).join(blocks)}
## Profit across thresholds
![profit by threshold](figures/threshold_profit_{TAG}.png)

Curve values per model and threshold: `threshold_curve_{TAG}.csv`.

## What goes to the test
All four thresholds per model are fixed in `thresholds_{TAG}.json` and are applied unchanged to the
test films' calibrated probabilities (2005-2015 model + all-673 Platt calibrator). The paper names no
single headline rule; which one leads the write-up is decided before the backtest runs.
"""
(OUT / f"threshold_{TAG}.md").write_text(rep, encoding="utf-8")
print(rep)
