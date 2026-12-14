"""Step 10B - Studio share s and payoff range (paper 3.8, docs/SENSITIVITY_PLAN.md section B).

s = 0.40-0.60 for each hit cutoff whose models exist. Models and calibrators are reused (s changes only
money): per cell, g and l from 2005-2015, the theoretical thresholds, the validation-optimal threshold
rechosen on the 2016-2017 out-of-fold probabilities of the chosen calibration method, and the test policies
on the saved fixed-origin calibrated test probabilities. Built-in check: s = 0.5 equals backtest_hit{c}.json.
Payoff range: test profit for every threshold 0.00-0.99 at cutoff 1.0, s = 0.5 (a description only).

Usage:  python -I -X utf8 src/09_share.py
Writes  outputs/modeling/sensitivity_share.md / .json, sensitivity_threshold_curve_test_hit100.csv,
        figures/sensitivity_share.png, figures/test_profit_curve_hit100.png
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT  # noqa: E402
from evaluation import GRID, best_threshold, bootstrap_portfolio, portfolio, profit, profit_curve  # noqa: E402
from models import MODELS, NAMES  # noqa: E402
from plotstyle import CAT, INK, INK2, REF, plt, tidy  # noqa: E402
from procedure import B, R, THR_KEYS, budget_masks, theoretical  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
S_GRID = (0.40, 0.45, 0.50, 0.55, 0.60)
MATCHED = {(0.40, "150"), (0.50, "100"), (0.60, "050")}
BASE = ("fund_all", "largest_10", "largest_25", "largest_50")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


sha = sha_file(DATA)
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
d = pd.read_csv(DATA)
tr, va, te = (d[d.split == k].reset_index(drop=True) for k in ("train", "validation", "test"))
assert (len(tr), len(va), len(te)) == (3403, 673, 929)
bmask = budget_masks(d, te)
cutoffs = [c for c in ("050", "100", "150") if (OUT / f"backtest_hit{c}.json").exists()]
print("cutoffs with a finished backtest:", cutoffs, flush=True)

res, used = {}, {}
for c in cutoffs:
    Y, TAG = f"outcome_hit_{c}", f"hit{c}"
    cal = json.loads((OUT / f"calibration_{TAG}.json").read_text(encoding="utf-8"))
    bt = json.loads((OUT / f"backtest_{TAG}.json").read_text(encoding="utf-8"))
    assert cal["data_sha256"] == bt["data_sha256"] == sha
    vp = pd.read_csv(OUT / f"calibration_val_predictions_{TAG}.csv")
    tp = pd.read_csv(OUT / f"backtest_test_predictions_{TAG}.csv")
    for f in (f"calibration_val_predictions_{TAG}.csv", f"backtest_test_predictions_{TAG}.csv",
              f"backtest_{TAG}.json", f"calibration_{TAG}.json"):
        used[f] = sha_file(OUT / f)
    assert vp.tmdb_id.tolist() == va.tmdb_id.tolist() and tp.tmdb_id.tolist() == te.tmdb_id.tolist()
    oof = {m: vp[f"{m}_oof_{cal['choice'][m]}"].to_numpy() for m in MODELS}
    pte = {m: tp[f"{m}_cal"].to_numpy() for m in MODELS}
    y = te[Y].to_numpy()
    res[c] = {}
    for s in S_GRID:
        pi_va, pi_te = profit(va[B], va[R], s), profit(te[B], te[R], s)
        t_main, pay = theoretical(tr.outcome_roi, tr[Y], s)
        ext = (tr.extreme_roi == 1).to_numpy()
        t_ne, pay_ne = theoretical(tr.outcome_roi[~ext], tr[Y][~ext], s)
        masks = {"fund_all": np.ones(len(te), bool), **bmask}
        thr = {}
        for m in MODELS:
            thr[m] = {"validation_optimal": best_threshold(oof[m], pi_va), "theoretical": t_main,
                      "theoretical_no_extremes": t_ne, "conventional": 0.5}
            for k in THR_KEYS:
                masks[f"{m}|{k}"] = pte[m] > thr[m][k]
        bus = {}
        for k, mk in masks.items():
            po = portfolio(te[B], te[R], y, mk, s)
            bs = bootstrap_portfolio(te[B], te[R], mk, reference=masks["fund_all"], s=s)
            bus[k] = {**po, "profit_ci": bs["total_profit_ci"], "diff_vs_all": po["total_profit"] - pi_te.sum(),
                      "diff_ci": bs["profit_diff_ci"], "roi_diff_ci": bs["roi_diff_ci"]}
        res[c][f"{s:.2f}"] = {"payoffs": pay, "payoffs_no_extremes": pay_ne, "break_even_roi": 1 / s - 1,
                              "matched": (s, c) in MATCHED, "thresholds": thr, "business": bus}
        if s == 0.50:                                      # built-in check against the backtest
            fb = bt["fixed_origin"]["business"]["2018-2022"]
            for m in MODELS:
                for k in THR_KEYS:
                    assert abs(thr[m][k] - bt["thresholds"][m][k]) < 1e-12, (c, m, k)
            for k, v in fb.items():
                assert abs(v["total_profit"] - bus[k]["total_profit"]) < 1e-3, (c, k)
                assert np.allclose(v["diff_ci"], bus[k]["diff_ci"], rtol=0, atol=1e-3), (c, k)
            print(f"cutoff {c}: s = 0.5 reproduces backtest_{TAG}.json", flush=True)

# ---------- payoff range: test profit for every threshold, cutoff 1.0, s = 0.5 ----------
tp = pd.read_csv(OUT / "backtest_test_predictions_hit100.csv")
pi = profit(te[B], te[R], 0.5)
curve = pd.DataFrame({"t": GRID, **{m: profit_curve(tp[f"{m}_cal"], pi) for m in MODELS}})
curve.to_csv(OUT / "sensitivity_threshold_curve_test_hit100.csv", index=False)
th100 = res["100"]["0.50"]["thresholds"]

(OUT / "sensitivity_share.json").write_text(json.dumps(
    {"data_sha256": sha, "files_used_sha256": used, "plan": "docs/SENSITIVITY_PLAN.md B", "s_grid": S_GRID,
     "results": res, "test_profit_curve_best": {m: {"t": float(GRID[curve[m].argmax()]), "profit": float(curve[m].max())}
                                                for m in MODELS}},
    indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o)), encoding="utf-8")

# ---------- figures ----------
fig, axes = plt.subplots(1, len(cutoffs), figsize=(max(8.6, 3.2 * len(cutoffs) + 1.2), 4.6), dpi=150, sharey=True, squeeze=False)
fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.14, wspace=0.08)
for ax, c in zip(axes[0], cutoffs):
    for j, m in enumerate(MODELS):
        xs = np.array(S_GRID) + (j - 1.5) * 0.007
        v = [res[c][f"{s:.2f}"]["business"][f"{m}|validation_optimal"] for s in S_GRID]
        ax.vlines(xs, [x["diff_ci"][0] / 1e9 for x in v], [x["diff_ci"][1] / 1e9 for x in v], color=CAT[m], lw=1.3)
        ax.plot(xs, [x["diff_vs_all"] / 1e9 for x in v], "o", ms=4.5, color=CAT[m], mec="white", mew=0.8,
                label=NAMES[m])
    ax.axhline(0, color=REF, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(S_GRID, [f"{s:.2f}" for s in S_GRID])
    ax.set_title(f"Hit = ROI > {int(c) / 100}", loc="left", fontsize=10)
    ax.set_xlabel("Studio share s")
    tidy(ax)
axes[0][0].set_ylabel("Headline minus fund every film, $B")
fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper left", ncol=4, frameon=False,
           bbox_to_anchor=(0.07, 0.905), fontsize=8.5)
fig.text(0.02, 0.955, "Test 2018-2022: headline policy minus funding every film, by studio share (paired 95% interval)", fontsize=11, weight="bold")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / "sensitivity_share.png", facecolor="white")

fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), dpi=150, sharex=True, sharey=True)
fig.subplots_adjust(left=0.1, right=0.98, top=0.84, bottom=0.09, hspace=0.3, wspace=0.08)
MK = {"validation_optimal": ("o", "headline"), "theoretical": ("s", "theoretical"),
      "theoretical_no_extremes": ("D", "no extremes"), "conventional": ("^", "0.5")}
for ax, m in zip(axes.flat, MODELS):
    ax.plot(GRID, curve[m] / 1e9, color=CAT[m], lw=1.6)
    ax.axhline(pi.sum() / 1e9, color=REF, lw=1, ls=(0, (4, 3)))
    for k, (mk, lab) in MK.items():
        t = th100[m][k]
        v = profit_curve(tp[f"{m}_cal"], pi, [t])[0]
        ax.plot(t, v / 1e9, mk, ms=6, color=CAT[m], mfc=CAT[m] if k == "validation_optimal" else "white", mew=1.2)
    ax.set_title(NAMES[m], loc="left", fontsize=10)
    tidy(ax)
for ax in axes[1]:
    ax.set_xlabel("Threshold t (fund when calibrated P(hit) > t)")
for ax in axes[:, 0]:
    ax.set_ylabel("Total profit, $B")
axes[0][0].text(0.99, pi.sum() / 1e9, "fund every film", ha="right", va="bottom", fontsize=8, color=INK2,
                transform=axes[0][0].get_yaxis_transform())
fig.text(0.02, 0.955, "Test 2018-2022: total profit for every threshold, hit = ROI > 1.0, s = 0.5", fontsize=11,
         weight="bold")
fig.text(0.02, 0.885, "Description only: no threshold is chosen from this.\nFilled circle = headline (validation-optimal); "
         "square = theoretical; diamond = theoretical without ROI > 50 films; triangle = 0.5.", fontsize=8.2, color=INK2)
fig.savefig(OUT / "figures" / "test_profit_curve_hit100.png", facecolor="white")

# ---------- report ----------
def bn(x):
    return f"{x / 1e9:+.2f}"


def tfmt(t):
    return "fund all" if t == -np.inf else ("fund none" if t == np.inf else f"{t:.3f}")


lines = [f"# Studio share sensitivity (paper 3.8)\n",
         "Plan: `docs/SENSITIVITY_PLAN.md` section B. Models and calibrators of each cutoff are reused; per cell "
         "the payoffs, the theoretical thresholds and the validation-optimal threshold (2016-2017 out-of-fold "
         "probabilities) are recomputed, then applied to the 929 test films (2018-2022). Money in 2022 US$. "
         "Intervals: paired 95% bootstrap (2,000 resamples, seed 42) against funding every film. A sensitivity: "
         "the headline result (ROI > 1.0, s = 0.5) is unchanged. Built-in check passed: s = 0.5 reproduces each "
         "cutoff's backtest.\n",
         "Matched pairs (break-even ROI 1/s - 1 close to the hit cutoff) are marked with *.\n"]
for c in cutoffs:
    lines.append(f"## Hit = ROI > {int(c) / 100}\n")
    lines.append("| s | break-even ROI | g | l | theoretical t | fund every film $B | "
                 + " | ".join(f"{NAMES[m]}: t, headline minus fund all $B [95%]" for m in MODELS) + " |")
    lines.append("|" + "---|" * (6 + len(MODELS)))
    for s in S_GRID:
        r = res[c][f"{s:.2f}"]
        fa = r["business"]["fund_all"]["total_profit"]
        cells = []
        for m in MODELS:
            v = r["business"][f"{m}|validation_optimal"]
            cells.append(f"{r['thresholds'][m]['validation_optimal']:.2f}, {bn(v['diff_vs_all'])} "
                         f"[{bn(v['diff_ci'][0])}, {bn(v['diff_ci'][1])}]")
        lines.append(f"| {s:.2f}{'*' if r['matched'] else ''} | {r['break_even_roi']:.2f} | {r['payoffs']['g']:.3f} | "
                     f"{r['payoffs']['l']:.3f} | {tfmt(r['thresholds'][MODELS[0]]['theoretical'])} | {fa / 1e9:.2f} | "
                     + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Other policies, profit minus fund every film $B (theoretical / no extremes / 0.5 rule / largest 25% budgets):\n")
    lines.append("| s | " + " | ".join(NAMES[m] for m in MODELS) + " | largest 25% |")
    lines.append("|" + "---|" * (2 + len(MODELS)))
    for s in S_GRID:
        b_ = res[c][f"{s:.2f}"]["business"]
        cells = [" / ".join(bn(b_[f"{m}|{k}"]["diff_vs_all"]) for k in ("theoretical", "theoretical_no_extremes",
                                                                        "conventional")) for m in MODELS]
        lines.append(f"| {s:.2f} | " + " | ".join(cells) + f" | {bn(b_['largest_25']['diff_vs_all'])} |")
    lines.append("")
lines.append("## Payoff range: test profit for every threshold (ROI > 1.0, s = 0.5)\n")
lines.append(f"Fund every film: ${pi.sum() / 1e9:.2f}B. Description only (the test films were used to draw it).\n")
lines.append("| Model | headline t | profit at headline $B | best t on the test (hindsight) | profit there $B | "
             "lowest-highest t within $0.25B of the hindsight best |")
lines.append("|---|---|---|---|---|---|")
for m in MODELS:
    best = curve[m].max()
    near = GRID[(curve[m] >= best - 0.25e9).to_numpy()]
    t0_ = th100[m]["validation_optimal"]
    lines.append(f"| {NAMES[m]} | {t0_:.2f} | {profit_curve(tp[f'{m}_cal'], pi, [t0_])[0] / 1e9:.2f} | "
                 f"{GRID[curve[m].argmax()]:.2f} | {best / 1e9:.2f} | {near.min():.2f}-{near.max():.2f} |")
lines.append("\nFigures: `figures/sensitivity_share.png`, `figures/test_profit_curve_hit100.png`. "
             "All figures: `sensitivity_share.json`.")
(OUT / "sensitivity_share.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("written sensitivity_share.md", flush=True)
