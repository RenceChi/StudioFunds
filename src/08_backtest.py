"""Step 9 - Backtest on the test period 2018-2022 (paper 3.9-3.11, docs/BACKTEST_PLAN.md).

Fixed origin (main): 2005-2015 models + 2016-2017 Platt calibrators + the thresholds fixed in
thresholds_hit{cutoff}.json, applied once to the 929 test films. Headline policy: the validation-optimal
threshold (decided 2026-12-12). Rolling origin: the whole procedure moved forward one year at a time
(tuned settings unchanged); its 2018 origin must reproduce the main design exactly.

Usage:  python -I -X utf8 src/08_backtest.py [--cutoff 100]
Writes  outputs/modeling/backtest_hit{cutoff}.md / .json, backtest_test_predictions_hit{cutoff}.csv,
        figures/backtest_profit_diff_hit{cutoff}.png, figures/backtest_by_year_hit{cutoff}.png
"""
import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration import METHODS, cross_fit, ece, load_calibrator, make_folds  # noqa: E402
from common import OUTPUTS, ROOT  # noqa: E402
from evaluation import (N_BOOT, S_MAIN, SEED, best_threshold, bootstrap_portfolio, payoffs,  # noqa: E402
                        portfolio, profit)
from features import Prep  # noqa: E402
from models import MODELS, NAMES, load, make, model_dir, predict  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"   # CLAUDE.md, 2026-12-12
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
B, R = "budget_2022usd", "outcome_revenue_2022usd"
TIE = 0.0005
THR_KEYS = ("validation_optimal", "theoretical", "theoretical_no_extremes", "conventional")
TLAB = {"validation_optimal": "Validation-optimal (headline)", "theoretical": "Theoretical",
        "theoretical_no_extremes": "Theoretical, no extremes", "conventional": "0.5 rule"}
BASE = {"fund_all": "Fund every film", "largest_10": "Largest 10% budgets",
        "largest_25": "Largest 25% budgets", "largest_50": "Largest 50% budgets"}
SHARES = {"largest_10": 0.10, "largest_25": 0.25, "largest_50": 0.50}
PERIODS = {"2018-2022": (2018, 2022), "2018-2019": (2018, 2019), "2020-2022": (2020, 2022)}

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", default="100", choices=["050", "100", "150"])
args = ap.parse_args()
TAG, Y = f"hit{args.cutoff}", f"outcome_hit_{args.cutoff}"
S = S_MAIN
t0 = time.time()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


sha = sha_file(DATA)
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")

# ---------- everything fixed before the test is read ----------
TH = json.loads((OUT / f"thresholds_{TAG}.json").read_text(encoding="utf-8"))
CAL = json.loads((OUT / f"calibration_{TAG}.json").read_text(encoding="utf-8"))
TUNED = json.loads((OUT / f"tuned_params_{TAG}.json").read_text(encoding="utf-8"))
CFG = json.loads((ROOT / "config/tuning_grids.json").read_text(encoding="utf-8"))
assert TH["data_sha256"] == CAL["data_sha256"] == TUNED["data_sha256"] == sha and TH["s"] == S
bundles = {m: load(m, args.cutoff) for m in MODELS}
cals = {m: load_calibrator(m, args.cutoff) for m in MODELS}
used = {f"models_{TAG}/{m}.joblib": sha_file(model_dir(args.cutoff) / f"{m}.joblib") for m in MODELS}
used |= {f"calibrators_{TAG}/{m}.joblib": sha_file(OUT / f"calibrators_{TAG}" / f"{m}.joblib") for m in MODELS}
used |= {f"thresholds_{TAG}.json": sha_file(OUT / f"thresholds_{TAG}.json")}
THR = {m: {k: TH["thresholds"][m][k] for k in THR_KEYS} for m in MODELS}

d = pd.read_csv(DATA)
assert d.split.value_counts().to_dict() == {"train": 3403, "test": 929, "validation": 673}
P = json.loads((ROOT / "outputs/build/feature_list.json").read_text(encoding="utf-8"))["predictors"]
te = d[d.split == "test"].reset_index(drop=True)                   # the one read of the test films
y = te[Y].to_numpy()
pi = profit(te[B], te[R], S)
pre_rate = d.loc[d.year <= 2017, Y].mean()                       # no-skill: hit rate known before the test

# ---------- fixed-origin probabilities and policies ----------
raw = {m: predict(bundles[m], te) for m in MODELS}
calp = {m: cals[m]["calibrator"].predict(raw[m]) for m in MODELS}
masks = {"fund_all": np.ones(len(te), bool)}
budget_cut = {}
for k, share in SHARES.items():
    f = np.zeros(len(te), bool)
    for yr in sorted(te.year.unique()):
        cut = d.loc[d.year < yr, B].quantile(1 - share)
        budget_cut[(k, int(yr))] = float(cut)
        rows = (te.year == yr).to_numpy()
        f[rows] = te.loc[rows, B].to_numpy() >= cut
    masks[k] = f
for m in MODELS:
    for k in THR_KEYS:
        masks[f"{m}|{k}"] = calp[m] > THR[m][k]


def period_rows(name):
    lo, hi = PERIODS[name]
    return te.year.between(lo, hi).to_numpy()


def business(sel, mk, keys, ref="fund_all"):
    b, r, h = te[B][sel], te[R][sel], y[sel]
    out = {}
    for k in keys:
        po = portfolio(b, r, h, mk[k][sel], S)
        bs = bootstrap_portfolio(b, r, mk[k][sel], reference=mk[ref][sel], s=S)
        out[k] = {**po, "profit_ci": bs["total_profit_ci"], "roi_ci": bs["portfolio_roi_ci"],
                  "diff_vs_all": po["total_profit"] - pi[sel].sum(), "diff_ci": bs["profit_diff_ci"],
                  "roi_diff_ci": bs["roi_diff_ci"]}
    return out


def paired(sel, mk, a, b_):
    bb, rr = te[B][sel], te[R][sel]
    pa = portfolio(bb, rr, y[sel], mk[a][sel], S)
    pb = portfolio(bb, rr, y[sel], mk[b_][sel], S)
    bs = bootstrap_portfolio(bb, rr, mk[a][sel], reference=mk[b_][sel], s=S)
    return {"a": a, "b": b_, "profit_diff": pa["total_profit"] - pb["total_profit"], "profit_diff_ci": bs["profit_diff_ci"],
            "roi_diff": pa["portfolio_roi"] - pb["portfolio_roi"], "roi_diff_ci": bs["roi_diff_ci"]}


def prediction(sel, probs):
    yy = y[sel]
    idx = np.random.default_rng(SEED).integers(0, len(yy), size=(N_BOOT, len(yy)))
    out = {}
    for m in MODELS:
        p, pr = probs[m][sel], raw[m][sel]
        auc_b = [roc_auc_score(yy[i], p[i]) for i in idx]
        pr_b = [average_precision_score(yy[i], p[i]) for i in idx]
        br_b = ((p[idx] - yy[idx]) ** 2).mean(axis=1)
        q = lambda v: tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))
        out[m] = {"auc": roc_auc_score(yy, p), "auc_ci": q(auc_b),
                  "pr_auc": average_precision_score(yy, p), "pr_auc_ci": q(pr_b),
                  "brier": brier_score_loss(yy, p), "brier_ci": q(br_b),
                  "brier_raw": brier_score_loss(yy, pr), "log_loss": log_loss(yy, p, labels=[0, 1]),
                  "log_loss_raw": log_loss(yy, pr, labels=[0, 1]), "ece": ece(p, yy), "ece_raw": ece(pr, yy),
                  "mean_p": float(p.mean()), "mean_p_raw": float(pr.mean())}
    c = np.full(len(yy), pre_rate)
    out["no_skill"] = {"brier": brier_score_loss(yy, c), "log_loss": log_loss(yy, c, labels=[0, 1]),
                       "pr_auc": float(yy.mean()), "auc": 0.5}
    return out


ALLKEYS = list(BASE) + [f"{m}|{k}" for m in MODELS for k in THR_KEYS]
fixed = {"business": {}, "prediction": {}, "primary": {}, "secondary": [], "model_pairs": []}
for name in PERIODS:
    sel = period_rows(name)
    fixed["business"][name] = business(sel, masks, ALLKEYS)
    fixed["prediction"][name] = prediction(sel, calp)
sel_all = period_rows("2018-2022")
for m in MODELS:
    h = f"{m}|validation_optimal"
    fixed["primary"][m] = paired(sel_all, masks, h, "fund_all")
    for other in ("largest_10", "largest_25", "largest_50", f"{m}|conventional", f"{m}|theoretical",
                  f"{m}|theoretical_no_extremes"):
        fixed["secondary"].append(paired(sel_all, masks, h, other))
for a, b_ in itertools.combinations(MODELS, 2):
    fixed["model_pairs"].append(paired(sel_all, masks, f"{a}|validation_optimal", f"{b_}|validation_optimal"))
per_year = {}
for yr in sorted(te.year.unique()):
    sel = (te.year == yr).to_numpy()
    per_year[int(yr)] = {"n": int(sel.sum()), "hit_rate": float(y[sel].mean()),
                         **{k: portfolio(te[B][sel], te[R][sel], y[sel], masks[k][sel], S) for k in ALLKEYS}}
print(f"fixed origin done ({time.time() - t0:,.0f}s)", flush=True)

# ---------- rolling origin ----------
INP = CFG["inputs"]


def run_origin(yr):
    fit, cal, tst = d[d.year <= yr - 3], d[d.year.between(yr - 2, yr - 1)], d[d.year == yr]
    ycal = cal[Y].to_numpy()
    pi_cal = profit(cal[B], cal[R], S)
    pay = payoffs(fit.outcome_roi, fit[Y], S)
    ext = fit.extreme_roi == 1
    pay_ne = payoffs(fit.outcome_roi[~ext], fit[Y][~ext], S)
    folds = make_folds(cal.year, ycal)
    info = {"fit_years": [int(fit.year.min()), int(fit.year.max())], "n_fit": len(fit),
            "cal_years": [yr - 2, yr - 1], "n_cal": len(cal), "n_test": len(tst), "models": {}}
    probs = {}
    preps = {k: Prep(k, min_count=INP["min_count"], cap_q=INP["cap_q"]).fit(fit[P]) for k in ("linear", "tree")}
    for m in MODELS:
        prep = preps[CFG["models"][m]["prep"]]
        mdl = make(m, CFG, TUNED["winners"][m]["setting"]).fit(prep.transform(fit[P]), fit[Y].to_numpy())
        pc = mdl.predict_proba(prep.transform(cal[P]))[:, 1]
        oof = {k: cross_fit(pc, ycal, folds, k) for k in METHODS}
        br = {k: brier_score_loss(ycal, oof[k]) for k in METHODS}
        choice = "isotonic" if br["isotonic"] < br["platt"] - TIE else "platt"
        calib = METHODS[choice]().fit(pc, ycal)
        thr = {"validation_optimal": best_threshold(oof[choice], pi_cal),
               "theoretical": pay["threshold"], "theoretical_no_extremes": pay_ne["threshold"],
               "conventional": 0.5}
        thr = {k: (-np.inf if v is None else v) for k, v in thr.items()}
        probs[m] = calib.predict(mdl.predict_proba(prep.transform(tst[P]))[:, 1])
        info["models"][m] = {"calibration": choice, "brier_oof": br, "thresholds": thr}
    return tst.index.to_numpy(), probs, info


roll_p = {m: np.full(len(te), np.nan) for m in MODELS}
roll_masks = {k: masks[k] for k in BASE}
roll_info = {}
pos = pd.Series(np.arange(len(te)), index=d.index[d.split == "test"])
for yr in range(2018, 2023):
    ix, probs, info = run_origin(yr)
    rows = pos.loc[ix].to_numpy()
    roll_info[yr] = info
    for m in MODELS:
        roll_p[m][rows] = probs[m]
        for k in THR_KEYS:
            roll_masks.setdefault(f"{m}|{k}", np.zeros(len(te), bool))[rows] = probs[m] > info["models"][m]["thresholds"][k]
    print(f"rolling origin {yr}: {time.time() - t0:,.0f}s", flush=True)

# built-in check: the 2018 origin is the main design
r18 = (te.year == 2018).to_numpy()
chk = {m: float(np.abs(roll_p[m][r18] - calp[m][r18]).max()) for m in MODELS}
for m in MODELS:
    t18 = roll_info[2018]["models"][m]
    assert t18["calibration"] == CAL["choice"][m], m
    for k in THR_KEYS:
        assert abs(t18["thresholds"][k] - THR[m][k]) < 1e-12, (m, k, t18["thresholds"][k], THR[m][k])
if max(chk.values()) > 1e-9:
    raise SystemExit(f"rolling 2018 origin does not reproduce the main design: {chk}")
assert not any(np.isnan(v).any() for v in roll_p.values())

rolling = {"business": business(sel_all, roll_masks, ALLKEYS), "prediction": prediction(sel_all, roll_p),
           "primary": {m: paired(sel_all, roll_masks, f"{m}|validation_optimal", "fund_all") for m in MODELS},
           "check_2018_max_diff": chk}
both = {**{f"roll:{k}": v for k, v in roll_masks.items()}, **{f"fix:{k}": v for k, v in masks.items()}}
rolling["rolling_minus_fixed"] = {m: paired(sel_all, both, f"roll:{m}|validation_optimal", f"fix:{m}|validation_optimal")
                                  for m in MODELS}
roll_year = {int(yr): {k: portfolio(te[B][(te.year == yr).to_numpy()], te[R][(te.year == yr).to_numpy()],
                                    y[(te.year == yr).to_numpy()], roll_masks[k][(te.year == yr).to_numpy()], S)
                       for k in ALLKEYS} for yr in sorted(te.year.unique())}

# ---------- files ----------
pred = te[["tmdb_id", "title", "year", Y, B, R]].copy()
for m in MODELS:
    pred[f"{m}_raw"], pred[f"{m}_cal"], pred[f"{m}_rolling_cal"] = raw[m], calp[m], roll_p[m]
    pred[f"{m}_fund_headline"] = masks[f"{m}|validation_optimal"].astype(int)
pred.to_csv(OUT / f"backtest_test_predictions_{TAG}.csv", index=False)
(OUT / f"backtest_{TAG}.json").write_text(json.dumps(
    {"cutoff": args.cutoff, "s": S, "data_sha256": sha, "files_used_sha256": used, "plan": "docs/BACKTEST_PLAN.md",
     "thresholds": THR, "budget_cutoffs": {f"{k}|{yr}": v for (k, yr), v in budget_cut.items()},
     "no_skill_rate_2005_2017": pre_rate, "fixed_origin": fixed, "per_year_fixed": per_year,
     "rolling_origin": rolling, "rolling_per_origin": roll_info, "per_year_rolling": roll_year},
    indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o)), encoding="utf-8")

# ---------- figures (reference palette; validated slots) ----------
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
CAT = {"logit_plain": "#257de0", "logit_regularized": "#f47230", "random_forest": "#00b894", "lightgbm": "#f2a600"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#bdbdbd"})
bus = fixed["business"]["2018-2022"]
rows_fig = [("Baselines", k, BASE[k]) for k in ("largest_10", "largest_25", "largest_50")]
for m in MODELS:
    rows_fig += [(NAMES[m], f"{m}|{k}", TLAB[k]) for k in THR_KEYS]
STY = {"validation_optimal": dict(marker="o", mfc=None), "theoretical": dict(marker="s", mfc="white"),
       "theoretical_no_extremes": dict(marker="D", mfc="white"), "conventional": dict(marker="^", mfc="white")}
fig, ax = plt.subplots(figsize=(8.6, 8.4), dpi=150)
fig.subplots_adjust(left=0.36, right=0.97, top=0.9, bottom=0.08)
ypos, labels, group_y = [], [], {}
yv = 0
for i, (grp, key, lab) in enumerate(rows_fig):
    if i == 0 or rows_fig[i - 1][0] != grp:
        yv += 0.8
        group_y[grp] = yv
        yv += 1
    v = bus[key]
    col = "#666666" if grp == "Baselines" else CAT[key.split("|")[0]]
    st = STY.get(key.split("|")[1], dict(marker="o", mfc=None)) if "|" in key else dict(marker="o", mfc=None)
    ax.plot([v["diff_ci"][0] / 1e9, v["diff_ci"][1] / 1e9], [yv, yv], color=col, lw=1.5, solid_capstyle="round")
    ax.plot(v["diff_vs_all"] / 1e9, yv, ls="none", marker=st["marker"], ms=7, color=col,
            mfc=st["mfc"] or col, mec=col if st["mfc"] else "white", mew=1.2)
    ypos.append(yv)
    labels.append(lab)
    yv += 1
ax.axvline(0, color="#9c9c9c", lw=1, ls=(0, (4, 3)))
ax.set_yticks(ypos, labels)
for grp, gy in group_y.items():
    ax.text(-0.53, gy, grp, transform=ax.get_yaxis_transform(), fontsize=9.5, weight="bold", color=INK, va="center")
ax.set_ylim(yv, 0)
ax.grid(axis="x", color=GRIDC, lw=0.6)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel("Total profit minus funding every film, $ billion (2022), with paired 95% bootstrap interval")
fig.text(0.02, 0.955, f"Test 2018-2022 (n = {len(te)}): profit against funding every film "
         f"(${pi.sum() / 1e9:,.2f}B), s = {S}, hit = ROI > {int(args.cutoff) / 100}", fontsize=11, weight="bold")
fig.text(0.02, 0.925, "Fixed origin: 2005-2015 models, 2016-2017 calibration and thresholds. Filled circle = headline policy.",
         fontsize=8.5, color=INK2)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / f"backtest_profit_diff_{TAG}.png", facecolor="white")

years = sorted(per_year)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 7), dpi=150, sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
fig.subplots_adjust(left=0.11, right=0.98, top=0.84, bottom=0.08, hspace=0.3)
xs = np.arange(len(years))
a1.bar(xs, [per_year[yr]["fund_all"]["total_profit"] / 1e9 for yr in years], width=0.6, color="#b3b3b3")
for x, yr in zip(xs, years):
    v = per_year[yr]["fund_all"]["total_profit"] / 1e9
    a1.text(x, v + (0.15 if v >= 0 else -0.15), f"{v:,.1f}", ha="center", va="bottom" if v >= 0 else "top",
            fontsize=8.5, color=INK)
a1.axhline(0, color="#9c9c9c", lw=0.8)
a1.set_ylabel("$ billion")
a1.set_title("Fund every film: total profit per year", loc="left", fontsize=10)
w = 0.19
for j, m in enumerate(MODELS):
    vals = [(per_year[yr][f"{m}|validation_optimal"]["total_profit"] - per_year[yr]["fund_all"]["total_profit"]) / 1e9
            for yr in years]
    a2.bar(xs + (j - 1.5) * w, vals, width=w, color=CAT[m], edgecolor="white", lw=1, label=NAMES[m])
a2.axhline(0, color="#9c9c9c", lw=0.8)
a2.set_ylabel("$ billion")
a2.set_title("Headline policy minus funding every film, per year", loc="left", fontsize=10)
a2.set_xticks(xs, [f"{yr}\n({per_year[yr]['n']} films)" for yr in years])
for a in (a1, a2):
    a.grid(axis="y", color=GRIDC, lw=0.6)
    a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.tick_params(length=0)
fig.legend(*a2.get_legend_handles_labels(), loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.1, 0.935), fontsize=8.5)
fig.text(0.02, 0.955, f"Test years 2018-2022, fixed origin, s = {S}, hit = ROI > {int(args.cutoff) / 100}",
         fontsize=11, weight="bold")
fig.savefig(OUT / "figures" / f"backtest_by_year_{TAG}.png", facecolor="white")


# ---------- report ----------
def table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)


bn = lambda v: f"{v / 1e9:,.2f}"
ci = lambda c: f"[{bn(c[0])}, {bn(c[1])}]"
rci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"


def name_of(k):
    if k in BASE:
        return BASE[k]
    m, t = k.split("|")
    return f"{NAMES[m]}: {TLAB[t]}"


def bus_table(bu, keys, thr=None):
    return table(pd.DataFrame([{
        "policy": name_of(k) if thr is None else TLAB[k.split("|")[1]] if "|" in k else BASE[k],
        "t": (f"{thr[k.split('|')[1]]:.3f}" if thr is not None and "|" in k else "-"),
        "films": bu[k]["n_funded"], "hit rate": f"{bu[k]['hit_rate']:.1%}" if bu[k]["n_funded"] else "-",
        "budget $B": bn(bu[k]["total_budget"]),
        "profit $B [95% CI]": f"{bn(bu[k]['total_profit'])} {ci(bu[k]['profit_ci'])}",
        "portfolio ROI [95% CI]": f"{bu[k]['portfolio_roi']:.3f} {rci(bu[k]['roi_ci'])}" if bu[k]["n_funded"] else "-",
        "vs fund every film $B [95% CI]": "-" if k == "fund_all" else f"{bn(bu[k]['diff_vs_all'])} {ci(bu[k]['diff_ci'])}"}
        for k in keys]))


def pred_table(pr):
    rows = [{"model": NAMES[m], "AUC [95% CI]": f"{pr[m]['auc']:.3f} {rci(pr[m]['auc_ci'])}",
             "PR-AUC [95% CI]": f"{pr[m]['pr_auc']:.3f} {rci(pr[m]['pr_auc_ci'])}",
             "Brier [95% CI]": f"{pr[m]['brier']:.4f} [{pr[m]['brier_ci'][0]:.4f}, {pr[m]['brier_ci'][1]:.4f}]",
             "Brier raw": f"{pr[m]['brier_raw']:.4f}", "log loss cal / raw": f"{pr[m]['log_loss']:.4f} / {pr[m]['log_loss_raw']:.4f}",
             "ECE cal / raw": f"{pr[m]['ece']:.3f} / {pr[m]['ece_raw']:.3f}",
             "mean P cal / raw": f"{pr[m]['mean_p']:.3f} / {pr[m]['mean_p_raw']:.3f}"} for m in MODELS]
    ns = pr["no_skill"]
    rows.append({"model": f"No skill (constant {pre_rate:.3f})", "AUC [95% CI]": "0.500", "PR-AUC [95% CI]": f"{ns['pr_auc']:.3f}",
                 "Brier [95% CI]": f"{ns['brier']:.4f}", "Brier raw": "-", "log loss cal / raw": f"{ns['log_loss']:.4f}",
                 "ECE cal / raw": "-", "mean P cal / raw": f"{pre_rate:.3f}"})
    return table(pd.DataFrame(rows))


def pair_table(lst):
    return table(pd.DataFrame([{"policy A": name_of(p["a"]), "minus policy B": name_of(p["b"]),
                                "profit diff $B [95% CI]": f"{bn(p['profit_diff'])} {ci(p['profit_diff_ci'])}",
                                "ROI diff [95% CI]": f"{p['roi_diff']:+.3f} {rci(p['roi_diff_ci'])}"} for p in lst]))


fb = fixed["business"]
prim = pd.DataFrame([{
    "model": NAMES[m], "t": f"{THR[m]['validation_optimal']:.2f}",
    "films funded": fb["2018-2022"][f"{m}|validation_optimal"]["n_funded"],
    "profit $B": bn(fb["2018-2022"][f"{m}|validation_optimal"]["total_profit"]),
    "minus fund every film $B [95% CI]": f"{bn(fixed['primary'][m]['profit_diff'])} {ci(fixed['primary'][m]['profit_diff_ci'])}",
    "ROI diff [95% CI]": f"{fixed['primary'][m]['roi_diff']:+.3f} {rci(fixed['primary'][m]['roi_diff_ci'])}"} for m in MODELS])

yrs = pd.DataFrame([{"year": yr, "films": per_year[yr]["n"], "hit rate": f"{per_year[yr]['hit_rate']:.3f}",
                     "fund every film $B": bn(per_year[yr]["fund_all"]["total_profit"]),
                     **{f"{NAMES[m]} headline minus all": bn(per_year[yr][f"{m}|validation_optimal"]["total_profit"]
                                                              - per_year[yr]["fund_all"]["total_profit"]) for m in MODELS},
                     "largest 25% minus all": bn(per_year[yr]["largest_25"]["total_profit"] - per_year[yr]["fund_all"]["total_profit"])}
                    for yr in years])

sub = []
for name in ("2018-2019", "2020-2022"):
    bu, pr = fb[name], fixed["prediction"][name]
    sub.append(f"### {name} ({int(period_rows(name).sum())} films, hit rate {y[period_rows(name)].mean():.3f})\n"
               + bus_table(bu, ["fund_all", "largest_10", "largest_25", "largest_50"]
                           + [f"{m}|validation_optimal" for m in MODELS])
               + "\nPrediction:\n\n" + pred_table(pr))

ro = []
for yr, info in roll_info.items():
    thin = " (thin)" if info["n_cal"] < 150 else ""
    ro.append({"test year": yr, "fit years": f"{info['fit_years'][0]}-{info['fit_years'][1]} ({info['n_fit']:,})",
               "calibration years": f"{info['cal_years'][0]}-{info['cal_years'][1]} ({info['n_cal']}){thin}",
               "test films": info["n_test"],
               "calibration chosen": " / ".join(info["models"][m]["calibration"] for m in MODELS),
               "theoretical t": f"{info['models']['lightgbm']['thresholds']['theoretical']:.3f}",
               "validation-optimal t": " / ".join(f"{info['models'][m]['thresholds']['validation_optimal']:.2f}" for m in MODELS)})
rb = rolling["business"]
rprim = pd.DataFrame([{
    "model": NAMES[m], "films funded": rb[f"{m}|validation_optimal"]["n_funded"],
    "profit $B": bn(rb[f"{m}|validation_optimal"]["total_profit"]),
    "minus fund every film $B [95% CI]": f"{bn(rolling['primary'][m]['profit_diff'])} {ci(rolling['primary'][m]['profit_diff_ci'])}",
    "rolling minus fixed headline $B [95% CI]": f"{bn(rolling['rolling_minus_fixed'][m]['profit_diff'])} "
                                                f"{ci(rolling['rolling_minus_fixed'][m]['profit_diff_ci'])}",
    "AUC": f"{rolling['prediction'][m]['auc']:.3f}", "Brier": f"{rolling['prediction'][m]['brier']:.4f}"} for m in MODELS])
ryrs = pd.DataFrame([{"year": yr, **{f"{NAMES[m]} headline minus all": bn(roll_year[yr][f"{m}|validation_optimal"]["total_profit"]
                                                                        - roll_year[yr]["fund_all"]["total_profit"]) for m in MODELS}}
                     for yr in years])

model_blocks = "\n".join(f"### {NAMES[m]}\n" + bus_table(fb["2018-2022"], [f"{m}|{k}" for k in THR_KEYS], THR[m])
                         for m in MODELS)
rep = f"""# Backtest on 2018-2022, hit = ROI > {int(args.cutoff) / 100}, s = {S}

Plan: `docs/BACKTEST_PLAN.md` (written before any test film was read). The {len(te)} test films were read
once, with the models, calibrators and thresholds fixed beforehand (sha256 of each file in
`backtest_{TAG}.json`). Fund a film when its calibrated P(hit) > t. Money in 2022 dollars; profit of a
funded film = {S} x revenue - budget. Intervals: 2,000 bootstrap resamples of films, seed 42, paired
across policies. Headline policy: the validation-optimal threshold (decided 2026-12-12).

## Test films
{table(yrs[["year", "films", "hit rate", "fund every film $B"]])}
## Primary result: headline policy against funding every film (fixed origin)
Funding every film: {len(te)} films, profit ${bn(pi.sum())}B, portfolio ROI
{fb['2018-2022']['fund_all']['portfolio_roi']:.3f}.
{table(prim)}
## Prediction on the test films (calibrated probabilities)
{pred_table(fixed['prediction']['2018-2022'])}
## All policies, 2018-2022 (fixed origin)
### Baselines
{bus_table(fb['2018-2022'], list(BASE))}
{model_blocks}
## Secondary comparisons (paired, 2018-2022)
{pair_table(fixed['secondary'])}
### Headline policies against each other
{pair_table(fixed['model_pairs'])}
## Drift: before and after 2020 (fixed origin)
{chr(10).join(sub)}
### Per year (point figures, $B)
{table(yrs)}
## Rolling-origin backtest
The whole procedure moved forward one year at a time (tuned settings unchanged). Check: the 2018
origin reproduces the main design (largest difference in 2018 probabilities
{max(chk.values()):.1e}; same calibrators and thresholds).
{table(pd.DataFrame(ro))}
Calibration and validation-optimal t are listed as plain logit / lasso / RF / LightGBM.

### Pooled 2018-2022
{table(rprim)}
### Per year (point figures, $B)
{table(ryrs)}
## Figures
![profit difference](figures/backtest_profit_diff_{TAG}.png)

![by year](figures/backtest_by_year_{TAG}.png)

## Files
`backtest_test_predictions_{TAG}.csv` (per test film: raw, calibrated and rolling calibrated
probabilities, headline funding decision), `backtest_{TAG}.json` (every figure above, budget
cutoffs, per-origin details, sha256 of the files used).
"""
(OUT / f"backtest_{TAG}.md").write_text(rep, encoding="utf-8")
print(rep)
print(f"total {time.time() - t0:,.0f}s")
