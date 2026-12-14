"""Step 10D - Feature-group ablation (paper 3.11, docs/SENSITIVITY_PLAN.md section D), ROI > 1.0, s = 0.5.

Groups dropped one at a time: cast and director track records, budget, release timing. Tuned settings
unchanged (user, 2026-12-13). Per group and model: expanding-window CV on 2011-2015 (the tuning folds),
then the full fixed-origin procedure (src/procedure.py) and the test. Built-in check: dropping nothing
reproduces the tuning out-of-fold predictions and the main case's test probabilities and thresholds.

Usage:  python -I -X utf8 src/11_ablation.py
Writes  outputs/modeling/ablation_hit100.md / .json, ablation_test_predictions_hit100.csv,
        figures/ablation_hit100.png
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT  # noqa: E402
from evaluation import N_BOOT, SEED, bootstrap_portfolio, portfolio  # noqa: E402
from models import MODELS, NAMES  # noqa: E402
from plotstyle import CAT, INK2, REF, plt, tidy  # noqa: E402
from procedure import B, R, THR_KEYS, cv_oof, run_fixed, scores  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
Y, TAG, S = "outcome_hit_100", "hit100", 0.5
t0 = time.time()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


sha = sha_file(DATA)
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
d = pd.read_csv(DATA)
P = json.loads((ROOT / "outputs/build/feature_list.json").read_text(encoding="utf-8"))["predictors"]
CFG = json.loads((ROOT / "config/tuning_grids.json").read_text(encoding="utf-8"))
TUNED = json.loads((OUT / f"tuned_params_{TAG}.json").read_text(encoding="utf-8"))
TH = json.loads((OUT / f"thresholds_{TAG}.json").read_text(encoding="utf-8"))
OOF = pd.read_csv(OUT / f"tuning_oof_{TAG}.csv")
tp = pd.read_csv(OUT / f"backtest_test_predictions_{TAG}.csv")
used = {p.name: sha_file(p) for p in (OUT / f"tuned_params_{TAG}.json", OUT / f"thresholds_{TAG}.json",
                                      OUT / f"tuning_oof_{TAG}.csv", OUT / f"backtest_test_predictions_{TAG}.csv")}

GROUPS = {
    "cast_director": [c for c in P if c.startswith(("director_", "cast_", "actor1_", "actor2_", "actor3_"))],
    "budget": ["budget_2022usd"],
    "release_timing": ["release_month", "release_season", "holiday_window"],
}
GLAB = {"none": "Full model", "cast_director": "Without cast and director track records",
        "budget": "Without budget", "release_timing": "Without release timing"}
assert len(GROUPS["cast_director"]) == 30 and all(set(g) <= set(P) for g in GROUPS.values())

tr = d[d.split == "train"]
te = d[d.split == "test"]
assert te.tmdb_id.tolist() == tp.tmdb_id.tolist()
cv_rows = tr[tr.year.isin(CFG["cv"]["score_years"])]
ycv, yte = cv_rows[Y].to_numpy(), te[Y].to_numpy()
idx_cv = np.random.default_rng(SEED).integers(0, len(cv_rows), size=(N_BOOT, len(cv_rows)))
idx_te = np.random.default_rng(SEED).integers(0, len(te), size=(N_BOOT, len(te)))


def per_film_ll(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cv_summary(oof):
    out = {}
    for m in MODELS:
        p = oof[m].loc[cv_rows.index].to_numpy()
        yrs = cv_rows.year.to_numpy()
        out[m] = {"p": p, "mean_log_loss": float(np.mean([log_loss(ycv[yrs == y], p[yrs == y], labels=[0, 1])
                                                          for y in CFG["cv"]["score_years"]])),
                  "mean_auc": float(np.mean([roc_auc_score(ycv[yrs == y], p[yrs == y]) for y in CFG["cv"]["score_years"]]))}
    return out


res = {}
for g in ["none", *GROUPS]:
    preds = [c for c in P if c not in GROUPS.get(g, [])]
    oof = cv_oof(tr, preds, Y, CFG, TUNED)
    run = run_fixed(d, preds, Y, CFG, TUNED, S)
    res[g] = {"n_predictors": len(preds), "cv": cv_summary(oof), "run": run}
    if g == "none":                                         # built-in check
        ref = OOF.set_index("tmdb_id").loc[cv_rows.tmdb_id]
        c1 = {m: float(np.abs(res[g]["cv"][m]["p"] - ref[m].to_numpy()).max()) for m in MODELS}
        c2 = {m: float(np.abs(run["models"][m]["cal_test"] - tp[f"{m}_cal"].to_numpy()).max()) for m in MODELS}
        for m in MODELS:
            for k in THR_KEYS:
                assert abs(run["models"][m]["thresholds"][k] - TH["thresholds"][m][k]) < 1e-12, (m, k)
        if max(c1.values()) > 1e-9 or max(c2.values()) > 1e-9:
            raise SystemExit(f"drop-nothing run does not reproduce the main case: {c1} {c2}")
        check = {"cv_oof_max_diff": c1, "test_prob_max_diff": c2}
        print(f"check passed: drop nothing reproduces tuning and main case ({time.time() - t0:,.0f}s)", flush=True)
    print(f"{g}: done ({time.time() - t0:,.0f}s)", flush=True)

# ---------- comparisons against the full model ----------
full = res["none"]
comp = {}
for g in GROUPS:
    comp[g] = {}
    for m in MODELS:
        a, f_ = res[g], full
        pa, pf = a["cv"][m]["p"], f_["cv"][m]["p"]
        dl = per_film_ll(ycv, pa) - per_film_ll(ycv, pf)
        dl_b = dl[idx_cv].mean(axis=1)
        qa, qf = a["run"]["models"][m]["cal_test"], f_["run"]["models"][m]["cal_test"]
        auc_b = np.array([roc_auc_score(yte[i], qa[i]) - roc_auc_score(yte[i], qf[i]) for i in idx_te])
        br_b = ((qa[idx_te] - yte[idx_te]) ** 2).mean(axis=1) - ((qf[idx_te] - yte[idx_te]) ** 2).mean(axis=1)
        ma = qa > a["run"]["models"][m]["thresholds"]["validation_optimal"]
        mf = qf > f_["run"]["models"][m]["thresholds"]["validation_optimal"]
        bs = bootstrap_portfolio(te[B], te[R], ma, reference=mf, s=S)
        pa_, pf_ = portfolio(te[B], te[R], yte, ma, S), portfolio(te[B], te[R], yte, mf, S)
        sa, sf = scores(yte, qa), scores(yte, qf)
        q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
        comp[g][m] = {
            "cv_mean_log_loss_diff": a["cv"][m]["mean_log_loss"] - f_["cv"][m]["mean_log_loss"],
            "cv_pooled_log_loss_diff": float(dl.mean()), "cv_pooled_log_loss_diff_ci": q(dl_b),
            "cv_mean_auc_diff": a["cv"][m]["mean_auc"] - f_["cv"][m]["mean_auc"],
            "test_auc": sa["auc"], "test_auc_diff": sa["auc"] - sf["auc"], "test_auc_diff_ci": q(auc_b),
            "test_brier": sa["brier"], "test_brier_diff": sa["brier"] - sf["brier"], "test_brier_diff_ci": q(br_b),
            "threshold": a["run"]["models"][m]["thresholds"]["validation_optimal"],
            "calibration": a["run"]["models"][m]["calibration"],
            "n_funded": pa_["n_funded"], "headline_profit": pa_["total_profit"],
            "headline_profit_diff": pa_["total_profit"] - pf_["total_profit"], "headline_profit_diff_ci": bs["profit_diff_ci"]}

fund_all = float((S * te[R] - te[B]).sum())
pred = te[["tmdb_id", "year", Y, B, R]].copy()
for g, r in res.items():
    for m in MODELS:
        pred[f"{g}|{m}_cal"] = r["run"]["models"][m]["cal_test"]
pred.to_csv(OUT / f"ablation_test_predictions_{TAG}.csv", index=False)
dump = {g: {"n_predictors": r["n_predictors"],
            "cv": {m: {k: v for k, v in r["cv"][m].items() if k != "p"} for m in MODELS},
            "models": {m: {k: r["run"]["models"][m][k] for k in ("calibration", "brier_oof", "thresholds", "n_inputs")}
                       for m in MODELS}} for g, r in res.items()}
(OUT / f"ablation_{TAG}.json").write_text(json.dumps(
    {"cutoff": "100", "s": S, "data_sha256": sha, "files_used_sha256": used, "plan": "docs/SENSITIVITY_PLAN.md D",
     "groups": GROUPS, "check": check, "fund_every_film_test": fund_all, "results": dump, "vs_full": comp},
    indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o)), encoding="utf-8")

# ---------- figure: test headline profit, reduced minus full ----------
fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), dpi=150, sharey=True)
fig.subplots_adjust(left=0.17, right=0.98, top=0.7, bottom=0.12, wspace=0.12)
METRICS = [("cv_pooled_log_loss_diff", "cv_pooled_log_loss_diff_ci", 1, "CV log loss change (2011-2015)\nhigher = worse"),
           ("test_auc_diff", "test_auc_diff_ci", 1, "Test AUC change\nlower = worse"),
           ("headline_profit_diff", "headline_profit_diff_ci", 1e9, "Test headline profit change, $B\nlower = worse")]
ylabs = ["Without cast and\ndirector records", "Without budget", "Without\nrelease timing"]
for ax, (k, kci, sc, title) in zip(axes, METRICS):
    for gi, g in enumerate(GROUPS):
        for j, m in enumerate(MODELS):
            yv = gi + (j - 1.5) * 0.17
            v = comp[g][m]
            ax.plot([v[kci][0] / sc, v[kci][1] / sc], [yv, yv], color=CAT[m], lw=1.4)
            ax.plot(v[k] / sc, yv, "o", ms=5, color=CAT[m], mec="white", mew=0.8, label=NAMES[m] if gi == 0 else None)
    ax.axvline(0, color=REF, lw=1, ls=(0, (4, 3)))
    ax.set_title(title, loc="left", fontsize=9)
    tidy(ax, "x")
axes[0].set_yticks(range(len(GROUPS)), ylabs)
axes[0].set_ylim(len(GROUPS) - 0.5, -0.5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=4, frameon=False,
           bbox_to_anchor=(0.16, 0.915), fontsize=8.5)
fig.text(0.02, 0.955, "Feature-group ablation, hit = ROI > 1.0, s = 0.5: reduced model minus full model (95% interval)",
         fontsize=11, weight="bold")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / f"ablation_{TAG}.png", facecolor="white")


# ---------- report ----------
def f3(x, ci=None, mult=1, fmt="{:+.4f}"):
    s_ = fmt.format(x / mult)
    return s_ + (f" [{fmt.format(ci[0] / mult)}, {fmt.format(ci[1] / mult)}]" if ci else "")


L = ["# Feature-group ablation, hit = ROI > 1.0, s = 0.5 (paper 3.11)\n",
     "Plan: `docs/SENSITIVITY_PLAN.md` section D. Each group is dropped from the predictors and the model is rebuilt "
     "with the **tuned settings unchanged**: expanding-window CV on 2011-2015 (1,599 films), then refit on 2005-2015, "
     "calibration choice on 2016-2017, validation-optimal threshold, test 2018-2022 (929 films). Differences are "
     "reduced minus full; intervals are paired 95% bootstrap (2,000 resamples of films, seed 42). Budget is dropped "
     "only as an input; it still sets each film's profit. A sensitivity: the headline is unchanged.\n",
     "Built-in check passed: dropping nothing reproduces the tuning out-of-fold predictions and the main test "
     f"probabilities and thresholds (max difference {max(max(check['cv_oof_max_diff'].values()), max(check['test_prob_max_diff'].values())):.1e}).\n",
     "Groups: cast and director track records = 30 columns (director, cast, actor 1-3: prior films, has-history "
     "flag, median prior ROI, hit rates); budget = `budget_2022usd`; release timing = month, season, holiday window.\n",
     "## Full model (reference)\n",
     "| Model | CV mean log loss | CV mean AUC | test AUC | test Brier | headline t | headline profit $B |",
     "|---|---|---|---|---|---|---|"]
for m in MODELS:
    r = full["run"]["models"][m]
    sc_ = scores(yte, r["cal_test"])
    pf_ = portfolio(te[B], te[R], yte, r["cal_test"] > r["thresholds"]["validation_optimal"], S)
    L.append(f"| {NAMES[m]} | {full['cv'][m]['mean_log_loss']:.4f} | {full['cv'][m]['mean_auc']:.3f} | {sc_['auc']:.3f} | "
             f"{sc_['brier']:.4f} | {r['thresholds']['validation_optimal']:.2f} | {pf_['total_profit'] / 1e9:.2f} |")
L.append(f"\nFund every film on the test: ${fund_all / 1e9:.2f}B.\n")
for g in GROUPS:
    L += [f"## {GLAB[g]}\n",
          "| Model | CV mean log loss change | CV pooled log loss change [95%] | CV mean AUC change | test AUC change [95%] | "
          "test Brier change [95%] | headline t | headline profit change $B [95%] |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        v = comp[g][m]
        L.append(f"| {NAMES[m]} | {v['cv_mean_log_loss_diff']:+.4f} | {f3(v['cv_pooled_log_loss_diff'], v['cv_pooled_log_loss_diff_ci'])} | "
                 f"{v['cv_mean_auc_diff']:+.3f} | {f3(v['test_auc_diff'], v['test_auc_diff_ci'], fmt='{:+.3f}')} | "
                 f"{f3(v['test_brier_diff'], v['test_brier_diff_ci'])} | {v['threshold']:.2f} | "
                 f"{f3(v['headline_profit_diff'], v['headline_profit_diff_ci'], 1e9, '{:+.2f}')} |")
    L.append("")
L.append("Figure: `figures/ablation_hit100.png`. All figures: `ablation_hit100.json`.")
(OUT / f"ablation_{TAG}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"written ablation_{TAG}.md ({time.time() - t0:,.0f}s)", flush=True)
