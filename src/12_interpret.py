"""Step 10E - Interpretation, hit = ROI > 1.0 (paper 3.11, docs/SENSITIVITY_PLAN.md section E).

Odds ratios: plain logit with 95% Wald intervals (covariance inv(X'WX) on the prepared 2005-2015 inputs plus
intercept), lasso without intervals. SHAP: LightGBM, TreeExplainer on the 2005-2015 model (log-odds), on the
929 test films and the 3,403 training films. Built-in checks: plain logit within 0.5 SE of the exact maximum
(one Newton step; the distance is reported) and base value + SHAP = raw log-odds.

Usage:  python -I -X utf8 src/12_interpret.py
Writes  outputs/modeling/odds_ratios_hit100.csv, shap_importance_hit100.csv, interpret_hit100.md / .json,
        figures/shap_beeswarm_hit100.png, figures/shap_groups_hit100.png, figures/shap_budget_hit100.png
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT  # noqa: E402
from models import load  # noqa: E402
from plotstyle import INK2, REF, plt, tidy  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
TAG = "hit100"
MONEY = "budget_2022usd"
SE_FLAG = 2.0


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


sha = sha_file(DATA)
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
d = pd.read_csv(DATA)
tr, te = d[d.split == "train"], d[d.split == "test"]
used = {f"models_{TAG}/{m}.joblib": sha_file(OUT / f"models_{TAG}" / f"{m}.joblib")
        for m in ("logit_plain", "logit_regularized", "lightgbm")}

# ---------- odds ratios ----------
rows = []
plain = load("logit_plain", "100")
X = plain["prep"].transform(tr[plain["predictors"]])
y = tr[plain["outcome"]].to_numpy()
mdl = plain["model"]
beta = np.r_[mdl.intercept_[0], mdl.coef_[0]]
Xa = np.c_[np.ones(len(X)), X.to_numpy()]
p = mdl.predict_proba(X)[:, 1]
names = ["(intercept)", *X.columns]
score = Xa.T @ (y - p)                                        # MLE: score equations are zero
score_max = float(np.abs(score).max())
H = Xa.T @ (Xa * (p * (1 - p))[:, None])
cond = float(np.linalg.cond(H))
ev, evec = np.linalg.eigh(H)
null = evec[:, ev < 1e-9 * ev.max()]                       # month and season are collinear (season = f(month))
ident = np.linalg.norm(null, axis=1) < 1e-6 if null.shape[1] else np.ones(len(H), bool)
cov = np.linalg.pinv(H, hermitian=True)                    # exact for identified coefficients
se = np.where(ident, np.sqrt(np.clip(np.diag(cov), 0, None)), np.nan)
step = np.abs((cov @ score) / se)                          # distance to the exact maximum, in SEs (one Newton step)
newton = float(np.nanmax(step[ident]))
newton_at = names[int(np.nanargmax(np.where(ident, step, -1)))]
assert newton < 0.5, f"plain logit is far from the likelihood maximum: Newton step {newton:.3f} SE"
prep = plain["prep"]
for j, c in enumerate(names):
    kind = "intercept" if j == 0 else ("per sd" if c in prep.center_ else "0/1")
    b_, s_ = beta[j], se[j]
    rows.append({"model": "logit_plain", "input": c, "scale": kind, "coef": b_, "se": s_, "identified": bool(ident[j]),
                 "odds_ratio": np.exp(b_), "or_lo": np.exp(b_ - 1.96 * s_), "or_hi": np.exp(b_ + 1.96 * s_),
                 "z": b_ / s_, "flag_large_se": bool(s_ > SE_FLAG)})
lasso = load("logit_regularized", "100")
lc = np.r_[lasso["model"].intercept_[0], lasso["model"].coef_[0]]
Xl = lasso["prep"].transform(tr[lasso["predictors"]])
for j, c in enumerate(["(intercept)", *Xl.columns]):
    if j and lc[j] == 0:
        continue
    kind = "intercept" if j == 0 else ("per sd" if c in lasso["prep"].center_ else "0/1")
    rows.append({"model": "logit_regularized", "input": c, "scale": kind, "coef": lc[j], "odds_ratio": np.exp(lc[j])})
orr = pd.DataFrame(rows)
orr.to_csv(OUT / f"odds_ratios_{TAG}.csv", index=False)
n_lasso_kept = int((lc[1:] != 0).sum())
doubling = {}
for nm, b in (("logit_plain", plain), ("logit_regularized", lasso)):
    cf = orr[(orr.model == nm) & (orr.input == MONEY)].coef.iloc[0]
    doubling[nm] = float(np.exp(cf * np.log(2) / b["prep"].scale_[MONEY]))

# ---------- SHAP, LightGBM ----------
lg = load("lightgbm", "100")
expl = shap.TreeExplainer(lg["model"])
sv, Xs, base = {}, {}, None
for nm, part in (("test", te), ("train", tr)):
    Xs[nm] = lg["prep"].transform(part[lg["predictors"]])
    v = expl.shap_values(Xs[nm])
    v = v[1] if isinstance(v, list) else v
    ev = expl.expected_value
    base = float(ev[1] if np.ndim(ev) else ev)
    raw = lg["model"].predict(Xs[nm], raw_score=True)
    gap = float(np.abs(base + v.sum(axis=1) - raw).max())
    assert gap < 1e-6, (nm, gap)
    sv[nm] = v
cols = list(Xs["test"].columns)


def group_of(c):
    if c.startswith(("director_", "cast_", "actor1_", "actor2_", "actor3_")):
        return "Cast and director track records"
    if c == MONEY:
        return "Budget"
    if c in ("release_month", "holiday_window") or c.startswith("season_"):
        return "Release timing"
    if c.startswith("genre"):
        return "Genre"
    if c.startswith("studio_") or c == "n_companies":
        return "Studio"
    if c.startswith(("country_", "lang_")) or c == "n_production_countries":
        return "Country and language"
    return "Runtime and other"


grp = {c: group_of(c) for c in cols}
imp = pd.DataFrame({"input": cols, "group": [grp[c] for c in cols],
                    "mean_abs_shap_test": np.abs(sv["test"]).mean(axis=0),
                    "mean_abs_shap_train": np.abs(sv["train"]).mean(axis=0)}).sort_values("mean_abs_shap_test", ascending=False)
imp["rank_test"] = np.arange(1, len(imp) + 1)
imp["rank_train"] = imp.mean_abs_shap_train.rank(ascending=False, method="first").astype(int)
imp.to_csv(OUT / f"shap_importance_{TAG}.csv", index=False)
gnames = sorted(set(grp.values()))
gimp = {nm: {g: float(np.abs(sv[nm][:, [i for i, c in enumerate(cols) if grp[c] == g]].sum(axis=1)).mean())
             for g in gnames} for nm in sv}
rank_corr = float(imp[["mean_abs_shap_test", "mean_abs_shap_train"]].corr(method="spearman").iloc[0, 1])

# ---------- budget shape (paper 3.11: Erdogan et al. 2026, budget's contribution weakens at higher spending) ----------
# Fixed round bands in 2022 US$ (not chosen from the plot). Budget is never missing, so every film has a band.
jb = cols.index(MONEY)
BANDS = [(0, 1e6, "< $1M"), (1e6, 1e7, "$1-10M"), (1e7, 5e7, "$10-50M"), (5e7, 1e8, "$50-100M"),
         (1e8, 2e8, "$100-200M"), (2e8, np.inf, ">= $200M")]
bands = []
for lo, hi, lab in BANDS:
    row = {"band": lab}
    for nm, part in (("train", tr), ("test", te)):
        b_ = part[MONEY].to_numpy()
        msk = (b_ >= lo) & (b_ < hi)
        row[f"n_{nm}"] = int(msk.sum())
        row[f"hit_rate_{nm}"] = float(part[lg["outcome"]].to_numpy()[msk].mean())
        row[f"mean_shap_{nm}"] = float(sv[nm][msk, jb].mean())
    row["n_extreme_roi_train"] = int(tr.extreme_roi.to_numpy()[(tr[MONEY].to_numpy() >= lo) & (tr[MONEY].to_numpy() < hi)].sum())
    bands.append(row)
assert sum(r["n_train"] for r in bands) == len(tr) and sum(r["n_test"] for r in bands) == len(te)
# where the budget SHAP value is positive for every training film at the two ends
b_tr, s_tr = tr[MONEY].to_numpy(), sv["train"][:, jb]
o = np.argsort(b_tr)
neg = np.flatnonzero(s_tr[o] <= 0)
low_all_pos = float(b_tr[o][neg[0] - 1]) if neg[0] > 0 else None       # largest budget below which all are > 0
high_all_pos = float(b_tr[o][neg[-1] + 1]) if neg[-1] + 1 < len(o) else None  # smallest budget above which all are > 0
ms = [r["mean_shap_train"] for r in bands]
u_shape = ms[0] > 0 and ms[-1] > 0 and min(ms) < 0 and 0 < int(np.argmin(ms)) < len(ms) - 1
hr = [r["hit_rate_train"] for r in bands]
hit_u = 0 < int(np.argmin(hr)) < len(hr) - 1 and hr[0] > min(hr) and hr[-1] > min(hr)
budget_shape = {"bands": bands, "all_positive_below": low_all_pos, "all_positive_from": high_all_pos,
                "u_shape_train": bool(u_shape), "hit_rate_u_shape_train": bool(hit_u)}

(OUT / f"interpret_{TAG}.json").write_text(json.dumps(
    {"data_sha256": sha, "files_used_sha256": used, "plan": "docs/SENSITIVITY_PLAN.md E",
     "plain_logit": {"max_abs_score": score_max, "max_newton_step_in_se": newton, "max_newton_step_input": newton_at, "rank_deficit": int(null.shape[1]),
                     "not_identified": [n for n, k in zip(names, ident) if not k], "hessian_condition": cond, "n_inputs": len(names) - 1,
                     "n_flag_large_se": int(orr[(orr.model == "logit_plain")].flag_large_se.sum())},
     "lasso_kept": n_lasso_kept, "budget_odds_ratio_per_doubling": doubling,
     "shap": {"base_log_odds": base, "group_mean_abs_sum": gimp, "rank_spearman_test_vs_train": rank_corr,
              "budget_shape": budget_shape}},
    indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o)), encoding="utf-8")

# ---------- figures ----------
(OUT / "figures").mkdir(parents=True, exist_ok=True)
plt.figure()
shap.summary_plot(sv["test"], Xs["test"], max_display=20, show=False, plot_size=(8.6, 7.2),
                  rng=np.random.default_rng(42))       # the beeswarm jitters dots at random: seed it so reruns match
fig = plt.gcf()
fig.suptitle("LightGBM SHAP values on the test films (2018-2022), hit = ROI > 1.0, log-odds scale", y=1.02,
             x=0.02, ha="left", fontsize=11, weight="bold")
fig.savefig(OUT / "figures" / f"shap_beeswarm_{TAG}.png", dpi=150, facecolor="white", bbox_inches="tight")
plt.close("all")

order = sorted(gnames, key=lambda g: -gimp["test"][g])
fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=150)
fig.subplots_adjust(left=0.3, right=0.97, top=0.8, bottom=0.14)
yy = np.arange(len(order))
ax.barh(yy - 0.18, [gimp["test"][g] for g in order], height=0.34, color="#f2a600", label="Test films (929)")
ax.barh(yy + 0.18, [gimp["train"][g] for g in order], height=0.34, color="#bdbdbd", label="Training films (3,403)")
ax.set_yticks(yy, order)
ax.invert_yaxis()
ax.set_xlabel("Mean |sum of the group's SHAP values| (log-odds)")
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
tidy(ax, "x")
fig.text(0.02, 0.93, "LightGBM: how much each feature group moves a film's predicted log-odds, hit = ROI > 1.0",
         fontsize=11, weight="bold")
fig.savefig(OUT / "figures" / f"shap_groups_{TAG}.png", facecolor="white")
plt.close(fig)

j = cols.index(MONEY)
fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.13)
ax.scatter(Xs["train"][MONEY] / 1e6, sv["train"][:, j], s=6, color="#bdbdbd", alpha=0.6, lw=0, label="Training films")
ax.scatter(Xs["test"][MONEY] / 1e6, sv["test"][:, j], s=8, color="#f2a600", alpha=0.8, lw=0, label="Test films")
ax.set_xscale("log")
ax.axhline(0, color=REF, lw=1, ls=(0, (4, 3)))
ax.set_xlabel("Budget, $ million (2022), log scale")
ax.set_ylabel("SHAP value of budget (log-odds)")
ax.legend(frameon=False, fontsize=8.5, markerscale=2)
tidy(ax)
fig.text(0.02, 0.93, "LightGBM: contribution of budget to the predicted log-odds of a hit (ROI > 1.0)",
         fontsize=11, weight="bold")
fig.savefig(OUT / "figures" / f"shap_budget_{TAG}.png", facecolor="white")
plt.close(fig)

# ---------- report ----------
pl = orr[(orr.model == "logit_plain") & (orr.input != "(intercept)")].copy()
pl = pl[pl.identified]
pl["absz"] = pl.z.abs()
top_pl = pl.sort_values("absz", ascending=False).head(20)
la = orr[(orr.model == "logit_regularized") & (orr.input != "(intercept)")].copy()
la["absc"] = la.coef.abs()
top_la = la.sort_values("absc", ascending=False).head(20)
L = ["# Interpretation, hit = ROI > 1.0 (paper 3.11)\n",
     "Plan: `docs/SENSITIVITY_PLAN.md` section E. Models: the 2005-2015 refits (`models_hit100/`). "
     "Continuous inputs are per standard deviation of the capped, standardized input; 0/1 inputs per yes vs no. "
     "Associations in the training years, not causal effects; correlated inputs (budget, studio size, track records) "
     "share their weight.\n",
     "## Odds ratios, plain logistic regression (95% Wald intervals)\n",
     f"{len(names) - 1} inputs. The odds ratios are those of the stored model (the one that made the test decisions). "
     f"The solver stopped at its tolerance, so the coefficients are within {newton:.2f} standard errors of the exact "
     f"maximum-likelihood solution (largest for `{newton_at}`; one Newton step; guard 0.5). "
     f"Hessian condition number {cond:.1e}. {int(pl.flag_large_se.sum())} inputs have a standard error above "
     f"{SE_FLAG} (flagged, usually rare categories). Season is fully determined by month, so the inputs are "
     f"collinear (rank deficit {null.shape[1]}): the intercept, month and season coefficients are **not identified** "
     f"one by one and get no interval ({', '.join(n for n, k in zip(names, ident) if not k)}). Predictions are not "
     f"affected; the release-timing ablation measures these inputs jointly. Intervals for every other input come from "
     f"the pseudo-inverse, which is exact for identified coefficients. Top 20 identified inputs by |z|:\n",
     "| Input | scale | odds ratio | 95% interval | z | flag |", "|---|---|---|---|---|---|"]
for r in top_pl.itertuples():
    L.append(f"| {r.input} | {r.scale} | {r.odds_ratio:.2f} | {r.or_lo:.2f}-{r.or_hi:.2f} | {r.z:+.1f} | "
             f"{'large SE' if r.flag_large_se else ''} |")
L += ["", f"## Odds ratios, regularized logistic regression (lasso, C = 0.3; no intervals after selection)\n",
      f"{n_lasso_kept} of {len(Xl.columns)} inputs kept. Top 20 by |coefficient|:\n",
      "| Input | scale | odds ratio |", "|---|---|---|"]
for r in top_la.itertuples():
    L.append(f"| {r.input} | {r.scale} | {r.odds_ratio:.2f} |")
L += ["", f"Budget, per doubling (other inputs fixed): odds ratio {doubling['logit_plain']:.3f} (plain), "
      f"{doubling['logit_regularized']:.3f} (lasso).\n",
      "## SHAP, LightGBM (log-odds scale)\n",
      f"Base value (average log-odds) {base:.3f}. Built-in check: base + SHAP = raw log-odds for every film (max gap below 1e-6). "
      f"Rank agreement of input importance, test vs training films: Spearman {rank_corr:.2f}.\n",
      "### By feature group (mean over films of |sum of the group's SHAP values|)\n",
      "| Group | test films | training films |", "|---|---|---|"]
for g in order:
    L.append(f"| {g} | {gimp['test'][g]:.3f} | {gimp['train'][g]:.3f} |")
L += ["", "### Top 20 inputs (mean |SHAP|, test films)\n", "| Rank | Input | group | test | train (rank) |", "|---|---|---|---|---|"]
for r in imp.head(20).itertuples():
    L.append(f"| {r.rank_test} | {r.input} | {r.group} | {r.mean_abs_shap_test:.3f} | {r.mean_abs_shap_train:.3f} ({r.rank_train}) |")
n_ext = int(tr.extreme_roi.sum())
k_ext = sum(r["n_extreme_roi_train"] for r in bands[:2])
ext_txt = f"all {n_ext}" if k_ext == n_ext else f"{k_ext} of the {n_ext}"
L += ["", "### Budget shape (paper 3.11; figure `figures/shap_budget_hit100.png`)\n",
      "The paper cites evidence that budget's contribution to ROI weakens at higher spending (Erdoğan et al. 2026). "
      "Fixed round budget bands (2022 US$, not chosen from the plot): mean SHAP value of budget in LightGBM "
      "(log-odds, other inputs held as they are) and the observed hit rate.\n",
      "| Budget band | films train / test | hit rate train / test | mean SHAP of budget, train / test | training films with ROI > 50 |",
      "|---|---|---|---|---|"]
for r in bands:
    L.append(f"| {r['band']} | {r['n_train']:,} / {r['n_test']:,} | {r['hit_rate_train']:.2f} / {r['hit_rate_test']:.2f} | "
             f"{r['mean_shap_train']:+.2f} / {r['mean_shap_test']:+.2f} | {r['n_extreme_roi_train']} |")
fmt = (lambda v: f"${v / 1e6:,.1f}M")
lo_txt = f"every training film below {fmt(low_all_pos)} has a positive budget SHAP value" if low_all_pos else ""
hi_txt = f"every training film from {fmt(high_all_pos)} up has a positive one" if high_all_pos else ""
L += ["", ("**Reading.** In LightGBM the budget effect is **U-shaped**, not a steady weakening: "
           if u_shape else "**Reading.** ")
      + f"{lo_txt}{'; ' if lo_txt and hi_txt else ''}{hi_txt}. "
      + ("The observed hit rates follow the same U, so the shape is in the data, not only in the model. " if hit_u else
         "The observed hit rates do not follow a U. ")
      + f"The low end holds the films with ROI > 50: {ext_txt} training films with ROI > 50 have budgets below $10M, "
      f"{bands[0]['n_extreme_roi_train']} of them below $1M. The logistic models use log budget with one slope (odds ratio "
      f"{doubling['logit_plain']:.2f} per doubling, plain), so they cannot show the upturn. Associations given the other "
      f"inputs, not causal effects."]
L.append("\nFiles: `odds_ratios_hit100.csv` (all coefficients), `shap_importance_hit100.csv`; figures "
         "`figures/shap_beeswarm_hit100.png`, `figures/shap_groups_hit100.png`, `figures/shap_budget_hit100.png`.")
(OUT / f"interpret_{TAG}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("written interpret_hit100.md", flush=True)
