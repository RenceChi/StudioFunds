"""Step 6 - Refit the four tuned models on all of 2005-2015 (docs/TUNING_PLAN.md section 4).

Settings come unchanged from outputs/modeling/tuned_params_hit{cutoff}.json, including the LightGBM
tree count (no rescaling for the larger sample). Inputs are prepared from 2005-2015 only.
Validation (2016-2017) and test (2018-2022) rows are dropped on load: nothing here reads them.

Checks, all must pass before anything is saved:
  1. models.make() rebuilds every out-of-fold prediction of the tuning run (5 folds x 4 models), so the
     refit models are built exactly like the tuned ones. For LightGBM this also shows that fitting
     600 trees directly equals the tuning's 2,000-tree fit read after 600 trees.
  2. The saved files reload and give the same predictions as the models in memory.

Usage:  python -I -X utf8 src/05_refit.py [--cutoff 100]
Writes  outputs/modeling/models_hit{cutoff}/<model>.joblib, refit_hit{cutoff}.md,
        refit_logit_coefficients_hit{cutoff}.csv
"""
import argparse
import hashlib
import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT, SPLITS  # noqa: E402
from features import Prep  # noqa: E402
from models import MODELS, NAMES, make, model_dir, predict, versions  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"   # CLAUDE.md, 2026-12-12
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
TOL_REPRO = 1e-12

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", default="100", choices=["050", "100", "150"])
args = ap.parse_args()
TAG, Y = f"hit{args.cutoff}", f"outcome_hit_{args.cutoff}"

CFG = json.loads((ROOT / "config/tuning_grids.json").read_text(encoding="utf-8"))
INP = CFG["inputs"]
PARAMS_FILE = OUT / f"tuned_params_{TAG}.json"
TUNED = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
OOF = pd.read_csv(OUT / f"tuning_oof_{TAG}.csv")

sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
assert TUNED["data_sha256"] == sha and TUNED["cutoff"] == args.cutoff
assert set(TUNED["winners"]) == set(MODELS)

d = pd.read_csv(DATA)
lo, hi = SPLITS["train"]
d = d[d.year.between(lo, hi)].reset_index(drop=True)            # validation and test never enter
assert set(d.split) == {"train"} and len(d) == 3403, (set(d.split), len(d))
P = json.loads((ROOT / "outputs/build/feature_list.json").read_text(encoding="utf-8"))["predictors"]
y = d[Y].to_numpy()
KIND = {m: CFG["models"][m]["prep"] for m in MODELS}


def fit(name, X, yy):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = make(name, CFG, TUNED["winners"][name]["setting"]).fit(X, yy)
    return m, sum(issubclass(x.category, ConvergenceWarning) for x in w)


# ---------- check 1: rebuild the tuning's out-of-fold predictions ----------
t0 = time.time()
repro = {m: 0.0 for m in MODELS}
for yr in TUNED["score_years"]:
    fit_rows, sc = d[d.year < yr], d[d.year == yr]
    ref = OOF[OOF.year == yr].set_index("tmdb_id").loc[sc.tmdb_id]
    for kind in ("linear", "tree"):
        prep = Prep(kind, min_count=INP["min_count"], cap_q=INP["cap_q"]).fit(fit_rows[P])
        Xf, Xs = prep.transform(fit_rows[P]), prep.transform(sc[P])
        for m in (m for m in MODELS if KIND[m] == kind):
            p = fit(m, Xf, fit_rows[Y].to_numpy())[0].predict_proba(Xs)[:, 1]
            repro[m] = max(repro[m], float(np.abs(p - ref[m].to_numpy()).max()))
print("check 1, max |rebuilt - tuning out-of-fold|:", repro, f"({time.time() - t0:,.0f}s)", flush=True)
bad = {m: v for m, v in repro.items() if v > TOL_REPRO}
if bad:
    raise SystemExit(f"tuning predictions not reproduced: {bad}")

# ---------- refit on all of 2005-2015 ----------
preps = {k: Prep(k, min_count=INP["min_count"], cap_q=INP["cap_q"]).fit(d[P]) for k in ("linear", "tree")}
X = {k: preps[k].transform(d[P]) for k in preps}
fitted, info = {}, {}
for m in MODELS:
    t1 = time.time()
    fitted[m], n_warn = fit(m, X[KIND[m]], y)
    p = fitted[m].predict_proba(X[KIND[m]])[:, 1]
    info[m] = {"seconds": time.time() - t1, "warnings": n_warn, "n_inputs": X[KIND[m]].shape[1], "p": p}
    print(f"{m}: {info[m]['seconds']:,.1f}s, {n_warn} convergence warning(s)", flush=True)

# ---------- save, then check 2: reload ----------
DIR = model_dir(args.cutoff)
DIR.mkdir(parents=True, exist_ok=True)
for m in MODELS:
    joblib.dump({"name": m, "cutoff": args.cutoff, "outcome": Y, "setting": TUNED["winners"][m]["setting"],
                 "tuned_params_file": PARAMS_FILE.name, "prep_kind": KIND[m], "prep": preps[KIND[m]],
                 "model": fitted[m], "predictors": P, "fit_years": [lo, hi], "n_fit": len(d),
                 "fit_hit_rate": float(y.mean()), "data_sha256": sha, "versions": versions(),
                 "created": date.today().isoformat()}, DIR / f"{m}.joblib", compress=3)
reload = {}
for m in MODELS:
    b = joblib.load(DIR / f"{m}.joblib")
    reload[m] = float(np.abs(predict(b, d) - info[m]["p"]).max())
print("check 2, max |reloaded - in memory|:", reload, flush=True)
if any(v > TOL_REPRO for v in reload.values()):          # RF n_jobs=-1 sums trees in thread order
    raise SystemExit(f"reloaded models differ: {reload}")

# ---------- logistic coefficients ----------
lin = preps["linear"]
coef = pd.DataFrame({"input": lin.columns_,
                     "scale": ["per 1 sd (capped, standardized)" if c in lin.center_ else "0/1" for c in lin.columns_],
                     "plain": fitted["logit_plain"].coef_[0], "lasso": fitted["logit_regularized"].coef_[0]})
coef.loc[coef.input == "budget_2022usd", "scale"] = "per 1 sd of log budget"
coef = pd.concat([pd.DataFrame([{"input": "(intercept)", "scale": "-",
                                 "plain": fitted["logit_plain"].intercept_[0],
                                 "lasso": fitted["logit_regularized"].intercept_[0]}]), coef], ignore_index=True)
coef["odds_ratio_plain"], coef["odds_ratio_lasso"] = np.exp(coef.plain), np.exp(coef.lasso)
coef.to_csv(OUT / f"refit_logit_coefficients_{TAG}.csv", index=False)


# ---------- report ----------
def table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)


main = pd.DataFrame([{
    "model": NAMES[m], "inputs": f"{KIND[m]} ({info[m]['n_inputs']})",
    "setting": ", ".join(f"{k}={v}" for k, v in TUNED["winners"][m]["setting"].items()) or "none (no penalty)",
    "CV log loss (tuning)": f"{TUNED['winners'][m]['cv_log_loss']:.4f}",
    "fit time": f"{info[m]['seconds']:.1f}s", "convergence warnings": info[m]["warnings"],
    "file": f"`models_{TAG}/{m}.joblib` ({(DIR / f'{m}.joblib').stat().st_size / 1e6:.1f} MB)"} for m in MODELS])

ins = pd.DataFrame([{
    "model": NAMES[m], "mean P(hit)": f"{info[m]['p'].mean():.4f}",
    "min / max": f"{info[m]['p'].min():.3f} / {info[m]['p'].max():.3f}",
    "log loss": f"{log_loss(y, info[m]['p']):.4f}", "AUC": f"{roc_auc_score(y, info[m]['p']):.3f}",
    "PR-AUC": f"{average_precision_score(y, info[m]['p']):.3f}",
    "Brier": f"{brier_score_loss(y, info[m]['p']):.4f}"} for m in MODELS])

nz = coef[(coef.input != "(intercept)") & (coef.lasso != 0)]
nz = nz.loc[nz.lasso.abs().sort_values(ascending=False).index]
top =nz.head(15).assign(plain=lambda t: t.plain.map("{:+.3f}".format),
                         lasso=lambda t: t.lasso.map("{:+.3f}".format),
                         odds_ratio_lasso=lambda t: t.odds_ratio_lasso.map("{:.2f}".format))[
    ["input", "scale", "lasso", "odds_ratio_lasso", "plain"]]
zero = coef[(coef.input != "(intercept)") & (coef.lasso == 0)].input.tolist()

rep = f"""# Refit on 2005-2015, hit = ROI > {int(args.cutoff) / 100}

Plan: `docs/TUNING_PLAN.md` section 4. Each tuned model is refit once on all {len(d):,} films of
{lo}-{hi} (hit rate {y.mean():.3f}), with the settings from `{PARAMS_FILE.name}` unchanged, including
the LightGBM tree count. Inputs are prepared by `src/features.py` from these years only
({len(preps['linear'].countries_)} countries and {len(preps['linear'].languages_)} languages get their own column).
Data sha256 matches the frozen file. Validation (2016-2017) and test (2018-2022) were not read.

## Models
{table(main)}
## Checks
- **Same models as in tuning:** `src/models.py` rebuilt all out-of-fold predictions of the tuning run
  (5 scoring years x 4 models). Largest difference: {max(repro.values()):.1e} (limit {TOL_REPRO:.0e}).
  For LightGBM this also confirms that 600 trees fitted directly equal the tuning's 2,000-tree fit
  read after 600 trees.
- **Saved files reload unchanged:** largest difference between reloaded and in-memory predictions:
  {max(reload.values()):.1e}.
- Package versions saved with each model: {", ".join(f"{k} {v}" for k, v in versions().items())}.
  `models.load()` refuses a model saved under another sklearn or LightGBM version.

## Fit on the training films themselves (in-sample)
These numbers describe how closely each model fits the films it learned from. **They are not a
measure of skill** (the CV log losses above are): Random Forest with leaves of 1 film nearly
memorizes the training films. The mean P(hit) of the plain logistic regression equals the hit rate
by construction, which is a check on the fit.
{table(ins)}
## Logistic regression coefficients (log odds)
Continuous inputs are capped at the 1st/99th percentiles and standardized, so their coefficient is the
change in log odds per standard deviation; 0/1 inputs are per yes. References: English, January, first
season. Lasso (C = {TUNED['winners']['logit_regularized']['setting'].get('C')}) keeps {len(nz)} of
{len(coef) - 1} inputs and sets {len(zero)} to exactly zero. Largest 15 lasso coefficients:

{table(top)}
Full table (both models, all inputs, odds ratios): `refit_logit_coefficients_{TAG}.csv`.
Inputs the lasso drops: {", ".join(zero) if zero else "none"}.
Coefficients describe association in 2005-2015, not causes. Correlated inputs (the hit-rate and
median-ROI track records) share their weight, so single coefficients should be read with care.

## Next
Calibration on 2016-2017 (Platt vs isotonic by 5-fold cross-fitting), then the threshold. Load a model
with `models.load(name, "{args.cutoff}")` and score rows with `models.predict(bundle, df)`.
"""
(OUT / f"refit_{TAG}.md").write_text(rep, encoding="utf-8")
print(rep)
print(f"total {time.time() - t0:,.0f}s")
