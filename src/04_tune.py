"""Step 5 - Hyperparameter tuning by expanding-window CV inside 2005-2015 (option B).

Follows docs/TUNING_PLAN.md exactly; the grids and rules are read from config/tuning_grids.json.
Each scoring year 2011-2015 is predicted by a model fit on all earlier years, with inputs prepared
inside the fold (src/features.py). Winner per model = lowest mean log loss; ties within the
tolerance go to the simplest setting; remaining ties to the lower mean log loss.
Validation (2016-2017) and test (2018-2022) rows are dropped on load.

Usage:  python -I -X utf8 src/04_tune.py [--cutoff 100] [--quick]
        --quick: 2 folds and 2 settings per model, to check the code; writes *_quick files.
"""
import argparse
import hashlib
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT  # noqa: E402
from features import Prep  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"   # CLAUDE.md, 2026-12-12
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
OUT.mkdir(parents=True, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", default="100", choices=["050", "100", "150"])
ap.add_argument("--quick", action="store_true")
ap.add_argument("--grids", default="config/tuning_grids.json", help="grid file (a per-cutoff grid-edge extension)")
args = ap.parse_args()
TAG = f"hit{args.cutoff}" + ("_quick" if args.quick else "")
Y = f"outcome_hit_{args.cutoff}"

CFG = json.loads((ROOT / args.grids).read_text(encoding="utf-8"))
CV = CFG["cv"]
SEED, TOL = CV["seed"], CV["tie_tolerance"]
YEARS = CV["score_years"][:2] if args.quick else CV["score_years"]

sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
d = pd.read_csv(DATA)
d = d[d.year <= 2015].reset_index(drop=True)                    # validation and test never enter
assert set(d.split) == {"train"}
P = json.loads((ROOT / "outputs/build/feature_list.json").read_text(encoding="utf-8"))["predictors"]
INP = CFG["inputs"]

# ---------- folds, inputs prepared inside each fold ----------
folds = []
for y in YEARS:
    fit, sc = d[d.year < y], d[d.year == y]
    f = {"year": y, "y_fit": fit[Y].to_numpy(), "y_sc": sc[Y].to_numpy(), "idx": sc.index.to_numpy(),
         "base": fit[Y].mean()}
    for kind in ("linear", "tree"):
        prep = Prep(kind, min_count=INP["min_count"], cap_q=INP["cap_q"]).fit(fit[P])
        f[kind] = (prep.transform(fit[P]), prep.transform(sc[P]))
    folds.append(f)


def grid(model):
    g = CFG["models"][model]["grid"]
    combos = [dict(zip(g, v)) for v in itertools.product(*g.values())] if g else [{}]
    return combos[:2] if args.quick else combos


def metrics(y, p):
    return {"log_loss": log_loss(y, p, labels=[0, 1]), "auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p)}


rows, preds = [], {}          # preds[(model, key)] = out-of-fold probabilities, aligned with d


def record(model, setting, f, p, warn=0):
    key = json.dumps(setting, sort_keys=True)
    rows.append({"model": model, "setting": key, "year": f["year"], "n": len(p), "warnings": warn,
                 **metrics(f["y_sc"], p)})
    preds.setdefault((model, key), np.full(len(d), np.nan))[f["idx"]] = p


def fit_logit(model, fixed, setting, f):
    kw = {**fixed, **setting}
    kw["C"] = np.inf if kw["C"] == "inf" else float(kw["C"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = LogisticRegression(random_state=SEED, **kw).fit(f["linear"][0], f["y_fit"])
    n_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    record(model, setting, f, m.predict_proba(f["linear"][1])[:, 1], n_warn)


def fit_rf(model, fixed, setting, f):
    m = RandomForestClassifier(random_state=SEED, **fixed, **setting).fit(*f["tree"][:1], f["y_fit"])
    record(model, setting, f, m.predict_proba(f["tree"][1])[:, 1])


def fit_lgbm(model, fixed, setting, f, counts):
    fx = dict(fixed)
    kw = {"objective": fx.pop("objective"), "learning_rate": fx.pop("learning_rate"),
          "max_depth": fx.pop("max_depth"), "subsample": fx.pop("bagging_fraction"),
          "subsample_freq": fx.pop("bagging_freq"), "verbose": fx.pop("verbose"),
          "num_leaves": setting["num_leaves"], "min_child_samples": setting["min_child_samples"],
          "colsample_bytree": setting["feature_fraction"], "reg_lambda": setting["lambda_l2"],
          "n_estimators": max(counts), "random_state": SEED, "deterministic": True,
          "force_row_wise": True, "n_jobs": 8}
    assert not fx, fx
    m = lgb.LGBMClassifier(**kw).fit(f["tree"][0], f["y_fit"])
    for n in counts:
        record(model, {**setting, "n_estimators": n}, f, m.predict_proba(f["tree"][1], num_iteration=n)[:, 1])


t0 = time.time()
for model, spec in CFG["models"].items():
    fixed = dict(spec["fixed"])
    t1 = time.time()
    if model == "lightgbm":
        g = {k: v for k, v in spec["grid"].items() if k != "n_estimators"}
        counts = spec["grid"]["n_estimators"]
        settings = [dict(zip(g, v)) for v in itertools.product(*g.values())]
        settings = settings[:2] if args.quick else settings
        for s in settings:
            for f in folds:
                fit_lgbm(model, fixed, s, f, counts)
    else:
        for s in grid(model):
            for f in folds:
                {"logit_plain": fit_logit, "logit_regularized": fit_logit, "random_forest": fit_rf}[model](
                    model, fixed, s, f)
    print(f"{model}: {time.time() - t1:,.0f}s", flush=True)
print(f"total {time.time() - t0:,.0f}s")

res = pd.DataFrame(rows)
res.to_csv(OUT / f"tuning_cv_folds_{TAG}.csv", index=False)
summ = (res.groupby(["model", "setting"], sort=False)
        .agg(log_loss=("log_loss", "mean"), log_loss_sd=("log_loss", "std"), auc=("auc", "mean"),
             pr_auc=("pr_auc", "mean"), brier=("brier", "mean"), warnings=("warnings", "sum"))
        .reset_index())


# ---------- winner: lowest mean log loss, ties within TOL go to the simplest ----------
def simplicity(model, s):
    """Sort key, smaller = simpler (config 'simpler_means')."""
    if model == "logit_regularized":
        return (s["C"],)
    if model == "random_forest":
        mf = s["max_features"]
        share = np.sqrt(84) / 84 if mf == "sqrt" else mf
        return (-s["min_samples_leaf"], share)
    if model == "lightgbm":
        return (s["n_estimators"], s["num_leaves"], -s["min_child_samples"], -s["lambda_l2"])
    return ()


EDGES = {   # numeric settings whose grid end can be extended (natural limits excluded: l1_ratio, lambda_l2 = 0)
    "logit_regularized": ["C"], "random_forest": ["min_samples_leaf", "max_features"],
    "lightgbm": ["num_leaves", "min_child_samples", "feature_fraction", "lambda_l2", "n_estimators"]}

winners = {}
for model, g in summ.groupby("model", sort=False):
    best = g.log_loss.min()
    tied = g[g.log_loss <= best + TOL].copy()
    tied["key"] = [simplicity(model, json.loads(s)) for s in tied.setting]
    w = tied.sort_values(["key", "log_loss"], kind="stable").iloc[0]
    s = json.loads(w.setting)
    edge = []
    for k in EDGES.get(model, []):
        vals = CFG["models"][model]["grid"][k]
        if (k, s[k]) in {("lambda_l2", 0), ("min_samples_leaf", 1), ("num_leaves", 2)}:
            continue                                 # natural limits: the grid cannot go further
        if k == "max_features":
            if s[k] == vals[-1]:
                edge.append(f"{k} = {s[k]} (top of grid)")
            continue
        if s[k] in (vals[0], vals[-1]):
            edge.append(f"{k} = {s[k]} ({'bottom' if s[k] == vals[0] else 'top'} of grid)")
    winners[model] = {"setting": s, "cv_log_loss": w.log_loss, "cv_log_loss_sd": w.log_loss_sd,
                      "cv_auc": w.auc, "cv_pr_auc": w.pr_auc, "cv_brier": w.brier,
                      "best_log_loss_any_setting": best, "n_tied": len(tied), "n_settings": len(g),
                      "grid_edge": edge, "convergence_warnings": int(w.warnings)}

(OUT / f"tuned_params_{TAG}.json").write_text(json.dumps(
    {"cutoff": args.cutoff, "data_sha256": sha, "grids": args.grids,
     "score_years": YEARS, "winners": winners}, indent=2, default=float), encoding="utf-8")

# out-of-fold predictions of the winners, plus the no-skill floor
oof = d.loc[d.year.isin(YEARS), ["tmdb_id", "title", "year", Y]].copy()
oof["no_skill"] = np.concatenate([np.full(len(f["idx"]), f["base"]) for f in folds])
for model, w in winners.items():
    oof[model] = preds[(model, json.dumps(w["setting"], sort_keys=True))][oof.index]
oof.to_csv(OUT / f"tuning_oof_{TAG}.csv", index=False)

# ---------- report ----------
NAMES = {"logit_plain": "Plain logistic regression", "logit_regularized": "Regularized logistic regression",
         "random_forest": "Random Forest", "lightgbm": "LightGBM", "no_skill": "No skill (earlier years' hit rate)"}


def table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)


cols = ["no_skill", *winners]
yr = pd.DataFrame({"year": YEARS} | {NAMES[c]: [f"{log_loss(g[Y], g[c], labels=[0, 1]):.4f}"
                                                for _, g in oof.groupby("year")] for c in cols})
main = pd.DataFrame([{
    "model": NAMES[c],
    "mean log loss": f"{np.mean([log_loss(g[Y], g[c], labels=[0, 1]) for _, g in oof.groupby('year')]):.4f}",
    "AUC": f"{np.mean([roc_auc_score(g[Y], g[c]) for _, g in oof.groupby('year')]):.3f}" if c != "no_skill" else "0.500",
    "PR-AUC": f"{np.mean([average_precision_score(g[Y], g[c]) for _, g in oof.groupby('year')]):.3f}",
    "Brier": f"{np.mean([brier_score_loss(g[Y], g[c]) for _, g in oof.groupby('year')]):.4f}",
    "chosen setting": "-" if c == "no_skill" else ", ".join(f"{k}={v}" for k, v in winners[c]["setting"].items()) or "none",
    "tied / tried": "-" if c == "no_skill" else f"{winners[c]['n_tied']} / {winners[c]['n_settings']}",
} for c in cols])

top = []
for model, g in summ.groupby("model", sort=False):
    for r in g.nsmallest(5, "log_loss").itertuples():
        top.append({"model": NAMES[model], "setting": r.setting.replace('"', ""),
                    "mean log loss": f"{r.log_loss:.4f}", "sd over years": f"{r.log_loss_sd:.4f}",
                    "AUC": f"{r.auc:.3f}"})
edges = [f"- {NAMES[m]}: {', '.join(w['grid_edge'])}" for m, w in winners.items() if w["grid_edge"]]
warn = [f"- {NAMES[m]}: {w['convergence_warnings']} convergence warning(s) for the chosen setting"
        for m, w in winners.items() if w["convergence_warnings"]]
n_warn_all = int(summ.warnings.sum())

rep = f"""# Tuning results, hit = ROI > {int(args.cutoff) / 100}{" (QUICK CHECK, not a result)" if args.quick else ""}

Plan: `docs/TUNING_PLAN.md` (grids `{args.grids}`, fixed before this run).
Expanding-window CV inside 2005-2015: each scoring year {YEARS[0]}-{YEARS[-1]} is predicted by a model fit on
all earlier years. Mean = average over the scoring years, each year weighted equally.
Data sha256 matches the frozen file. Validation and test were not read.

## Chosen setting per model
{table(main)}
Chosen = lowest mean log loss; settings within {TOL} of the best count as tied and the simplest wins.

## Log loss by scoring year (chosen settings)
{table(yr)}
## Five best settings per model
{table(pd.DataFrame(top))}
## Grid edges
{chr(10).join(edges) if edges else "No chosen setting is on the edge of its grid."}

## Convergence
{chr(10).join(warn) if warn else "The chosen settings fit without convergence warnings."}
All settings together: {n_warn_all} convergence warning(s) (logistic regression only can warn).

Files: `tuning_cv_folds_{TAG}.csv` (every setting x year), `tuned_params_{TAG}.json` (winners),
`tuning_oof_{TAG}.csv` (out-of-fold probabilities of the winners).
"""
(OUT / f"tuning_report_{TAG}.md").write_text(rep, encoding="utf-8")
print(rep)
