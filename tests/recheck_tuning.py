"""Independent tuning checks for a cutoff (same checks as for ROI > 1.0).

Written 2026-12-13 as a scratch script, kept in tests/ since 2026-12-13. Recomputes the winners and the tie rule
from the per-year CV file, checks the out-of-fold predictions and that run 2 reproduces run 1.

Usage: python -I -X utf8 tests/recheck_tuning.py [project root] <cutoff 050|100|150>
       (project root defaults to the folder above tests/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT, C = (Path(sys.argv[1]), sys.argv[2]) if len(sys.argv) > 2 else (Path(__file__).resolve().parents[1], sys.argv[1])
OUT = ROOT / "outputs/modeling"
cv = pd.read_csv(OUT / f"tuning_cv_folds_hit{C}.csv")
r1 = pd.read_csv(OUT / f"tuning_cv_folds_hit{C}_run1.csv")
tuned = json.loads((OUT / f"tuned_params_hit{C}.json").read_text(encoding="utf-8"))
oof = pd.read_csv(OUT / f"tuning_oof_hit{C}.csv")
d = pd.read_csv(ROOT / "data/processed/eligible_2005_2022.csv")
Y = f"outcome_hit_{C}"
fails = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


years = [2011, 2012, 2013, 2014, 2015]
cnt = cv.groupby(["model", "setting"]).year.apply(lambda s: sorted(s) == years)
ok(cnt.all(), f"every setting has all 5 years ({len(cnt)} settings)")
ok(cv.warnings.sum() == 0, "no convergence warnings")


def key(model, s):
    if model == "logit_regularized":
        return (s["C"] if s["C"] != "inf" else np.inf,)
    if model == "random_forest":
        mf = s["max_features"]
        return (-s["min_samples_leaf"], np.sqrt(84) / 84 if mf == "sqrt" else mf)
    if model == "lightgbm":
        return (s["n_estimators"], s["num_leaves"], -s["min_child_samples"], -s["lambda_l2"])
    return ()


mean = cv.groupby(["model", "setting"], sort=False).log_loss.mean().reset_index()
for m, g in mean.groupby("model", sort=False):
    tied = g[g.log_loss <= g.log_loss.min() + 0.0005]
    win = min(tied.setting, key=lambda s: key(m, json.loads(s)))
    ok(json.loads(win) == tuned["winners"][m]["setting"], f"{m}: winner recomputed {win}")

oo = oof.merge(d[["tmdb_id", Y]], on="tmdb_id", suffixes=("", "_d"))
ok(len(oo) == len(oof) and (oo[Y] == oo[f"{Y}_d"]).all() and set(oof.year) == set(years)
   and len(oof) == d.year.isin(years).sum(), f"out-of-fold rows are exactly the 2011-2015 films ({len(oof)})")
for m in tuned["winners"]:
    ll = np.mean([log_loss(oof[oof.year == y][Y], oof[oof.year == y][m], labels=[0, 1]) for y in years])
    ok(abs(ll - tuned["winners"][m]["cv_log_loss"]) < 1e-12, f"{m}: out-of-fold predictions reproduce CV log loss {ll:.4f}")

j = r1.merge(cv, on=["model", "setting", "year"], suffixes=("_1", "_2"))
ok(len(j) == len(r1) and np.allclose(j.log_loss_1, j.log_loss_2, rtol=0, atol=1e-12),
   f"all {len(r1)} run-1 results reproduced in run 2")
print(f"\n{len(fails)} failures")
sys.exit(1 if fails else 0)
