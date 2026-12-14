"""Diagnostic only (changes no project file): would one more feature_fraction step have changed a tuned winner?

Rebuilds the tuning folds exactly as src/04_tune.py does, scores LightGBM with an extra feature_fraction value over
the full grid of the other LightGBM settings of that cutoff's final grid file, then applies the plan's winner rule
(lowest mean log loss; ties within 0.0005 to the simplest; remaining ties to lower log loss) to the union of the
original results and the new ones.

Kept in tests/ 2026-12-13. Result for cutoff 1.5: outputs/modeling/grid_edge_check_hit150.md.

Usage: python -I -X utf8 tests/diag_grid_edge.py <cutoff> <extra feature_fraction> <grid file>
       e.g. tests/diag_grid_edge.py 150 1.0 config/tuning_grids_hit150.json   (about 7 minutes)
"""
import itertools
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
C, FF, GRIDS = sys.argv[1], float(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(ROOT / "src"))
from features import Prep  # noqa: E402

CFG = json.loads((ROOT / GRIDS).read_text(encoding="utf-8"))
OUT = ROOT / "outputs/modeling"
Y = f"outcome_hit_{C}"
SEED, TOL = CFG["cv"]["seed"], CFG["cv"]["tie_tolerance"]
YEARS = CFG["cv"]["score_years"]
d = pd.read_csv(ROOT / "data/processed/eligible_2005_2022.csv")
d = d[d.year <= 2015].reset_index(drop=True)
P = json.loads((ROOT / "outputs/build/feature_list.json").read_text(encoding="utf-8"))["predictors"]
folds = []
for y in YEARS:
    fit, sc = d[d.year < y], d[d.year == y]
    prep = Prep("tree", min_count=CFG["inputs"]["min_count"], cap_q=CFG["inputs"]["cap_q"]).fit(fit[P])
    folds.append((y, prep.transform(fit[P]), fit[Y].to_numpy(), prep.transform(sc[P]), sc[Y].to_numpy()))

spec = CFG["models"]["lightgbm"]
fx = dict(spec["fixed"])
counts = spec["grid"]["n_estimators"]
tuned = json.loads((OUT / f"tuned_params_hit{C}.json").read_text(encoding="utf-8"))["winners"]["lightgbm"]


def run(setting):
    out = []
    for y, Xf, yf, Xs, ys in folds:
        m = lgb.LGBMClassifier(objective=fx["objective"], learning_rate=fx["learning_rate"], max_depth=fx["max_depth"],
                               subsample=fx["bagging_fraction"], subsample_freq=fx["bagging_freq"], verbose=fx["verbose"],
                               num_leaves=setting["num_leaves"], min_child_samples=setting["min_child_samples"],
                               colsample_bytree=setting["feature_fraction"], reg_lambda=setting["lambda_l2"],
                               n_estimators=max(counts), random_state=SEED, deterministic=True, force_row_wise=True,
                               n_jobs=8).fit(Xf, yf)
        for n in counts:
            out.append({"setting": json.dumps({**setting, "n_estimators": n}, sort_keys=True), "year": y,
                        "log_loss": log_loss(ys, m.predict_proba(Xs, num_iteration=n)[:, 1], labels=[0, 1])})
    return out


# 1. harness check: the tuned winner's per-year log loss must equal the tuning file
w = {k: v for k, v in tuned["setting"].items() if k != "n_estimators"}
chk = pd.DataFrame(run(w))
cv = pd.read_csv(OUT / f"tuning_cv_folds_hit{C}.csv")
cv = cv[cv.model == "lightgbm"]
m_ = chk.merge(cv, on=["setting", "year"], suffixes=("_new", "_tune"))
gap = float((m_.log_loss_new - m_.log_loss_tune).abs().max())
print(f"harness check: {len(m_)} setting-years matched, max gap {gap:.1e}")
assert len(m_) == len(chk) and gap < 1e-12

# 2. the extra feature_fraction value over the full grid of the other settings
g = {k: v for k, v in spec["grid"].items() if k not in ("n_estimators", "feature_fraction")}
t0 = time.time()
new = []
for v in itertools.product(*g.values()):
    new += run({**dict(zip(g, v)), "feature_fraction": FF})
print(f"scored {len(new) // len(YEARS)} new settings in {time.time() - t0:,.0f}s")
new = pd.DataFrame(new)
allr = pd.concat([cv[["setting", "year", "log_loss"]], new], ignore_index=True)
mean = allr.groupby("setting", sort=False).log_loss.mean().reset_index()


def simplicity(s):
    return (s["n_estimators"], s["num_leaves"], -s["min_child_samples"], -s["lambda_l2"])


best = mean.log_loss.min()
tied = mean[mean.log_loss <= best + TOL].copy()
tied["key"] = [simplicity(json.loads(s)) for s in tied.setting]
win = tied.sort_values(["key", "log_loss"], kind="stable").iloc[0]
newmean = mean[mean.setting.isin(new.setting)]
nb = newmean.sort_values("log_loss").iloc[0]
print(f"tuned winner: {json.dumps(tuned['setting'], sort_keys=True)}  {tuned['cv_log_loss']:.5f}")
print(f"best with feature_fraction {FF}: {nb.setting}  {nb.log_loss:.5f}  (minus tuned winner {nb.log_loss - tuned['cv_log_loss']:+.5f})")
print(f"best of all settings: {best:.5f}; tied within {TOL}: {len(tied)}")
print(f"winner under the plan's rule with feature_fraction {FF} added: {win.setting}  {win.log_loss:.5f}")
print("WINNER UNCHANGED" if json.loads(win.setting) == tuned["setting"] else "WINNER WOULD CHANGE")
