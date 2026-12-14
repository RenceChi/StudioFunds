"""Diagnostic only (changes no project file): cutoff 1.5 LightGBM, tuned winner vs the setting one more
feature_fraction step would have picked, through the whole fixed-origin procedure (src/procedure.py).

Kept in tests/ 2026-12-13. Result: outputs/modeling/grid_edge_check_hit150.md.

Usage: python -I -X utf8 tests/diag_grid_edge_downstream_hit150.py   (about 1 minute)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from procedure import business, run_fixed, scores  # noqa: E402

OUT = ROOT / "outputs/modeling"
C, Y = "150", "outcome_hit_150"
cfg = json.loads((ROOT / "config/tuning_grids_hit150.json").read_text(encoding="utf-8"))
tuned = json.loads((OUT / f"tuned_params_hit{C}.json").read_text(encoding="utf-8"))
bt = json.loads((OUT / f"backtest_hit{C}.json").read_text(encoding="utf-8"))
d = pd.read_csv(ROOT / "data/processed/eligible_2005_2022.csv")
P = json.loads((ROOT / "outputs/build/feature_list.json").read_text(encoding="utf-8"))["predictors"]
te = d[d.split == "test"]
tp = pd.read_csv(OUT / f"backtest_test_predictions_hit{C}.csv")

alt = {"feature_fraction": 1.0, "lambda_l2": 0, "min_child_samples": 1, "n_estimators": 300, "num_leaves": 15}
res = {}
for label, setting in (("tuned winner", tuned["winners"]["lightgbm"]["setting"]), ("one more step", alt)):
    tw = {"winners": {"lightgbm": {"setting": setting}}}
    r = run_fixed(d, P, Y, cfg, tw, models=("lightgbm",))["models"]["lightgbm"]
    t = r["thresholds"]["validation_optimal"]
    masks = {"fund_all": np.ones(len(te), bool), "headline": r["cal_test"] > t,
             "no_extremes": r["cal_test"] > r["thresholds"]["theoretical_no_extremes"]}
    b = business(te, Y, masks)
    sc = scores(te[Y].to_numpy(), r["cal_test"])
    res[label] = (r, b)
    print(f"{label}: {json.dumps(setting, sort_keys=True)}")
    print(f"  calibration {r['calibration']}, validation-optimal t {t:.2f}, funds {masks['headline'].sum()} films")
    print(f"  headline minus fund all ${b['headline']['diff_vs_ref'] / 1e9:+.2f}B "
          f"[{b['headline']['diff_ci'][0] / 1e9:+.2f}, {b['headline']['diff_ci'][1] / 1e9:+.2f}]")
    print(f"  no-extremes threshold minus fund all ${b['no_extremes']['diff_vs_ref'] / 1e9:+.2f}B")
    print(f"  test AUC {sc['auc']:.3f}, Brier {sc['brier']:.4f}, log loss {sc['log_loss']:.4f}")

# reproduction check: the tuned winner must equal the saved backtest
r0 = res["tuned winner"][0]
gap = float(np.abs(r0["cal_test"] - tp["lightgbm_cal"].to_numpy()).max())
t_bt = json.loads((OUT / f"thresholds_hit{C}.json").read_text(encoding="utf-8"))["thresholds"]["lightgbm"]["validation_optimal"]
print(f"check: tuned winner reproduces the backtest's calibrated test probabilities (max gap {gap:.1e}) "
      f"and threshold ({r0['thresholds']['validation_optimal']:.2f} vs {t_bt:.2f})")
assert gap < 1e-9 and abs(r0["thresholds"]["validation_optimal"] - t_bt) < 1e-12
a, b_ = res["tuned winner"][0]["cal_test"], res["one more step"][0]["cal_test"]
print(f"correlation of calibrated test probabilities: {np.corrcoef(a, b_)[0, 1]:.3f}; "
      f"funding decisions agree on {np.mean((a > r0['thresholds']['validation_optimal']) == (b_ > res['one more step'][0]['thresholds']['validation_optimal'])):.1%} of test films")
