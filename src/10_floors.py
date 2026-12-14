"""Step 10C - Budget floors $100k and $1M (docs/SENSITIVITY_PLAN.md section C), hit = ROI > 1.0, s = 0.5.

Primary: the whole fixed-origin procedure (src/procedure.py, tuned settings unchanged) on the floor sample.
Secondary: the main case's test decisions restricted to the floor test films (no refit).
Built-in checks: every floor film is in the main sample with identical predictors and outcomes, and the
procedure on the full sample reproduces the main case (probabilities, calibration choice, thresholds).

Usage:  python -I -X utf8 src/10_floors.py
Writes  outputs/modeling/sensitivity_floors.md / .json, sensitivity_floor_{100000,1000000}_test_predictions_hit100.csv
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, ROOT  # noqa: E402
from models import MODELS, NAMES  # noqa: E402
from procedure import THR_KEYS, budget_masks, business, run_fixed, scores  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
FLOORS_CSV = ROOT / "data/processed/sensitivity_budget_floors.csv"
OUT = OUTPUTS / "modeling"
Y, TAG, S = "outcome_hit_100", "hit100", 0.5
FLOORS = {"100000": ("$100k", 4891), "1000000": ("$1M", 4468)}
t0 = time.time()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


sha = sha_file(DATA)
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
d = pd.read_csv(DATA)
fl = pd.read_csv(FLOORS_CSV)
P = json.loads((ROOT / "outputs/build/feature_list.json").read_text(encoding="utf-8"))["predictors"]
CFG = json.loads((ROOT / "config/tuning_grids.json").read_text(encoding="utf-8"))
TUNED = json.loads((OUT / f"tuned_params_{TAG}.json").read_text(encoding="utf-8"))
TH = json.loads((OUT / f"thresholds_{TAG}.json").read_text(encoding="utf-8"))
CAL = json.loads((OUT / f"calibration_{TAG}.json").read_text(encoding="utf-8"))
assert TUNED["data_sha256"] == TH["data_sha256"] == sha
tp = pd.read_csv(OUT / f"backtest_test_predictions_{TAG}.csv")
used = {p.name: sha_file(p) for p in (FLOORS_CSV, OUT / f"tuned_params_{TAG}.json", OUT / f"thresholds_{TAG}.json",
                                      OUT / f"backtest_test_predictions_{TAG}.csv")}

# ---------- check 1: floor films are main-sample films with identical values ----------
assert fl.tmdb_id.is_unique and fl.tmdb_id.isin(d.tmdb_id).all()
m_ = d.set_index("tmdb_id").loc[fl.tmdb_id]
for c in P + ["outcome_roi", Y, "budget_2022usd", "outcome_revenue_2022usd", "split", "year", "extreme_roi"]:
    a, b = m_[c].to_numpy(), fl[c].to_numpy()
    same = (pd.isna(a) & pd.isna(b)) | (a == b) if a.dtype == object else np.isclose(
        a.astype(float), b.astype(float), rtol=1e-12, atol=0, equal_nan=True)
    assert np.all(same), c
counts = {k: int(fl[f"eligible_budget_{k}"].sum()) for k in FLOORS}
for k, (lab, n) in FLOORS.items():
    assert counts[k] == n, (k, counts[k])
    assert fl.loc[fl[f"eligible_budget_{k}"], "budget_nominal"].min() >= int(k)
    assert (fl.loc[~fl[f"eligible_budget_{k}"], "budget_nominal"] < int(k)).all()
print("check 1 passed: floor counts", counts, flush=True)

# ---------- check 2: the procedure on the full sample is the main case ----------
full = run_fixed(d, P, Y, CFG, TUNED, S)
diff = {}
for m in MODELS:
    r = full["models"][m]
    assert r["calibration"] == CAL["choice"][m], m
    for k in THR_KEYS:
        assert abs(r["thresholds"][k] - TH["thresholds"][m][k]) < 1e-12, (m, k)
    diff[m] = float(np.abs(r["cal_test"] - tp[f"{m}_cal"].to_numpy()).max())
if max(diff.values()) > 1e-9:
    raise SystemExit(f"procedure does not reproduce the main case: {diff}")
print(f"check 2 passed: max diff {max(diff.values()):.1e} ({time.time() - t0:,.0f}s)", flush=True)

# ---------- floors ----------
res = {"check_full_sample_max_diff": diff, "counts": counts}
for k, (lab, n) in FLOORS.items():
    ids = set(fl.tmdb_id[fl[f"eligible_budget_{k}"]])
    df = d[d.tmdb_id.isin(ids)]
    te = df[df.split == "test"]
    run = run_fixed(df, P, Y, CFG, TUNED, S)
    masks = {"fund_all": np.ones(len(te), bool), **budget_masks(df, te)}
    for m in MODELS:
        for t in THR_KEYS:
            masks[f"{m}|{t}"] = run["models"][m]["cal_test"] > run["models"][m]["thresholds"][t]
    prim = {"n": run["n"], "payoffs": run["payoffs"], "payoffs_no_extremes": run["payoffs_no_extremes"],
            "models": {m: {kk: run["models"][m][kk] for kk in ("calibration", "brier_oof", "thresholds", "n_inputs")}
                       | {"test_scores": scores(te[Y].to_numpy(), run["models"][m]["cal_test"])} for m in MODELS},
            "hit_rate": {s_: float(df.loc[df.split == s_, Y].mean()) for s_ in ("train", "validation", "test")},
            "business": business(te, Y, masks, S)}
    # secondary: main decisions restricted to the floor test films
    tsel = tp.tmdb_id.isin(ids).to_numpy()
    te_main = d[d.split == "test"].reset_index(drop=True)
    assert te_main.tmdb_id.tolist() == tp.tmdb_id.tolist()
    sub = te_main[tsel]
    m2 = {"fund_all": np.ones(len(sub), bool)}
    for m in MODELS:
        for t in THR_KEYS:
            m2[f"{m}|{t}"] = tp.loc[tsel, f"{m}_cal"].to_numpy() > TH["thresholds"][m][t]
    sec = {"n_test": int(tsel.sum()), "business": business(sub, Y, m2, S)}
    res[k] = {"label": lab, "primary": prim, "secondary_main_models": sec}
    pred = te[["tmdb_id", "year", Y, "budget_2022usd", "outcome_revenue_2022usd"]].copy()
    for m in MODELS:
        pred[f"{m}_cal"] = run["models"][m]["cal_test"]
    pred.to_csv(OUT / f"sensitivity_floor_{k}_test_predictions_{TAG}.csv", index=False)
    print(f"floor {lab}: done ({time.time() - t0:,.0f}s)", flush=True)

(OUT / "sensitivity_floors.json").write_text(json.dumps(
    {"cutoff": "100", "s": S, "data_sha256": sha, "files_used_sha256": used, "plan": "docs/SENSITIVITY_PLAN.md C",
     "results": res}, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o)), encoding="utf-8")


# ---------- report ----------
def bn(x):
    return f"{x / 1e9:+.2f}"


def ci(v):
    return f"{bn(v['diff_vs_ref'])} [{bn(v['diff_ci'][0])}, {bn(v['diff_ci'][1])}]"


main_bt = json.loads((OUT / f"backtest_{TAG}.json").read_text(encoding="utf-8"))["fixed_origin"]["business"]["2018-2022"]
L = ["# Budget floor sensitivity, hit = ROI > 1.0, s = 0.5\n",
     "Plan: `docs/SENSITIVITY_PLAN.md` section C. Floors on the nominal budget. **Primary**: the whole fixed-origin "
     "procedure on the floor sample (inputs, models with the tuned settings unchanged, Platt vs isotonic on its "
     "2016-2017 films, g and l from its 2005-2015 films, thresholds), tested on its 2018-2022 films. "
     "**Secondary**: the main case's decisions on the floor test films (no refit). Money in 2022 US$; paired 95% "
     "bootstrap intervals against funding every film on the same films. A sensitivity: the headline is unchanged.\n",
     f"Built-in checks passed: every floor film is a main-sample film with identical values; the procedure on the "
     f"full sample reproduces the main case (max probability difference {max(diff.values()):.1e}).\n",
     "| Sample | train / validation / test films | test hit rate | fund every film $B | theoretical t | "
     + " | ".join(f"{NAMES[m]}: t, headline minus fund all $B [95%]" for m in MODELS) + " |",
     "|" + "---|" * (5 + len(MODELS))]
mainrow = (f"| Main ($10k) | 3,403 / 673 / 929 | {d.loc[d.split == 'test', Y].mean():.3f} | "
           f"{main_bt['fund_all']['total_profit'] / 1e9:.2f} | {TH['thresholds'][MODELS[0]]['theoretical']:.3f} | "
           + " | ".join(f"{TH['thresholds'][m]['validation_optimal']:.2f}, {bn(main_bt[f'{m}|validation_optimal']['diff_vs_all'])} "
                        f"[{bn(main_bt[f'{m}|validation_optimal']['diff_ci'][0])}, {bn(main_bt[f'{m}|validation_optimal']['diff_ci'][1])}]"
                        for m in MODELS) + " |")
L.append(mainrow)
for k, (lab, n) in FLOORS.items():
    p_ = res[k]["primary"]
    bu = p_["business"]
    L.append(f"| {lab} floor | {p_['n']['train']:,} / {p_['n']['validation']:,} / {p_['n']['test']:,} | "
             f"{p_['hit_rate']['test']:.3f} | {bu['fund_all']['total_profit'] / 1e9:.2f} | "
             f"{p_['models'][MODELS[0]]['thresholds']['theoretical']:.3f} | "
             + " | ".join(f"{p_['models'][m]['thresholds']['validation_optimal']:.2f}, {ci(bu[f'{m}|validation_optimal'])}"
                          for m in MODELS) + " |")
L += ["", "## Primary, all policies (profit minus fund every film, $B [95%])\n"]
for k, (lab, n) in FLOORS.items():
    bu, p_ = res[k]["primary"]["business"], res[k]["primary"]
    L += [f"### {lab} floor\n",
          f"Calibration chosen: " + ", ".join(f"{NAMES[m]} {p_['models'][m]['calibration']}" for m in MODELS)
          + f". g = {p_['payoffs']['g']:.3f}, l = {p_['payoffs']['l']:.3f}. Largest 10 / 25 / 50% budgets: "
          + " / ".join(ci(bu[b]) for b in ("largest_10", "largest_25", "largest_50")) + ".\n",
          "| Model | validation-optimal | theoretical | no extremes | 0.5 rule | test AUC | test Brier |",
          "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        sc = p_["models"][m]["test_scores"]
        L.append(f"| {NAMES[m]} | " + " | ".join(ci(bu[f"{m}|{t}"]) for t in THR_KEYS)
                 + f" | {sc['auc']:.3f} | {sc['brier']:.3f} |")
    L.append("")
L += ["## Secondary: the main models' decisions on the floor test films (no refit)\n",
      "| Sample | test films | fund every film $B | " + " | ".join(f"{NAMES[m]} headline minus fund all $B [95%]" for m in MODELS) + " |",
      "|" + "---|" * (3 + len(MODELS))]
for k, (lab, n) in FLOORS.items():
    s_ = res[k]["secondary_main_models"]
    L.append(f"| {lab} floor | {s_['n_test']} | {s_['business']['fund_all']['total_profit'] / 1e9:.2f} | "
             + " | ".join(ci(s_["business"][f"{m}|validation_optimal"]) for m in MODELS) + " |")
L.append("\nAll figures: `sensitivity_floors.json`.")
(OUT / "sensitivity_floors.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"written sensitivity_floors.md ({time.time() - t0:,.0f}s)", flush=True)
