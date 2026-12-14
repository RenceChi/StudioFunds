"""Independent recheck of step 10 (no project evaluation / procedure / calibration code).

Written 2026-12-13 as a scratch script, kept in tests/ since 2026-12-13. Rebuilds the studio-share, floor,
ablation and interpretation figures from the saved predictions, money columns and models with plain pandas /
sklearn / numpy and LightGBM's own TreeSHAP, and compares them with the reports.

Usage: python -I -X utf8 tests/recheck_sensitivity.py [project root]   (default: the folder above tests/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/modeling"
d = pd.read_csv(ROOT / "data/processed/eligible_2005_2022.csv")
tr, va, te = (d[d.split == k].reset_index(drop=True) for k in ("train", "validation", "test"))
B, R = "budget_2022usd", "outcome_revenue_2022usd"
MODELS = ("logit_plain", "logit_regularized", "random_forest", "lightgbm")
fails = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


# ---------- B: studio share, every finished cutoff ----------
sh = json.loads((OUT / "sensitivity_share.json").read_text(encoding="utf-8"))
for c, cells in sh["results"].items():
    Y = f"outcome_hit_{c}"
    cal = json.loads((OUT / f"calibration_hit{c}.json").read_text(encoding="utf-8"))
    vp = pd.read_csv(OUT / f"calibration_val_predictions_hit{c}.csv")
    tp = pd.read_csv(OUT / f"backtest_test_predictions_hit{c}.csv")
    worst = 0.0
    for s_txt, cell in cells.items():
        s = float(s_txt)
        pd_tr = s * tr[R] / tr[B] - 1                          # per-dollar profit from money, not ROI
        h = tr[Y] == 1
        g, l = pd_tr[h].mean(), -pd_tr[~h].mean()
        t_theo = l / (g + l)
        ok(abs(g - cell["payoffs"]["g"]) < 1e-6 and abs(l - cell["payoffs"]["l"]) < 1e-6, f"B {c} s={s_txt}: g, l")
        prof_va = (s * va[R] - va[B]).to_numpy()
        prof_te = (s * te[R] - te[B]).to_numpy()
        for m in MODELS:
            p = vp[f"{m}_oof_{cal['choice'][m]}"].to_numpy()
            grid = np.round(np.arange(100) / 100, 2)
            tot = np.array([prof_va[p > t].sum() for t in grid])
            best = grid[np.flatnonzero(tot == tot.max())]
            t_vo = best[(len(best) - 1) // 2]
            th = cell["thresholds"][m]
            ok(abs(t_vo - th["validation_optimal"]) < 1e-12 and abs(t_theo - th["theoretical"]) < 1e-9,
               f"B {c} s={s_txt} {m}: thresholds")
            q = tp[f"{m}_cal"].to_numpy()
            diff = prof_te[q > t_vo].sum() - prof_te.sum()
            worst = max(worst, abs(diff - cell["business"][f"{m}|validation_optimal"]["diff_vs_all"]))
    ok(worst < 1.0, f"B {c}: headline minus fund all, max gap ${worst:.4f}")

# ---------- C: floors (from saved predictions and thresholds) ----------
fl = json.loads((OUT / "sensitivity_floors.json").read_text(encoding="utf-8"))
th_main = json.loads((OUT / "thresholds_hit100.json").read_text(encoding="utf-8"))["thresholds"]
tp100 = pd.read_csv(OUT / "backtest_test_predictions_hit100.csv")
raw = pd.read_csv(ROOT / "data/processed/sensitivity_budget_floors.csv")
for k in ("100000", "1000000"):
    ids = set(raw.tmdb_id[raw[f"eligible_budget_{k}"]])
    fp = pd.read_csv(OUT / f"sensitivity_floor_{k}_test_predictions_hit100.csv")
    ok(set(fp.tmdb_id) == ids & set(te.tmdb_id), f"C {k}: floor test films")
    prof = (0.5 * fp[R] - fp[B]).to_numpy()
    r = fl["results"][k]["primary"]
    ok(abs(prof.sum() - r["business"]["fund_all"]["total_profit"]) < 1, f"C {k}: fund every film")
    for m in MODELS:
        t = r["models"][m]["thresholds"]["validation_optimal"]
        dd = prof[fp[f"{m}_cal"].to_numpy() > t].sum() - prof.sum()
        ok(abs(dd - r["business"][f"{m}|validation_optimal"]["diff_vs_ref"]) < 1, f"C {k} {m}: headline minus fund all")
        sub = tp100[tp100.tmdb_id.isin(ids)]
        ps = (0.5 * sub[R] - sub[B]).to_numpy()
        d2 = ps[sub[f"{m}_cal"].to_numpy() > th_main[m]["validation_optimal"]].sum() - ps.sum()
        ok(abs(d2 - fl["results"][k]["secondary_main_models"]["business"][f"{m}|validation_optimal"]["diff_vs_ref"]) < 1,
           f"C {k} {m}: secondary")
    # largest 25% budgets on the floor sample, cutoff from earlier floor years
    dfl = d[d.tmdb_id.isin(ids)]
    tef = dfl[dfl.split == "test"]
    f = np.concatenate([tef[tef.year == y][B].to_numpy() >= dfl[dfl.year < y][B].quantile(0.75)
                        for y in sorted(tef.year.unique())])
    tef_sorted = pd.concat([tef[tef.year == y] for y in sorted(tef.year.unique())])
    pr = (0.5 * tef_sorted[R] - tef_sorted[B]).to_numpy()
    ok(abs(pr[f].sum() - r["business"]["largest_25"]["total_profit"]) < 1, f"C {k}: largest 25% budgets")

# ---------- D: ablation test AUC and headline profit ----------
ab = json.loads((OUT / "ablation_hit100.json").read_text(encoding="utf-8"))
ap = pd.read_csv(OUT / "ablation_test_predictions_hit100.csv")
y = ap.outcome_hit_100.to_numpy()
prof = (0.5 * ap[R] - ap[B]).to_numpy()
for g in ("cast_director", "budget", "release_timing"):
    for m in MODELS:
        a, f_ = ap[f"{g}|{m}_cal"].to_numpy(), ap[f"none|{m}_cal"].to_numpy()
        v = ab["vs_full"][g][m]
        ok(abs(roc_auc_score(y, a) - roc_auc_score(y, f_) - v["test_auc_diff"]) < 1e-12, f"D {g} {m}: test AUC change")
        ta = ab["results"][g]["models"][m]["thresholds"]["validation_optimal"]
        tf = ab["results"]["none"]["models"][m]["thresholds"]["validation_optimal"]
        ok(abs(prof[a > ta].sum() - prof[f_ > tf].sum() - v["headline_profit_diff"]) < 1, f"D {g} {m}: headline change")
ok(np.allclose(ap[[f"none|{m}_cal" for m in MODELS]].to_numpy(), tp100[[f"{m}_cal" for m in MODELS]].to_numpy(),
               atol=1e-9), "D: drop-nothing predictions equal the main test predictions")

# ---------- E: Wald intervals by another route; SHAP by LightGBM's own TreeSHAP ----------
sys.path.insert(0, str(ROOT / "src"))
import joblib  # noqa: E402

b = joblib.load(OUT / "models_hit100/logit_plain.joblib")
X = b["prep"].transform(tr[b["predictors"]])
mdl = b["model"]
p = mdl.predict_proba(X)[:, 1]
# full-rank route: drop the 3 season columns (season = f(month)) and the intercept-month redundancy is gone
keep = [c for c in X.columns if not c.startswith("season_")]
Xa = np.c_[np.ones(len(X)), X[keep].to_numpy()]
H = Xa.T @ (Xa * (p * (1 - p))[:, None])
se_inv = np.sqrt(np.diag(np.linalg.inv(H)))[1:]
orr = pd.read_csv(OUT / "odds_ratios_hit100.csv")
pl = orr[(orr.model == "logit_plain") & orr.identified.astype(bool) & (orr.input != "(intercept)")].set_index("input")
se_map = dict(zip(keep, se_inv))
gap = max(abs(se_map[c] - pl.loc[c, "se"]) for c in pl.index)
ok(gap < 1e-6, f"E: plain-logit SE of identified inputs, max gap {gap:.1e} (full-rank inverse vs pseudo-inverse)")
ok(len(pl) + 13 == len(X.columns) + 1, f"E: {len(pl)} identified inputs + 13 not identified")

lg = joblib.load(OUT / "models_hit100/lightgbm.joblib")
Xt = lg["prep"].transform(te[lg["predictors"]])
contrib = lg["model"].booster_.predict(Xt, pred_contrib=True)          # LightGBM's own TreeSHAP
imp = pd.read_csv(OUT / "shap_importance_hit100.csv").set_index("input")
own = pd.Series(np.abs(contrib[:, :-1]).mean(axis=0), index=Xt.columns)
gap = float((own - imp.loc[own.index, "mean_abs_shap_test"]).abs().max())
ok(gap < 1e-6, f"E: mean |SHAP| equals LightGBM pred_contrib, max gap {gap:.1e}")

# budget shape: band means of budget's contribution and hit rates, by LightGBM's own TreeSHAP
bs = json.loads((OUT / "interpret_hit100.json").read_text(encoding="utf-8"))["shap"]["budget_shape"]
edges = [0, 1e6, 1e7, 5e7, 1e8, 2e8, np.inf]
jb = list(Xt.columns).index(B)
for nm, part in (("train", tr), ("test", te)):
    Xp = lg["prep"].transform(part[lg["predictors"]])
    cb = lg["model"].booster_.predict(Xp, pred_contrib=True)[:, jb]
    band = np.digitize(part[B].to_numpy(), edges[1:-1])                 # 0..5, left-closed bands
    worst = 0.0
    for k, row in enumerate(bs["bands"]):
        m_ = band == k
        worst = max(worst, abs(cb[m_].mean() - row[f"mean_shap_{nm}"]),
                    abs(part.outcome_hit_100.to_numpy()[m_].mean() - row[f"hit_rate_{nm}"]))
        ok(m_.sum() == row[f"n_{nm}"], f"E budget band {row['band']} {nm}: {m_.sum()} films")
    ok(worst < 1e-6, f"E budget bands {nm}: mean SHAP and hit rate, max gap {worst:.1e}")
    if nm == "train":
        o = np.argsort(part[B].to_numpy())
        bb, cc = part[B].to_numpy()[o], cb[o]
        lo = bb[np.flatnonzero(cc <= 0)[0] - 1]
        hi = bb[np.flatnonzero(cc <= 0)[-1] + 1]
        ok(abs(lo - bs["all_positive_below"]) < 1 and abs(hi - bs["all_positive_from"]) < 1,
           f"E budget: all positive below ${lo / 1e6:.2f}M and from ${hi / 1e6:.2f}M")

# ---------- share statement (src/14_share_statement.py): every sign straight from the interval ----------
st_path = OUT / "share_statement.json"
if st_path.exists():
    st = json.loads(st_path.read_text(encoding="utf-8"))
    n_cells = bad = 0
    for c, cells in sh["results"].items():
        for s_txt, cell in cells.items():
            for k, v in cell["business"].items():
                if k == "fund_all":
                    continue
                lo, hi = v["diff_ci"]
                want = 1 if lo > 0 else (-1 if hi < 0 else 0)
                key = f"{k}|{c}" if "|" in k else f"{k}|all"
                n_cells += 1
                bad += st["signs"][key][s_txt] != want
    ok(bad == 0, f"share statement: {n_cells} signs match the intervals in sensitivity_share.json")
    for m in MODELS:
        up = sum(st["signs"][f"{m}|validation_optimal|{c}"][s] == 1 for c in sh["results"] for s in st["s_grid"])
        ok(up == sum(len(v) for v in st["holds"][f"{m}|validation_optimal"].values()),
           f"share statement: {m} headline holds in {up} of 15 cells")
    fb_path = OUT / "franchise_baseline.json"
    if fb_path.exists():
        fbj = json.loads(fb_path.read_text(encoding="utf-8"))
        flag = pd.read_csv(OUT / "franchise_flag.csv")[["tmdb_id", "franchise_flag"]]
        tt = te.merge(flag, on="tmdb_id", how="left")
        for s_txt, v in fbj["share"].items():
            s_ = float(s_txt)
            pf = s_ * tt[R] - tt[B]
            diff = pf[tt.franchise_flag == 1].sum() - pf.sum()
            ok(abs(diff - v["diff_vs_all"]) < 1, f"franchise s={s_txt}: franchise-only minus fund all ${diff / 1e9:+.2f}B")
            lo, hi = v["diff_ci"]
            ok(st["signs"]["franchise_only|all"][s_txt] == (1 if lo > 0 else (-1 if hi < 0 else 0)),
               f"franchise s={s_txt}: statement sign")
        # strict flag (both sources agree) and each model's headline policy minus franchise-only, from raw files
        fl2 = pd.read_csv(OUT / "franchise_flag.csv")[["tmdb_id", "flag_tmdb", "flag_wikidata"]]
        t2 = te.merge(fl2, on="tmdb_id", how="left")
        strict = ((t2.flag_tmdb == 1) & (t2.flag_wikidata == 1)).to_numpy()
        pf5 = (0.5 * t2[R] - t2[B]).to_numpy()
        d_strict = pf5[strict].sum() - pf5.sum()
        ok(abs(d_strict - fbj["strict"]["share"]["0.50"]["diff_vs_all"]) < 1,
           f"franchise strict s=0.50: minus fund all ${d_strict / 1e9:+.2f}B ({int(strict.sum())} films)")
        broad = (tt.franchise_flag == 1).to_numpy()
        for c in ("050", "100", "150"):
            pr = te[["tmdb_id"]].merge(pd.read_csv(OUT / f"backtest_test_predictions_hit{c}.csv"), on="tmdb_id", how="left")
            thr = json.loads((OUT / f"thresholds_hit{c}.json").read_text(encoding="utf-8"))["thresholds"]
            for m in MODELS:
                head = (pr[f"{m}_cal"] > thr[m]["validation_optimal"]).to_numpy()
                for key, fr, blk in (("main", broad, fbj["vs_headline"]), ("strict", strict, fbj["strict"]["vs_headline"])):
                    diff = pf5[head].sum() - pf5[fr].sum()
                    ok(abs(diff - blk[c][m]["headline_minus_franchise"]) < 1,
                       f"franchise {key} cutoff {c} {m}: headline minus franchise-only ${diff / 1e9:+.2f}B")

print(f"\n{len(fails)} failures")
sys.exit(1 if fails else 0)
