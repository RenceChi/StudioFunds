"""The fixed-origin procedure for any sample and predictor list (step 10, docs/SENSITIVITY_PLAN.md C-D).

Same rules as steps 6-9, with the tuned settings unchanged: inputs prepared and models fitted on the
sample's 2005-2015 films; Platt vs isotonic by 5-fold cross-fitting on its 2016-2017 films (pooled
out-of-fold Brier decides, isotonic must win by more than 0.0005), the chosen method refit on all of
them; theoretical thresholds from the training films' g and l; validation-optimal threshold on the
out-of-fold probabilities of the chosen method; 0.5. Then the calibrated test probabilities.

Given the full sample and every predictor it reproduces the main case (checked by the callers).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from calibration import METHODS, cross_fit, make_folds
from evaluation import S_MAIN, best_threshold, payoffs, profit
from features import Prep
from models import MODELS, make

B, R = "budget_2022usd", "outcome_revenue_2022usd"
TIE = 0.0005
THR_KEYS = ("validation_optimal", "theoretical", "theoretical_no_extremes", "conventional")
SHARES = {"largest_10": 0.10, "largest_25": 0.25, "largest_50": 0.50}


def theoretical(roi, hit, s):
    """Threshold from Equation 6. -inf = fund every film (l <= 0), +inf = fund none (g <= 0)."""
    q = payoffs(roi, hit, s)
    if q["l"] <= 0:
        return -np.inf, q
    if q["g"] <= 0:
        return np.inf, q
    return q["threshold"], q


def run_fixed(d, predictors, y_col, cfg, tuned, s=S_MAIN, models=MODELS):
    """d: rows with split in train / validation / test. Returns per-model results and payoffs."""
    tr, va, te = (d[d.split == k] for k in ("train", "validation", "test"))
    inp = cfg["inputs"]
    preps = {k: Prep(k, min_count=inp["min_count"], cap_q=inp["cap_q"]).fit(tr[predictors])
             for k in ("linear", "tree")}
    X = {k: {n: preps[k].transform(part[predictors]) for n, part in (("tr", tr), ("va", va), ("te", te))}
         for k in preps}
    yva = va[y_col].to_numpy()
    pi_va = profit(va[B], va[R], s)
    folds = make_folds(va.year, yva)
    t_main, pay = theoretical(tr.outcome_roi, tr[y_col], s)
    ext = (tr.extreme_roi == 1).to_numpy()
    t_ne, pay_ne = theoretical(tr.outcome_roi[~ext], tr[y_col][~ext], s)
    out = {"n": {"train": len(tr), "validation": len(va), "test": len(te)},
           "payoffs": pay, "payoffs_no_extremes": pay_ne, "models": {}}
    for m in models:
        x = X[cfg["models"][m]["prep"]]
        mdl = make(m, cfg, tuned["winners"][m]["setting"]).fit(x["tr"], tr[y_col].to_numpy())
        pv = mdl.predict_proba(x["va"])[:, 1]
        oof = {k: cross_fit(pv, yva, folds, k) for k in METHODS}
        br = {k: float(brier_score_loss(yva, oof[k])) for k in METHODS}
        choice = "isotonic" if br["isotonic"] < br["platt"] - TIE else "platt"
        calib = METHODS[choice]().fit(pv, yva)
        raw_te = mdl.predict_proba(x["te"])[:, 1]
        out["models"][m] = {
            "calibration": choice, "brier_oof": br, "n_inputs": x["tr"].shape[1],
            "thresholds": {"validation_optimal": best_threshold(oof[choice], pi_va), "theoretical": t_main,
                           "theoretical_no_extremes": t_ne, "conventional": 0.5},
            "raw_val": pv, "oof_val": oof[choice], "raw_test": raw_te, "cal_test": calib.predict(raw_te),
            "test_index": te.index.to_numpy()}
    return out


def budget_masks(d, te):
    """Largest 10 / 25 / 50% budgets: cutoff = percentile of all earlier years' budgets in d."""
    masks = {}
    for k, share in SHARES.items():
        f = np.zeros(len(te), bool)
        for yr in sorted(te.year.unique()):
            cut = d.loc[d.year < yr, B].quantile(1 - share)
            rows = (te.year == yr).to_numpy()
            f[rows] = te.loc[rows, B].to_numpy() >= cut
        masks[k] = f
    return masks


def cv_oof(d_train, predictors, y_col, cfg, tuned, models=MODELS):
    """Expanding-window out-of-fold predictions on the tuning scoring years (2011-2015)."""
    inp = cfg["inputs"]
    out = {m: pd.Series(np.nan, index=d_train.index) for m in models}
    for yr in cfg["cv"]["score_years"]:
        fit, sc = d_train[d_train.year < yr], d_train[d_train.year == yr]
        for kind in ("linear", "tree"):
            prep = Prep(kind, min_count=inp["min_count"], cap_q=inp["cap_q"]).fit(fit[predictors])
            xf, xs = prep.transform(fit[predictors]), prep.transform(sc[predictors])
            for m in (m for m in models if cfg["models"][m]["prep"] == kind):
                mdl = make(m, cfg, tuned["winners"][m]["setting"]).fit(xf, fit[y_col].to_numpy())
                out[m].loc[sc.index] = mdl.predict_proba(xs)[:, 1]
    return out


def business(te, y_col, masks, s=S_MAIN, ref="fund_all"):
    """Portfolio figures per policy, with bootstrap intervals paired against `ref`."""
    from evaluation import bootstrap_portfolio, portfolio
    total_ref = portfolio(te[B], te[R], te[y_col], masks[ref], s)["total_profit"]
    out = {}
    for k, mk in masks.items():
        po = portfolio(te[B], te[R], te[y_col], mk, s)
        bs = bootstrap_portfolio(te[B], te[R], mk, reference=masks[ref], s=s)
        out[k] = {**po, "profit_ci": bs["total_profit_ci"], "diff_vs_ref": po["total_profit"] - total_ref,
                  "diff_ci": bs["profit_diff_ci"], "roi_diff_ci": bs["roi_diff_ci"]}
    return out


def scores(y, p):
    return {"log_loss": float(log_loss(y, p, labels=[0, 1])), "auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p))}
