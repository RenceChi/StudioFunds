"""Model construction and the saved refit models, shared from step 6 on (refit, calibration, backtest).

make() builds each of the four models exactly as src/04_tune.py built it during tuning (same fixed
settings from config/tuning_grids.json, same seed). src/05_refit.py proves this by rebuilding every
out-of-fold prediction of the tuning run. load() and predict() read the models saved by 05_refit.py.
"""
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from common import OUTPUTS

MODELS = ("logit_plain", "logit_regularized", "random_forest", "lightgbm")
NAMES = {"logit_plain": "Plain logistic regression", "logit_regularized": "Regularized logistic regression",
         "random_forest": "Random Forest", "lightgbm": "LightGBM"}


def make(name, cfg, setting):
    """Unfitted model `name` with the tuned `setting` (a winner from tuned_params_hit*.json)."""
    fixed, seed = dict(cfg["models"][name]["fixed"]), cfg["cv"]["seed"]
    if name in ("logit_plain", "logit_regularized"):
        kw = {**fixed, **setting}
        kw["C"] = np.inf if kw["C"] == "inf" else float(kw["C"])
        return LogisticRegression(random_state=seed, **kw)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **fixed, **setting)
    if name == "lightgbm":
        kw = {"objective": fixed.pop("objective"), "learning_rate": fixed.pop("learning_rate"),
              "max_depth": fixed.pop("max_depth"), "subsample": fixed.pop("bagging_fraction"),
              "subsample_freq": fixed.pop("bagging_freq"), "verbose": fixed.pop("verbose"),
              "num_leaves": setting["num_leaves"], "min_child_samples": setting["min_child_samples"],
              "colsample_bytree": setting["feature_fraction"], "reg_lambda": setting["lambda_l2"],
              "n_estimators": setting["n_estimators"], "random_state": seed, "deterministic": True,
              "force_row_wise": True, "n_jobs": 8}
        assert not fixed, fixed
        return lgb.LGBMClassifier(**kw)
    raise KeyError(name)


def versions():
    return {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}


def model_dir(cutoff="100"):
    return OUTPUTS / "modeling" / f"models_hit{cutoff}"


def load(name, cutoff="100"):
    """Saved bundle: model, its fitted Prep, predictors, setting and fit details."""
    b = joblib.load(model_dir(cutoff) / f"{name}.joblib")
    now = versions()
    bad = {k: (b["versions"][k], now[k]) for k in ("sklearn", "lightgbm") if b["versions"][k] != now[k]}
    if bad:
        raise SystemExit(f"{name}: saved with other package versions {bad}; rerun src/05_refit.py")
    return b


def predict(bundle, df):
    """P(hit) for the rows of df (any years), inputs prepared by the bundle's 2005-2015 Prep."""
    X = bundle["prep"].transform(df[bundle["predictors"]])
    return bundle["model"].predict_proba(X)[:, 1]
