"""Probability calibration (step 7, paper 3.7). Rules fixed in docs/CALIBRATION_PLAN.md.

Platt: logistic regression of the label on logit(p), with intercept, no penalty.
Isotonic: non-decreasing step function of p, outputs in [0, 1], clipped outside the fitted range.
cross_fit() gives out-of-fold calibrated probabilities; ece() and reliability() score them.
Tests: python -I tests/test_calibration.py
"""
import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6
N_BINS = 10
SEED = 42


def _z(p):
    return logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))


class Platt:
    name = "platt"

    def fit(self, p, y):
        lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000).fit(_z(p).reshape(-1, 1), y)
        self.slope_, self.intercept_ = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, p):
        return expit(self.intercept_ + self.slope_ * _z(p))


class Isotonic:
    name = "isotonic"

    def fit(self, p, y):
        self.iso_ = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            np.asarray(p, float), np.asarray(y, float))
        return self

    def predict(self, p):
        return self.iso_.predict(np.asarray(p, float))


METHODS = {"platt": Platt, "isotonic": Isotonic}


def make_folds(year, y, k=5, seed=SEED):
    """Fold id per row, stratified by year x label, shuffled."""
    strata = np.asarray(year).astype(int) * 2 + np.asarray(y).astype(int)
    fold = np.full(len(strata), -1)
    for i, (_, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(strata, strata)):
        fold[te] = i
    return fold


def cross_fit(p, y, fold, method):
    """Out-of-fold calibrated probabilities: each fold predicted by a calibrator fit on the others."""
    p, y, fold = np.asarray(p, float), np.asarray(y), np.asarray(fold)
    out = np.full(len(p), np.nan)
    for f in np.unique(fold):
        te = fold == f
        out[te] = METHODS[method]().fit(p[~te], y[~te]).predict(p[te])
    return out


def _bins(p, n_bins, strategy):
    p = np.asarray(p, float)
    if strategy == "width":
        return np.minimum((p * n_bins).astype(int), n_bins - 1)
    order = np.argsort(p, kind="stable")                  # equal count: rank-based, ties split by order
    b = np.empty(len(p), int)
    b[order] = np.arange(len(p)) * n_bins // len(p)
    return b


def reliability(p, y, n_bins=N_BINS, strategy="width"):
    """Per non-empty bin: (bin, n, mean p, hit rate)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = _bins(p, n_bins, strategy)
    return [(k, int((b == k).sum()), float(p[b == k].mean()), float(y[b == k].mean()))
            for k in range(n_bins) if (b == k).any()]


def ece(p, y, n_bins=N_BINS, strategy="width"):
    """Expected calibration error: count-weighted mean |mean p - hit rate| over the bins."""
    n = len(p)
    return sum(m / n * abs(mp - hr) for _, m, mp, hr in reliability(p, y, n_bins, strategy))


def brier_diff_ci(y, p_a, p_b, n_boot=2000, seed=SEED):
    """Mean Brier(a) - Brier(b) and its 95% percentile interval, resampling rows (predictions fixed)."""
    y = np.asarray(y, float)
    d = (np.asarray(p_a, float) - y) ** 2 - (np.asarray(p_b, float) - y) ** 2
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    return float(d.mean()), tuple(float(v) for v in np.percentile(boot, [2.5, 97.5]))


def cal_dir(cutoff="100"):
    from common import OUTPUTS
    return OUTPUTS / "modeling" / f"calibrators_hit{cutoff}"


def load_calibrator(name, cutoff="100"):
    """Saved calibrator bundle of model `name` (src/06_calibrate.py); apply with bundle["calibrator"].predict(p)."""
    import joblib
    from models import versions
    c = joblib.load(cal_dir(cutoff) / f"{name}.joblib")
    if c["versions"]["sklearn"] != versions()["sklearn"]:
        raise SystemExit(f"{name}: calibrator saved under sklearn {c['versions']['sklearn']}; rerun src/06_calibrate.py")
    return c
