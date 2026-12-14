"""Hand-computed checks for src/calibration.py.  Run: python -I tests/test_calibration.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from calibration import Isotonic, Platt, brier_diff_ci, cross_fit, ece, make_folds, reliability  # noqa: E402

# ECE, equal-width bins by hand: p = 0.05, 0.15, 0.15 (bins 0, 1, 1) and 0.95 (bin 9)
p, y = np.array([0.05, 0.15, 0.15, 0.95]), np.array([0, 1, 0, 1])
r = reliability(p, y)
assert [(b, n) for b, n, _, _ in r] == [(0, 1), (1, 2), (9, 1)]
assert np.isclose(ece(p, y), (1 * 0.05 + 2 * abs(0.15 - 0.5) + 1 * 0.05) / 4)
assert reliability(np.array([1.0]), np.array([1]))[0][0] == 9            # p = 1 falls in the last bin
assert np.isclose(ece(np.full(10, 0.3), np.r_[np.ones(3), np.zeros(7)]), 0)   # a constant can have ECE 0
# equal-count bins: 20 rows, 10 bins -> 2 rows each
pc = np.linspace(0.01, 0.99, 20)
assert [n for _, n, _, _ in reliability(pc, np.zeros(20), strategy="count")] == [2] * 10

# Platt recovers a known miscalibration: true P = expit(0.5 + 0.6 * logit(p))
rng = np.random.default_rng(0)
praw = rng.uniform(0.02, 0.98, 200_000)
yy = rng.random(len(praw)) < expit(0.5 + 0.6 * logit(praw))
pl = Platt().fit(praw, yy)
assert abs(pl.slope_ - 0.6) < 0.02 and abs(pl.intercept_ - 0.5) < 0.02, (pl.slope_, pl.intercept_)
# ... and leaves already-calibrated probabilities (almost) unchanged
yc = rng.random(len(praw)) < praw
pc_ = Platt().fit(praw, yc)
assert abs(pc_.slope_ - 1) < 0.02 and abs(pc_.intercept_) < 0.02
assert np.all(np.isfinite(Platt().fit(praw, yy).predict(np.array([0.0, 1.0]))))   # clipped, no inf

# Isotonic: non-decreasing, in [0, 1], clipped outside the fitted range
iso = Isotonic().fit(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0, 1, 0, 1]))
out = iso.predict(np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.9]))
assert np.all(np.diff(out) >= 0) and out.min() >= 0 and out.max() <= 1
assert np.allclose(out, [0, 0, 0.5, 0.5, 1, 1])                           # pooled middle pair

# Folds: a partition, every year x label group spread over all 5 folds, reproducible
year = np.repeat([2016, 2017], 50)
lab = np.tile(np.r_[np.ones(20), np.zeros(30)], 2).astype(int)
f = make_folds(year, lab)
assert set(f) == set(range(5)) and (f >= 0).all()
for yr in (2016, 2017):
    for lb in (0, 1):
        assert np.bincount(f[(year == yr) & (lab == lb)], minlength=5).min() >= 4
assert (make_folds(year, lab) == f).all()

# Cross-fitting: each fold is predicted by a calibrator that never saw it
pp = rng.uniform(0.05, 0.95, 100)
oof = cross_fit(pp, lab, f, "platt")
for k in range(5):
    te = f == k
    assert np.allclose(oof[te], Platt().fit(pp[~te], lab[~te]).predict(pp[te]))
assert not np.isnan(oof).any()

# Paired Brier difference
yb = np.array([1, 0, 1, 0])
d, (lo, hi) = brier_diff_ci(yb, np.array([0.5] * 4), np.array([1.0, 0.0, 1.0, 0.0]))
assert np.isclose(d, 0.25) and lo <= d <= hi
d, (lo, hi) = brier_diff_ci(yb, np.full(4, 0.3), np.full(4, 0.3))
assert d == 0 and lo == 0 and hi == 0

print("test_calibration: all passed")
