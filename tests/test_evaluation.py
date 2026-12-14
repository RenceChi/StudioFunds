"""Hand-computed checks for src/evaluation.py.  Run: python -I tests/test_evaluation.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation import GRID, best_threshold, bootstrap_portfolio, payoffs, portfolio, profit, profit_curve  # noqa: E402

B, R, H = [10.0, 20.0], [40.0, 10.0], [1, 0]

# Eq 2: profit = s * revenue - budget
assert np.allclose(profit(B, R, s=0.5), [10, -15])
assert np.allclose(profit(B, R, s=0.4), [6, -16])

# Eq 7 and 8
p = portfolio(B, R, H, [True, True], s=0.5)
assert p["n_funded"] == 2 and np.isclose(p["total_profit"], -5) and np.isclose(p["portfolio_roi"], -5 / 30)
assert np.isclose(p["hit_rate"], 0.5)
p = portfolio(B, R, H, [True, False], s=0.5)
assert p["n_funded"] == 1 and np.isclose(p["portfolio_roi"], 1.0) and p["hit_rate"] == 1
p = portfolio(B, R, H, [False, False], s=0.5)
assert p["n_funded"] == 0 and p["total_profit"] == 0 and np.isnan(p["portfolio_roi"])

# Eq 6: g = mean hit profit per dollar, l = mean non-hit loss per dollar, threshold = l / (g + l)
q = payoffs([3.0, -0.5], [1, 0], s=0.5)
assert np.isclose(q["g"], 1.0) and np.isclose(q["l"], 0.75) and np.isclose(q["threshold"], 0.75 / 1.75)
q = payoffs([3.0, 1.5], [1, 0], s=0.5)          # non-hits still make money: no threshold
assert q["l"] < 0 and q["threshold"] is None

# paired bootstrap: a policy against itself differs by exactly zero in every resample
o = bootstrap_portfolio(B, R, [True, True], reference=[True, True], s=0.5, n_boot=200)
assert o["profit_diff_ci"] == (0.0, 0.0) and o["roi_diff_ci"] == (0.0, 0.0)
# same seed, same result
assert o == bootstrap_portfolio(B, R, [True, True], reference=[True, True], s=0.5, n_boot=200)


# Threshold grid search (docs/THRESHOLD_PLAN.md): fund when p > t, strictly
assert len(GRID) == 100 and GRID[0] == 0 and GRID[-1] == 0.99
assert profit_curve([0.3], [1.0], grid=np.array([0.3, 0.29])).tolist() == [0.0, 1.0]
pt, pf = [0.1, 0.3, 0.6, 0.9], [-5.0, 2.0, -1.0, 4.0]
# t < 0.1: all funded (0); 0.10-0.29: 5; 0.30-0.59: 3; 0.60-0.89: 4; >= 0.90: 0
c = profit_curve(pt, pf)
assert c[0] == 0 and c[10] == 5 and c[29] == 5 and c[30] == 3 and c[60] == 4 and c[90] == 0
assert best_threshold(pt, pf) == 0.19          # 20 tied values 0.10-0.29 -> lower middle = 0.19
assert best_threshold([0.5], [-1.0]) == 0.74   # funding nothing ties on 0.50-0.99 (50 values) -> lower middle 0.74

print("test_evaluation: all checks passed")
