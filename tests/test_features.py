"""Checks for src/features.py on small hand-made tables.  Run: python -I tests/test_features.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import Prep  # noqa: E402

n = 40
fit = pd.DataFrame({
    "budget_2022usd": np.linspace(1e6, 4e7, n),
    "director_med_roi": np.r_[np.linspace(0, 2, n - 1), 500.0],      # one extreme value
    "cast_n_prior": np.r_[np.arange(n - 2, dtype=float), np.nan, np.nan],
    "actor1_n_prior": np.r_[2 * np.arange(n - 2, dtype=float), np.nan, np.nan],   # same missing rows
    "genre_tv_movie": np.zeros(n),                                   # constant
    "studio_max_prior": np.arange(n, dtype=float),
    "studio_max_prior_log": np.log1p(np.arange(n, dtype=float)),
    "release_month": np.tile(np.arange(1, 11), 4),
    "release_season": ["winter", "spring", "summer", "autumn"] * 10,
    "original_language": ["en"] * 30 + ["fr"] * 9 + ["xx"],
    "production_countries": ["United States of America"] * 20 + ["France, United Kingdom"] * 10 + ["France"] * 5 +[""] * 4 + [np.nan],
    "country_us": [1] * 20 + [0] * 20,
})
new = fit.head(3).copy()
new["production_countries"] = ["Japan", "France", "United Kingdom, Brazil"]
new["original_language"] = ["ja", "fr", "en"]
new.loc[0, "cast_n_prior"] = np.nan
new.loc[1, "director_med_roi"] = 10_000.0

for kind in ("linear", "tree"):
    p = Prep(kind=kind, min_count=5).fit(fit)
    a, b = p.transform(fit), p.transform(new)
    assert list(a.columns) == list(b.columns) == p.columns_, kind
    assert not a.isna().any().any() and not b.isna().any().any(), kind
    assert "genre_tv_movie" not in a and "studio_max_prior" not in a and "studio_max_prior_log" in a
    assert {"country_france", "country_united_kingdom", "country_other"} <= set(a) and "country_japan" not in a
    assert b.loc[0, "country_other"] == 1 and b.loc[2, "country_other"] == 1 and b.loc[1, "country_other"] == 0
    assert "lang_fr" in a and "lang_other" in a and b.loc[0, "lang_other"] == 1      # ja unseen, xx rare
    assert "cast_n_prior_missing" in a and "actor1_n_prior_missing" not in a        # duplicate dropped
    assert b.loc[0, "cast_n_prior_missing"] == 1
    for c in ("production_countries", "original_language", "release_season"):
        assert c not in a

lin = Prep(kind="linear", min_count=5).fit(fit)
a, b = lin.transform(fit), lin.transform(new)
assert "lang_en" not in a and "month_1" not in a and "month_2" in a and "release_month" not in a   # references
assert np.allclose(a[list(lin.center_)].mean(), 0, atol=1e-9)                   # standardized on fit data
assert set(a.lang_fr.unique()) == {0, 1} and "director_med_roi" in lin.center_   # 0/1 columns untouched
cap = lin.clip_["director_med_roi"][1]
assert cap < 500                                                               # 99th percentile, not the max
z = (cap - lin.center_["director_med_roi"]) / lin.scale_["director_med_roi"]
assert np.isclose(b.loc[1, "director_med_roi"], z)                             # new extreme capped at fit bound
assert np.isclose(lin.fill_["cast_n_prior"], np.nanmedian(fit.cast_n_prior))   # median from fit rows only

tree = Prep(kind="tree", min_count=5).fit(fit)
a = tree.transform(fit)
assert a.director_med_roi.max() == 500 and "release_month" in a and "month_2" not in a   # untouched for trees
assert np.allclose(a.budget_2022usd, fit.budget_2022usd)

# fitting on different data must not change an already fitted object
before = dict(lin.fill_)
lin.transform(new.assign(cast_n_prior=999.0))
assert lin.fill_ == before

print("test_features: all checks passed")
