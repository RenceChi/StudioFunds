"""Hand-computed checks of the franchise rule and the acceptance bar (src/13_franchise_baseline.py).

Usage: python -I tests/test_franchise.py
"""
import importlib.util
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("franchise", SRC / "13_franchise_baseline.py")
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)

parts = [{"id": 1, "title": "Part 1", "release_date": "2001-05-01"},
         {"id": 2, "title": "Part 2", "release_date": "2004-06-01"},
         {"id": 3, "title": "Part 3", "release_date": "2004-06-01"},      # same day as part 2
         {"id": 4, "title": "Part 4", "release_date": ""},               # undated: ignored
         {"id": 5, "title": "Part 5", "release_date": None}]

# the first instalment is not a franchise film
assert fb.earlier_parts(1, "2001-05-01", parts) == []
# a sequel counts every part released strictly earlier, never itself
assert [p["id"] for p in fb.earlier_parts(2, "2004-06-01", parts)] == [1]
assert [p["id"] for p in fb.earlier_parts(3, "2004-06-01", parts)] == [1]          # same-day part is not earlier
assert [p["id"] for p in fb.earlier_parts(9, "2010-01-01", parts)] == [1, 2, 3]   # undated parts ignored
# the study's own date decides, even if the film is listed with a different date in the collection
assert fb.earlier_parts(1, "2000-01-01", parts) == []
# a film whose collection has no other dated part
assert fb.earlier_parts(4, "2020-01-01", [{"id": 4, "release_date": ""}]) == []

# recall: precision 0.95 of 400 flagged = 380 true; 2% of 4,600 unflagged missed = 92; 380 / 472 = 0.8051
assert math.isclose(fb.estimate_recall(0.95, 400, 0.02, 4600), 380 / 472)
assert math.isclose(fb.estimate_recall(1.0, 500, 0.0, 4500), 1.0)
assert math.isnan(fb.estimate_recall(0.0, 0, 0.0, 10))

# bar: precision >= 0.95, recall >= 0.90, at most 2 misses among the 50 largest test budgets and among ranks 51-100
assert fb.passes(0.95, 0.90, 2, 2)
assert not fb.passes(0.949, 0.99, 0, 0)
assert not fb.passes(1.0, 0.899, 0, 0)
assert not fb.passes(1.0, 1.0, 3, 0)
assert not fb.passes(1.0, 1.0, 0, 3)
assert fb.BAR == {"precision": 0.95, "recall": 0.90, "top50_misses": 2, "next50_misses": 2}   # docs/FRANCHISE_PLAN.md

# Wikidata rule: only IMDb feature films, never the film itself, strictly earlier (TMDB date, else IMDb year)
movies = {"tt1": ("2001-05-01", 2001),          # earlier, dated
          "tt2": ("2010-06-01", 2010),          # later
          "tt3": (None, 2009),                  # undated in TMDB, earlier IMDb year
          "tt4": (None, 2010),                  # undated, same year: not counted (cannot tell which came first)
          "tt5": ("2010-03-01", 2010),          # same year, earlier date: counted
          "tt9": ("2005-01-01", 2005)}          # the film itself
cand = ["tt1", "tt2", "tt3", "tt4", "tt5", "tt9", "tt7"]   # tt7: not a feature film in IMDb (book, short, TV ...)
assert fb.earlier_films("tt9", "2010-05-01", 2010, cand, movies) == ["tt1", "tt3", "tt5"]
assert fb.earlier_films("tt1", "2001-05-01", 2001, ["tt1"], movies) == []
assert fb.earlier_films("tt8", "2010-05-01", 2010, [], movies) == []
# duplicates in the candidates are counted once
assert fb.earlier_films("tt9", "2010-05-01", 2010, ["tt1", "tt1"], movies) == ["tt1"]

# weighted precision: strata (population, checked, true); 400 x 30/30 + 100 x 27/30 + 100 x 24/30 over 600
assert math.isclose(fb.weighted_precision([(400, 30, 30), (100, 30, 27), (100, 30, 24)]),
                    (400 * 1.0 + 100 * 0.9 + 100 * 0.8) / 600)
assert math.isclose(fb.weighted_precision([(50, 30, 30), (0, 0, 0)]), 1.0)     # an empty stratum is skipped
print("test_franchise: all checks passed")
