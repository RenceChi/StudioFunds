# StudioFunds

Code, settings and analysis plans for the research paper **"Which Films Should Studios Fund? A Profit-Driven,
Leakage-Safe Framework for Predicting Film ROI Before Release"** (Ching & Ola, New Era University).

The study predicts, from pre-release information only, the chance that a film earns an ROI above a cutoff. It turns
that probability into a funding decision with a payoff-based threshold, and backtests the decisions on 2018-2022
films against simple strategies (funding every film, the largest budgets, franchise films only).

**No data files are included.** The IMDb non-commercial datasets may not be republished, so every data file is
rebuilt from the original sources by the scripts below.

## Setup

Python 3.13 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Run every script from the repository root with `python -I` (isolated mode), because the scripts read downloaded files.
Add `-X utf8` when output includes non-ASCII film titles.

## Data sources

| Source | Script | Needs |
|---|---|---|
| Full TMDB Movies Dataset 2024 (Kaggle, `asaniczka/tmdb-movies-dataset-2023-930k-movies`, ODC-By) and IMDb non-commercial datasets (`title.basics`, `title.crew`, `title.principals`, `name.basics`) | `src/00_acquire.py` | Kaggle API credentials |
| CPI-U, all items, not seasonally adjusted (FRED `CPIAUCNS`) | `src/00c_fetch_cpi.py` | - |
| TMDB collections (franchise baseline only) | `src/00d_fetch_tmdb_collections.py` | Your own TMDB API key in the `TMDB_API_KEY` environment variable or `~/.tmdb_api_key` (never commit it) |
| Wikidata links (franchise baseline only) | `src/00e_fetch_wikidata_links.py` | - |

Downloads go to `data/raw/` and are treated as untrusted input. The Kaggle snapshot is not refreshed over time, so a
later download may differ; the frozen modeling table is checked by its SHA-256 hash, and scripts 04-12 refuse to run
on a different file.

This product uses the TMDB API but is not endorsed or certified by TMDB. Information courtesy of IMDb
(https://www.imdb.com), used with permission for non-commercial use.

## Pipeline

Scripts in `src/` are numbered in run order.

| Step | Script | What it does |
|---|---|---|
| 0 | `00_acquire.py`, `00b_inspect.py`, `00c_fetch_cpi.py` | Download and inspect the raw data |
| 1 | `01_audit.py` | Data audit: usable films per year |
| 2 | `02_build_dataset.py` | Cleaning, IMDb linking, CPI adjustment, track records (12-month lag), labels, features |
| 3 | `03_baselines.py` | Fund every film; fund the largest 10 / 25 / 50% of budgets |
| 4-8 | `04_tune.py` ... `08_backtest.py` (`--cutoff 050/100/150`) | Tuning by expanding-window CV, refit, calibration, thresholds, test-period backtest |
| 9-12 | `09_share.py`, `10_floors.py`, `11_ablation.py`, `12_interpret.py` | Studio share, budget floors, ablation, odds ratios and SHAP |
| 13-15 | `13_franchise_baseline.py`, `14_share_statement.py`, `15_included_vs_excluded.py` | Franchise-only baseline, share statement, included vs excluded films |

Shared code: `common.py` (data rules), `features.py` (fold-safe input preparation), `models.py`, `calibration.py`,
`evaluation.py` (profit, payoffs, bootstrap), `procedure.py` (whole fixed-origin procedure).

Settings: `config/` holds the tuning grids (fixed before tuning), the manual IMDb matches, the researcher exclusions,
the sourced budget corrections and the Wikidata group exclusions.

## Plans and decisions

Each analysis step followed a plan written before it was run: `docs/TUNING_PLAN.md`, `CALIBRATION_PLAN.md`,
`THRESHOLD_PLAN.md`, `BACKTEST_PLAN.md`, `SENSITIVITY_PLAN.md`, `FRANCHISE_PLAN.md`, `EXCLUDED_COMPARISON_PLAN.md`.
Departures from the research proposal are logged in `docs/PAPER_CHANGES.md`. Paper drafts are in `docs/*_DRAFT.md`.

## Tests

```
python -I tests/test_features.py
python -I tests/test_evaluation.py
python -I tests/test_calibration.py
python -I tests/test_franchise.py
python -I -X utf8 tests/verify_phase_a.py
```

`tests/recheck_*.py` recompute the main results independently; `tests/main_case_fingerprints.sha256` holds the hashes
of the 38 main-case output files.
