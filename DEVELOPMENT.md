# Development flow and timeline - data collection and processing

Reference: the research proposal PDF in this folder (Sections 3.2-3.5). Modeling phases are listed for context but are not planned in detail yet.

## Flow

```mermaid
flowchart TD
    A[0. Acquire<br/>Kaggle TMDB 2024 + IMDb files<br/>src/00_acquire.py] --> B[0b. Inspect<br/>columns, counts per year, imdb_id match<br/>src/00b_inspect.py]
    B --> C[1. Audit<br/>usable films per year,<br/>included vs excluded]
    C --> D{{Checkpoint:<br/>user approves split years}}
    D --> E[2. Clean<br/>filter, dedupe, CPI adjust,<br/>release month / holiday window]
    E --> F[3. Join IMDb<br/>director + top-billed cast per film]
    F --> G[4. Track records<br/>prior films, avg ROI, hit rate<br/>12-month lag, pre-2005 included]
    G --> H[5. Label<br/>ROI and hit at 0.5 / 1.0 / 1.5]
    H --> I[6. Feature table<br/>pre-release features only<br/>+ leakage tests]
    I --> J[Phase B: tuning, refit, calibration,<br/>threshold, backtest, sensitivities<br/>done 2026-12-13]
    J --> K[Phase C: write-up<br/>all sections drafted,<br/>authors' review next]
```

## Status

| # | Step | Script | Output | Status |
|---|------|--------|--------|--------|
| 0 | Acquire TMDB + IMDb | `src/00_acquire.py` | `data/raw/`, `data/raw/MANIFEST.json` | Done 2026-12-08 |
| 0b | Inspect raw data | `src/00b_inspect.py` | `outputs/acquisition_report.md` | Done 2026-12-08 |
| 1 | Audit and split-year proposal | `src/01_audit.py` | `outputs/audit_report.md` | Re-run 2026-12-10: window 2005-2022, $10k rule, IMDb runtime fill; 5,304 films |
| 0c | Fetch CPI-U (FRED CPIAUCNS) | `src/00c_fetch_cpi.py` | `data/raw/cpi/CPIAUCNS.csv` | Done 2026-12-10 |
| - | Checkpoint: approve split years 2005-15 / 16-17 / 18-22 | - | decision in `CLAUDE.md` | Approved 2026-12-10 |
| 2 | Clean, dedupe, CPI adjust (old version, superseded) | `src/02_clean.py` | `data/interim/films_clean.parquet` | Superseded 2026-12-11 by `02_build_dataset.py` |
| 2-6 | Single pipeline: clean, IMDb match, credits, track records (12-month lag, shrunk median ROI), labels, features, built-in checks | `src/02_build_dataset.py` | `data/processed/*.csv`, `outputs/build/` | Final Phase A build 2026-12-12: spot-check exclusions and 6 sourced budget corrections, stage recordings, Seediq Bale, manual review (11 accepted, 29 rejected), extreme_roi flag, hit = ROI > cutoff, sequel_title_rule out of predictors: 5,005 films (3,403 / 673 / 929). **Phase A closed.** |
| V | Independent Phase A verification | `tests/verify_phase_a.py` | `outputs/verification/phase_a_verification.md` | 2026-12-12 rerun: 82 PASS, 0 FAIL, 11 notes |
| S | External spot-check (ROI > 50 and random 50) | - | `outputs/verification/spot_check_roi50.md`, `spot_check_random50.md` | Done 2026-12-12; all decisions applied (incl. 3 stage or concert recordings excluded) |
| B0 | Modeling setup: install lightgbm 4.7.0 + shap 0.54.1, smoke test on one training fold | - | - | Done 2026-12-12 |
| 3 | Baselines (fund every film; largest 10/25/50% budgets), dev years 2011-2015, bootstrap intervals | `src/03_baselines.py`, `src/evaluation.py` | `outputs/modeling/baselines_dev.md` | Done 2026-12-12; tests in `tests/test_evaluation.py` |
| 4 | Model input preparation (fold-safe encoding, capping, scaling, missing markers); no franchise flag | `src/features.py` | - | Done 2026-12-12; tests in `tests/test_features.py` |
| 5a | Tuning plan fixed before running (grids, score, tie rule, grid-edge rule) | `config/tuning_grids.json` | `docs/TUNING_PLAN.md` | Done 2026-12-12 |
| 5b | Tuning, ROI > 1.0: expanding-window CV 2011-2015, 1,138 settings incl. one grid-edge extension | `src/04_tune.py` | `outputs/modeling/tuning_report_hit100.md` | Done 2026-12-12; winners checked independently |
| 6 | Refit the four winners on all of 2005-2015, ROI > 1.0 (settings unchanged; validation and test not read) | `src/05_refit.py`, `src/models.py` | `outputs/modeling/refit_hit100.md`, `outputs/modeling/models_hit100/` | Done 2026-12-12; tuning out-of-fold predictions reproduced exactly, saved files reload unchanged |
| 7 | Calibration on 2016-2017, ROI > 1.0: Platt vs isotonic by 5-fold cross-fitting, pooled out-of-fold Brier decides (plan written first) | `src/06_calibrate.py`, `src/calibration.py` | `outputs/modeling/calibration_hit100.md`, `figures/reliability_hit100.png`, `calibrators_hit100/` | Done 2026-12-12: Platt for all four; tests in `tests/test_calibration.py`; results rechecked independently |
| 8 | Thresholds on 2016-2017, ROI > 1.0, s = 0.5: theoretical (with / without ROI > 50 films), validation-optimal (out-of-fold Platt), 0.5 (plan written first) | `src/07_threshold.py` | `outputs/modeling/threshold_hit100.md`, `thresholds_hit100.json`, `figures/threshold_profit_hit100.png` | Done 2026-12-12; grid search tested in `tests/test_evaluation.py`; results rechecked independently |
| 9 | Backtest on 2018-2022 (read once), ROI > 1.0, s = 0.5: fixed origin + rolling origin, baselines, bootstrap intervals and paired tests, 2018-2019 vs 2020-2022 (plan written first) | `src/08_backtest.py` | `outputs/modeling/backtest_hit100.md`, `backtest_hit100.json`, `backtest_test_predictions_hit100.csv`, `figures/backtest_*_hit100.png` | Done 2026-12-12; rolling 2018 origin reproduces the main design; results rechecked independently |
| - | Decision: validation usage (option B: tune by time CV in 2005-15; 2016-17 for calibration + threshold only) | - | `CLAUDE.md`, `docs/PAPER_CHANGES.md` | Decided 2026-12-12 |
| 10 | Sensitivity plan written before any run (test already read, so all results are sensitivities) | - | `docs/SENSITIVITY_PLAN.md` | Done 2026-12-13 |
| 10A | Hit cutoffs 0.5 and 1.5: steps 4-8 rerun with each cutoff's labels (one grid-edge extension each) | `src/04_tune.py --cutoff 050/150 --grids`, `05`-`08` | `outputs/modeling/*_hit050*`, `*_hit150*` | Done 2026-12-13; Platt for all; tuning winners rechecked independently |
| 10B | Studio share s 0.40-0.60 x 3 cutoffs; payoff range (test profit at every threshold) | `src/09_share.py` | `sensitivity_share.md`, `figures/sensitivity_share.png`, `figures/test_profit_curve_hit100.png` | Done 2026-12-13; s = 0.5 reproduces each backtest |
| 10C | Budget floors $100k and $1M: whole procedure on the floor sample + main decisions on floor films | `src/10_floors.py`, `src/procedure.py` | `sensitivity_floors.md` | Done 2026-12-13; procedure reproduces the main case |
| 10D | Feature-group ablation (cast and director, budget, release timing), tuned settings unchanged | `src/11_ablation.py` | `ablation_hit100.md`, `figures/ablation_hit100.png` | Done 2026-12-13 |
| 10E | Odds ratios (plain logit with Wald intervals, lasso) and SHAP (LightGBM) | `src/12_interpret.py` | `interpret_hit100.md`, `odds_ratios_hit100.csv`, `shap_importance_hit100.csv`, `figures/shap_*_hit100.png` | Done 2026-12-13; budget-shape section (U shape by budget band) added the same day |
| 10F | Cross-sensitivity summary | - | `outputs/modeling/sensitivity_summary.md` | Done 2026-12-13; independent recheck `tests/recheck_sensitivity.py` 143 / 143 pass, `tests/recheck_tuning.py` passes for all cutoffs. **Phase B closed.** |
| 10G | Verification of step 10 against the tuning plan; grid-edge diagnostic for the cutoff 1.5 LightGBM winner (no result changed) | `tests/diag_grid_edge.py`, `tests/diag_grid_edge_downstream_hit150.py` | `outputs/modeling/grid_edge_check_hit150.md` | Done 2026-12-13: rules followed; one more step would change the 1.5 LightGBM winner; user decided 2026-12-13 to keep the plan's winner and report it as a caveat |
| C | Phase C: write-up (methods, results, discussion with limitations, conclusion) | - | - | In progress (2026-12-14): analysis complete; all four sections (methods, results, discussion, conclusion) drafted. Next: the authors' review |
| C1 | Phase C decisions recorded (lead model, franchise flag source, studio-share criterion) | - | `CLAUDE.md`, `docs/NEXT_SESSION.md` | Decided 2026-12-13 (user) |
| C2 | Studio-share statement: sign of each policy's paired interval per cutoff x share, drafted sentences | `src/14_share_statement.py` | `outputs/modeling/share_statement.md` / `.json` | Done 2026-12-13; 285 signs rechecked |
| C3 | Franchise flag and franchise-only baseline: plan and bar fixed first; v1 TMDB collections (failed, parked); v2 TMDB OR Wikidata; group review; hand-check; evaluate; baseline | `docs/FRANCHISE_PLAN.md`, `src/00d_fetch_tmdb_collections.py`, `src/00e_fetch_wikidata_links.py`, `src/13_franchise_baseline.py`, `tests/test_franchise.py` | `data/raw/tmdb_api/`, `data/raw/wikidata/`, `config/wikidata_group_exclusions.csv`, `outputs/modeling/franchise_flag.csv`, `outputs/verification/franchise_check.csv`, `outputs/modeling/franchise_baseline.md` | Done 2026-12-13: flag failed the precision bar (0.886 vs 0.95, recall 1.00); reported with accuracy and a strict-flag check at the user's decision; recheck 183 / 183 |
| C4 | Included vs excluded films (paper 3.2 promise; 3.12 limitation): plan fixed first | `docs/EXCLUDED_COMPARISON_PLAN.md`, `src/15_included_vs_excluded.py` | `outputs/build/included_vs_excluded.md` / `.json` / `_pool.csv`, `outputs/build/figures/included_vs_excluded_coverage.png` | Done 2026-12-13; text in PAPER_CHANGES 2dd, 2z |
| C5 | Methods text: Section 3 rewritten (3.1-3.11, 3.13) from PAPER_CHANGES entry 1 and rows 2a-2dd; Tables 1-2 rebuilt, Table 3 (grids) new; trace table and open points | - | `docs/METHODS_DRAFT.md` | Draft 2026-12-13; five drafting decisions applied (user); wording awaits the authors' review; 3.12 is the next task |
| C6 | Limitations text (drafted as 3.12, moved to Discussion 5.9 on 2026-12-13; 3.12 keeps the scope): sample selection, data quality, money assumptions, test period, analysis choices | - | `docs/DISCUSSION_DRAFT.md` 5.9, `docs/METHODS_DRAFT.md` 3.12 (scope); PAPER_CHANGES 2ee | Draft 2026-12-13, awaiting the authors' review |
| C7 | Discussion (5.1-5.8): one point per research gap; budget U-shape, grid-edge caveat, franchise result, model choice | - | `docs/DISCUSSION_DRAFT.md` | Draft 2026-12-13, awaiting the authors' review |
| C8 | Results section (Section 4): 4.1-4.8, Tables 3-11, Figures 3-9 | - | `docs/RESULTS_DRAFT.md` | Draft 2026-12-14, awaiting the authors' review |
| C9 | Conclusion (Section 6): general objective, five gaps, scope, recommendations | - | `docs/CONCLUSION_DRAFT.md` | Draft 2026-12-14, awaiting the authors' review |

## Timeline (proposed, adjustable)

| Week | Dates | Work |
|------|-------|------|
| W1 | Dec 8-14, 2026 | Acquisition, inspection, audit report |
| W2 | Dec 15-21 | Split-year checkpoint, cleaning and CPI, IMDb join |
| W3 | Dec 22-28 | Track records, labels, feature table, leakage tests |
| W4+ | January 2027 | Modeling phases (to be planned) |

## Leakage rules checked in step 6
- No column derived from revenue, vote_average, vote_count or popularity in the feature table.
- Every film used in a track record has release_date <= target release_date - 365 days.
- Split periods do not overlap, and the test period is not touched before the final backtest.

## Notes
- IMDb files stay gzipped. Processed tables are written as compressed parquet (needs `pip install pyarrow`).
- C: is nearly full (~19 GB free at start). Check free space before each large step.
