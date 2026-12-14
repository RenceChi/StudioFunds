# Sensitivity and interpretation plan (written 2026-12-13, before any sensitivity run)

Paper 3.3 (other hit cutoffs), 3.8 (studio share s, payoff range), 3.11 (odds ratios, SHAP, feature-group
ablation), plus the budget-floor sensitivities in CLAUDE.md. The test period 2018-2022 was already read once
by the main backtest (`outputs/modeling/backtest_hit100.md`). Everything here is therefore reported as a
**sensitivity or an interpretation**. The headline result (hit = ROI > 1.0, s = 0.5, validation-optimal
threshold, fixed origin) stays as it is: no model, calibrator or threshold of the main case is changed, and no
choice in the main case is revisited because of what these runs show.

User decisions (2026-12-13): write this plan, then run it; the ablation keeps the tuned settings (no re-tuning).

## A. Hit cutoffs 0.5 and 1.5 (paper 3.3)
- The whole procedure is rerun with each cutoff's own labels (`outcome_hit_050`, `outcome_hit_150`), using
  the existing scripts without changes: `src/04_tune.py --cutoff 050` (and `150`), then `05_refit.py`,
  `06_calibrate.py`, `07_threshold.py`, `08_backtest.py` with the same flag.
- Tuning: the same `config/tuning_grids.json` as it stands now (it includes the ROI > 1.0 run-2 extensions),
  the same winner and tie rules. The grid-edge rule (`docs/TUNING_PLAN.md` section 5) may be used once per
  cutoff, logged there with the date; the final run for each cutoff is kept whatever it shows.
- Inputs are unchanged. Track-record hit rates at all three cutoffs remain inputs, as at 1.0.
- Reported per cutoff: CV log loss of the four winners and no-skill; the calibration choice; g, l and the four
  thresholds; the test business and prediction figures; headline minus fund every film (paired 95%
  interval); 2018-2019 vs 2020-2022; the rolling origin.
- If non-hits do not lose money on average (l <= 0), there is no theoretical threshold and the rule is
  "fund every film" (paper 3.8; already in `evaluation.payoffs`). This is reported as such, not forced.

## B. Studio share s (paper 3.8)
- s = 0.40, 0.45, 0.50, 0.55, 0.60, crossed with the cutoffs 0.5, 1.0, 1.5 (15 cells).
- s changes only the money, not the labels, so the models and calibrators of each cutoff are reused.
  In each cell these are recomputed:
  - g and l from 2005-2015 (all films; and without the ROI > 50 films), so the theoretical thresholds;
  - the validation-optimal threshold, chosen again on the 2016-2017 out-of-fold probabilities of the chosen
    calibration method (`calibration_val_predictions_hit{c}.csv`), same grid and tie rule;
  - the test policies on the fixed-origin calibrated test probabilities (`backtest_test_predictions_hit{c}.csv`);
  - fund every film and the largest 10 / 25 / 50% budget baselines;
  - per model, headline minus fund every film, paired 95% interval.
- If g <= 0 (hits do not make money on average, possible when s is low and the cutoff is below the break-even
  ROI 1/s - 1), the theoretical rule funds nothing and this is reported as such.
- Built-in check: the s = 0.5 cells reproduce `backtest_hit{c}.json` (thresholds and profits).
- The paper's matched pairs (break-even ROI = cutoff) are marked: s = 0.4 with cutoff 1.5; s = 0.5 with 1.0;
  s = 0.6 (break-even about 0.67) with 0.5, the nearest cutoff.
- **Payoff range (3.8, "results across a range of plausible values").** For cutoff 1.0 and s = 0.5, the test
  profit of each model for every threshold 0.00-0.99, with fund every film and the four fixed thresholds
  marked. This shows how much the result depends on the exact threshold. It is a description: no threshold
  is chosen from it.

## C. Budget floors $100k and $1M
- Samples: `data/processed/sensitivity_budget_floors.csv` (`eligible_budget_100000`, `eligible_budget_1000000`).
  The file currently holds 4,891 films for $100k and 4,468 for $1M; `docs/NEXT_SESSION.md` says 4,888 / 4,465
  (written before the last Phase A changes). The counts are asserted at run time and the handoff text fixed.
  Every floor film must be in the main sample with identical predictors and outcomes (built-in check).
- **Primary: the whole procedure on the floor sample**, tuned settings unchanged (as in the rolling origin):
  inputs prepared and models fitted on the floor's 2005-2015 films; Platt vs isotonic by 5-fold cross-fitting
  on its 2016-2017 films (Brier decides, ties within 0.0005 to Platt), refit on all of them; g and l from its
  training films; the four thresholds; test on its 2018-2022 films against fund every film on the same films.
  Cutoff 1.0, s = 0.5.
- **Secondary: the main models on the floor films.** The main case's decisions restricted to the floor test
  films (no refit). Asks whether the main gains rest on very small films.

## D. Feature-group ablation (paper 3.11)
- Groups, dropped one at a time from the predictors (`outputs/build/feature_list.json`):
  1. Cast and director track records: every `director_*`, `cast_*`, `actor1_*`, `actor2_*`, `actor3_*` column (30).
  2. Budget: `budget_2022usd`.
  3. Release timing: `release_month`, `release_season`, `holiday_window`.
- Tuned settings unchanged (user, 2026-12-13), so only the inputs differ from the full model. RF
  `max_features` and LightGBM `feature_fraction` are shares, so they apply to the smaller input set. The
  input preparation rules (`src/features.py`) are unchanged.
- Per group and model, cutoff 1.0, s = 0.5:
  - Expanding-window CV on 2011-2015 (the tuning folds): mean log loss and AUC, minus the full model's.
    Uncertainty: paired bootstrap of films within the 1,599 scored films.
  - The full procedure: refit on 2005-2015, calibration choice on 2016-2017, theoretical and validation-optimal
    thresholds, test 2018-2022. Reported: test AUC and Brier minus the full model's, and the reduced model's
    headline profit minus the full model's headline profit (paired 95% interval).
- Budget is dropped only as an input. It still sets each film's profit and the largest-budget baselines.
- Built-in check: running the same code with nothing dropped reproduces the tuning out-of-fold predictions
  and the main case's test probabilities and thresholds.

## E. Interpretation, cutoff 1.0 (paper 3.11)
- **Odds ratios.**
  - Plain logit: exp(coefficient) with 95% Wald intervals; covariance inv(X'WX) on the model's prepared
    2005-2015 inputs with an intercept, computed with numpy. Inputs with a standard error above 2 on the
    log-odds scale (rare categories) are flagged.
  - Lasso (C = 0.3): exp(coefficient) for the non-zero coefficients, without intervals (intervals after
    selection are not valid).
  - Continuous inputs are per standard deviation of the capped input, as fitted. Log budget is also given
    per doubling of budget.
- **SHAP, LightGBM.** `shap.TreeExplainer` on the 2005-2015 model, log-odds scale. The Platt calibrator is
  monotone, so the ranking of films and the direction of effects are the same after calibration.
  - On the 929 test films (what drove the test decisions) and on the 3,403 training films (stability).
  - Mean |SHAP| ranking; beeswarm of the top 20 inputs; mean |SHAP| summed by group (cast and director
    track records, budget, release timing, genre, studio, country and language, runtime and other); budget
    dependence plot (the paper cites budget's weakening effect at higher spending, Erdoğan et al. 2026).
  - Built-in check: base value plus a film's SHAP values equals its raw log-odds (tolerance 1e-6).

## F. Shared rules
- Frozen data sha256 `6410f585...784e7b` checked by every script.
- 2,000 resamples, seed 42, the same resamples for every policy in a comparison (paired).
- Money in 2022 US$. Fund a film when the calibrated probability > t.
- No multiple-comparison correction; intervals are read as descriptive.
- Every report records the sha256 of the files it used. The main-case files (`*_hit100*`, models,
  calibrators) are fingerprinted before this step and must be byte-identical after it.

## G. Files
- `src/procedure.py`: the fixed-origin procedure for any sample and predictor list (used by C and D). It must
  reproduce the main case exactly when given the full sample and all predictors.
- `src/09_share.py` (B), `src/10_floors.py` (C), `src/11_ablation.py` (D), `src/12_interpret.py` (E).
- Reports in `outputs/modeling/`: `sensitivity_share.md`, `sensitivity_floors.md`, `ablation_hit100.md`,
  `interpret_hit100.md`, the cutoff reports from steps 4-9 (`*_hit050*`, `*_hit150*`), and
  `sensitivity_summary.md` across A-E.

## Change log
- 2026-12-13: plan written. No sensitivity run yet. Main-case files fingerprinted (38 files).
- 2026-12-13: cutoffs 0.5 and 1.5 run through steps 4-8; the grid-edge rule was used once for each (LightGBM
  min_child_samples), with the extended grids in `config/tuning_grids_hit050.json` / `_hit150.json` (read with
  `04_tune.py --grids`; the shared grid file unchanged). Logged in `docs/TUNING_PLAN.md`.
- 2026-12-13: floor sample counts confirmed at run time: 4,891 ($100k) and 4,468 ($1M).
- 2026-12-13: plain-logit odds ratios use a pseudo-inverse: month and season are collinear (rank deficit 3), so the
  intercept, month and season coefficients get no interval. Every other input's interval is exact.
- 2026-12-13: all sections run and checked (independent recheck 128 / 128; main-case files unchanged). Summary:
  `outputs/modeling/sensitivity_summary.md`.
- 2026-12-13 (after the summary): added to section E a budget-shape table (fixed round bands < $1M, $1-10M,
  $10-50M, $50-100M, $100-200M, >= $200M; mean SHAP of budget, hit rate, ROI > 50 films per band), because the
  planned dependence plot had no written description. Added after the results were seen; a description, not a test.
  The beeswarm figure is now seeded (it was redrawn with random jitter on every run).
