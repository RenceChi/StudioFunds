# Backtest plan (written 2026-12-12, before any test film was read)

Paper 3.9-3.11. The test period 2018-2022 (929 films) is read once, by `src/08_backtest.py`, with
everything fixed beforehand: the 2005-2015 models (`models_hit100/`), the 2016-2017 Platt calibrators
(`calibrators_hit100/`) and the four thresholds per model (`thresholds_hit100.json`). Main case:
hit = ROI > 1.0, s = 0.5, money in 2022 dollars. Nothing is changed after the test results are seen;
the report records the sha256 of every file it used.

## 1. Test probabilities
Raw P(hit) from each 2005-2015 model, then its all-673 Platt calibrator. Fund a film when the
calibrated probability > t.

## 2. Policies
| Policy | Rule | Role |
|---|---|---|
| **Validation-optimal** | t = 0.27 / 0.30 / 0.33 / 0.32 (plain logit / lasso / RF / LightGBM) | **Headline** (decided by the user 2026-12-12) |
| Theoretical | t = 0.199 | Paper's comparison |
| Theoretical, no extremes | t = 0.257 | Sensitivity |
| 0.5 rule | t = 0.5 | Paper's comparison (3.9) |
| Fund every film | all 929 films | Baseline |
| Largest 10% / 25% / 50% budgets | budget >= the 90th / 75th / 50th percentile of all earlier years' budgets (each test year uses every film released in earlier years, 2005 on) | Baselines, as defined in step 3 |
No franchise-only baseline (no validated flag; paper change 2j/2k).

## 3. What is reported
- **Business (3.9):** per policy: films funded, hit rate among them, total budget, total profit
  (Equation 7), portfolio ROI (Equation 8), each with a 95% bootstrap interval.
- **Primary comparison:** for each model, the headline policy minus funding every film, in total
  profit, with a paired 95% bootstrap interval. Four models, four primary comparisons; no
  multiple-comparison correction, so the intervals are read as descriptive.
- **Secondary comparisons (paired):** each model's headline policy against the three largest-budget
  baselines, its own 0.5 rule and its own theoretical threshold; the four headline policies against
  each other (6 pairs). Profit and portfolio ROI differences.
- **Prediction (3.10):** per model, AUC, PR-AUC, Brier score (calibrated) with 95% bootstrap intervals,
  plus log loss and ECE (10 equal-width bins) for raw and calibrated probabilities. No-skill reference:
  the 2005-2017 hit rate as a constant.
- **Drift (3.11, paper change 2c):** all business and prediction figures also for 2018-2019 and
  2020-2022 separately (bootstrap within each sub-period), and point figures per year.
- **Bootstrap:** 2,000 resamples of test films (within the period being reported), seed 42; the same
  resamples for every policy, so the comparisons are paired.

## 4. Rolling-origin backtest (3.9, "if sample size permits")
The whole procedure moved forward one year at a time, with the tuned settings unchanged (no re-tuning):
| Test year | Fit years | Calibration and threshold years |
|---|---|---|
| 2018 | 2005-2015 | 2016-2017 |
| 2019 | 2005-2016 | 2017-2018 |
| 2020 | 2005-2017 | 2018-2019 |
| 2021 | 2005-2018 | 2019-2020 |
| 2022 | 2005-2019 | 2020-2021 |
- Each origin repeats every rule: inputs prepared from the fit years (`src/features.py`); Platt vs isotonic
  by 5-fold cross-fitting on the two calibration years (Brier decides, ties within 0.0005 to Platt), the
  chosen method refit on both years; theoretical thresholds from the fit years' g and l; validation-optimal
  threshold on the cross-fitted probabilities of the two calibration years; 0.5.
- The 2018 origin is exactly the main design, so its 2018 predictions and thresholds must equal the main
  backtest's (built-in check).
- Pooled over 2018-2022: the same business figures and paired comparisons as the main backtest, and
  per-year figures. Also, per model, the rolling headline policy minus the fixed-origin headline policy
  (paired), which shows whether updating every year pays. Calibration windows with fewer than 150 films are flagged as thin; the run goes ahead
  either way.
- This version uses test-period years for fitting and calibrating later origins; each year is still
  predicted only from earlier years. It answers "what if the studio updated the model every year?" and
  is reported next to the main (fixed-origin) backtest, not instead of it.

## 5. Not in this step
SHAP and odds-ratio interpretation, the feature-group ablation, s from 0.4 to 0.6, the hit cutoffs 0.5
and 1.5 and the budget floors (sensitivity step).

## Change log
- 2026-12-12: plan written. No test film read yet.
- 2026-12-12, before the run: added the rolling-minus-fixed headline comparison (section 4).
- 2026-12-12, run (`src/08_backtest.py`, `outputs/modeling/backtest_hit100.md`). No policy, threshold, model or calibrator changed after the results. The script was rerun once to move a figure legend that covered a bar; `backtest_hit100.json` and the report came out byte-identical.
