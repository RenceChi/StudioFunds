# Threshold plan (written 2026-12-12, before any profit was computed on 2016-2017)

Paper 3.8: a film is funded when its probability of being a hit exceeds the theoretical threshold
l / (g + l) (Equation 6), with g and l estimated from the training period; this is compared with the
threshold that maximizes realized profit on the validation period, and both with 0.5.
This file fixes the details before the validation profits are seen. Main case: hit = ROI > 1.0, s = 0.5.

## 1. Inputs
- g and l: all 2005-2015 films (3,403), from `src/evaluation.py` `payoffs()`: profit per dollar of a
  film = s x (1 + ROI) - 1; g = mean over hits, l = minus the mean over non-hits (plain means, not
  budget-weighted).
- Validation: the 673 films of 2016-2017, with budget and revenue in 2022 dollars. Profit of a funded
  film = s x revenue - budget (Equation 2); a declined film adds nothing.
- Probabilities (decided by the user 2026-12-12): the cross-fitted (out-of-fold) Platt probabilities
  from `calibration_val_predictions_hit100.csv`, so no film's probability comes from a calibrator
  fitted on that film.

## 2. Funding rule
Fund a film when its calibrated probability p > t (strictly: expected profit per dollar
p x g - (1 - p) x l is then positive). If l <= 0 (non-hits do not lose money on average), there is no
theoretical threshold and funding every film is reported instead (paper 3.8).

## 3. The thresholds (per model)
| Name | Rule | Role |
|---|---|---|
| Theoretical | l / (g + l), g and l from all 2005-2015 films | Paper's rule (decided 2026-12-12: plain mean, extreme films included) |
| Theoretical, no extremes | same, without training films with `extreme_roi` = 1 (ROI > 50) | Sensitivity (decided 2026-12-12) |
| Validation-optimal | the grid value t in 0.00, 0.01, ..., 0.99 with the largest total profit on 2016-2017 | Paper's comparison |
| Conventional | 0.5 | Paper's comparison |

- Ties for the validation-optimal threshold (several grid values with exactly the same profit): the
  middle one of the tied values (the lower middle if their number is even).
- The two theoretical thresholds are the same for all four models (they do not depend on the model).

## 4. Reported on 2016-2017
- Per model and threshold, plus "fund every film": films funded, hit rate among them, total budget,
  total profit, portfolio ROI; 95% bootstrap intervals (2,000 resamples of films, seed 42) for the
  profit and for the paired profit difference against funding every film.
- The validation-optimal row is optimistic by construction: it is chosen on the same films.
- Stability of the validation-optimal threshold: rechosen on each of the 2,000 bootstrap samples
  (same grid and tie rule); 2.5th, 50th and 97.5th percentiles reported.
- Total profit across the whole grid (curve, CSV and figure).

## 5. What goes to the test
All four thresholds per model are fixed in `outputs/modeling/thresholds_hit100.json` and applied,
unchanged, to the test films' calibrated probabilities (2005-2015 model + all-673 Platt calibrator).
None is changed after the test is seen. The paper names no single headline rule; which one leads
the write-up is to be decided before the backtest runs.

## 6. Not in this step
s from 0.4 to 0.6 and the hit cutoffs 0.5 and 1.5 belong to the sensitivity step.

## Change log
- 2026-12-12: plan written. No validation profit computed yet.
- 2026-12-12, run for hit = ROI > 1.0, s = 0.5 (`src/07_threshold.py`, `outputs/modeling/threshold_hit100.md`): theoretical 0.199, no extremes 0.257, validation-optimal 0.27 / 0.30 / 0.33 / 0.32 (plain logit / lasso / RF / LightGBM), no ties. No rule changed after the results.
