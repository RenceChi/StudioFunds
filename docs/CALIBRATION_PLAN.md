# Calibration plan (written 2026-12-12, before any validation film was read)

Paper 3.7: probabilities are calibrated with Platt scaling and isotonic regression on the validation
period; quality is judged by the Brier score, expected calibration error (ECE) and reliability plots;
the choice between the two is made empirically. Option B (`docs/PAPER_CHANGES.md` entry 1) adds
5-fold cross-fitting inside 2016-2017, then a refit of the chosen method on all 673 films.
This file fixes the details the paper leaves open, before the results are seen.

## 1. Inputs
- The four models refit on 2005-2015 (`outputs/modeling/models_hit100/`, `src/05_refit.py`).
- Validation films 2016-2017 (673), hit = ROI > 1.0. Test rows (2018-2022) are dropped on load.
- Raw probability p = each refit model's P(hit) for those films. The models are not refit.

## 2. The two methods (`src/calibration.py`)
- **Platt:** logistic regression of the hit label on logit(p), with an intercept and no penalty
  (maximum likelihood; p is clipped to [1e-6, 1 - 1e-6] before the logit). Two parameters. Slope 1 and
  intercept 0 would leave p unchanged, so Platt contains "no calibration" as a special case.
  (Platt's original target smoothing is not used; with about 540 films per fit it changes little.)
- **Isotonic:** non-decreasing step function of p fitted by isotonic regression, outputs limited to
  [0, 1], values outside the fitted range clipped to its ends. It can return exactly 0 or 1.

## 3. Cross-fitting
- 5 folds, stratified by release year x hit label (4 groups), shuffled with seed 42. The same folds
  are used for every model and both methods.
- Each calibrator is fitted on 4 folds (about 538 films) and predicts the remaining fold. The 673
  out-of-fold predictions are pooled and scored together (per-fold scores of about 135 films would
  be too noisy, ECE especially).

## 4. Scores and the choice (per model)
- **Decides: pooled out-of-fold Brier score**, lower is better. Brier is a proper score; ECE is not
  (it depends on the bins and can be zero for a useless constant forecast).
- **Tie rule:** if isotonic does not beat Platt by more than 0.0005 in Brier, Platt is chosen
  (fewer parameters, smooth, never exactly 0 or 1). Same tolerance as the tuning rule.
- **Reported, not deciding:** ECE with 10 equal-width bins (count-weighted mean |mean p - hit rate|),
  ECE with 10 equal-count bins, log loss, AUC; and the raw (uncalibrated) scores as a reference.
  Raw is not a candidate: paper 3.7 calibrates, and Platt already contains the raw probabilities.
- Uncertainty: paired bootstrap of the Brier difference (isotonic - Platt) over films, 2,000
  resamples, seed 42, with the out-of-fold predictions held fixed.
- Also reported: the no-skill references (the 2005-2015 hit rate as a constant; the 2016-2017 hit
  rate itself, which no model could know in advance), and mean P(hit) against the hit rate per year.

## 5. Final calibrator
- The chosen method is refit on all 673 films and saved with each model
  (`outputs/modeling/calibrators_hit100/<model>.joblib`). Test model = 2005-2015 fit + this calibrator.
- The validation predictions file keeps raw, out-of-fold Platt and isotonic, and the final
  (all-673) calibrated probabilities. Which of these the threshold step uses is decided there
  (the out-of-fold ones avoid choosing a threshold on films the calibrator was fitted to).

## 6. Reliability plots
One panel per model: raw, Platt (out-of-fold) and isotonic (out-of-fold) hit rate against mean P(hit)
in 10 equal-width bins, with the diagonal, and the count of films per bin.

## Change log
- 2026-12-12: plan written. No validation film read yet.
- 2026-12-12, run for hit = ROI > 1.0 (`src/06_calibrate.py`, `outputs/modeling/calibration_hit100.md`): Platt chosen for all four models (isotonic worse by 0.002-0.005 Brier). No rule changed after the results. Figure only: bins with fewer than 10 films are drawn hollow and not joined, after the first render showed one-film bins as large spikes; the scores are unaffected.
