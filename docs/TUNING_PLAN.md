# Tuning plan (written 2026-12-12, before any tuning run)

This fixes, in advance, which settings are tried for each model and how the winner is chosen, so the
choice cannot be shaped by looking at results. The machine-readable copy is
`config/tuning_grids.json`; the tuning script reads that file, so the two cannot differ.

## 1. Folds and score (agreed design, option B)

| Fold | Fit years | Scoring year | Films scored |
|---|---|---|---|
| 1 | 2005-2010 | 2011 | 318 |
| 2 | 2005-2011 | 2012 | 303 |
| 3 | 2005-2012 | 2013 | 336 |
| 4 | 2005-2013 | 2014 | 330 |
| 5 | 2005-2014 | 2015 | 312 |

- Inputs are prepared inside each fold by `src/features.py`, learned from the fit years only.
- Score: **log loss**, averaged over the 5 scoring years with each year weighted equally. Log loss is
  chosen because the funding decision uses the probability itself (paper 3.7-3.8).
- Reported but not used to choose: AUC, PR-AUC, Brier score, per-year log loss.
- No class reweighting: it would distort the probabilities the decision depends on.
- Seed 42 for everything random (Random Forest, LightGBM bagging).
- Validation (2016-2017) and test (2018-2022) are not read.

## 2. Settings to try

### Plain logistic regression (paper's interpretable baseline)
No penalty (`C = inf`, lbfgs). Nothing to tune; it is still scored on the 5 folds so it can be compared.

### Regularized logistic regression - 27 settings
| Setting | Values | Meaning |
|---|---|---|
| `C` (inverse penalty strength) | 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10 | smaller = stronger shrinkage |
| `l1_ratio` | 0 (ridge, L2), 0.5 (elastic net), 1 (lasso, L1) | L1 can set coefficients to exactly zero |

Solver saga (handles all three). Inputs are standardized, which saga and the penalty both need.

### Random Forest - 20 settings
| Setting | Values | Why these |
|---|---|---|
| `max_features` (inputs tried per split) | sqrt (about 9 of 84), 0.2, 0.33, 0.5 | the setting that matters most for forests |
| `min_samples_leaf` | 1, 5, 10, 20, 40 | larger leaves give smoother, less extreme probabilities, which log loss rewards |

Fixed: 1,000 trees (more trees never hurt a forest, they only cost time), full depth limited by leaf
size, bootstrap sampling.

### LightGBM - 36 settings x 9 tree counts
| Setting | Values | Why these |
|---|---|---|
| `num_leaves` | 7, 15, 31 | tree complexity; samples of 1,800-3,100 films suit small trees |
| `min_child_samples` | 20, 50, 100 | minimum films per leaf |
| `feature_fraction` | 0.5, 0.8 | share of inputs each tree may use |
| `lambda_l2` | 0, 10 | shrinks leaf values |
| `n_estimators` (trees) | 100, 200, 300, 400, 600, 800, 1000, 1500, 2000 | with learning rate 0.02 |

Fixed: learning rate 0.02, row bagging 0.8 every iteration. The tree count is handled by fitting
2,000 trees once per setting and fold and scoring after each listed count. This gives exactly the
same result as fitting each count separately, and the count is chosen by the mean over the folds,
like every other setting. No early stopping on the scoring year inside a fold.

Total: 1 + 27 + 20 + 324 = 372 settings, each scored on 5 folds.

## 3. Choosing the winner
1. Lowest mean log loss over the 5 folds.
2. Ties: settings within 0.0005 of the best mean count as tied, and the simplest one wins.
   "Simplest" is fixed per model in `config/tuning_grids.json` (`simpler_means`): smaller `C`;
   larger leaves, then fewer inputs per split; fewer trees, fewer leaves, larger minimum leaf size,
   larger `lambda_l2`.
3. The winner of each of the 4 models goes forward. All four are kept: the paper compares them,
   it does not pick one at this stage.

## 4. After tuning
- Each winner is refit once on all of 2005-2015 (3,403 films) with the chosen settings unchanged,
  including the LightGBM tree count (no rescaling for the larger sample).
- Then calibration and threshold on 2016-2017, as already agreed.

## 5. Grid-edge rule (the only allowed change)
If a winner sits at the edge of a numeric grid (for example `C = 10`, or 2,000 trees), the grid is
extended by up to two more steps in that direction, once, using the same spacing, and the extension is
logged here with the date. No other change after tuning starts.

## 6. Other hit cutoffs
The sensitivity cutoffs (ROI > 0.5 and > 1.5) rerun this same procedure with the same grids. The
studio share s does not affect the models, only the profit and the threshold.

## Change log
- 2026-12-12: plan written. No tuning run yet.
- 2026-12-12, run 1 (hit = ROI > 1.0) finished. Winners on a grid edge: RF max_features = 0.5 (top);
  LightGBM num_leaves = 7, min_child_samples = 20, feature_fraction = 0.5 (all bottom). RF
  min_samples_leaf = 1 is also at the bottom but is the smallest possible value, so it cannot be extended.
- 2026-12-12: grid-edge rule applied once. RF max_features + 0.67, 0.83. LightGBM num_leaves + 3
  (the doubling grid's next step; 1 is not allowed), min_child_samples + 10, 5, feature_fraction + 0.2
  (0.3 spacing; one step only). Run 1 files kept as `outputs/modeling/*_run1.*`. Run 2 is final for
  this cutoff, whatever it shows: no further extension.
- 2026-12-12, run 2 finished (final for ROI > 1.0; `outputs/modeling/tuning_report_hit100.md`). All
  1,860 run-1 results reproduced exactly. Only LightGBM feature_fraction = 0.2 is still on an edge;
  the 0.3 spacing allows no further step, and the plan allows no second extension.
  LightGBM tie (within 0.0005): 3 leaves x 1,000 trees (0.6272) and 7 leaves x 600 trees (0.6274);
  the fixed rule (fewer trees first) picks 7 leaves x 600 trees.
- 2026-12-13, hit = ROI > 0.5, run 1 finished (`outputs/modeling/*_hit050_run1.*`). Winner on a grid edge: LightGBM
  min_child_samples = 5 (bottom). Grid-edge rule applied once for this cutoff: min_child_samples + 2, 1 (the halving
  grid's next steps, rounded; 1 is the smallest possible value, so no further extension is possible). The shared
  `config/tuning_grids.json` is not changed (the ROI > 1.0 results were tuned with it); the extended grid is
  `config/tuning_grids_hit050.json`, read with `src/04_tune.py --grids` (option added 2026-12-13; default unchanged).
  Run 2 is final for this cutoff, whatever it shows.
- 2026-12-13, hit = ROI > 0.5, run 2 finished (final): the extension did not change any winner (LightGBM keeps
  min_child_samples = 5; 2 and 1 score no better). No setting on a grid edge.
- 2026-12-13, hit = ROI > 1.5, run 1 finished (`outputs/modeling/*_hit150_run1.*`). Winner on a grid edge: LightGBM
  min_child_samples = 5 (bottom). Same one-time extension as for 0.5 (+ 2, 1), in `config/tuning_grids_hit150.json`.
  Run 2 is final for this cutoff, whatever it shows.
- 2026-12-13, hit = ROI > 1.5, run 2 finished (final). LightGBM winner changed: min_child_samples 2 (from 5) and
  feature_fraction 0.8 (from 0.5), 15 leaves, 300 trees; CV log loss 0.6243 (run 1: 0.6248). feature_fraction = 0.8 is
  now on the top edge; the plan allows no second extension, so it stays. All 5,690 run-1 results reproduced exactly.
- 2026-12-13, diagnostic after step 10 (no change made): would one more step have moved the ROI > 1.5 LightGBM winner
  off the feature_fraction = 0.8 edge? Scoring feature_fraction 1.0 over the whole 1.5 grid gives a best CV log loss of
  0.62379 (feature_fraction 1.0, min_child_samples 1, 15 leaves, 300 trees) vs the winner's 0.62433: 0.00054 better,
  just past the 0.0005 tolerance, so the winner would change. Through the whole procedure the test gain is about the
  same (+$0.97B [0.41, 1.42] vs +$1.15B [-0.25, 2.41]) but its interval moves above 0. Per this plan the winner stays;
  any change is the authors' decision. Report: `outputs/modeling/grid_edge_check_hit150.md`.
- 2026-12-13, decision (user): the ROI > 1.5 LightGBM winner is kept; the diagnostic is reported as a caveat.
