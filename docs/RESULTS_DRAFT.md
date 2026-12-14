# Results: draft (Phase C, started 2026-12-14)

Draft of Section 4 of the paper. It reports what the study found; what the findings mean is left to the Discussion
(`docs/DISCUSSION_DRAFT.md`), which refers to these results.
- **Sources:** the source file of each figure is named in brackets; remove these before submission. Every number was
  copied from the report named, except Table 3, which was computed from the frozen sample on 2026-12-14.
- **Scope:** unless stated otherwise, results are for hit = ROI > 1.0, studio share s = 0.5, the validation-optimal
  threshold and the fixed origin. Money is in 2022 US dollars. Intervals are 95% percentile intervals from 2,000
  bootstrap resamples of films (seed 42); differences between policies use paired resamples. The intervals are not
  corrected for multiple comparisons.
- **Numbering:** Tables 1 and 2 are in Section 3 and Table A1 in Appendix A, so this section starts at Table 3. The
  proposal's Figures 1 and 2 show the data sources, so this section starts at Figure 3.
- **Tense:** past tense for what was found, present tense for what a table shows (Methods drafting decision 1).

**Status:** draft for the authors' review; the wording is not yet approved.

---

## 4. Results

### 4.1 Sample

The final sample holds 5,005 films released from 2005 to 2022 (Section 3.2). Table 3 describes the three periods.

**Table 3. The sample by period.**

| Period | Films | Median budget | Median revenue | Median ROI | Hit rate at ROI > 0.5 / 1.0 / 1.5 | Profit if every film is funded (s = 0.5) |
|---|---|---|---|---|---|---|
| Training, 2005-2015 | 3,403 | $16.1M | $21.3M | 0.69 | 0.535 / 0.445 / 0.364 | $48.59B |
| Validation, 2016-2017 | 673 | $11.9M | $17.6M | 0.94 | 0.582 / 0.481 / 0.415 | $14.76B |
| Test, 2018-2022 | 929 | $16.0M | $19.4M | 0.44 | 0.493 / 0.428 / 0.365 | $16.80B |
| All | 5,005 | $15.1M | $20.3M | 0.69 | 0.534 / 0.447 / 0.371 | $80.15B |

**Returns were highly skewed.** About a third of the films (36%) earned less than their budget, while 24 films had an
ROI above 50; these are kept and flagged (Section 3.2). Sixteen of the 24 fall in the training period.

**The test period was unusual.** Its hit rate fell from 0.517 and 0.480 in 2018 and 2019 to 0.302 in 2020 and 0.305
in 2021, before recovering to 0.413 in 2022. Funding every film would have earned 7.63 and 7.52 billion dollars in
2018 and 2019, but lost 0.90 billion in 2020 and earned only 0.13 billion in 2021 and 2.42 billion in 2022 (Figure 6).
Over 2020-2022 as a whole, the hit rate was 0.343. [eligible_2005_2022.csv, backtest_hit100.md]

### 4.2 Model fit and calibration

**Tuning.** Table 4 gives each model's cross-validated log loss on the training years (scoring years 2011-2015) at
the setting chosen by the rules of Section 3.6.
- **Every model beat a no-skill forecast** that always predicts the earlier years' hit rate. At the main cutoff,
  LightGBM had the lowest log loss (0.627 against 0.698 for no skill), followed by the regularized logistic regression
  (0.631), Random Forest (0.633) and the plain logistic regression (0.637).
- **The gaps between models were small.** They were smaller than the year-to-year spread of each model's log loss
  (standard deviation 0.009-0.021 across the five scoring years).
- **Chosen settings.** The regularized logistic regression chose a lasso penalty (C = 0.3) at cutoffs 0.5 and 1.0 and
  a ridge penalty (C = 0.03) at 1.5. The grid-edge extension was used once at each cutoff (Appendix A).
- **Grid edges remaining.** At the main cutoff, LightGBM's feature fraction (0.2) lies at the lowest value its grid
  spacing allows. At cutoff 1.5, LightGBM's feature fraction (0.8) lies on the upper edge after the one extension had
  been used; Section 4.7 reports what one more step would have changed.

**Table 4. Cross-validated mean log loss (training years, scoring years 2011-2015) and test AUC.**

| Model | Log loss, ROI > 0.5 | Log loss, ROI > 1.0 | Log loss, ROI > 1.5 | Test AUC, ROI > 1.0 [95%] |
|---|---|---|---|---|
| No skill | 0.689 | 0.698 | 0.675 | 0.500 |
| Plain logistic regression | 0.616 | 0.637 | 0.636 | 0.705 [0.671, 0.736] |
| Regularized logistic regression | 0.608 | 0.631 | 0.628 | 0.711 [0.678, 0.744] |
| Random Forest | 0.620 | 0.633 | 0.631 | 0.681 [0.647, 0.715] |
| LightGBM | 0.608 | 0.627 | 0.624 | 0.708 [0.675, 0.740] |

[tuning_report_hit050.md, tuning_report_hit100.md, tuning_report_hit150.md, backtest_hit100.md]

**Calibration.** Platt scaling was chosen over isotonic regression for all four models at all three cutoffs. At the
main cutoff, isotonic regression's cross-fitted Brier score was 0.0023-0.0050 worse than Platt scaling's.
- **Little change for three models.** The Platt slopes fitted on the 673 validation films were 1.04 (regularized
  logistic regression), 1.00 (Random Forest) and 1.05 (LightGBM). A slope near 1 means the raw probabilities already
  fitted the validation years.
- **Plain logistic regression overconfident.** Its slope was 0.84, meaning its raw probabilities were too spread out.
  Its slope was 0.79-0.84 across the three cutoffs.

Figure 3 shows the reliability of each model on the validation films. [calibration_hit100.md, sensitivity_summary.md]

### 4.3 Payoffs and decision thresholds

**Payoffs.** On the training films at s = 0.5, a hit earned on average 2.497 dollars of profit per dollar of budget
(g), and a non-hit lost 0.619 (l). Equation 6 therefore gives a theoretical threshold of 0.199: a film is worth
funding when its chance of being a hit exceeds about 20%.
- **Extreme films.** The plain mean of g is pulled up by the 16 training films with an ROI above 50. Without them, g
  falls to 1.792 and the theoretical threshold rises to 0.257.
- **Non-hits lose money.** g and l were positive at every cutoff and share tested (g 1.45-3.84, l 0.43-0.77 across
  the 15 combinations), so the case in which funding every film is already optimal (Section 3.8) did not arise.

**Thresholds.** Table 5 gives the thresholds at each cutoff. The validation-optimal thresholds at the main cutoff were
0.27-0.33, above the theoretical value. They were also uncertain: re-chosen on bootstrap resamples of the validation
films, they ranged from about 0.25 to 0.49 across the four models.

**Table 5. Payoffs and decision thresholds, s = 0.5.**

| Hit cutoff | g | l | Theoretical | Theoretical without ROI > 50 films | Validation-optimal: plain logit / regularized logit / Random Forest / LightGBM |
|---|---|---|---|---|---|
| ROI > 0.5 | 2.058 | 0.714 | 0.258 | 0.327 | 0.48 / 0.36 / 0.51 / 0.43 |
| ROI > 1.0 | 2.497 | 0.619 | 0.199 | 0.257 | 0.27 / 0.30 / 0.33 / 0.32 |
| ROI > 1.5 | 3.031 | 0.524 | 0.147 | 0.194 | 0.17 / 0.16 / 0.32 / 0.36 |

The conventional threshold of 0.5 is the same for every model and cutoff.
[threshold_hit050.md, threshold_hit100.md, threshold_hit150.md, thresholds_hit100.json]

**On the validation films.** Funding every validation film would have earned 14.76 billion dollars.
- The validation-optimal thresholds added 0.57 to 0.75 billion. This figure is optimistic, because those thresholds
  were chosen to maximize exactly this profit.
- The theoretical thresholds funded 620-641 of the 673 films and added 0.12-0.39 billion.
- The 50% rule funded about 300 films and earned 0.26-1.10 billion less than funding every film.

Figure 4 shows validation profit across all thresholds. [threshold_hit100.md]

### 4.4 Profit on the test period

**Main result.** Funding every one of the 929 test films would have earned 16.80 billion dollars, a portfolio ROI of
0.463. Funding by model with the validation-optimal threshold earned more for three of the four models (Table 6 and
Figure 5):
- the regularized logistic regression added 1.05 billion dollars (interval 0.66 to 1.45);
- LightGBM added 1.01 billion (0.45 to 1.46);
- Random Forest added 0.67 billion (0.07 to 1.13);
- the plain logistic regression added 0.09 billion, with an interval that includes zero (-1.68 to 1.28). Among the
  films it declined were two of the most profitable of the test period, *Joker* and *Captain Marvel*.

The three positive gains are 4-6% of the profit from funding every film. The four models declined between 135 and 183
films each and raised portfolio ROI by 0.03 to 0.06.

**Table 6. Test period 2018-2022: each model's policies against funding every film (ROI > 1.0, s = 0.5).**

| Model | Threshold rule | t | Films funded | Hit rate among funded | Profit $B | Minus funding every film, $B [95%] |
|---|---|---|---|---|---|---|
| Fund every film | - | - | 929 | 42.8% | 16.80 | - |
| Plain logistic regression | Validation-optimal | 0.27 | 794 | 47.9% | 16.89 | +0.09 [-1.68, 1.28] |
| | Theoretical | 0.199 | 867 | 45.1% | 17.00 | +0.20 [-0.91, 0.90] |
| | Theoretical, no extremes | 0.257 | 809 | 47.2% | 16.80 | +0.00 [-1.75, 1.20] |
| | 0.5 rule | 0.50 | 484 | 58.3% | 16.68 | -0.13 [-2.58, 1.96] |
| Regularized logistic regression | Validation-optimal | 0.30 | 753 | 49.0% | 17.85 | **+1.05 [0.66, 1.45]** |
| | Theoretical | 0.199 | 872 | 44.8% | 17.20 | **+0.40 [0.20, 0.60]** |
| | Theoretical, no extremes | 0.257 | 810 | 47.4% | 17.65 | **+0.84 [0.55, 1.17]** |
| | 0.5 rule | 0.50 | 482 | 58.9% | 17.60 | +0.80 [-1.37, 2.74] |
| Random Forest | Validation-optimal | 0.33 | 790 | 48.1% | 17.47 | **+0.67 [0.07, 1.13]** |
| | Theoretical | 0.199 | 903 | 43.6% | 16.97 | **+0.17 [0.01, 0.33]** |
| | Theoretical, no extremes | 0.257 | 859 | 44.9% | 16.95 | +0.15 [-0.43, 0.54] |
| | 0.5 rule | 0.50 | 486 | 55.8% | 16.54 | -0.26 [-2.30, 1.43] |
| LightGBM | Validation-optimal | 0.32 | 746 | 49.6% | 17.81 | **+1.01 [0.45, 1.46]** |
| | Theoretical | 0.199 | 883 | 44.7% | 17.25 | **+0.45 [0.26, 0.65]** |
| | Theoretical, no extremes | 0.257 | 834 | 46.8% | 17.52 | **+0.72 [0.49, 0.97]** |
| | 0.5 rule | 0.50 | 461 | 58.4% | 16.19 | -0.61 [-2.75, 1.24] |

Bold: interval above zero. [backtest_hit100.md]

**Threshold rules compared.**
- **Theoretical threshold.** It funded 867-903 films, close to funding every film. Its gain was smaller than the
  validation-optimal threshold's but above zero for the regularized logistic regression, Random Forest and LightGBM.
  The validation-optimal threshold earned clearly more than the theoretical one for the regularized logistic
  regression (+0.65 billion, interval 0.34 to 0.98) and LightGBM (+0.56, 0.03 to 0.98).
- **Theoretical threshold without the extreme films.** Its result was close to the validation-optimal one for the
  regularized logistic regression (difference 0.21 billion, interval -0.01 to 0.41) and LightGBM (0.29, -0.19 to
  0.66), but not for Random Forest (0.53, 0.30 to 0.75).
- **The 50% rule.** It funded 461-486 films and had the highest hit rate among funded films (56-59%) and the highest
  portfolio ROI (0.57-0.68). Its total profit did not differ clearly from funding every film for any model (from -0.61
  to +0.80 billion, every interval including zero).

**Prediction quality on the test films.** The models ranked films about equally well (Table 4: AUC 0.681-0.711;
PR-AUC 0.588-0.629). Calibrated Brier scores were 0.218-0.227, against 0.245 for a constant forecast of the training
hit rate. Expected calibration error was 0.065-0.079. [backtest_hit100.md]

### 4.5 Simple funding rules and model against model

**Largest budgets.** Funding only the largest budgets earned less than funding every film at every size tested
(Table 7). The largest 10% of budgets had a higher hit rate (58.7%) than the test films as a whole, but funded only 104
films. Every model's headline policy earned more than the largest-10% and largest-25% rules; against the largest-50%
rule, the regularized logistic regression, Random Forest and LightGBM earned 1.97 to 2.35 billion more (intervals
above zero), while the plain logistic regression's difference included zero.

**Franchise films only.** With the main franchise flag (Section 3.9; 89% of flagged films confirmed as franchise
films), the franchise-only rule funded 224 films with a budget of 18.16 billion dollars, half the budget of funding
every film. It earned 15.98 billion, a difference from funding every film that is not statistically clear (-0.82
billion, interval -3.75 to 1.97), and had the highest portfolio ROI of any rule (0.880).
- **Against the models.** Each model's headline policy earned 0.8 to 2.1 billion dollars more than franchise-only
  across the three cutoffs, but no interval lies above zero.
- **Strict flag.** When both sources had to agree (137 films funded), franchise-only earned 12.32 billion, clearly
  less than funding every film (-4.48 billion, interval -8.56 to -0.77), and every model's headline policy earned
  clearly more (+4.5 to 5.8 billion, every interval above zero).
- **Development years.** On the films of 2011-2015, franchise-only fell 8.74 billion dollars short of funding every
  film (interval -12.12 to -5.56).

**Table 7. Simple funding rules on the test period (s = 0.5).**

| Rule | Films funded | Hit rate among funded | Budget $B | Profit $B | Portfolio ROI | Minus funding every film, $B [95%] |
|---|---|---|---|---|---|---|
| Fund every film | 929 | 42.8% | 36.26 | 16.80 | 0.463 | - |
| Largest 10% budgets | 104 | 58.7% | 19.00 | 11.43 | 0.602 | -5.37 [-8.26, -2.68] |
| Largest 25% budgets | 229 | 52.4% | 27.39 | 14.49 | 0.529 | -2.31 [-3.98, -0.73] |
| Largest 50% budgets | 479 | 42.8% | 33.83 | 15.50 | 0.458 | -1.30 [-2.04, -0.64] |
| Franchise films only (main flag) | 224 | 63% | 18.16 | 15.98 | 0.880 | -0.82 [-3.75, 1.97] |
| Franchise films only (strict flag) | 137 | 65% | 12.07 | 12.32 | 1.021 | -4.48 [-8.56, -0.77] |

[backtest_hit100.md, franchise_baseline.md]

**Model against model.** At the main cutoff, no pair of models' headline policies differed clearly in profit; the
largest difference, regularized logistic regression minus Random Forest, was +0.38 billion (interval -0.09 to 0.98).
At other cutoffs, single pairs did differ:
- at ROI > 0.5, LightGBM earned more than the regularized logistic regression (+0.57 billion, interval 0.17 to 0.95);
- at ROI > 1.5, Random Forest earned more than the regularized logistic regression (+0.83 billion, interval 0.09 to
  1.47).

[backtest_hit100.md, backtest_hit050.md, backtest_hit150.md]

### 4.6 Before and during the COVID years

**Two sub-periods.** Table 8 splits the test period at 2020.
- **2018-2019.** Funding every film earned 15.15 billion dollars. Only the regularized logistic regression's gain was
  clearly above zero (+0.46 billion, interval 0.19 to 0.75). LightGBM's (+0.28) and Random Forest's (+0.05) included
  zero, and the plain logistic regression's point estimate was negative (-0.48).
- **2020-2022.** Funding every film earned only 1.65 billion. Every model's headline policy gained 0.57 to 0.73
  billion, each interval above zero, mainly by declining films that went on to lose money.

**Calibration in the COVID years.** The models' ranking of films held (AUC 0.658-0.695 in 2020-2022, against
0.701-0.730 in 2018-2019), but their calibration did not. Expected calibration error rose from 0.036-0.052 in
2018-2019 to 0.144-0.161 in 2020-2022. The models predicted a mean hit probability of 0.486-0.504, while the
observed hit rate was 0.343.

**Table 8. Headline policies minus funding every film, by sub-period (ROI > 1.0, s = 0.5), $B [95%].**

| | 2018-2019 (509 films) | 2020-2022 (420 films) |
|---|---|---|
| Hit rate | 0.499 | 0.343 |
| Fund every film, profit | 15.15 | 1.65 |
| Plain logistic regression | -0.48 [-2.21, 0.72] | **+0.57 [0.35, 0.80]** |
| Regularized logistic regression | **+0.46 [0.19, 0.75]** | **+0.59 [0.34, 0.84]** |
| Random Forest | +0.05 [-0.50, 0.44] | **+0.62 [0.40, 0.86]** |
| LightGBM | +0.28 [-0.19, 0.65] | **+0.73 [0.52, 0.97]** |
| Largest 25% budgets | **-2.77 [-4.25, -1.45]** | +0.46 [-0.41, 1.21] |
| Expected calibration error (four models) | 0.036-0.052 | 0.144-0.161 |

Bold: interval excludes zero. [backtest_hit100.md]

**Other cutoffs.** The same pattern held at ROI > 0.5 and 1.5. In 2020-2022, every headline policy gained clearly
except Random Forest at 0.5. In 2018-2019, the regularized logistic regression's gain was clearly above zero at every
cutoff (+0.29, +0.46 and +0.19 billion), and LightGBM's only at 0.5. [sensitivity_summary.md]

**Rolling origin.** Moving the whole procedure forward one year at a time did not earn clearly more than the fixed
origin for any model. The differences, rolling minus fixed, were -0.08 (plain logistic regression), -0.04
(regularized logistic regression), -1.51 (Random Forest; interval -3.35 to 0.05) and +0.02 billion (LightGBM).
- Against funding every film, only LightGBM's rolling-origin gain was clearly above zero (+1.03 billion, interval
  0.19 to 1.78).
- The 2022 origin was calibrated on 2020-2021. Its validation-optimal thresholds rose to 0.40-0.52, and it funded too
  few films in the 2022 recovery; Random Forest's rolling policy lost 1.15 billion against funding every film in 2022.
- The rolling origin added nothing at the other cutoffs either.

[backtest_hit100.md, sensitivity_summary.md]

### 4.7 Sensitivity analyses

These analyses were planned after the test period had been read and are reported as sensitivities; the main result
was not changed in response to them (Section 3.11). Table 9 summarizes them.

**Table 9. Headline policy minus funding every film across the sensitivity analyses, $B [95%].**

| Check | Plain logistic regression | Regularized logistic regression | Random Forest | LightGBM |
|---|---|---|---|---|
| Main: ROI > 1.0, s = 0.5 | +0.09 [-1.68, 1.28] | **+1.05 [0.66, 1.45]** | **+0.67 [0.07, 1.13]** | **+1.01 [0.45, 1.46]** |
| Hit = ROI > 0.5 | -0.01 [-1.95, 1.55] | **+0.64 [0.34, 0.94]** | +0.40 [-1.01, 1.53] | **+1.20 [0.73, 1.66]** |
| Hit = ROI > 1.5 | +0.31 [-0.82, 1.01] | **+0.46 [0.27, 0.66]** | **+1.28 [0.56, 1.94]** | +1.15 [-0.25, 2.41] |
| $100k budget floor | +0.28 [-1.44, 1.49] | **+1.10 [0.76, 1.48]** | **+0.80 [0.18, 1.31]** | **+1.01 [0.73, 1.30]** |
| $1M budget floor | +0.31 [-1.38, 1.52] | **+0.87 [0.52, 1.26]** | **+0.80 [0.20, 1.32]** | **+1.01 [0.70, 1.36]** |
| Studio share 0.40-0.60 x 3 cutoffs: combinations with interval above 0 | 1 of 15 | **14 of 15** | 6 of 15 | **13 of 15** |
| Rolling origin, ROI > 1.0 | +0.01 [-2.35, 1.91] | +1.01 [-0.76, 2.44] | -0.83 [-2.77, 0.71] | **+1.03 [0.19, 1.78]** |

Bold: interval above zero. The regularized logistic regression is a lasso at cutoffs 0.5 and 1.0 and a ridge at 1.5.
[sensitivity_summary.md]

**Hit cutoff.** The regularized logistic regression's gain stayed above zero at every cutoff, and LightGBM's at 0.5
and 1.0. At 1.5, LightGBM's gain (+1.15 billion) has an interval that crosses zero (-0.25 to 2.41). This depends on a
grid edge: one more tuning step (feature fraction 1.0) would have been chosen under the tuning rule (cross-validated
log loss 0.62379 against 0.62433) and would have given a similar gain (+0.97 billion) with an interval above zero
(0.41 to 1.42). The difference comes mostly from the validation-optimal threshold (0.36 against 0.22). The reported
result keeps the setting chosen by the rule fixed in advance. [grid_edge_check_hit150.md]

**Studio share.** Gains over funding every film were largest at s = 0.40 (0.9 to 2.3 billion dollars) and generally
shrank as s rose (Figure 7).
- **Headline policies.** Counting the 15 combinations of cutoff and share in which a policy holds (its interval
  against funding every film lies above zero; Section 3.10), the regularized logistic regression held in 14, LightGBM
  in 13, Random Forest in 6 and the plain logistic regression in 1. The regularized logistic regression's one
  exception was ROI > 0.5 at s = 0.45.
- **Theoretical thresholds.** The regularized logistic regression held in all 15 combinations with either theoretical
  threshold. With the plain theoretical threshold, LightGBM held in 13, the plain logistic regression in 7 and Random
  Forest in 5; without the extreme films, in 14, 2 and 9.
- **The 50% rule.** It was clearly better than funding every film in only 4 of the 60 combinations of model, cutoff
  and share, all at s = 0.40. It was clearly worse in 9, all at s = 0.55 or above.
- **Largest budgets.** None of the three budget rules beat funding every film at any share. The largest-50% rule was
  clearly worse at every share; the largest-10% rule at s = 0.45 and above; the largest-25% rule at s = 0.50 and
  above.
- **Franchise films only.** It was clearly better than funding every film at s = 0.40 (+2.96 billion, interval 0.59
  to 5.30) and clearly worse at s = 0.60 (-4.61, interval -8.08 to -1.37).

[share_statement.md, franchise_baseline.md]

**Budget floors.** Rerunning the whole procedure on films with budgets of at least 100,000 dollars (4,891 films) or 1
million dollars (4,468 films) left the gains unchanged or larger (Table 9). At the 1 million floor, g fell to 1.79 and
the theoretical threshold rose to 0.257, the same value as the main analysis gives without the extreme films: the
films with extreme ROI that raise g are small films. [sensitivity_floors.md, sensitivity_summary.md]

**Payoff range.** In hindsight, the best single threshold on the test films would have earned 0.10 to 0.56 billion
dollars more than each model's headline threshold. The headline threshold lay within 0.25 billion of that best for
the regularized logistic regression and LightGBM, but not for Random Forest or the plain logistic regression. This is
a description only: no threshold was chosen from the test films. [sensitivity_summary.md]

### 4.8 What drives the predictions

**Odds ratios.** In the plain logistic regression (per standard deviation for continuous inputs), the strongest
identified associations with a hit were:
- studio experience, odds ratio 1.86 (interval 1.65 to 2.08);
- runtime, 1.58 (1.42 to 1.76);
- budget, 0.57 (0.50 to 0.66), which is 0.80 per doubling of budget;
- no listed production company, 0.24 (0.15 to 0.40);
- drama, 0.68 (0.56 to 0.83);
- Tamil and Korean as the original language, 5.5 and 11.4, with wide intervals (2.1 to 14.1 and 2.2 to 58.7).

Month and season overlap completely, so their coefficients are not identified one by one (Section 3.11). The lasso
kept 68 of the 103 inputs, with similar leading inputs (budget odds ratio 0.82 per doubling).
[interpret_hit100.md, odds_ratios_hit100.csv]

**SHAP values.** In LightGBM, the three most important single inputs were studio experience, budget and runtime.
By group (Figure 8), the cast and director track records had the largest combined contribution (mean absolute SHAP
value 0.31 on the test films), followed by studio (0.28), budget (0.23), country and language (0.18), runtime and other
inputs (0.18), genre (0.14) and release timing (0.05). The ranking of inputs on test and training films agreed closely
(Spearman correlation 0.99). [interpret_hit100.md]

**The shape of the budget effect.** In LightGBM, the effect of budget on the predicted chance of a hit was U-shaped
rather than steadily weakening (Figure 9, Table 10). It was positive for every training film below about 1.7 million
dollars and for every one from about 127 million up, and negative between. Observed hit rates in the training films
showed the same shape, from 0.53 below 1 million to 0.38 from 1 to 10 million and 0.76 at 200 million and above, and
the test films followed the same pattern. All 16 training films with ROI above 50 had budgets below 10 million
dollars, 11 of them below 1 million. The logistic models use a single slope for log budget and cannot show this
shape. These are associations, not causal effects.

**Table 10. Budget bands: observed hit rate and LightGBM's mean SHAP value of budget (ROI > 1.0).**

| Budget band (2022 US$) | Films, training / test | Hit rate, training / test | Mean SHAP of budget, training / test | Training films with ROI > 50 |
|---|---|---|---|---|
| Under $1M | 313 / 79 | 0.53 / 0.52 | +0.61 / +0.80 | 11 |
| $1-10M | 1,046 / 283 | 0.38 / 0.39 | -0.04 / -0.04 | 5 |
| $10-50M | 1,294 / 365 | 0.41 / 0.37 | -0.18 / -0.17 | 0 |
| $50-100M | 401 / 93 | 0.48 / 0.52 | -0.13 / -0.13 | 0 |
| $100-200M | 236 / 67 | 0.64 / 0.54 | +0.21 / +0.25 | 0 |
| $200M and above | 113 / 42 | 0.76 / 0.62 | +0.53 / +0.53 | 0 |

The bands were fixed round values, not chosen from the plot. [interpret_hit100.md]

**Ablation.** Table 11 gives the change when each group of inputs was removed and the models were rebuilt with their
tuned settings.
- **Cast and director track records.** Removing them produced no detectable change in cross-validated log loss, test
  AUC, Brier score or test profit for any model, although SHAP ranks them first as a group.
- **Budget.** Removing budget as an input worsened cross-validated log loss for the regularized logistic regression,
  Random Forest and LightGBM (intervals above zero), but did not lower test profit. The two logistic regressions even
  earned more without it (+0.46 and +0.50 billion, intervals above zero).
- **Release timing.** Removing month, season and holiday window left the fit unchanged. The profit changes were small
  and of opposite sign: -0.22 billion for the regularized logistic regression and +0.23 for Random Forest (both
  intervals excluding zero), with the other two including zero.

**Table 11. Feature-group ablation: change in test profit of the headline policy, reduced minus full model, $B [95%].**

| Group removed | Plain logistic regression | Regularized logistic regression | Random Forest | LightGBM |
|---|---|---|---|---|
| Cast and director track records (30 inputs) | +0.99 [-0.80, 3.03] | -0.08 [-0.33, 0.19] | -0.75 [-1.89, 0.13] | +0.19 [-0.81, 1.08] |
| Budget | **+0.46 [0.16, 0.76]** | **+0.50 [0.21, 0.81]** | +0.01 [-0.17, 0.19] | -0.08 [-0.77, 0.49] |
| Release timing | -0.08 [-0.56, 0.31] | **-0.22 [-0.42, -0.01]** | **+0.23 [0.07, 0.41]** | +0.06 [-0.28, 0.53] |

Bold: interval excludes zero. Budget is removed only as an input; it still sets each film's profit.
[ablation_hit100.md]

**Summary.** No single group of inputs was essential to the profit result.

---

## Figures

Figure files are in `outputs/modeling/figures/`. All captions were checked against the images on 2026-12-14. Figure 8
is the group chart (user, 2026-12-14).

| Figure | File | Draft caption |
|---|---|---|
| 3 | `reliability_hit100.png` | Reliability of the four models on the validation films 2016-2017 (ROI > 1.0): raw and out-of-fold Platt and isotonic probabilities against observed hit rates, ten equal-width bins. |
| 4 | `threshold_profit_hit100.png` | Validation profit (2016-2017, s = 0.5, out-of-fold Platt probabilities) at every decision threshold, by model, with funding every film, the theoretical thresholds, 0.5 and the validation-optimal point marked. |
| 5 | `backtest_profit_diff_hit100.png` | Test profit (2018-2022, s = 0.5, ROI > 1.0) of each policy minus funding every film ($16.80B), with paired 95% bootstrap intervals. |
| 6 | `backtest_by_year_hit100.png` | Profit of funding every film by test year (top) and each model's headline policy minus funding every film by year (bottom). |
| 7 | `sensitivity_share.png` | Headline policy minus funding every film by studio share s, at the three hit cutoffs, with paired 95% intervals. |
| 8 | `shap_groups_hit100.png` | LightGBM (ROI > 1.0): how much each input group moves a film's predicted log-odds of a hit, as the mean absolute sum of the group's SHAP values, for the 929 test films and the 3,403 training films. |
| 9 | `shap_budget_hit100.png` | LightGBM: contribution of budget to the predicted log-odds of a hit, training and test films, budget on a log scale. |

Optional: `ablation_hit100.png` (ablation), `test_profit_curve_hit100.png` (payoff range), and
`outputs/build/figures/included_vs_excluded_coverage.png` (coverage by year; belongs with Section 3.2).

---

## Notes for the authors

- **Overlap with Section 3.2.** The sample counts and the included-versus-excluded comparison stay in 3.2 (Methods
  drafting decision 5; confirmed by the user 2026-12-14, "for now"); 4.1 adds only Table 3 and the test-period
  pattern.
- **Table 3** was computed on 2026-12-14 from the frozen sample (`data/processed/eligible_2005_2022.csv`); its
  fund-every-film profits match the validation and backtest reports (14.76 and 16.80 billion).
- **Carry-overs respected:** the grid-edge caveat at cutoff 1.5 (4.7); the U-shaped budget effect (4.8); the
  franchise flag's accuracy and the strict-flag check (4.5); the 2020-2022 hit rate of 0.343 (4.1, 4.6); "most robust,
  not most profitable" (4.5 reports the pairs where other models earned more; the recommendation itself stays in 5.6);
  g, l and the theoretical thresholds placed next to the validation-optimal ones (4.3).
- **Discussion cross-references.** Done 2026-12-14: the Discussion's source brackets were replaced by references to
  these subsections, and its 2018-2019 calibration error corrected to 0.036-0.052.
- **Length.** The course sets no page limit (user, 2026-12-14), so every table stays in the section.
