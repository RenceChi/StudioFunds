# Discussion: draft points (Phase C, started 2026-12-13)

Draft of the paper's Discussion. It is organized around the five research gaps of the proposal (1.1-1.5) and the
objectives (2.2), so that each gap gets an answer.
- **Paragraphs:** each point gives the claim, the evidence, how to read it, and its caveat. The paragraphs are
  written to be used in the paper.
- **Sources:** each point refers to the Results section (`docs/RESULTS_DRAFT.md`) that reports its figures; the
  source files are named there. (Brackets replaced by Section 4 references on 2026-12-14.)
- **Scope:** all results are for the test years 2018-2022 (929 films), at hit = ROI > 1.0 and studio share s = 0.5,
  unless stated otherwise. Money is in 2022 US dollars. Intervals are paired 95% bootstrap intervals.

**Status:** draft for the authors' review; the wording is not yet approved. The Results section that these points
refer to is drafted in `docs/RESULTS_DRAFT.md` (2026-12-14).

Decisions (user, 2026-12-13):
1. **Numbering:** 4 Results, 5 Discussion, 6 Conclusion.
2. **Limitations:** moved here as 5.9 from Methods 3.12, which keeps a short scope statement.
3. **Model recommendation:** kept in 5.6, worded as "most robust, not most profitable".
4. **Length:** all points kept. The course sets no page limit (user, 2026-12-14), so 5.3 and 5.7 stay separate.

---

## 5. Discussion

### 5.1 Model-based funding beats simple strategies, by a modest and uncertain margin (gap 1.5)

**Gains over funding every film.** Funding every test film would have earned 16.80 billion dollars. Funding by
model earned more for three of the four models:

| Model | Gain over funding every film | 95% interval | Share of 16.80B |
|---|---|---|---|
| Regularized logistic regression | +1.05B | 0.66 to 1.45 | 6% |
| LightGBM | +1.01B | 0.45 to 1.46 | 6% |
| Random Forest | +0.67B | 0.07 to 1.13 | 4% |
| Plain logistic regression | +0.09B | -1.68 to 1.28 | about 0 |

The gain is real but modest. The intervals are wide relative to the gain, and the gain depends on the COVID years
(Section 5.5).

**Funding the largest budgets loses money.** The common intuition that bigger productions are safer bets did not pay.
Funding only the largest 10, 25 or 50 percent of budgets earned 5.37, 2.31 and 1.30 billion dollars less than
funding every film, with every interval below zero, at every cutoff and budget floor tested. Large films have higher
hit rates (59% among the largest 10%), but a rule that funds only them gives up the profit of the many smaller films
that also succeed (Section 4.5, Table 7).

**Funding franchise films only.** The comparison depends on how franchise films are identified.
- **Main flag.** Franchise-only earned about as much as funding every film (15.98 against 16.80 billion; difference
  -0.82, interval -3.75 to 1.97) on half the budget, with the highest portfolio ROI of any policy (0.88). Each model
  earned 0.8 to 2.1 billion dollars more than franchise-only, but none of these differences is statistically clear.
- **Strict flag.** When both sources must agree, franchise-only was clearly worse than funding every film (-4.48
  billion), and every model clearly beat it (by 4.5 to 5.8 billion).
- **Instability.** In the development years 2011-2015, franchise-only fell 8.74 billion dollars short of funding
  every film.

A franchise strategy is therefore unstable across periods and sensitive to its definition, while the models' gain
over funding every film is not (Section 4.5).

**Profit or ROI.** Which policy is "best" depends on the goal. Franchise-only and the 50 percent rule reach the
highest portfolio ROI (0.88 and 0.57-0.68), because they fund fewer, safer films. Total profit was the goal of this
study, and on that measure the payoff-based thresholds win. A studio with a fixed slate budget, where films compete
for the same money, would weigh ROI more heavily (Section 5.9). The framework would then need a budget constraint,
which this study did not model.

### 5.2 Accuracy says little about money (gap 1.1)

**Similar accuracy, different profit.** The four models discriminate hits from non-hits about equally well (test AUC
0.68 to 0.71), yet their profit differs widely.
- **Plain logistic regression.** Its AUC (0.705) is practically the same as the regularized model's (0.711), but its
  gain over funding every film is 0.09 billion dollars against 1.05. It declined two of the most profitable test
  films, *Joker* and *Captain Marvel*. Its probabilities are overconfident (Platt slope 0.84; 0.79-0.84 across
  cutoffs), so a few confident mistakes on very large films outweigh many correct small decisions.
- **Random Forest.** It has the lowest AUC (0.681) yet a positive gain.

This supports the premise of the study: measures that treat every error as equally costly cannot rank funding
policies, because errors on large budgets cost far more than errors on small ones (Elkan, 2001; Verbraken et al.,
2013). See Sections 4.2 and 4.4.

**The threshold matters as much as the model.**
- **The 50 percent rule.** It funded 460 to 490 of 929 films and had the highest hit rate and portfolio ROI. Its
  profit did not differ clearly from funding every film. At higher studio shares it was clearly worse, in 9 of 60
  model and setting combinations, all at s of 0.55 or more.
- **Payoff-based thresholds.** These were far lower, around 0.2 to 0.3, because a hit earns about four times what a
  non-hit loses (g = 2.497 against l = 0.619 per dollar). They funded most films and declined only those with a low
  chance of success.

This is the practical point Erdoğan et al. (2026) raised: classifiers need a threshold set for the decision, not the
default. See Sections 4.3, 4.4 and 4.7.

**Theoretical against validation-optimal threshold.**
- **Validation-optimal earned more.** The threshold chosen on the validation period earned more than the theoretical
  threshold of Equation 6 for the regularized model (+0.65 billion, interval 0.34 to 0.98) and LightGBM (+0.56,
  interval 0.03 to 0.98).
- **Why the theoretical threshold is too low.** It rests on mean payoffs, and the mean gain of hits is pulled up by a
  few films with extreme ROI. Without the 16 training films with ROI above 50, the theoretical threshold rises from
  0.199 to 0.257. For the regularized model and LightGBM its result then moves close to the validation-optimal one
  (differences 0.21 and 0.29 billion, both intervals including zero). For Random Forest it does not (0.53, interval
  0.30 to 0.75).
- **Reading.** The cost-benefit formula points in the right direction, but in a market this skewed its inputs need a
  robust estimate. The empirical threshold, though noisier, was the better guide here (Section 4.4).

### 5.3 Calibration mattered little in normal years and failed under the shock (gaps 1.1 and 1.4)

**Normal years.** Platt scaling was chosen for every model, but it changed the probabilities little: Platt slopes were
1.00-1.05 for the regularized model, Random Forest and LightGBM. Those models' raw probabilities already fitted the
validation years. The exception was the plain logistic regression, whose overconfidence calibration only partly
corrected.

**The COVID years.** In 2020-2022, calibration broke down: the expected calibration error rose to 0.14-0.16, from
0.036-0.052 in 2018-2019. The models predicted a mean hit probability of about 0.50 when the observed hit rate was 0.34.
Their ranking of films held (AUC 0.66-0.70).

**Reading.** In this setting the larger risk to the funding rule is not a badly calibrated model but a market that
moves after calibration. This is the kind of degradation the drift literature warns about (Bayram et al., 2022).
Calibration should be checked again whenever conditions change, rather than treated as fixed once done (Silva Filho
et al., 2023). See Sections 4.2 and 4.6.

### 5.4 What drives the decisions: studio, budget and runtime, not cast (objective 6; gap 1.3)

**Top inputs.** The inputs that mattered most were studio experience, budget and runtime (the top three by SHAP in
LightGBM). The plain logistic regression agrees:
- each standard deviation of studio experience raises the odds of a hit 1.86-fold;
- each standard deviation of runtime raises them 1.58-fold;
- each doubling of budget lowers them to 0.80.

**Cast and director track records add nothing detectable.** Removing them changed neither fit nor profit for any
model, although SHAP ranks them first as a group. They carry the same signal as studio experience and budget, so the
trees use whichever is available. This fits Ravid's (1999) finding that star power does not translate reliably into
returns. It also fits the selection noted in Section 5.9: track records count only earlier films with known money.

**Release timing mattered little.** Removing month, season and holiday window left the fit unchanged, and the profit
changes were small and of opposite sign (Section 4.8, Table 11).

**The budget effect is U-shaped, not steadily weakening.** The proposal cited evidence that the contribution of
budget to ROI weakens at higher spending, beyond roughly 25 million dollars (Erdoğan et al., 2026). This study found
a different shape:
- **In LightGBM.** The budget effect was positive below about 1.7 million dollars and again from about 127 million,
  and negative between.
- **In the raw data.** Hit rates in the training films follow the same U: 0.53 under 1 million, 0.38 from 1 to 10
  million, 0.41 from 10 to 50 million, 0.48 from 50 to 100 million, 0.64 from 100 to 200 million and 0.76 at 200
  million and above.

The two ends probably have different causes:
- **The low end** holds all 16 training films with ROI above 50 and may reflect which very small films have their
  revenue recorded (Section 5.9).
- **The high end** probably reflects franchise and tentpole films. This is untested, because the franchise flag did
  not reach its accuracy bar.

The difference from Erdoğan et al. may also come from the samples: their data end in 2017 and use above-median ROI as
the outcome. The logistic models use one slope for log budget and cannot show this shape, which is one reason the
tree models can exploit budget differently. These are associations, not causal effects (Section 4.8, Table 10).

**Some strong inputs reflect the data, not the market.** Having no listed production company (odds ratio 0.24), and
Korean or Tamil as the original language (odds ratios 11.4 and 5.5, with wide intervals), were among the strongest
signals. They probably reflect which TMDB records are complete, or which non-US films have their money recorded,
rather than anything a studio sees before release. A model trained on a database learns the database's gaps as well
as the market. This is a caution for any study built on TMDB (Sections 4.8 and 5.9).

### 5.5 The gain depends on the COVID years and on the studio's share (gaps 1.3 and 1.4)

**Most of the gain came from 2020-2022.** In those years funding every film earned only 1.65 billion dollars, and
every model's headline policy gained 0.57 to 0.73 billion by declining films that went on to lose money. In
2018-2019, when funding every film earned 15.15 billion, only the regularized logistic regression's gain was clearly
above zero (+0.46 billion). The models proved most useful when the market turned bad, which a studio may value. But
the evidence for a gain in normal years is thin, and it rests on one model (Section 4.6, Table 8).

**Updating the model every year did not help.** The rolling-origin backtest, which refits and recalibrates each
year, did not earn clearly more than the fixed origin for any model, and its point estimates were mostly lower.
Its 2022 origin was calibrated on the COVID years 2020-2021,
chose thresholds of 0.40-0.52 and funded too little in the 2022 recovery. Under an abrupt shock, frequent retraining
can carry the shock forward. This suggests pairing retraining with a check of whether the recent years are typical
(Bayram et al., 2022; Hewamalage et al., 2023). See Section 4.6.

**The studio's share matters as much as the model.** Gains over funding every film were largest at s = 0.40
(0.9-2.3 billion dollars) and shrank as s rose. A higher share turns more marginal films profitable, so declining them
costs more.
- **Regularized logistic regression:** its gain was above zero in 14 of the 15 combinations of hit cutoff (0.5, 1.0,
  1.5) and share (0.40-0.60).
- **LightGBM:** in 13.
- **Random Forest:** in 6.
- **Plain logistic regression:** in 1.

Since s is an assumption from trade press, the conclusion should be stated with its range: the regularized model's
advantage holds across the plausible range of s, and the others' does not, or not everywhere (Section 4.7, Figure 7).

**The definition of a hit.** The conclusion survives changes in the definition of a hit for the regularized model:
its gain is above zero at cutoffs 0.5, 1.0 and 1.5 and at both budget floors. Which model earns the most does change
with the cutoff:
- **At the main cutoff,** no pair of models differs clearly in profit.
- **At 0.5,** LightGBM earned clearly more than the regularized model (+0.57 billion, interval 0.17 to 0.95).
- **At 1.5,** Random Forest did (+0.83 billion, interval 0.09 to 1.47).

**LightGBM at cutoff 1.5.** Its gain at this cutoff (+1.15 billion) has an interval that crosses zero (-0.25 to 2.41).
This depends on a grid edge: one more tuning step would have chosen a setting with a similar gain (+0.97) and an
interval above zero (0.41 to 1.42). The reported result keeps the setting chosen by the rule fixed in advance.
See Section 4.7.

### 5.6 Which model to use (objective 2.2)

**Robustness.** The regularized logistic regression is the most robust choice. Its gain over funding every film stays
above zero at every hit cutoff, both budget floors and almost every studio share, and in 2018-2019 at every cutoff.

**Ease of use.** It is also the simplest of the four models to explain and to run.

**Highest profit.** Most robust is not the same as most profitable. LightGBM was close behind, and at some cutoffs
LightGBM or Random Forest earned more.

**Plain logistic regression.** It never reliably beat funding every film, because its probabilities are overconfident.

**Comparison with earlier studies.** Earlier film studies found Random Forest strong when models were judged mainly
by prediction measures (Donega e Souza et al., 2023; Erdoğan et al., 2026). Tree-based models are also expected to do
well on medium-sized tabular data (Grinsztajn et al., 2022). Judged by profit across settings, however, their
advantage over a well-regularized linear model was small and unstable here. This suggests that the pre-release signal
is modest and mostly simple.

### 5.7 Pre-release prediction is modest, and that is the honest ceiling (gap 1.2)

**Modest accuracy.** Using only information available before release, the models reached a test AUC of about 0.70,
and their cross-validated log loss was about 10 percent better than a no-skill forecast (0.627 against 0.698 at the
main cutoff).

**Why that is not a failure.** Studies that include vote counts or popularity explain returns after the fact rather
than forecast them (Kapoor & Narayanan, 2023; Erdoğan et al., 2026). The modest accuracy here is the level of signal
a studio actually has when it decides. Even so, combined with a payoff-based threshold, that level of signal was
enough to add profit over funding every film.

### 5.8 Practical implications

**How a studio could use this.**
- **Screen, not decide.** Use a regularized logistic regression as a screen that flags films with a low chance of
  success.
- **Choose the threshold from money.** Set the threshold from the studio's own payoffs and a recent validation
  period, not at 50 percent.
- **Recheck calibration.** Check calibration whenever the market shifts.

**What to expect.** The expected gain is a few percent of portfolio profit, with wide uncertainty.

**What the framework does not cover.** It does not replace judgment about scripts, talent or strategy. It does not
cover marketing costs, streaming releases or budget constraints (Section 5.9).

### 5.9 Limitations

**Who the sample represents.** The study is limited to films with available budget and revenue data, which tends to
favor larger productions.
- **The comparison in Section 3.2 confirms this.** The sample over-represents widely seen US and English-language
  films that have a listed production company and longer runtimes.
- **The gap remains among well-known films.** Of films with 100 or more TMDB votes, 38% are included. The excluded
  ones are more often non-US, non-English and recent.
- **The most-voted excluded films** include streaming releases with no box office (such as *Bird Box* and
  *Extraction*) and non-US successes with no recorded budget (such as *Your Name.* and *Miracle in Cell No. 7*).
- **What this means.** The results describe theatrical films whose money is reported. They say little about small,
  non-US, documentary or streaming-only productions.

**Only films that were made.** The data hold only films that were made and released. Projects a studio turned down
never appear, so the backtest asks which released films were worth funding, not which proposals would have been.

**Track records share the same selection.** They count only earlier films with a usable budget and revenue. A
director's or actor's experience is therefore understated when their earlier films lack these figures.

**Data quality.**
- **Study window.** The window ends in 2022 instead of 2024, because the Kaggle snapshot does not update a record
  after it is added (Section 3.2).
- **Falling coverage.** Coverage fell over the period, from 6.5% of eligible films in 2005 to under 2% in 2020-2022.
  The test years therefore rest on a more selected sample than the training years.
- **Label noise.** A check of 50 random films against published sources found the main hit label wrong for 2 or 3
  of them (about 4-6%). The usual cause was TMDB holding only the US gross, which understates ROI. These errors were
  not corrected film by film, because only the checked films could have been corrected.
- **Implausible budgets.** Six films with ROI above 50 have budgets that look implausibly low, but no published
  source contradicts them. They are kept and flagged, and the theoretical threshold is also reported without the
  films with ROI above 50 (Section 3.8).

**Inputs that may reflect data completeness.** Some strong inputs probably reflect which database records are
complete rather than anything a studio could use:
- **No listed production company.** In the training films, the 127 films without one (3.7%) had a hit rate of 0.29
  against 0.45 for the rest, and a median budget of 1.6 million dollars.
- **Korean and Tamil films.** Korean films (38, hit rate 0.71) and Tamil films (51, hit rate 0.82) carry large
  positive coefficients, probably because TMDB records money mostly for their successes.
- **Very small films.** Films with a budget but no revenue are much smaller than the sample (median 0.21 against
  15.1 million 2022 dollars). The high hit rate of very small films in the sample may therefore reflect which of
  them have their revenue recorded.

These explanations have not been tested.

**Money assumptions.**
- Budgets generally exclude marketing costs.
- Revenue reflects worldwide gross rather than studio earnings.
- The payoff model is an assumption rather than a studio's actual accounts. The studio share s rests on trade press
  and differs by market.
- Declining a film is assumed to cost nothing, which ignores development spending and the value of using the money
  elsewhere.
- The rule assumes a studio can fund any number of films. A real studio works within a fixed budget and slate, where
  films compete for the same money.

**The test period.** The test period includes 2020 and 2021, when cinemas were closed for long periods. Most of the
models' gain came from those years, and calibration broke down in them (Sections 5.3 and 5.5). The results may
therefore overstate what the models would gain in years without such a shock.

**Analysis choices.**
- **Shared validation period.** Calibration and threshold selection share the validation period, so the
  validation-optimal threshold may be slightly optimistic. With 673 films it is also uncertain: across the four
  models, its bootstrap range ran from about 0.25 to 0.49. The theoretical threshold, which does not depend on the
  validation period, is reported alongside it.
- **Sensitivity plan written late.** The sensitivity analyses were planned after the test period had been read, and
  they reuse the test films.
- **Uncorrected intervals.** Their intervals are not corrected for multiple comparisons: the studio-share analysis
  alone computes more than 250 paired intervals against funding every film. A few intervals will exclude zero by
  chance, so the conclusions rest on patterns across many settings rather than on any single interval.
- **Grid edges.** Two LightGBM settings remain on the edge of their search grids: feature fraction 0.2 at the main
  cutoff (the grid's spacing allowed no further step) and 0.8 at the 1.5 cutoff (the one allowed extension was
  already used). At 1.5 this decides whether LightGBM's gain is statistically clear (Section 5.5). The reported
  results keep the setting chosen by the rule fixed in advance.
- **Franchise flag.** The flag fell short of the precision required in advance (89% against 95%). The franchise-only
  baseline carries this error, which is why it is repeated with the strict flag (Section 3.9).
- **Associations, not causes.** Odds ratios, SHAP values and the ablation describe associations in this sample, not
  the causal effect of budget, cast or release timing on returns.

These limitations are reported openly, and the sensitivity analysis was designed to show how much they matter.

---

## The Results section (drafted 2026-12-14 in `docs/RESULTS_DRAFT.md`)
The Discussion above refers to results that the paper must first report. Planned contents, all now in the draft:
- **Sample description.** From 3.2.
- **Tuning and calibration outcomes.** The chosen settings, CV log loss, and the Platt choice.
- **Thresholds.** The values held in `docs/METHODS_DRAFT.md`, "Held for the results".
- **The main backtest table.** `backtest_hit100.md`.
- **Baselines and the franchise baseline.** Including 2k's results sentence.
- **Sub-periods and rolling origin.**
- **Sensitivities and the share statement.** `share_statement.md`.
- **Interpretation.** Odds ratios, SHAP, ablation, and 2cc's U-shape sentence.
- **Figures.** `outputs/modeling/figures/` and `outputs/build/figures/`.

## Open points for the authors
None left from the first draft; the four decisions above were made on 2026-12-13. Still open: the wording review (the
course sets no page limit, user 2026-12-14).
