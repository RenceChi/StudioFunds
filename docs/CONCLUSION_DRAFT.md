# Conclusion: draft (Phase C, started 2026-12-14)

Draft of Section 6 of the paper. It answers the general objective (2.1), then each research gap (1.1-1.5) and the
specific objectives they cover (2.2), and ends with recommendations.
- **Sources:** every figure is reported in Section 4 (`docs/RESULTS_DRAFT.md`), which names its source file. The
  Conclusion adds no new number.
- **Scope:** test years 2018-2022 (929 films), hit = ROI > 1.0, studio share s = 0.5, validation-optimal threshold,
  unless stated otherwise. Money in 2022 US dollars; intervals are paired 95% bootstrap intervals.
- **Tense:** past tense for what was found, present tense for standing conclusions (Methods drafting decision 1).

**Status:** draft for the authors' review; the wording is not yet approved.

---

## 6. Conclusion

### 6.1 Answer to the general objective

This study set out to develop and test a way of deciding which films to fund, using only information available
before release, and to determine whether it earns more than accuracy-based and rule-based approaches. It does, by a
modest margin.
- **Against funding every film.** On the 929 films released from 2018 to 2022, funding every film would have earned
  16.80 billion dollars. Funding by a regularized logistic regression with a payoff-based threshold earned 1.05
  billion more (interval 0.66 to 1.45), and LightGBM (+1.01) and Random Forest (+0.67) also earned clearly more. The
  plain logistic regression did not (+0.09, interval -1.68 to 1.28).
- **Against the alternatives.** The accuracy-based 50 percent rule did not earn clearly more than funding every film
  for any model, and funding only the largest budgets earned clearly less.
- **Size of the gain.** The gain is about 4-6 percent of portfolio profit. It is real but uncertain, and much of it
  came from the cinema closures of 2020-2022 (Sections 4.4-4.6).

### 6.2 Answers to the research gaps

**Accuracy is measured, but money is not (gap 1.1).** Accuracy did not rank the funding policies. The plain and
regularized logistic regressions ranked films almost equally well (test AUC 0.705 and 0.711), yet their profit
differed by about one billion dollars. The threshold mattered as much as the model: because a hit earned about four
times what a non-hit lost per dollar, the profitable thresholds were about 0.2 to 0.33, not 0.5 (Sections 4.3 and
4.4).

**Information from after release (gap 1.2).** With only pre-release inputs, the models reached a test AUC of about
0.70, and their cross-validated log loss was about 10 percent better than a no-skill forecast. This is the modest
level of signal a studio actually has when it decides, and combined with a payoff-based threshold it was enough to add
profit (Sections 4.2 and 4.4).

**One definition of success, and validation that ignores time (gap 1.3).** All models were tuned, calibrated and
tested in time order. The regularized logistic regression's gain over funding every film held at hit cutoffs of 0.5,
1.0 and 1.5 and at budget floors of 100,000 and 1 million dollars, but which model earned the most changed with the
cutoff (Sections 4.5 and 4.7). The effect of budget was U-shaped, favoring the smallest and the largest films,
rather than steadily weakening as the literature cited in the proposal suggests (Section 4.8).

**Stability over time (gap 1.4).** The models were most useful when the market turned bad. In 2020-2022 every model
gained clearly over funding every film, while in 2018-2019 only the regularized logistic regression did. In the same
years calibration broke down: the models expected about half of the films to be hits when only a third were. Refitting
every year did not help: refitted on the COVID years, the models funded too few films in the 2022 recovery (Section
4.6).

**Decision support tested as a portfolio (gap 1.5).** Simulated as a funding policy and compared with simple
strategies, the models beat funding every film and funding the largest budgets. Against funding franchise films only,
the answer depends on how franchise films are identified: with the main flag no model earned clearly more, and with a
strict flag every model did (Section 4.5).

**What drives the decisions (objective 2.2, sixth bullet).** Studio experience, budget and runtime mattered most.
The track records of the director and lead cast added nothing detectable once those were known, and release timing
mattered little (Section 4.8).

**Changes in the payoff assumptions (objective 2.2, last bullet).** Gains were largest when the studio keeps a smaller
share of the gross and shrank as the share rose. The regularized logistic regression held its advantage over funding
every film in 14 of the 15 combinations of hit cutoff and studio share from 0.40 to 0.60; LightGBM held in 13, Random
Forest in 6 and the plain logistic regression in 1 (Section 4.7).

**Which model (objective 2.2, third bullet).** The regularized logistic regression is the most robust choice, not the
most profitable one. Its gain was the most stable across settings, and it is the simplest of the four models to
explain and run. LightGBM was close behind and earned clearly more at a hit cutoff of 0.5, as did Random Forest at
1.5. The plain logistic regression never reliably beat funding every film, because its probabilities were
overconfident (Sections 4.2, 4.5 and 5.6).

### 6.3 Scope of the conclusions

These conclusions apply to theatrical feature films whose budget and revenue are recorded in TMDB. Only 3.7 percent of
eligible films met that condition, and they are mostly widely seen US and English-language productions (Section 3.2).
The profit figures rest on the payoff assumptions of Section 3.8: the studio keeps a share of worldwide gross, budgets
exclude marketing, declining a film costs nothing, and any number of films can be funded. The limitations are
discussed in Section 5.9.

### 6.4 Recommendations

**For studios.**
- Use a regularized logistic regression as a screen that flags films with a low chance of success, not as a
  replacement for judgment about scripts, talent and strategy.
- Set the funding threshold from the studio's own gains and losses and a recent validation period, not at 50 percent.
- Recheck calibration whenever the market shifts, and check whether recent years are typical before refitting on
  them.

**For future research.**
- Add marketing costs and a fixed slate budget, so that films compete for the same money and portfolio ROI can be
  weighed against total profit.
- Extend the sample to streaming releases and to films outside the main US and English-language market, using more
  complete sources of budget and revenue.
- Repeat the analysis on 2023 and later films once their records are complete, to test the models outside the COVID
  shock.
- Estimate the payoffs robustly, so that a few films with extreme returns do not drive the theoretical threshold.
- Build a franchise indicator validated to a fixed accuracy, and test it as a predictor and as an explanation of the
  high hit rate of the largest budgets.
