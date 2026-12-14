# Methods: revised draft (Phase C, started 2026-12-13)

Draft rewrite of Section 3 of the proposal, so that it describes what the study actually did. It brings together
entry 1 and rows 2a-2dd of `docs/PAPER_CHANGES.md`. The trace table at the end shows where each row went.
**Status: draft for the authors' review.** The five drafting decisions below were made by the user on 2026-12-13;
the wording itself is not yet approved.

Drafting decisions (user, 2026-12-13):
1. **Tense:** past tense for what the study did ("films were excluded"), present tense for definitions and facts that
   still hold ("ROI is ...", "the sample has ..."). The proposal's "will" is gone.
2. **Code sharing:** code, settings and plans in a public GitHub repository, archived on Zenodo with a DOI at
   submission; no data files, because IMDb's terms forbid republishing. The repository URL and DOI are placeholders
   until the repository exists (setting it up is a separate step).
3. **Tuning grids:** in Appendix A (Table A1); Section 3.6 keeps one sentence.
4. **Outside Section 3:** only Objective 2.2 changes (see "Changes outside Section 3" below). The literature review's
   XGBoost mentions describe other studies and stay; Figure 1's caption is the dataset's name and stays.
5. **Numbers:** the sample counts and the included-vs-excluded comparison stay in 3.2, and the franchise flag's
   accuracy stays in 3.9. The values of g and l and the theoretical thresholds move to the results, next to the
   validation-optimal thresholds (see "Held for the results" below).

Other conventions:
- Equations 1-8 keep their current form and numbers. They are written out once below for checking against the
  proposal's images.
- Table 1 (variables) and Table 2 (data splitting) are rebuilt.
- Section 3.12 holds only the scope; the limitations moved to Discussion 5.9 (`docs/DISCUSSION_DRAFT.md`), decided
  2026-12-13 (user).

---

## 3. Methods

### 3.1 Research design
This study used a quantitative, predictive and decision-analytic design. Machine learning models estimated the
probability that a film earns an acceptable return, and a payoff-based rule converted those probabilities into
funding decisions. The decisions were then evaluated in a time-ordered backtest, so that each model was always tested
on films released after the films it learned from. Each analysis step (tuning, calibration, threshold choice,
backtest and sensitivity analysis) followed a written plan that was fixed before the step was run (Section 3.13).

### 3.2 Data sources and sample

**Sources.**
- **TMDB.** The main source was the Full TMDB Movies Dataset 2024 (Figure 1), a copy of The Movie Database (TMDB).
  It provides budget, revenue, genres, runtime, release date, production companies, production countries and
  original language. It holds no cast or crew.
- **IMDb.** Directors and cast therefore came from the IMDb non-commercial datasets (title.basics, title.crew,
  title.principals and name.basics; Figure 2).
- **Linking.** Each TMDB film was linked to an IMDb title of type "movie" through the IMDb identifier stored in
  TMDB. Where that identifier was missing, films were matched by title, release year and runtime. Links whose
  release years differed by more than one year, or whose IMDb year was missing, were checked by hand.
- **How the study films were linked.** Of the 5,005 study films, 4,962 were linked by identifier, 12 by title, year
  and runtime, and 31 by hand.

**Licenses.** The TMDB dataset is distributed on Kaggle under the ODC Attribution License (ODC-By), with movie data
originally from TMDB (https://www.themoviedb.org). The IMDb datasets are limited to personal and non-commercial use
and may not be republished, so no data files are redistributed with this study. Information courtesy of IMDb
(https://www.imdb.com). Used with permission. The franchise flag (Section 3.9) also used the TMDB API and Wikidata.
This product uses the TMDB API but is not endorsed or certified by TMDB. Franchise links were taken from Wikidata
(https://www.wikidata.org), retrieved 13 December 2026.

**Inflation.** Budget and revenue were adjusted to 2022 US dollars with the Consumer Price Index for All Urban
Consumers (all items, not seasonally adjusted; FRED series CPIAUCNS). Each film's factor is the annual average for
its release year. Budget and revenue are scaled by the same factor, so ROI is unchanged.

**Cleaning rules.** Films with missing or zero budget or revenue, which usually indicate missing data in these
sources, were excluded rather than imputed. Films were also excluded if any of the following held:
- they were not released, or were adult titles;
- they had no link to an IMDb feature film;
- their runtime was under 40 or over 400 minutes (TMDB's runtime was used, or IMDb's where TMDB's was under 40
  minutes);
- their budget or revenue was below 10,000 dollars, a floor that removes figures such as one-dollar budgets;
- they showed signs of placeholder or copied data: budget equal to revenue, the pair of 10,000 and 100,000 dollars,
  or money copied from another film.

Alternate cuts and re-releases were removed by title pattern. Duplicate records of the same film were reduced to
one.

**Researcher exclusions.** 43 records were excluded by a documented researcher decision:
- 28 were rejected at the manual review of uncertain IMDb links (not feature films, duplicate records or
  implausible figures);
- 15 had money contradicted by, or untraceable in, published sources, carried one money figure for two films, or
  were recorded stage or concert performances.

**Checks against published figures.** The films with ROI above 50, plus a random sample of 50 films, were checked
against The Numbers, Box Office Mojo and Wikipedia.
- Records contradicted by these sources were either excluded or, for six films, given the published budget in
  place of TMDB's.
- The source of each corrected figure is recorded. This replaces a wrong figure with a published one; no figure was
  estimated.
- Films with ROI above 50 whose figures could not be contradicted were kept and flagged (24 study films). The flag
  is never a predictor.

**Study window.** The analysis covers films released from 2005 to 2022, not 2024 as planned. The planned check of
recent years for incomplete revenue showed that the Kaggle snapshot does not update a record after it is added, so
recent films keep the figures they had when first entered:
- *Dune: Part Two* (2024) is still listed as in post-production, with zero budget and revenue;
- no 2024 film has more than 7 TMDB votes;
- only 219 films from 2023 have more than 100 votes, against 550 to 800 in earlier years.

Films released before 2005 (4,312, from 1914 on) passed the same rules and were used only to build track records
(Section 3.4).

**Sample.** The file held 1,538,765 records.
1. After 1,407 duplicate records were removed, 18,779 records had a positive budget and revenue.
2. 7,219 of them were dated 2005 to 2022.
3. The rules above left 5,005 films. Most of the other 2,214 fell below the money floors; others had no link to an
   IMDb feature film or ran under 40 minutes. A film can fail several rules.

**Included and excluded films.** To see whom the sample represents, it was compared with every feature film of the
same years that met the study's other rules (released, not adult, an IMDb feature film of 40 to 400 minutes, not an
alternate cut).
- Of these 135,273 films, 5,005 (3.7%) had a usable budget and revenue.
- Most excluded films are little seen: 89% lack both figures, and 5% have 100 or more TMDB votes, against 75% of the
  sample.
- Inclusion rises with visibility, from 0.4% of films with fewer than 10 votes to 83% of those with 1,000 or more.
- Compared with the excluded films, the sample has:
  - more US productions (61% vs 18%) and more English-language films (67% vs 47%);
  - longer runtimes (median 106 vs 90 minutes);
  - far fewer films without a listed production company (3% vs 43%);
  - fewer documentaries (2% vs 24%).
- Coverage fell over the period, from 6.5% of eligible films in 2005 to 1.5-1.8% in 2020-2022.

Vote counts are after-release measures and were used only for this description, never as predictors.

### 3.3 Outcome variable
Return on investment was computed as:

> Equation 1. ROI = (revenue - budget) / budget

A film was labeled a hit when its ROI exceeded a chosen cutoff (strictly greater; a film exactly at the cutoff is
not a hit). To avoid dependence on one arbitrary definition, the analysis was repeated for the cutoffs 0.5, 1.0 and
1.5. Gao et al. (2019) describe a gross of at least twice the reported budget, an ROI of at least 1, as a general
rule of thumb for financial success, so 1.0 served as the main definition and the other cutoffs as sensitivity
checks. If the studio keeps half of the worldwide gross, as assumed in Section 3.8, an ROI of 1.0 is the break-even
point, so the main label and the payoff calculation are consistent.

### 3.4 Features and leakage control

**Predictors.** Only information known when a funding decision is made was used as predictors:
- budget, runtime and genre indicators;
- release month, season and holiday window;
- original language and production country;
- studio experience;
- the prior track records of the director and the top three billed cast members.

Table 1 lists the variables. Variables that exist only after release (revenue, vote average, vote count and
popularity) were excluded, in line with the leakage concerns documented by Kapoor and Narayanan (2023).

**Franchise indicator.** A franchise indicator was not reliably available when the models were built, so it was not
used as a predictor. A flag built later from TMDB collections and Wikidata is used only for the franchise-only
comparison (Section 3.9).

**Track records.**
- **Prior films.** Track records were computed from earlier films with usable money in the cleaned data (the study
  films and the pre-2005 films), counting only films released at least 12 months before the target film. The gap
  reflects that earlier films may not have finished earning when a later film was approved.
- **Measures.** For the director (all credited directors of the film together), each record gives the number of prior films, whether there is any prior film, the
  median ROI of the prior films and the share of them that were hits at each of the three cutoffs.
- **Shrinkage.** A person with few prior films gets a noisy median and hit rate, so both were shrunk toward a
  baseline: (n × own value + 3 × baseline) / (n + 3), where n is the number of prior films. The baseline is the
  median ROI, or the hit rate, of all films in the cleaned data released at least 12 months before the target film.
  It therefore never uses the target film or anything released after the funding decision. A person with no prior
  films takes the baseline.
- **Cast.** Cast records were computed for the top three billed actors and actresses in IMDb title.principals as a
  group (any prior film of any of them), and for each of the three separately. Any listed acting role counts as
  prior experience.

**Studio experience.** Studio experience is the number of prior films of the most experienced listed production
company, under the same 12-month gap. It enters on a log scale, log(1 + count), together with the number of listed
companies.

**Release timing.** The holiday window marks releases in US holiday weeks:
- from the Wednesday before Memorial Day through Memorial Day;
- 28 June to 7 July;
- Thanksgiving week (Thanksgiving ± 3 days);
- 15 December to 3 January.

Seasons are winter (December to February), spring, summer and autumn.

**Preparation.** All preparation rules were learned from the fitting years only, and refit with each model.
- **Countries and languages.** Countries (other than the United States, which has its own flag) and languages with
  at least 30 fitting films have their own indicator; the rest are grouped as "other".
- **Missing values.** These take the fitting median, with a missing-value indicator.
- **Logistic regression.** Budget is logged, month is a set of categories, and continuous inputs are capped at the
  1st and 99th percentiles of the fitting films and standardized. 0/1 inputs stay 0/1. English, January and one
  season serve as reference levels.
- **Tree models.** These use the raw scale, with month as a number.
- **Dropped inputs.** Inputs that were constant in the fitting years were dropped (the TV Movie genre).
- **Class weights.** No class reweighting was used.

**Table 1. Variables used in the study.**

| Group | Variable | Definition |
|---|---|---|
| Money | Budget | Production budget in 2022 US dollars (logged for logistic regression) |
| Film | Runtime | Minutes; TMDB, or IMDb where TMDB's runtime is under 40 minutes |
| Film | Genre | One indicator for each of the 19 TMDB genres (a film can have several); genres-missing flag |
| Release timing | Month, season, holiday window | Release month; season; 1 if released in a US holiday window (see text) |
| Market | Original language | Indicator for each language with at least 30 fitting films; others grouped |
| Market | Production country | US production flag; indicator for each other country with at least 30 fitting films; number of countries |
| Studio | Studio experience | log(1 + prior films of the most experienced listed company), 12-month gap; number of listed companies |
| Director | Track record | Prior films, has-history flag, median prior ROI, prior hit rates at 0.5 / 1.0 / 1.5 (shrunk, 12-month gap) |
| Cast (top three billed, as a group) | Track record | As for the director |
| Each of the top three billed | Track record | As for the director, one set per person |
| Outcomes (never predictors) | ROI, hit labels | Equation 1; hit = ROI above 0.5, 1.0 or 1.5 |
| Sample filters | | Released 2005-2022; budget and revenue at least 10,000 dollars; the rules in Section 3.2 |

### 3.5 Data splitting

**Periods.** The data were split chronologically into training, validation and test periods.
- **Training.** Used to fit the models and to tune their hyperparameters through time-based cross-validation within
  that period (Section 3.6).
- **Validation.** Used only to calibrate probabilities and to choose the decision threshold. With 673 films it is
  too small to also tune four model families without overstating their performance.
- **Test.** Reserved for the final profit evaluation and read once.

**Cutoff years.** The cutoff years were fixed after the data audit, so that each period contains enough films
(Table 2). Chronological testing was preferred because it mirrors how a model would actually be used, and
forecast-evaluation guidance recommends time-respecting partitions such as fixed-origin and rolling-origin evaluation
(Hewamalage et al., 2023).

**COVID years.** The test period includes 2020 and 2021, when cinemas were closed for long periods. Results are
therefore also reported separately for 2018-2019 and 2020-2022 (Section 3.11).

**Table 2. Data splitting.**

| Period | Years | Films | Hit rate (ROI > 1.0) | Use |
|---|---|---|---|---|
| Training | 2005-2015 | 3,403 | 0.445 | Fit models; tune hyperparameters by expanding-window cross-validation (scoring years 2011-2015) |
| Validation | 2016-2017 | 673 | 0.481 | Calibrate probabilities and choose the decision threshold |
| Test | 2018-2022 | 929 | 0.428 | Final profit evaluation, also split into 2018-2019 (509 films) and 2020-2022 (420 films) |
| Rolling origin | test year t | | | Fit on films up to t - 3; calibrate and choose the threshold on t - 2 and t - 1; test on t |
| Track-record pool only | before 2005 | 4,312 | | Prior films for track records; never fitted or scored |

### 3.6 Models and baselines

**Models.** The study compared:
- logistic regression without a penalty, as the interpretable baseline;
- regularized logistic regression;
- Random Forest;
- LightGBM, a gradient boosting model.

Comparing an interpretable baseline with more flexible models follows recent film-profit work in which Random Forest
performed strongly (Donega e Souza et al., 2023; Erdoğan et al., 2026), and tree-based models remain strong on
medium-sized tabular data (Grinsztajn et al., 2022). The naive baselines (funding every film, the largest budgets or
franchise films only) are defined in Section 3.9.

**Tuning by cross-validation.** Hyperparameters were tuned within the training period by expanding-window
cross-validation:
- each fold fitted the model on all earlier training years and scored the next year, with 2011 to 2015 as the five
  scoring years (between 303 and 336 films each);
- the first fold fitted on 2005-2010 (1,804 films).

**Choosing a setting.**
- **Score.** The setting with the lowest mean log loss across the five folds was chosen. Log loss is a proper score,
  suited to a decision that uses the probability itself.
- **Ties.** Settings within 0.0005 of the best were treated as tied and resolved in favor of the simplest.
- **Grids.** The grids were fixed before tuning (Appendix A, Table A1). When a chosen value lay on the edge of its
  grid, that grid could be extended once per cutoff by up to two steps in the same direction.
- **Final fit.** The chosen setting was then refit on the full training period.

**Regularized logistic regression.** It was tuned over ridge, elastic net and lasso penalties.

### 3.7 Probability calibration

**Why calibrate.** Because the funding decision depends on the predicted probability itself, calibration is
essential. For a poorly calibrated classifier, optimal decision thresholds cannot be obtained without extra
optimization (Silva Filho et al., 2023).

**Methods compared.** Probabilities from the training-period model were calibrated on the validation period with
Platt scaling and isotonic regression, the standard post-hoc options reviewed in that survey:
- **Platt scaling** is a logistic regression of the label on the log-odds of the predicted probability.
- **Isotonic regression** was bounded to [0, 1].

**Choosing between them.** Because the validation period is small, the two were compared by cross-fitting within it:
- each calibrator was fitted on four fifths of the period and scored on the remaining fifth, with folds stratified by
  year and hit;
- the pooled out-of-fold Brier score, a proper scoring rule, decided;
- isotonic regression had to win by more than 0.0005, or Platt scaling was kept;
- the chosen method was then refitted on the whole validation period.

**Reporting.** Expected calibration error (ten equal-width bins), which depends on the binning, and reliability plots
are reported alongside.

**Test model.** The model applied to the test period is the training-period fit plus this calibrator. It was not
refit on 2005-2017, because the calibrator was fitted to the training-period model's outputs.

### 3.8 Payoff assumption and decision threshold

**Studio profit.** Revenue in the data is worldwide gross, which is not what the studio keeps. The studio's profit
from a film was therefore modeled as:

> Equation 2. profit = s × revenue - budget

where s is the share of worldwide gross that returns to the studio, known in the industry as rentals.

**The share s.** Industry reporting states that studios get back only about 50 percent of the worldwide box office
total as rentals (The Hollywood Reporter, 2016). It describes a studio's theatrical revenue on one major release as
between 40 and 50 percent of the total box office (The Hollywood Reporter, 2017). The main analysis therefore assumed
s = 0.5, and the sensitivity analysis varied s from 0.4 to 0.6. These sources are trade press rather than
peer-reviewed studies, and the share differs by market, so s is treated as an assumption supported by industry
reporting, not as a measured quantity. Budgets that exclude marketing costs are treated as a limitation
(Section 5.9).

**Break-even.** Profit per dollar of budget is then:

> Equation 3. profit / budget = s × (1 + ROI) - 1

Setting this to zero gives the break-even ROI:

> Equation 4. break-even ROI = 1 / s - 1

So s = 0.5 makes ROI = 1.0 the break-even point and matches the main hit cutoff, while s = 0.4 and s = 0.6 move it to
1.5 and about 0.67, which the cutoffs of 0.5, 1.0 and 1.5 roughly span.

**Payoffs.** Two payoffs were estimated from the training period, both per dollar of budget:
- g, the average profit of films labeled hits;
- l, the average loss of films not labeled hits (the negative of their average profit).

Both are plain means over all 2005-2015 films. A film that is not a hit under a higher cutoff can still be
profitable, so l is only meaningful when those films lose money on average. If they did not, funding every film
would already be the best policy for that cutoff, and this would be reported instead of forcing a threshold. This
case did not arise: g and l were positive at every cutoff and share tested.

**Funding rule.** If the model gives a film a calibrated probability p of being a hit, the expected profit per
dollar of funding it is:

> Equation 5. expected profit per dollar = p × g - (1 - p) × l

Declining a film is assumed to have no direct cash effect. Under these assumptions, a film should be funded when:

> Equation 6. p > l / (g + l)

This follows the general result of cost-sensitive decision theory that the optimal threshold is set by the costs and
benefits of each outcome and need not equal 0.5 (Elkan, 2001). It is consistent with profit-based evaluation in
customer churn prediction (Verbraken et al., 2013).

**Theoretical threshold.** g and l were estimated from the training films at each cutoff and share, and Equation 6
gives the theoretical threshold. Because a few films with very high ROI can dominate a plain mean, a version that
leaves out the training films with ROI above 50 is reported as a sensitivity.

**Validation-optimal threshold.** This is the threshold that maximized realized profit on the validation period.
- **Search.** Thresholds from 0 to 0.99 were searched in steps of 0.01.
- **Probabilities.** The search used the cross-fitted calibrated probabilities, so that no validation film was scored
  by a calibrator fitted to it.
- **Ties.** Tied thresholds were resolved to the middle tied value.
- **Role.** It is the main decision rule.

**Comparisons.** The theoretical thresholds and the conventional 50 percent threshold, the default decision rule
implied by standard classifiers (Elkan, 2001), are reported as comparisons. In every rule, a film is funded when its
calibrated probability exceeds the threshold.

**Uncertain payoffs.** Because the payoff parameters are uncertain, results are also reported across a range of
plausible values (Section 3.11), in the spirit of profit measures that treat costs and benefits as distributions
rather than fixed numbers (Verbraken et al., 2013).

### 3.9 Backtest

**Funding decisions.** On the test period, each film was greenlit or rejected using only information available to
the model. The realized outcomes were then used to compute total profit, portfolio ROI, the number of films funded and
the hit rate among funded films. With F the set of funded films, total profit and portfolio ROI are:

> Equation 7. total profit = Σ over i in F of (s × revenue_i - budget_i)
>
> Equation 8. portfolio ROI = total profit / Σ over i in F of budget_i

**Comparison policies.** Results were compared with the 50 percent rule and three simple policies:
- **Funding every film.**
- **Funding the largest budgets.** A film is funded when its 2022-dollar budget is at or above the 90th, 75th or 50th
  percentile of the budgets of all films released in earlier years (the largest 10, 25 or 50 percent).
- **Funding franchise films only.** A franchise film is a sequel, prequel, spin-off or remake of an earlier released
  feature film, or a film that shares a named film universe with one.

**Identifying franchise films.**
- **Sources.** Franchise films were identified from TMDB collections and from Wikidata links (follows, based on, film
  series, media franchise and fictional universe) to an earlier film. Wikidata supplied only the link. Whether the
  linked film exists as a feature film, and when it was released, came from IMDb and TMDB.
- **Excluded groups.** Eleven Wikidata groups that are studio catalogues or loose thematic sets, not story
  franchises, were excluded before any film was checked.
- **Hand-check.** A hand-check of 250 films against Wikipedia, IMDb and Box Office Mojo found that 89% of flagged
  films are franchise films, below the 95% required in advance. No franchise film among the 100 largest test-period
  budgets was missed.
- **Reporting.** The baseline is reported with this accuracy. It is repeated with a strict flag that requires both
  sources to agree: all 30 checked films were correct, but it missed 13 franchise films among the 50 largest
  test-period budgets.

**Rolling origin.** The main backtest uses a fixed origin. In a rolling-origin version, the full procedure (model
fit, calibration and threshold choice) was repeated for each test year:
- fitting used all films up to three years earlier;
- calibration and the threshold used the two preceding years;
- the hyperparameters stayed at their tuned values.

The 2018 origin equals the main design. The fixed-origin backtest remains the main result.

### 3.10 Evaluation and statistical testing
- **Predictive performance.** AUC, PR-AUC, the Brier score, log loss and expected calibration error.
- **Business performance.** Total profit, portfolio ROI, the number of films funded and the hit rate among funded
  films.
- **Intervals.** Key metrics are given with 95% percentile intervals from 2,000 bootstrap resamples of the test films.
- **Comparisons.** Differences between models or policies were tested with paired bootstrap comparisons of profit,
  which apply the same resamples to both policies.
- **When a policy "holds".** A policy is said to beat funding every film at a given share s when the paired 95%
  interval of its profit minus that of funding every film lies above zero.

### 3.11 Interpretation and robustness

**What drives decisions.**
- **Odds ratios.** Taken from the plain logistic regression, with Wald intervals. Month and season overlap
  completely, so their coefficients are not identified one by one and are not interpreted separately. The lasso
  coefficients are shown without intervals.
- **SHAP values.** Computed for LightGBM on the test and training films (Lundberg & Lee, 2017).

**Feature-group ablation.**
- **Groups.** It measured the contribution of three groups of inputs: cast and director track records, budget, and
  release timing (month, season and holiday window).
- **Procedure.** Each group was removed from the predictors and the models were rebuilt with their tuned settings
  unchanged, so that only the inputs differed from the full model. The comparison covers both cross-validated fit and
  test profit.
- **Motivation.** The cast ablation is motivated by evidence that star power and budget do not straightforwardly
  translate into returns (Ravid, 1999). The budget ablation is motivated by recent evidence that the contribution of
  budget to ROI weakens at higher spending levels (Erdoğan et al., 2026).

**Sensitivity analyses.**
- **Hit cutoff.** At 0.5 and 1.5, the full procedure was rerun: tuning with the same grids and rules, refit,
  calibration, thresholds and backtest.
- **Studio share.** s from 0.40 to 0.60 in steps of 0.05, for each cutoff. The models and calibrators were reused,
  and the payoffs and thresholds recomputed.
- **Payoff range.** Test profit at every threshold, shown as a description.
- **Budget floors.** Floors of 100,000 and 1,000,000 dollars, with the full procedure on each reduced sample and the
  tuned settings unchanged.

**Drift.** Performance in 2018-2019 was compared with 2020-2022 as a drift analysis, in line with the concept drift
literature (Bayram et al., 2022). The rolling-origin backtest (Section 3.9) is a second check.

**Order of the plans.** The sensitivity plan was written after the main backtest had read the test period. Every
result above is therefore reported as a sensitivity, and the main analysis was not changed in response to any of
them.

### 3.12 Scope
The study covers theatrical feature films released from 2005 to 2022 whose budget and revenue are recorded in TMDB.
It evaluates funding decisions under the payoff assumptions of Section 3.8: the studio keeps a share s of worldwide
gross, budgets exclude marketing costs, and declining a film costs nothing. Its limitations, several of which depend
on the results, are discussed in Section 5.9.

### 3.13 Tools and reproducibility
**Software.** The analysis used Python 3.13.2 with pandas 2.3.2, NumPy 2.2.4, scikit-learn 1.9.0, LightGBM 4.7.0,
SHAP 0.54.1 and Matplotlib 3.10.1, with random seed 42.

**Reproducibility controls.** The modeling data were frozen and checked by file hash. Each analysis plan (tuning,
calibration, threshold, backtest, sensitivity, franchise flag and the included-versus-excluded comparison) was written
before its analysis was run, and any later change was logged with its date.

**Code sharing.** The code, settings and analysis plans are available at [GitHub repository URL] and archived at
Zenodo ([DOI]). No data files are included, because the IMDb terms of use do not allow the data to be republished;
the repository explains how to download the same TMDB, IMDb and CPI files.

*[Placeholders until the repository exists. Leave out of it: the data folder, the TMDB API key and any output file
that lists IMDb names.]*

---

## Appendix A. Tuning grids

**Table A1. Hyperparameter grids (fixed before tuning; values added by the one allowed extension in brackets).**

| Model | Fixed settings | Tuned (grid) | "Simpler" in a tie |
|---|---|---|---|
| Logistic regression | No penalty | (none) | |
| Regularized logistic regression | saga solver | Inverse penalty C: 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10; mix: ridge, elastic net (0.5), lasso | Smaller C |
| Random Forest | 1,000 trees, Gini, full depth | Features per split: square root, 0.2, 0.33, 0.5 [0.67, 0.83]; minimum leaf size: 1, 5, 10, 20, 40 | Larger leaves, then fewer features |
| LightGBM | Learning rate 0.02, row subsampling 0.8 | Leaves: [3,] 7, 15, 31; minimum child samples: [1, 2, 5, 10,] 20, 50, 100; feature fraction: [0.2,] 0.5, 0.8; L2 penalty: 0, 10; trees: 100, 200, 300, 400, 600, 800, 1,000, 1,500, 2,000 | Fewer trees, fewer leaves, larger child samples, larger penalty |

Note to Table A1: the extension added different values at each cutoff. At ROI > 1.0 it added Random Forest feature
shares 0.67 and 0.83, three leaves, child samples 10 and 5, and feature fraction 0.2. The ROI > 0.5 and ROI > 1.5
runs started from that grid and added child samples 2 and 1.

---

## Changes outside Section 3

**Objective 2.2 (third bullet).** Current:
> "To compare a simple prediction model (logistic regression, with and without regularization) with more advanced
> models (Random Forest and gradient boosting, using LightGBM or XGBoost) on how well they identify hits and how
> trustworthy their predicted probabilities are."

Proposed:
> "To compare a simple prediction model (logistic regression, with and without regularization) with more advanced
> models (Random Forest and gradient boosting, using LightGBM) on how well they identify hits and how trustworthy
> their predicted probabilities are."

Checked and unchanged: the introduction and objectives give no study years; the literature review's XGBoost mentions
describe other studies; Figure 1's caption is the dataset's name ("Full TMDB Movies Dataset 2024").

## Held for the results
Moved out of 3.8 by decision 5, to be placed next to the validation-optimal thresholds:
- At ROI > 1.0 and s = 0.5: g = 2.497, l = 0.619, theoretical threshold 0.199.
- Without the 16 training films with ROI above 50: theoretical threshold 0.257 (g = 1.792).
- Validation-optimal thresholds (ROI > 1.0, s = 0.5): plain logistic regression 0.27, regularized 0.30, Random
  Forest 0.33, LightGBM 0.32 (`outputs/modeling/thresholds_hit100.json`).

---

## Trace: where each change-log row went

| Row | Section in this draft | Notes |
|---|---|---|
| Entry 1 | 3.5, 3.6, 3.7, 3.8, 5.9 | Fold table corrected to the frozen data (first fold 1,804 films; scoring years 303-336 films) |
| 2a | 3.2 (study window), 5.9 | |
| 2b | 3.5, Table 2 | |
| 2c | 3.5 (COVID paragraph), 3.11 (drift), 5.9 (test period) | 5.9 uses the backtest figures (2020-2022 hit rate 0.343; 2c's "about 0.30" was from an earlier build) |
| 2d | 3.4 (holiday window) | Memorial Day week written as "Wednesday before through Memorial Day", as coded |
| 2e | 3.4 (track records) | |
| 2f | 3.4 (studio experience) | Raw count dropped from the models; only its log enters |
| 2g, 2r | 3.2 (cleaning rules, sample flow) | |
| 2h | 3.2 (checks against published figures) | |
| 2i | 5.9 (data quality) | |
| 2j | 3.4 (franchise indicator) | Wording updated: the flag now combines TMDB collections and Wikidata |
| 2k | 3.9 (franchise, budgets) | The results sentence of 2k belongs in the results |
| 2l | 3.7 | |
| 2m, 2w | 3.8 | g, l and threshold values held for the results (decision 5) |
| 2n | 3.9 (rolling origin), Table 2 | |
| 2o | 3.11 | |
| 2p | 3.2 (sources) | Link counts added (4,962 / 12 / 31) |
| 2q | 3.2 (inflation) | |
| 2s | 3.2 (licenses) | |
| 2t | 3.4, Table 1 | Rebuilt by group, not one row per input |
| 2u | 3.4 (preparation) | |
| 2v | 3.6, Appendix A, Changes outside Section 3 | Objective 2.2 now says "LightGBM" |
| 2x | 3.10 | Adds the "holds" rule (CLAUDE.md, decided 2026-12-13) |
| 2y | 3.11, Table 2 | |
| 2z, 2bb | 3.12 (scope sentence), 5.9 | |
| 2cc | 3.11 (motivation), 5.9 (very small films) | The U-shape sentence belongs in the results |
| 2ee (new) | 3.12 (scope sentence), 5.9 | Four limitations not logged before: only films that were made; track records share the selection; declining costs nothing; no budget or slate limit |
| 2aa | 3.13 | |
| 2dd | 3.2 (included and excluded films) | |

## Open points for the authors
None left from the first draft: the five decisions above were made on 2026-12-13. Still open: the wording review
itself, and the repository URL and DOI for 3.13.
