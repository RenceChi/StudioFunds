# Session log

## 2026-12-08
**Done**
- Searched the machine for TMDB data. Found only the 2019 TMDB 5000 files (`Downloads\tmdb_5000_*.csv`, 4,803 films) and earlier merges (`cleaned_movie_data.xlsx`, `Csv Merge\merged_all_movies.csv`). All still contain leaky columns (vote_average, vote_count, popularity, score, votes) and none match the paper's dataset.
- Reviewed the user's 6-phase plan against the proposal PDF. Corrections: keep revenue for labels and profit (only exclude it from predictors); same-year deflation leaves ROI unchanged; the paper's sensitivities, ECE, bootstrap, rolling-origin backtest and included/excluded comparison were missing from the plan.
- OneDrive folder refused all writes (OneDrive client not running, placeholder folder). User moved the project to `C:\StudioFunds`.
- Created `CLAUDE.md`, `DEVELOPMENT.md`, `.gitignore`, `src/00_acquire.py`, `src/00b_inspect.py`.

**Decisions**
- Download both Kaggle TMDB 2024 and IMDb files. IMDb is required for director and cast.
- Data stays inside the project folder (`data/`).
- Split years decided after the audit.
- Franchise flag deferred (later via title patterns). Validation-set usage still open.

- Downloaded TMDB_movie_dataset_v11.csv (1,538,765 rows, 677 MB) and 4 IMDb files (~1.4 GB). Manifest with sha256 in `data/raw/MANIFEST.json`. pyarrow installed.
- Inspection (`outputs/acquisition_report.md`): no cast/crew columns, so the IMDb join is required. 8,466 films with budget>0 and revenue>0 for 2005-2024 (313-628 per year). imdb_id present for 73.3% of them, and only 65.2% match an IMDb movie. Coverage falls sharply after 2019 (2024: 84 of 619; 2023: 190 of 628).

- User chose option A (title+year fallback for missing imdb_id). Wrote and ran `src/01_audit.py` -> `outputs/audit_report.md`, `data/interim/audit_films.parquet`.
- Result: 6,090 candidate films (Released, non-adult, runtime>=40, budget>0, revenue>0, 2005-2024). Linked to IMDb 90.6% (direct 5,422, fallback only 93, ambiguous 5, unmatched 570). Fallback recovered few films; 2024 stays at 27% linked.
- The earlier 8,466 count shrank mainly because of the runtime>=40 filter: 2,315 films have runtime missing or <40 in TMDB (2024: 496 of 619). Fixing this by filling runtime from IMDb is proposed, not applied.

**Next**
- Decide runtime handling, then approve split years (working proposal: train 3,769 / validation 798 / test 1,523 candidates), then step 2 (clean + CPI).

## 2026-12-10
**Done**
- Checked the user's report that 2024 is missing. Confirmed: Dune: Part Two (TMDB 693134) is "Post Production" with budget, revenue and runtime 0. The most-voted 2024 film has 7 votes. Only 219 films from 2023 have more than 100 votes, against 550-800 for 2015-2022. Old records are not refreshed: 2023 blockbusters show late-2023 values (Barbie 5,074 votes, Oppenheimer $933.7M). The 93 audit "candidates" for 2024 were junk (median budget $500).
- Could not reproduce the user's split counts (3,363 / 660 / 1,003, with 103 from 2023+) under any filter tried. The source of those numbers is still unknown.
- Updated `src/01_audit.py` and re-ran it. The report adds sections on data freshness, the exclusion funnel, extreme ROI and the $1M sensitivity check. The parquet adds `runtime_imdb`, `runtime_final`, `runtime_source` and `budget_lt_1m`. The CSV view was re-exported.
- Result: 5,304 films, 96.7% linked to IMDb. Split: train 3,566 / validation 717 / test 1,021. The IMDb runtime fill recovered 46 films. The other 139 dropped at the runtime step are junk (video games, alternate cuts, fan edits).

**Decisions**
- The study window ends at 2022. This departs from paper 3.2 and goes in the limitations.
- Plausibility rule: budget and revenue must both be at least $10k. A $1M budget floor is the sensitivity check.
- Runtime is filled from IMDb when TMDB's is missing or under 40 minutes.

**Found for step 2**
- Duplicate films: 3 IMDb ids appear twice. Alternate-cut entries ("Extended Edition" and similar) carry the original film's money. 44 films have ROI > 50.

**Next**
- The user approves the split years. Then step 2: dedupe, remove alternate cuts, adjust for inflation.

### Later on 2026-12-10: split approved, step 2 done
- The user approved the split: train 2005-2015, validation 2016-2017, test 2018-2022.
- Moved the shared loaders and rules into `src/common.py`. `01_audit.py` now uses them, and its re-run report is byte-identical to the previous one.
- Added `src/00c_fetch_cpi.py`. It fetched FRED CPIAUCNS (1913 to Oct 2026), and its entry is in the manifest. Annual averages match the BLS figures (2022 = 292.655). `00_acquire.py`'s manifest now labels the cpi/ source correctly.
- Wrote and ran `src/02_clean.py`, producing `films_clean.parquet` (9,721 films) and `outputs/clean_report.md`. Study sample: 5,289 films (train 3,555 / validation 715 / test 1,019). Pre-2005 pool: 4,432 films (4,366 linked). The sample is 15 films smaller than the audit's 5,304 because of alternate cuts and duplicates.
- Reviewed the removal lists by hand. Fixed false positives (Cremaster 3 matched "remaster"; the IMAX documentary). Added a rule for copied money (John Wick Titans of Cult Edition, Star Wars 4K77, Hot Tub Time Machine 2).
- Verified: unique ids, years up to 2022, money ≥ $10k, runtime ≥ 40, correct CPI factors, ROI the same in real and nominal terms, no leaky columns.

**Next**
- Step 3: join IMDb credits (director from title.crew, top-billed cast from title.principals) for the linked films, including the pre-2005 pool.
- Confirm with the user whether a hit is ROI > cutoff (paper wording) or ≥ cutoff.

## 2026-12-11
**Done**
- Compared the partner's cleaned dataset (`Downloads\film_roi`, `build_dataset.py`, 4,935 films) with our step 2 sample (5,289). Same TMDB file (same SHA-256). 4,885 films are in both, and for all of them budget, revenue, ROI, date, runtime and hit label match exactly.
- 404 films are only in ours: 239 have budgets under $100k (the partner's floor), and the other 165 are mostly junk the partner's rules catch: no IMDb match, IMDb type not a movie (games, TV series, videos), runtime 999 placeholders, budget = revenue.
- 50 films are only in theirs: 47 have revenue between $1k and $10k (below our floor). The other 3 are films whose money was copied from another film, which our dedupe removed (Hot Tub Time Machine 2, The Exam, Chapiteau Show Part 2).

**Next**
- Decide whether to add the partner's rules to step 2: IMDb titleType = movie (or require an IMDb link), a runtime cap, and dropping films where budget = revenue.
- Agree on the floors, the CPI base year, the holiday window and the manual exclusions with the partner.

### Later on 2026-12-11: merged pipeline
**Decisions (user):** budget floor $10k, revenue floor $10k, CPI base 2022, holiday window = US holiday weeks, keep Lost in Thailand. The partner's `build_dataset.py` becomes the base of the single pipeline.
**Done**
- Wrote `src/02_build_dataset.py` from the partner's script. Changes: the floors above, FRED CPI with base 2022, IMDb runtime used when TMDB's is under 40, alternate cuts dropped (`ALT_CUT`, now in `common.py`), one record kept when several TMDB records share an IMDb title, and films with copied money dropped (the copy is the film whose title contains the other's, so a manual match no longer protects a copy). Manual files are in `config/`. Tables go to `data/processed/`, reports to `outputs/build/`.
- Result: 5,025 films (train 3,412 / validation 677 / test 936); all 9 checks pass. Compared with our old sample, 264 films are dropped (junk, copies, 2 manual exclusions) and none added. Compared with the partner's sample, 140 films are added (136 with budgets of $10k-$100k) and 50 dropped (47 with revenue under $10k, 3 copies). Shared films have identical values; track records differ because the pool of films behind them differs.
- Fixed one bug during review: The Exam was kept because its manual match outranked Exam (2009).
**Next**
- Track-record choices: mean ROI is skewed (top director average 525), studio count runs 0-1,221, and 47% of films have no director history.
- Step 6 decisions (user): median ROI for track records; shrink toward a baseline of all films released at least 12 months earlier (K = 3) with a has_history flag; studio experience = the most experienced listed company (`studio_max_prior`, plus a log version) and `n_companies`. Implemented and re-run: 5,025 films, 63 predictors, all 10 checks pass (the director brute-force check now also recomputes the shrunk median). No blanks in the track-record features; `studio_max_prior` is blank for the 170 films that list no company.
- Training-period Spearman correlation with hit: studio_max_prior_log 0.18, director_med_roi 0.13, cast_med_roi 0.13, n_companies -0.01.
- Watch: a director with 1 prior film that had an extreme ROI still gets a large value (top: 132, from 525). Consider log(1+ROI) or a cap when modeling.
**Next:** modeling setup. The validation-set usage decision is still open, and LightGBM/XGBoost/SHAP are not installed.

### Later on 2026-12-11: Phase A verification
- Wrote `tests/verify_phase_a.py`, which re-checks steps 0-6 against the raw files without importing the pipeline. Report: `outputs/verification/phase_a_verification.md`. Runtime about 2 minutes.
- Result on the 12:07 build (5,025 films; train 3,412 / validation 677 / test 936): 71 PASS, 1 FAIL, 12 notes.
- Passed: raw SHA-256s match the manifest; CPI matches BLS; all locked rules hold for every film (window, floors, runtime, IMDb movie link, budget != revenue, manual matches and exclusions, alternate cuts, dedupe); no film lost or altered versus raw TMDB (1,538,765 = 5,025 eligible + 1,533,740 excluded); directors and top-3 cast equal IMDb for all 11,578 linked films; all 31 track-record columns recomputed for all 5,025 films with 0 differences and a minimum 365-day gap; labels and CPI correct; no leaky predictors (best single-feature train AUC 0.60).
- FAIL: The Book of Mormon (TMDB 1814199) is the Broadway musical ($9M / $905M, ROI 99.6, in train). Its IMDb link (tt2058092) has no year, so the year-mismatch rule never ran.
- Data-quality notes: 19 Iranian films with exactly $10k / $100k (placeholder pattern); Seediq Bale Parts 1 and 2 share one money figure; 26 films have ROI exactly 1.0 (> vs >= matters only for these); 39 would-be study films wait in manual review.
- CLAUDE.md split counts (3,555 / 715 / 1,019) are out of date.

**Next**
- User to decide: exclude The Book of Mormon and send missing-IMDb-year matches to review; treat the $10k / $100k pattern and Seediq Bale; > vs >=; the 39 ambiguous matches; keep or drop sequel_title_rule.

### Later on 2026-12-11: fixes from the verification applied
- User approved: exclude The Book of Mormon (added to `config/manual_exclusions.csv`); send IMDb links whose title has no year to manual review; drop the $10,000 / $100,000 placeholder money pair. Both rules added to `src/02_build_dataset.py`.
- The placeholder rule is applied to the whole table, so it also removes 3 pre-2005 Iranian films from the track-record pool (same rules for sample and pool).
- Rebuild: 5,005 films (train 3,402 / validation 673 / test 930) = 5,025 - 19 placeholders - The Book of Mormon. Manual review grew 370 -> 410; the 39 extra no-year cases were all already excluded for other reasons.
- Verifier gained 3 checks; rerun gives 75 PASS, 0 FAIL, 12 notes. Pipeline's built-in checks also pass.

**Next (still open for Phase A)**
- Seediq Bale Parts 1 and 2 (one combined money figure), the 40 would-be study films in manual review, > vs >= for hits, keep or drop sequel_title_rule, spot-check against The Numbers / Box Office Mojo.

## 2026-12-12: validation-set usage decided
- User chose option B: hyperparameters are tuned by expanding-window CV inside 2005-2015 (scoring years 2011-2015: 320 / 304 / 336 / 330 / 311 films; first fold fits on 2005-2010, 1,801 films; mean log loss), then each model is refit on 2005-2015. 2016-2017 (673 films) is kept only for calibration and the threshold.
- Calibration: Platt vs isotonic, chosen by 5-fold cross-fitting inside 2016-2017, then refit on all 673. Test model = 2005-2015 fit + 2016-2017 calibrator (no refit on 2005-2017).
- This departs from paper 3.5-3.7. New `docs/PAPER_CHANGES.md` holds the proposed text changes (3.5, 3.6, 3.7, 3.8, 3.12), plus a checklist of earlier decisions that also need paper text (2005-2022 window, Table 2 split, COVID years, holiday window, track-record shrinkage, studio experience, cleaning floors).
- CLAUDE.md: decision moved to Locked decisions; new convention to log every departure from the paper in `docs/PAPER_CHANGES.md`.

**Next:** close the Phase A open items (Seediq Bale, 40 manual-review films, > vs >=, sequel_title_rule, spot-check), then Phase B.

### Later on 2026-12-12: spot-check of the 32 films with ROI > 50
- Checked TMDB budget and revenue against The Numbers, Box Office Mojo, Wikipedia and national box office sources. Report: `outputs/verification/spot_check_roi50.md`, per-film detail and sources in `spot_check_roi50.csv`.
- Result: 13 match, 1 minor difference (Catfish), 6 with a clearly wrong budget (Paranormal Activity, One Cut of the Dead, Secret Superstar, Dragon Ball Super: Broly, The Farewell, Mary Kom), 1 with a disputed budget (Lost in Thailand), 6 with an implausible budget that no source confirms (The Mistress, Keeping Mum, The Villainess, Tunnel, Me Against You, Pietà), 1 with wrong revenue (Khaltoor: $100M on TMDB vs about $1M), 4 unverifiable with placeholder-like round numbers (DeMonD, Semen Demon, Booye Gandom, I'm His Wife).
- Revenue is reliable; TMDB budgets for non-US films are often understated. No hit label at 1.0 changes for a film with a sourced corrected budget.
- Nothing changed in the data yet.

**Next:** user decides: exclude the 5 wrong or unverifiable films; correct or exclude the 6 sourced-budget films; keep flagged or exclude the 7 unsourced ones. Then the random-50 spot-check to measure the general error rate.

### Later on 2026-12-12: spot-check decisions applied, rebuild, random-50 check
- Applied (user approved): 5 more manual exclusions (Khaltoor, DeMonD the movie, Semen Demon, Booye Gandom, I'm His Wife) in `config/manual_exclusions.csv`. New `config/budget_corrections.csv`: 6 budgets replaced by a published figure with source and URL (Paranormal Activity $450k, One Cut of the Dead $25k, Secret Superstar $2.3M, Dragon Ball Super: Broly $8.5M, The Farewell $3M, Mary Kom $6.226M from INR 38 crore). Lost in Thailand and the 6 unsourced films kept.
- Pipeline: corrections applied right after the TMDB load (before every rule), with a stop if the raw budget no longer matches. New columns `budget_tmdb_original` and `budget_source` (master), plus `budget_source` and `extreme_roi` (ROI > 50) as identifier columns in the eligible table. The merged pipeline had no `extreme_roi` column before; it is now added, never a predictor.
- Rebuild: 5,000 films (train 3,399 / validation 673 / test 928). Corrected ROIs: Paranormal Activity 429, One Cut 1,103, Secret Superstar 58.7, Broly 13.7, The Farewell 6.7, Mary Kom 1.50 (hit at 1.0, not at 1.5). 24 films have `extreme_roi` = 1.
- Verifier gained 6 checks (budget corrections applied and sourced, raw fidelity except corrections, all manual exclusions out of the sample and pool, the 7 kept films flagged, extreme_roi definition). Result: 81 PASS, 0 FAIL, 12 notes.
- Random-50 spot-check (`outputs/verification/spot_check_random50.md`): 34 match, 9 differ without any label change, main hit label wrong for Marry Me and Aquarius (plus maybe 71: Into the Fire), 0.5-cutoff label wrong for Wish Upon and Ramaiya Vastavaiya. 1 is not a film (Madea on the Run - The Play, a stage recording) and 1 is unverifiable (Mexican Bloodbath). The usual error in typical films is TMDB holding only US revenue.
- PAPER_CHANGES.md: entries 2h (spot-check and corrections, 3.2) and 2i (label noise, 3.12).

**Next:** user decides on Madea on the Run - The Play (exclude; search for other stage recordings) and Mexican Bloodbath. Then the remaining Phase A items: Seediq Bale, the 40 manual-review films, > vs >=, sequel_title_rule.

### Later on 2026-12-12: random-50 follow-up (step 1)
- Excluded (user approved): Tyler Perry's Madea on the Run - The Play (436288, recorded stage play) and Mexican Bloodbath (72236, no source, round figures).
- Title search for stage or concert recordings across the sample and history pool ("the play", live, musical, concert, broadway, opera, tour, Tyler Perry, ...), plus Music+Documentary films. Theatrical concert films (Hannah Montana, U2 3D, Glee, This Is It, Justin Bieber, Katy Perry, One Direction) are real cinema releases and stay. Found 3 non-theatrical recordings, NOT yet excluded:
  - Carrie The Musical (1403949, 2012, $50k / $1.5M): no 2012 film exists, only the off-Broadway cast album and an NYPL archive tape.
  - Peter Gabriel - Live In Athens 1987 (225519, 2013, $100k / $1M): 2013 concert DVD/Blu-ray release.
  - Dream Theater: Images And Words - Live In Tokyo (35678, 1993, history pool only, $100k / $1M): concert video.
- Also noticed (not stage recordings): The Rise Of Serio, Gansterism Part 3, Billy Yeager The Ineffable Enigma carry small round budgets with large revenues. Worth a look later.
- Rebuild: 4,998 films (train 3,398 / validation 672 / test 928). Built-in checks pass; verifier 81 PASS, 0 FAIL.

**Next:** user decides on the 3 recordings. Step 2 (Seediq Bale, > vs >=, sequel_title_rule, 40 manual reviews) when the user chooses.

### Later on 2026-12-12: step 2 (closing Phase A items)
- Seediq Bale Parts 1 and 2 (98344, 313230) excluded: one combined money figure.
- Hit rule changed to ROI > cutoff (paper 3.3 "exceeds"), in the labels and in the track-record hit rates; verifier updated the same way. 25 films sit exactly at ROI 1.0 (7 at 0.5, 3 at 1.5).
- `sequel_title_rule` removed from the predictors (kept in master_films). Verifier note turned into a check.
- Rebuild: 4,996 films (train 3,396 / validation 672 / test 928). Hit rate at 1.0: 0.446 / 0.482 / 0.428 (was 0.451 / 0.495 / 0.430). Verifier 82 PASS, 0 FAIL, 11 notes.
- Manual review first pass: `outputs/build/manual_review_proposal.csv`. 10 accept, including 2 corrected IMDb ids found by title search (Chithiram Pesuthadi tt2325589, Posle zhizni tt2381275). 1 unsure (One Hundred Days, a band tour documentary). 29 reject: 4 duplicate TMDB records of films already in the sample (WALL-E, Raw, Bareilly Ki Barfi, Spider-Man: No Way Home), the God of War video game, Conditional Release and Unbound (implausible money), and 22 junk or already-excluded records. Not applied yet.
- Still waiting from step 1: the 3 stage or concert recordings (Carrie The Musical, Peter Gabriel - Live In Athens 1987, Dream Theater - Live In Tokyo).

**Next:** user confirms the manual-review proposal and the 3 recordings; apply, rebuild, recheck. That closes Phase A.

### Later on 2026-12-12: Phase A closed, modeling setup
- Applied (goal set by the user to close the dataset stage): the manual-review proposal as listed (11 accepted into `config/manual_matches.csv`, One Hundred Days included; 29 rejected into `config/manual_exclusions.csv`) and the 3 stage or concert recordings excluded.
- Verifier: the pending-review note now ignores films the researcher already rejected. 0 films pending review.
- Final Phase A build: **5,005 films** (train 3,403 / validation 673 / test 929), hit rate at ROI > 1.0: 0.445 / 0.481 / 0.428. Built-in checks pass; verifier 82 PASS, 0 FAIL, 11 notes. All 11 accepted films are in with the intended IMDb ids; no excluded film remains.
- Installed lightgbm 4.7.0 and shap 0.54.1 (prebuilt wheels, Python 3.13). Smoke test: LightGBM fit on 2005-2014, scored on 2015 (one CV fold of the agreed tuning design; validation and test untouched): AUC 0.71, SHAP values computed.

**Next (Phase B):** baselines including fund-everything, then logistic regression (plain and regularized), Random Forest and LightGBM, tuned by expanding-window CV inside 2005-2015.

### Later on 2026-12-12: Phase B step 1, baselines
- New `src/evaluation.py` (profit, portfolio ROI, payoffs g / l / threshold, paired bootstrap), with hand-computed tests in `tests/test_evaluation.py`. New `src/03_baselines.py`. Report: `outputs/modeling/baselines_dev.md` (+ `.csv`).
- Scored on 2011-2015 only (1,599 films, each year decided from earlier years). Validation and test rows are dropped on load.
- s = 0.5: fund every film $30.0B profit, portfolio ROI 0.53. Largest 25% budgets $24.8B, ROI 0.61. Largest 10%: $18.8B, 0.68. Largest 50%: $26.4B, 0.52. All three earn less total profit than fund-all (paired 95% interval below zero); only the 10% and 25% rules raise ROI.
- Fund-all headline figures cross-checked through ROI instead of revenue: match.
- No-skill floor at cutoff 1.0: Brier 0.252, log loss 0.698, PR-AUC 0.480.
- Theoretical threshold at s = 0.5, cutoff 1.0: 0.199 (g 2.50, l 0.62). Without the 16 ROI > 50 films: 0.257. Logged as an open decision.

**Next:** the four models, tuned by expanding-window CV (2011-2015 scoring years).

### Later on 2026-12-12: no franchise flag, model input preparation
- Decided (user): the models are built without a franchise/sequel flag.
- New `src/features.py` (`Prep`, linear and tree modes) with `tests/test_features.py`. All rules are learned from each fold's fit rows only; details in CLAUDE.md "Model inputs". Fold 1 (fit 2005-2010): 12 countries and 5 languages get their own column; 92 inputs for logistic regression, 84 for the trees.
- Fixes found by the tests: the "other" country/language columns are always kept even when the fit rows have none; only duplicate missing markers are dropped (not real columns that happen to match); 0/1 columns are not standardized.
- Data fingerprint recorded in CLAUDE.md (sha256 of `eligible_2005_2022.csv`) so the modeling data can be shown unchanged.
- Untuned check on the 5 CV folds (2011-2015): mean log loss 0.633 logistic regression (C = 0.1), 0.635 LightGBM, against 0.698 no-skill; AUC about 0.69. Not a tuning result.

**Next:** tuning grids for the four models, written down before running, then expanding-window CV.

### Later on 2026-12-12: tuning plan written
- `docs/TUNING_PLAN.md` and `config/tuning_grids.json` fix the settings before any tuning run: plain logit (no penalty), regularized logit (C 0.001-10 x ridge/elastic net/lasso, 27), Random Forest (max_features x min_samples_leaf, 20, 1,000 trees), LightGBM (36 settings x 9 tree counts, learning rate 0.02). 372 settings x 5 folds.
- Winner = lowest mean log loss over 2011-2015; ties within 0.0005 go to the simplest. Only allowed later change: extend a grid once if the winner is on its edge.
- Note: sklearn 1.9 deprecates `penalty`; no penalty is `C = inf`, the L1/L2 mix is `l1_ratio`.

**Next:** tuning script (`src/04_tune.py`) and the run.

### Later on 2026-12-12: Q&A on the modeling approach (no code or data changes)
- Explained the approach to the user: a classification study (P(hit) from pre-release features) that compares four separate models (plain logit, regularized logit, Random Forest, gradient boosting) run through the same pipeline: tune by time CV in 2005-2015, refit, calibrate and pick the profit threshold on 2016-2017, test on 2018-2022. Judged mainly by profit. Logistic regression is the interpretable baseline, not a stage the others build on. A confusion matrix is an evaluation tool, not a model.
- Verified against the paper (3.6, 3.11, objectives) and the project files. Corrections to earlier answers in the same conversation: LightGBM 4.7.0 and shap are installed (xgboost is not, so the boosted model is LightGBM); hit = ROI > cutoff (not >=); no franchise flag, so the naive baselines are fund-all and largest-budget rules; split is 3,403 / 673 / 929.
- Found: `src/02_build_dataset.py` line 648 writes "ROI >=" in the data-dictionary text for `*_hit_rate_*`, while the computation (lines 381, 399) uses ">". Label text only; not fixed (fixing it means rerunning the build).

**Next:** unchanged: `src/04_tune.py` and the tuning run.

### Later on 2026-12-12: data-dictionary text fixed (from the other session's review)
- Reviewed the other session's verification: its corrections all match the project files. One line number was off (the hit-rate count is line 380, not 381).
- Fixed `src/02_build_dataset.py`: the `*_hit_rate_*` description now says "ROI >" (it said ">="); the `outcome_hit_*` columns now describe their rule ("1 if ROI > cutoff") instead of only "Outcome".
- Rebuilt: all four files in `data/processed/` are byte-identical (sha256 checked), so the frozen fingerprint in CLAUDE.md still holds. `data_dictionary.csv` has no "ROI >=" left. Checker 82 PASS, 0 FAIL, 11 notes.
- `outputs/verification/verify.log` was a stale 2026-12-11 log (still showing ">=" and the old hit rates); it now holds the current checker output.

**Next:** unchanged: `src/04_tune.py` and the tuning run.

### Later on 2026-12-12: tuning, hit = ROI > 1.0
- New `src/04_tune.py` (reads `config/tuning_grids.json`, refuses to run if the data fingerprint changed, drops validation and test on load). Quick check on a subset first, then the full run.
- Run 1 (372 settings, 10 min): winners on grid edges (RF max_features 0.5; LightGBM num_leaves 7, min_child_samples 20, feature_fraction 0.5). Grid-edge rule applied once and logged in `docs/TUNING_PLAN.md`; run 1 files kept as `*_run1.*`. The edge check now treats min_samples_leaf = 1 as a natural limit.
- Run 2 (final, 1,138 settings, 22 min). Mean CV log loss: plain logit 0.637, regularized logit 0.631 (lasso, C = 0.3), RF 0.633 (max_features 0.5, leaf 1), LightGBM 0.627 (7 leaves, 600 trees, min_child_samples 10, feature_fraction 0.2); no-skill 0.698. AUC 0.69-0.70.
- Checks (separate script): every setting has all 5 years; winners and tie rule recomputed from the per-year file match; out-of-fold predictions reproduce the reported log loss; they cover exactly the 2011-2015 films; all 1,860 run-1 results reproduced exactly in run 2. No convergence warnings.
- Still on an edge: LightGBM feature_fraction = 0.2 (no further step possible; no second extension allowed).
- Gaps between models (0.004-0.010) are smaller than the year-to-year spread (sd 0.01-0.02): no model is clearly best on CV.

**Next:** refit the four winners on 2005-2015, then calibration on 2016-2017. Tuning for cutoffs 0.5 and 1.5 can run any time.

### Later on 2026-12-12: refit on 2005-2015, hit = ROI > 1.0
- New `src/models.py` (`make` builds each model exactly as tuning did; `load` / `predict` for the saved models) and `src/05_refit.py`. `src/04_tune.py` left unchanged.
- Check before saving: `models.make` rebuilt all tuning out-of-fold predictions (5 years x 4 models), max difference 1.1e-16. For LightGBM this also shows 600 trees fitted directly equal the 2,000-tree fit read at 600.
- Refit on all 3,403 films of 2005-2015 (hit rate 0.445), settings unchanged. Inputs learned from these years: 17 countries and 11 languages get columns; 103 inputs for logistic regression, 95 for trees. No convergence warnings. Saved to `outputs/modeling/models_hit100/` (RF 16 MB compressed); reloaded files give identical predictions.
- In-sample only (not skill): plain logit mean P(hit) 0.4455 = hit rate, as it must; RF in-sample AUC 1.000 (leaf size 1 memorizes).
- Lasso (C = 0.3) keeps 68 of 103 inputs. Strongest: no production company listed (-1.27; 127 train films, hit 0.29 vs 0.45), Korean (+1.04; 38 films, hit 0.71) and Tamil (+0.94; 51 films, hit 0.82), Italy (-0.69), studio experience (+0.58 per sd), log budget (-0.51 per sd). The first three likely reflect which TMDB records are complete or carry money, not studio-visible signals; added to the limitations list in CLAUDE.md. Inputs unchanged (changing them would mean re-tuning).
- Docs: CLAUDE.md, DEVELOPMENT.md, NEXT_SESSION.md (stale Phase A "first thing" list replaced, step numbering fixed).

**Next:** calibration on 2016-2017 (first step to read validation). Open decision on extreme ROI in g before the threshold step.

### Later on 2026-12-12: calibration on 2016-2017, hit = ROI > 1.0
- Plan written before any validation film was read: `docs/CALIBRATION_PLAN.md`. Platt = logistic regression on logit(p), no penalty; isotonic bounded to [0, 1]. 5-fold cross-fitting inside 2016-2017, stratified by year x hit, seed 42, same folds for all models. Pooled out-of-fold Brier decides; isotonic must win by more than 0.0005 or Platt is kept. ECE (10 equal-width and 10 equal-count bins), log loss, AUC reported; raw reported as a reference, not a candidate.
- New `src/calibration.py` (+ hand-computed `tests/test_calibration.py`, passes) and `src/06_calibrate.py`. Validation: 673 films (2016: 347, hit 0.473; 2017: 326, hit 0.491).
- Result: **Platt for all four**. Out-of-fold Brier raw / Platt / isotonic: plain logit 0.2165 / 0.2162 / 0.2213; lasso 0.2134 / 0.2138 / 0.2167; RF 0.2227 / 0.2231 / 0.2262; LightGBM 0.2198 / 0.2203 / 0.2226. No-skill (train rate 0.445) 0.2509. Raw AUC 0.69-0.72.
- Isotonic loses everywhere (by 0.002-0.005; the plain-logit gap's 95% interval excludes 0) and gives exact 0/1 probabilities (log loss 0.75-0.88).
- Calibration changes little: Platt on all 673 has slopes 0.84 (plain logit: too confident), 1.04, 1.00, 1.05 and intercepts near 0. For the lasso, RF and LightGBM, out-of-fold Platt is 0.0004-0.0005 Brier worse than raw (estimation noise); kept by the plan, which calibrates as paper 3.7 asks.
- Raw mean P(hit) on 2016-2017 is 0.48-0.49, close to the actual 0.481 (train rate was 0.445): the models carried the higher hit rate through the inputs.
- On validation the lasso scores best on every measure (Brier 0.2134), while LightGBM was best in CV. Validation is not used to pick a model: all four go forward.
- Figure `outputs/modeling/figures/reliability_hit100.png`: after the first render, sparse bins (< 10 films) are drawn hollow and unjoined and the spacing was fixed (display only).
- Independent recheck (scratch script with plain sklearn, not `calibration.py`): out-of-fold Platt and isotonic, the final fit, the Brier scores and the choice all reproduce (max diff 8e-15); folds 135/135/135/134/134 with equal hit shares; only 2016-2017 films in the file.
- Docs: CLAUDE.md, DEVELOPMENT.md, NEXT_SESSION.md, PAPER_CHANGES.md (row 2l), CALIBRATION_PLAN.md change log.

**Next:** threshold step on 2016-2017. First settle the extreme-ROI-in-g decision and which validation probabilities to use (out-of-fold Platt recommended).

### Later on 2026-12-12: decision thresholds on 2016-2017, hit = ROI > 1.0, s = 0.5
- Decided (user): g and l use the paper's plain mean over all 2005-2015 films (no-extremes version as a sensitivity); the validation-optimal threshold is chosen on the out-of-fold Platt probabilities. Recorded in CLAUDE.md (moved out of Open decisions).
- Plan written before any validation profit was computed: `docs/THRESHOLD_PLAN.md`. Fund when p > t; validation-optimal over 0.00-0.99 (step 0.01), ties to the middle tied value; bootstrap of the chosen threshold; all four thresholds go to the test unchanged.
- New `evaluation.profit_curve` / `best_threshold` with hand-computed tests (pass). New `src/07_threshold.py`.
- Payoffs (2005-2015): g 2.497, l 0.619, threshold 0.199; without the 16 ROI > 50 films g 1.792, threshold 0.257.
- Validation-optimal: plain logit 0.27, lasso 0.30, RF 0.33, LightGBM 0.32 (no ties; bootstrap 95% ranges about 0.25-0.49).
- 2016-2017 (fund every film: 673 films, $14.76B, ROI 0.631): theoretical funds 620-641 films, +$0.12-0.39B (interval above 0 only for the lasso); no-extremes funds 578-605, +$0.29-0.58B (all intervals above 0); validation-optimal funds 536-572, +$0.57-0.75B (optimistic, chosen on these films); 0.5 funds 297-316, portfolio ROI 0.82-0.90 but -$0.26 to -1.10B against funding everything (intervals include 0).
- Reading: the validation optimum sits above both theoretical thresholds. g is lifted by a few extreme hits that the models cannot pick out, so the theoretical rule is too lenient and funds almost everything; the no-extremes threshold lands closer to the validation optimum.
- Independent recheck (scratch script from money columns, brute-force grid): g, l, both thresholds, all validation-optimal thresholds and the policy figures match. Its first version flagged 2 films at exactly ROI = 1.0 where 2022-dollar rounding puts revenue a hair above 2x budget; the labels correctly use ROI, so the check was fixed, not the data.
- Docs: CLAUDE.md, DEVELOPMENT.md, NEXT_SESSION.md, PAPER_CHANGES.md (row 2m), THRESHOLD_PLAN.md change log.

**Next:** decide which threshold leads the write-up, write the backtest plan, then the one backtest on 2018-2022.

### Later on 2026-12-12: backtest on 2018-2022 (test read once), hit = ROI > 1.0, s = 0.5
- Decided (user): the validation-optimal threshold is the headline policy; theoretical (with / without ROI > 50 films) and 0.5 are the paper's comparisons.
- Plan written before any test film was read: `docs/BACKTEST_PLAN.md` (policies, primary comparison = headline minus fund every film per model, secondary paired comparisons, prediction metrics, 2018-2019 vs 2020-2022, rolling origin with the whole procedure moved forward one year and no re-tuning). One addition before the run: rolling minus fixed headline.
- New `src/08_backtest.py`. Ran in about 2 minutes; rolling 2018 origin reproduces the main design (max diff 1.1e-16, same calibrators and thresholds). Rerun once only to move a figure legend; JSON and report byte-identical.
- Test films: 929 (2018: 263, hit 0.517; 2019: 246, 0.480; 2020: 116, 0.302; 2021: 154, 0.305; 2022: 150, 0.413). Fund every film $16.80B, ROI 0.463.
- **Primary (headline minus fund every film, paired 95% CI):** lasso +$1.05B [0.66, 1.45]; LightGBM +$1.01B [0.45, 1.46]; RF +$0.67B [0.07, 1.13]; plain logit +$0.09B [-1.68, 1.28]. Portfolio ROI rises by 0.04-0.06 for the last three.
- Plain logit's wide interval: it declined Joker (P 0.22) and Captain Marvel (0.17), about $1.0B of profit; the lasso and LightGBM funded both. Fits its overconfidence at calibration (slope 0.84).
- Baselines: largest 10/25/50% budgets lose to funding everything (-$5.37 / -2.31 / -1.30B, intervals below 0). 0.5 rule: ROI 0.57-0.68 (highest) but profit not distinguishable from funding everything. Headline beats its own theoretical threshold by $0.50-0.65B for lasso, RF, LightGBM.
- Headline policies against each other: no pair clearly different in profit.
- Prediction: AUC 0.68-0.71, Brier 0.218-0.227 vs no-skill 0.245.
- Drift: 2018-2019 (fund all $15.15B): lasso +$0.46B [0.19, 0.75], others' intervals include 0. 2020-2022 (fund all $1.65B, hit rate 0.343): all four +$0.57-0.73B, intervals above 0: the models cut losses in the COVID years. Calibration broke there (ECE 0.14-0.16; mean P about 0.50 vs 0.343) while AUC held at 0.66-0.70.
- Rolling origin: no gain from updating yearly (rolling minus fixed: about 0 for three models, RF -$1.51B [-3.35, 0.05]); the 2022 origin calibrates on the COVID years 2020-2021 (270 films) and picks thresholds 0.40-0.52, so it funds less in 2022's recovery. LightGBM +$1.03B [0.19, 1.78] against funding everything; the others' intervals include 0.
- Independent recheck (scratch script, plain pandas/sklearn): Platt formulas reapplied to raw probabilities, funding decisions, profits, budget cutoffs, AUC, Brier, sub-period totals and rolling results all match; an own bootstrap (different seed) gives intervals within $0.11B of the report.
- Docs: CLAUDE.md, DEVELOPMENT.md, NEXT_SESSION.md, PAPER_CHANGES.md (row 2n), BACKTEST_PLAN.md change log.

**Next:** sensitivity and interpretation (cutoffs 0.5 / 1.5, s 0.4-0.6, budget floors, odds ratios, SHAP, feature-group ablation); plan first.

## 2026-12-13: Phase B step 10, sensitivities and interpretation (Phase B closed)
- Plan written before any sensitivity run: `docs/SENSITIVITY_PLAN.md` (A cutoffs 0.5 / 1.5, B studio share s 0.40-0.60, C budget floors, D feature-group ablation, E odds ratios and SHAP). The test had already been read, so everything is a sensitivity; the headline stays fixed. User decisions: write the plan first; ablation keeps the tuned settings. Main-case files (38) fingerprinted before and byte-identical after. Paper change row 2o.
- New scripts: `src/procedure.py` (fixed-origin procedure for any sample and input list; reproduces the main case to 1.1e-16; `business()` for per-policy figures with paired intervals), `src/09_share.py`, `src/10_floors.py`, `src/11_ablation.py`, `src/12_interpret.py`. `src/features.py` `Prep` now tolerates absent month / season / budget columns (needed for the ablation; unit tests still pass).
- Fixes: `src/04_tune.py` gained `--grids` so each cutoff's one-time grid extension lives in its own file (`config/tuning_grids_hit050.json`, `_hit150.json`; the shared grid file is unchanged). `src/05_refit.py` reload check now uses the 1e-12 tolerance (a 2.2e-16 parallel-prediction difference had failed the exact test). `10_floors.py` assertion rewritten elementwise; `12_interpret.py` uses a pseudo-inverse because month and season are collinear (plain-logit month / season / intercept coefficients not identified).
- Cutoffs 0.5 and 1.5: the first parallel tuning runs stopped on low memory; rerun one after the other. Both hit the LightGBM min_child_samples = 5 edge in run 1; one extension each (+2, +1). 0.5: extension changed nothing. 1.5: winner moved to min_child_samples 2, feature_fraction 0.8 (now on the top edge; no second extension allowed, logged). Regularized logit: lasso C = 0.3 at 0.5, ridge C = 0.03 at 1.5. Platt chosen for all four models at both cutoffs.
- Results (details in `outputs/modeling/sensitivity_summary.md`): headline gain vs fund every film at 0.5: lasso +0.64 [0.34, 0.94], LightGBM +1.20 [0.73, 1.66]; at 1.5: ridge +0.46 [0.27, 0.66], RF +1.28 [0.56, 1.94]. Regularized logit above 0 in 14 of 15 cutoff x share cells, LightGBM 13, RF 6, plain logit 1. Gains shrink as s rises; the 0.5 rule loses heavily at cutoff 1.5 from s = 0.5. Floors: gains unchanged ($1M: lasso +0.87, RF +0.80, LightGBM +1.01). Ablation: dropping cast and director track records changes nothing detectable; dropping budget hurts CV fit but not test profit. SHAP top inputs: studio experience, budget, runtime. Rolling origin adds nothing at any cutoff.
- Independent rechecks (scratch scripts `recheck_sensitivity.py`, `recheck_tuning.py` in the session scratchpad, not kept in the project): 128 of 128 sensitivity checks pass; tuning winners for 0.5 and 1.5 reproduce.
- Docs: `outputs/modeling/sensitivity_summary.md` written; CLAUDE.md, DEVELOPMENT.md, NEXT_SESSION.md (rewritten; it was stale since 2026-12-11), SENSITIVITY_PLAN.md change log.

**Next:** Phase C, the write-up. First decisions: which model the paper leads with, what to do about the franchise baseline (paper 3.9), and the s range statement.


## 2026-12-13: Phase C, paper change list completed
- Checked `docs/PAPER_CHANGES.md` against the proposal PDF (sections 3.2-3.13, Tables 1 and 2) and added rows 2p-2aa (section 3): IMDb required, CPI index, cleaning rules, data licenses, Table 1, input preparation, LightGBM and tuning, headline threshold, evaluation details, Table 2 and floors, limitations, tool versions.
- Added rows 2bb (cutoff 1.5 LightGBM grid-edge caveat) and 2cc (U-shaped budget effect, unlike the study cited in 3.11). Decided: no retraining before Phase C.
- The proposed wording in 2p-2cc is a draft, not yet approved. Fixed the row pointer in `docs/NEXT_SESSION.md`. The paper itself is unchanged.
- Data licenses checked: Kaggle TMDB copy is ODC-By; IMDb is non-commercial only and requires its acknowledgement sentence.

**Next:** decide the lead model, the franchise baseline and the studio-share range statement; then draft wording for rows 2a-2g and 2i-2k and run the included-vs-excluded comparison (also by budget band).

### Later on 2026-12-13: budget shape and recheck scripts kept
- Step 10 check against paper 3.11: the budget dependence plot (made for the Erdoğan et al. 2026 point, "budget's contribution weakens at higher spending") had no description in any report. Added a budget-shape section to `src/12_interpret.py` / `interpret_hit100.md`: fixed round bands (< $1M, $1-10M, $10-50M, $50-100M, $100-200M, >= $200M), films, hit rates, mean SHAP of budget on training and test films, ROI > 50 films per band.
- Result: U shape, not a steady weakening. Mean SHAP (train) +0.61 / -0.04 / -0.18 / -0.13 / +0.21 / +0.53; every training film below $1.7M and from $127.4M up has a positive budget SHAP value; raw training hit rates follow the same U (0.53 to 0.38 to 0.76). All 16 training films with ROI > 50 are below $10M (11 below $1M). The logit models (one slope on log budget, odds ratio 0.80 per doubling) cannot show it. The report's reading text is guarded by computed conditions, so a rerun cannot print a shape the numbers do not show.
- The beeswarm figure used shap's unseeded random jitter, so it changed on every rerun; now seeded (`rng=default_rng(42)`), and two reruns are byte-identical. Odds ratios, SHAP importance, the group and budget figures and every old JSON key are unchanged.
- Recheck scripts moved from the session scratchpad into `tests/recheck_sensitivity.py` and `tests/recheck_tuning.py` (project root now defaults to the folder above `tests/`). Added 15 budget-band checks using LightGBM's own TreeSHAP: 143 / 143 pass. `recheck_tuning.py` passes at 050, 100 and 150.
- Docs: `sensitivity_summary.md`, CLAUDE.md, DEVELOPMENT.md, NEXT_SESSION.md (budget shape added to the Phase C list).

**Next:** unchanged: Phase C decisions (lead model, franchise baseline, studio-share range).

### Later on 2026-12-13: step 10 checked against the tuning plan
- Rules (docs/TUNING_PLAN.md, SENSITIVITY_PLAN.md A) all followed for cutoffs 0.5 and 1.5: the grid files differ from the shared grid only by the logged `min_child_samples` + 2, 1 extension; folds fit only on earlier years, validation and test dropped on load, data fingerprint checked; winners and ties follow the rule (0.5 LightGBM: 600 trees over 1,500; 1.5 regularized: exact tie to the smaller C, ridge 0.03; 1.5 LightGBM: 15 leaves over 31, then min_child_samples 2 over 1); no convergence warnings; run 2 reproduces every run-1 result; one extension per cutoff, run 2 kept.
- Downstream used the tuned settings unchanged: every saved model (all 3 cutoffs) matches its tuned setting, LightGBM trees 600 / 600 / 300; refits rebuild the tuning predictions to 2.2e-16; every report's recorded file fingerprints match the current files (backtests 050/150, share, floors, ablation, interpretation); floors and ablation reproduce the main case.
- Outcomes: every winner beats no-skill in every scoring year at every cutoff.
- One outcome not fully reached: the 1.5 LightGBM winner sits on the feature_fraction = 0.8 edge. Diagnostic (`tests/diag_grid_edge.py`, `tests/diag_grid_edge_downstream_hit150.py`, report `outputs/modeling/grid_edge_check_hit150.md`): feature_fraction 1.0 would have won (CV 0.62379 vs 0.62433, past the 0.0005 tolerance); through the whole procedure its test gain is +$0.97B [0.41, 1.42] vs the plan winner's +$1.15B [-0.25, 2.41]. Winner kept per the plan; caveat added to the summary; decision added to CLAUDE.md and NEXT_SESSION.md.

**Next:** Phase C decisions, now four: lead model, franchise baseline, the 1.5 LightGBM edge, studio-share range.
- Decided (user, 2026-12-13): keep the plan's cutoff 1.5 LightGBM winner and report the grid-edge diagnostic as a caveat. Recorded in CLAUDE.md (decided list), NEXT_SESSION.md (Phase C work list), TUNING_PLAN.md change log, DEVELOPMENT.md, `grid_edge_check_hit150.md` and `sensitivity_summary.md`. No result changed.

**Next:** Phase C decisions: lead model, franchise baseline, studio-share range.

### Later on 2026-12-13: Phase C decisions (plan approved by the user)
- Decided (user): (1) report all four models, regularized logit named the most robust; (2) franchise flag from the TMDB API collections with the user's own key, used only for the franchise-only baseline; (3) a policy "holds" at a share s when its paired interval against funding every film is above 0. Recorded in CLAUDE.md (decided list), NEXT_SESSION.md, PAPER_CHANGES.md 2j / 2k / 2s.
- Correction while recording (1): "no pair of models differs clearly in profit" holds only at cutoff 1.0. At 0.5 LightGBM beats the regularized logit (+$0.57B [0.17, 0.95]); at 1.5 Random Forest does (+$0.83B [0.09, 1.47]). The framing now says the regularized logit is the most stable, not the highest earner (summary, CLAUDE.md). The question put to the user had the stronger wording.
- Keyword and title-rule flags rejected: TMDB keywords miss Star Wars: The Rise of Skywalker, No Time to Die, Dark Phoenix, Godzilla vs. Kong and tag recent films more often (17% of test vs 6% of train).
- New `src/14_share_statement.py` -> `outputs/modeling/share_statement.md` / `.json`: regularized logit holds in 14 / 15 / 15 cells (headline / theoretical / no extremes), LightGBM 13 / 13 / 14, RF 6 / 5 / 9, plain logit 1 / 7 / 2; the 0.5 rule is clearly better in 4 of 60 combinations (all s = 0.40) and clearly worse in 9 (all s >= 0.55); no other model policy is ever clearly worse. Earlier wording that quoted point losses for the 0.5 rule at s = 0.50 (intervals include 0) fixed in the summary and CLAUDE.md.
- Franchise: `docs/FRANCHISE_PLAN.md` written first (definition: a TMDB collection with an earlier released part; bar: precision >= 95%, estimated recall >= 90%, <= 2 misses among the 50 largest test budgets). Scripts `src/00d_fetch_tmdb_collections.py`, `src/13_franchise_baseline.py` (stages --flag / --evaluate / --baseline), `tests/test_franchise.py` (passes). Baseline stage dry-run in the scratchpad with the title rule as a stand-in flag to test code paths only (figures not results, nothing written to the project). No API call yet.
- `tests/main_case_fingerprints.sha256` (38 files) kept in the project; still all OK. `tests/recheck_sensitivity.py` now also checks the statement signs: 148 PASS, 0 failures.

**Next:** user saves the TMDB key in `C:\Users\97150\.tmdb_api_key`; then fetch, flag, hand-check sheet.

### Later on 2026-12-13: franchise flag and franchise-only baseline
- TMDB API key saved by the user in `C:\Users\97150\.tmdb_api_key` (never written into the project; it was pasted in chat, so the user may regenerate it). Fetch `src/00d_fetch_tmdb_collections.py` made parallel (8 workers, 20 requests/s overall); 5,005 films, 9 not found, 748 collections.
- v1 flag (TMDB collections only): 602 films; preliminary hand-check failed (recall about 0.80, 13 misses among the 50 largest test budgets: spin-offs, shared universes, remakes). User: do not make it official; find a better source. v1 sheet parked as `outputs/verification/franchise_check_tmdb_only.csv`.
- v2 (plan written first, `docs/FRANCHISE_PLAN.md` "Version 2"): Wikidata links via `src/00e_fetch_wikidata_links.py` (4,896 films found, 543 groups); Wikidata gives only the link, existence and dates from IMDb / TMDB. User's concern about Wikidata reliability handled by that rule, separate strata in the hand-check and outside sources for labels. Group review: 400 groups, 5 list articles dropped, 11 catalogues / thematic trilogies excluded (user approved). Flag: 903 films (both 525, Wikidata only 301, TMDB only 77).
- Hand-check v2 (fresh samples, seed 43, probe films excluded; 250 rows): weighted precision 0.886 (both 30/30, Wikidata only 22/30, TMDB only 21/30), recall 1.00, 0 misses among the 100 largest test budgets: failed the precision bar. Errors: Wikidata "follows" used for award or production order, a wrong franchise assignment, TMDB collections grouping unrelated films, grey-zone new adaptations (Dune, Tintin).
- Decision (user): report the baseline with its accuracy plus a strict-flag check (departure from the plan, PAPER_CHANGES 2k). Result: s = 0.5 franchise-only $15.98B vs fund every film $16.80B (-0.82 [-3.75, +1.97]); models +$0.8-2.1B over franchise-only, no interval above 0; strict flag: franchise-only clearly worse (-4.48) and every model clearly better (+4.5-5.8).
- `src/13_franchise_baseline.py` stages --groups / --flag / --evaluate / --baseline [--accept-failed-bar]; `tests/test_franchise.py` extended (Wikidata date rule, weighted precision); `tests/recheck_sensitivity.py` 183 / 183; share statement now has the franchise row; 38 main-case files unchanged.

**Next:** Phase C write-up (methods text per PAPER_CHANGES, limitations). Optional: user reviews the 16 unsure franchise labels.

### Later on 2026-12-13: included vs excluded films (paper 3.2 promise)
- Plan written first: `docs/EXCLUDED_COMPARISON_PLAN.md`. Pool = feature films of 2005-2022 that pass every
  non-money rule but lack usable budget and revenue; both groups described from the raw TMDB and IMDb records with
  the same definitions; standardized differences (|SMD| >= 0.1 notable), no p-values.
- `src/15_included_vs_excluded.py` -> `outputs/build/included_vs_excluded.md` / `.json` / `_pool.csv`, figure
  `outputs/build/figures/included_vs_excluded_coverage.png`. 5,005 included of 135,273 (3.7%); pool 130,268 (89%
  with neither figure). Largest gaps: >= 100 votes 75% vs 5% (inclusion 0.4% below 10 votes, 83% from 1,000),
  US production 61% vs 18%, no company listed 3% vs 43%, runtime 106 vs 90 min, documentaries 2% vs 24%, English
  67% vs 47%. Coverage fell from 6.5% (2005) to 1.5-1.8% (2020-2022). Among films with >= 100 votes (38% included)
  the gap remains (US 77% vs 44%, English 82% vs 55%, 2018-2022 20% vs 39%); the most-voted excluded films include
  streaming releases with a budget but no box office (Bird Box, Extraction, The Adam Project).
- Checks: frozen sample sha OK; no shared TMDB or IMDb id; every pool film fails a money rule; 27 study films fail
  the pool's screens (pipeline IMDb matches), as expected; rerun byte-identical; 38 main-case files OK.
- Drafted text: PAPER_CHANGES 2dd (3.2 sample sentence, new) and 2z (3.12 limitation, replaces "still to run").

**Next:** Phase C write-up (methods text per PAPER_CHANGES 2a-2dd, remaining limitations).

### Later on 2026-12-13: methods text (Phase C)
- `docs/METHODS_DRAFT.md`: Section 3 rewritten in the past tense from PAPER_CHANGES entry 1 and rows 2a-2dd (3.1-3.11,
  3.13; 3.12 left for the limitations task). Table 1 rebuilt by variable group, Table 2 with films and hit rates per
  period, new Table 3 with the tuning grids (extension values in brackets). Trace table maps every row to a section.
- Facts checked against code and data while drafting: sample flow (1,538,765 records, 1,407 duplicates, 18,779 with
  positive money, 7,219 dated 2005-2022, 5,005 kept); IMDb links 4,962 / 12 / 31; 43 researcher exclusions (28 at
  the IMDb review, 15 other); 4,312 pre-2005 pool films; holiday window as coded (Memorial Day window starts the
  Wednesday before); test sub-periods 509 / 420 films.
- Corrections: entry 1's fold table predated the final build (now 1,804 / 318 / 303 / 336 / 330 / 312); the strict
  franchise flag "missed 13 franchise films among the 50 largest test budgets" (2k said "13 of the 50 largest
  franchise films"); 2j now names TMDB collections and Wikidata.
- Open points for the authors: tense; where the code is shared; Table 3 in the text or an appendix; Objective 2.2
  and other text outside Section 3; results-like numbers kept in the methods.

**Next:** authors review the methods draft; then 3.12 limitations, then the discussion points.

### Later on 2026-12-13: methods drafting decisions applied
- Decided (user, all five recommendations): past tense for actions, present for definitions; code in a public GitHub
  repository archived on Zenodo, no data files; tuning grids to Appendix A (Table A1); only Objective 2.2 changes
  outside Section 3; g / l and theoretical thresholds move to the results, sample counts and franchise accuracy stay.
- Applied in `docs/METHODS_DRAFT.md`: 3.6 points to Appendix A; 3.8 states the rule without values; 3.13 code-sharing
  text with URL / DOI placeholders; new sections "Changes outside Section 3" (Objective 2.2 wording) and "Held for the
  results" (g 2.497, l 0.619, thresholds 0.199 / 0.257, validation-optimal 0.27 / 0.30 / 0.33 / 0.32, checked against
  `thresholds_hit100.json`). Recorded in CLAUDE.md and PAPER_CHANGES 2w, 2aa.

**Next:** 3.12 limitations; then the discussion points. GitHub repository only when the user asks.

### Later on 2026-12-13: limitations text (3.12)
- 3.12 drafted in `docs/METHODS_DRAFT.md` from the proposal paragraph, entry 1, rows 2a, 2c, 2i, 2z, 2bb, 2cc and the
  included-vs-excluded result. Five parts: who the sample represents, data quality, money assumptions, the test
  period, analysis choices.
- Four new limitations found while drafting, logged as PAPER_CHANGES 2ee: only films that were made appear; track
  records count only films with usable money; declining a film is assumed costless; no budget or slate limit.
- Figures checked against the outputs: fund-all $15.15B (2018-2019) vs $1.65B (2020-2022); LightGBM gain 0.73 of
  1.01 from 2020-2022; only the lasso clearly above 0 in 2018-2019; ECE 0.14-0.16 (2020-2022) vs 0.04-0.05
  (2018-2019); mean P about 0.50 vs hit rate 0.343; validation-optimal bootstrap range 0.25-0.49; no-company 127
  train films (hit 0.29 vs 0.45, median budget $1.6M); Korean 38 (0.71), Tamil 51 (0.82); the six unsourced
  implausible budgets still flagged in the sample. 2c's "hit rate about 0.30" was from an earlier build (now 0.343).

**Next:** discussion points (U-shaped budget, cutoff 1.5 grid edge, franchise result); the authors review 3.1-3.13.

### Later on 2026-12-13: discussion draft
- `docs/DISCUSSION_DRAFT.md`: 5.1 models vs simple strategies (budgets lose; franchise depends on the flag; profit vs
  ROI), 5.2 accuracy vs money and the threshold (plain logit: AUC like the lasso, gain 0.09 vs 1.05; 0.5 rule;
  theoretical vs validation-optimal), 5.3 calibration and the COVID break, 5.4 inputs (studio, budget, runtime; cast
  adds nothing; budget U-shape vs Erdogan; data-completeness inputs), 5.5 COVID years, rolling origin, share s, hit
  cutoff and the 1.5 grid-edge caveat, 5.6 model choice, 5.7 pre-release ceiling, 5.8 practical use.
- Self-check before reporting fixed five claims: 0.5-rule films 460-490 (not "about 480"); no-extremes threshold close
  to validation-optimal only for the lasso and LightGBM; rolling origin "not clearly more" (not "no more");
  Grinsztajn et al. (2022) cited only for trees on tabular data, not for linear vs trees; earlier studies judged
  "mainly by prediction measures".
- Gap found: the paper has no Results section draft yet; it was not on the Phase C list. Contents listed in the draft.

**Next:** Results section; the authors review methods, limitations and discussion.

### Later on 2026-12-13: paper structure decisions applied
- Decided (user, all four recommendations): 4 Results / 5 Discussion / 6 Conclusion; limitations moved to Discussion
  5.9 with a scope statement left in Methods 3.12; the regularized-logit recommendation kept ("most robust, not most
  profitable"); all discussion points kept, merge 5.3 into 5.5 and 5.7 into 5.2 only if a page limit applies.
- Applied: 3.12 body moved verbatim to 5.9; new 3.12 scope paragraph; all "Section 3.12" references (3.8 and five in
  the discussion) now point to 5.9; trace table updated; 5.9's test-period and grid-edge parts shortened to point
  back to 5.3 / 5.5, which hold the same figures.

**Next:** Results section; ask whether the course sets a page limit.

### End of the 2026-12-13 session: state saved for the next session
- `docs/NEXT_SESSION.md` rewritten from scratch. It had stale lines: 3.12 called a placeholder, the limitations
  placed in the methods draft, the budget-shape and grid-edge items listed as to-do. It now gives the state, the next
  steps in order, a table of drafts, the carry-overs the remaining text must respect, and the rerun commands
  (test_franchise and src/15 added).
- `CLAUDE.md` "Pending paper items" condensed into one Phase C writing status (done / drafted / not started / open
  with the authors); src/15 added to the Phase C tooling line. `DEVELOPMENT.md`: Phase C row and flowchart updated,
  C9 (Conclusion) added.
- Checks at close: 38 main-case files OK; no file under `data/` changed this session apart from the franchise and
  Wikidata caches fetched earlier.

**Next session:** start the Results section (Section 4), following the list at the end of
`docs/DISCUSSION_DRAFT.md`.

## 2026-12-14: Results section drafted (Phase C)
- New `docs/RESULTS_DRAFT.md`, Section 4 (4.1-4.8): sample (Table 3, computed from the frozen sample; its fund-every-film
  profits match the reports, 14.76 / 16.80B), tuning and calibration (Table 4), payoffs and thresholds (Table 5, holding
  the g / l / theoretical values moved out of 3.8), main backtest (Table 6), simple rules incl. franchise and model
  pairs (Table 7), sub-periods and rolling origin (Table 8), sensitivities (Table 9), odds ratios, SHAP, budget U-shape
  (Table 10) and ablation (Table 11); Figures 3-9 with draft captions (six checked against the images).
- Every figure copied from the named report; carry-overs respected (grid-edge caveat, U-shape, franchise accuracy and
  strict flag, 2020-2022 hit rate 0.343, model pairs where another model earned more).
- No analysis rerun; no file under `data/` or `outputs/` changed.
- Noted for the Discussion: replace its source brackets with Section 4 cross-references; its "ECE 0.04-0.05 in
  2018-2019" is 0.036-0.052 in the report.

**Next:** Conclusion (Section 6); then the authors review Sections 3-6 together.

### Later on 2026-12-14: Discussion linked to the Results
- `docs/DISCUSSION_DRAFT.md`: the 14 source-file brackets replaced by references to Sections 4.2-4.8 (with Tables 7,
  8, 10, 11 and Figure 7 where one table carries the point); 2018-2019 expected calibration error corrected from
  "0.04-0.05" to 0.036-0.052 (`backtest_hit100.md`). Sources line in its header updated. No other wording changed.
- Source files are now named only in `docs/RESULTS_DRAFT.md`; remove its brackets at final assembly.

**Next:** Conclusion (Section 6).

### Later on 2026-12-14: Conclusion drafted (Phase C)
- New `docs/CONCLUSION_DRAFT.md`, Section 6: 6.1 answer to the general objective (yes, modestly: +$1.05B regularized
  logit, about 4-6% of portfolio profit, much of it from 2020-2022); 6.2 one paragraph per research gap 1.1-1.5 plus
  the objectives on drivers, payoff assumptions and model choice ("most robust, not most profitable"); 6.3 scope
  (TMDB films with recorded money, 3.7% of eligible films; payoff assumptions); 6.4 recommendations for studios and
  future research.
- No new numbers: every figure is from Section 4. Gaps and objectives quoted from the proposal PDF (1.1-1.5, 2.1, 2.2).
- All four paper sections are now drafted (Methods, Results, Discussion, Conclusion); none approved.

**Next:** the authors review Sections 3-6 together; answer page limit and the GitHub / Zenodo question.

### Later on 2026-12-14: open questions answered, repository set up
- User answers: no page limit (Discussion 5.3 and 5.7 stay separate; every Results table stays); sample description
  stays in 3.2 for now; Figure 8 = SHAP group chart (`shap_groups_hit100.png`, caption checked against the image);
  the wording review has not started. Recorded in the drafts, `CLAUDE.md` and `docs/NEXT_SESSION.md`.
- Repository: the folder is now a git repo on `main`, pushed to the user's private https://github.com/RenceChi/StudioFunds
  (commit f1be681 on top of the remote's README commit). Added `README.md` (setup, data sources, pipeline, tests),
  `requirements.txt` (versions used), `.gitignore` (data/, outputs/, *.pdf, key files) and `.gitattributes`
  (`* -text`, so files keep their exact bytes). Scanned before pushing: no API key value, no IMDb person data; four
  doc lines name the key file's location only. `src/00d` docstring now says `~/.tmdb_api_key` instead of a local
  path. Main-case fingerprints still OK.
- Zenodo needs a public repository: 3.13's placeholders stay until the authors make it public at submission.

**Next:** the authors review Sections 3-6.
