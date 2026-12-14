# Franchise flag and "fund franchise films only" baseline (written 2026-12-13, before any API call)

Paper: Objective 2.2 ("compare ... with simple strategies, such as funding every film, funding the largest budgets, or
funding only franchise films") and 3.9 ("Results will be compared with ... funding franchise films only"). Decided
2026-12-13 (user): build the flag from the TMDB API collections. This plan is fixed before any collection is fetched
and before any franchise profit is computed. The test period 2018-2022 has already been read by the model backtests;
this baseline uses no model, so it has nothing to tune or choose on the test.

## 1. Scope
- The flag is used **only** for the franchise-only baseline. It is **not** a model input: the models, calibrators and
  thresholds were fixed before it existed, and adding it would mean re-tuning after the test was read (paper 3.4's
  "franchise or sequel indicator where reliably available" stays out of the models; `docs/PAPER_CHANGES.md` 2j).
- Films: the 5,005 study films (`data/processed/eligible_2005_2022.csv`).

## 2. Definition (pre-release)
A film is a **franchise film** if it belongs to a TMDB collection (`belongs_to_collection`) that contains at least
one other film with a release date **earlier** than the film's own release date (sequels, prequels, spin-offs,
reboots grouped in the collection, and back-to-back instalments released later than the first). The first released
film of a collection is not a franchise film. Collection parts without a release date are ignored. Release dates of
the parts come from the collection endpoint; the film's own date is the study's `release_date`. Whether an earlier
instalment exists is known before release, so the rule uses no post-release information.

## 3. Data (`src/00d_fetch_tmdb_collections.py`)
- TMDB API v3: `/movie/{id}` for each study film, then `/collection/{id}` once per collection. Raw responses cached
  as JSON lines in `data/raw/tmdb_api/` (untrusted data; read with `python -I`), entry in `data/raw/MANIFEST.json`
  (sha256, source, fetch time). 404 (merged or deleted ids) recorded, not fatal; such films count as not flagged and
  are reported.
- The API key is the user's, kept outside the project (`C:\Users\97150\.tmdb_api_key` or env `TMDB_API_KEY`); it is
  never printed, logged, written to the cache or committed.
- Attribution required by TMDB's terms, added to the paper (`PAPER_CHANGES.md` 2s): "This product uses the TMDB API
  but is not endorsed or certified by TMDB."

## 4. Validation and acceptance bar (fixed now)
Hand-check sheet `outputs/verification/franchise_check.csv` (`src/13_franchise_baseline.py --check-sheet`), seed 42:
- 60 random flagged and 60 random unflagged study films, and the 50 largest test-period (2018-2022) budgets.
- Each film gets a proposed true label (franchise film under section 2: is there an earlier released film of the same
  series?) with a short source note, then the user reviews the sheet.
- **Precision** = share of the 60 flagged films that are true franchise films. **Recall** is estimated from the miss
  rate among the 60 unflagged films scaled to the population: recall = F / (F + m x U), where F and U are the
  numbers of flagged and unflagged study films (weighted by precision for F) and m the unflagged miss rate.
- The flag passes if **precision >= 95%, estimated recall >= 90%, and at most 2 misses among the 50 largest test
  budgets**. If it fails, the baseline is not run: the paper says the franchise comparison could not be made reliably
  (fallback = drop and explain). The bar is not changed after the sheet is seen.

## 5. The baseline (only if the flag passes)
- Policy: fund every franchise film; decline the rest.
- Reported exactly like the other baselines: development years 2011-2015 (as `src/03_baselines.py`), and the test
  2018-2022 at s = 0.5 (main) and s = 0.40-0.60. Profit, portfolio ROI, films funded, hit rate among funded films
  (at cutoffs 0.5, 1.0, 1.5).
- Paired 95% bootstrap (2,000 resamples of films, seed 42, `evaluation.bootstrap_portfolio`) against funding every
  film, and against each model's headline policy at each cutoff (decisions from
  `backtest_test_predictions_hit{c}.csv` and the thresholds of `thresholds_hit{c}.json` / `sensitivity_share.json`).
- Output `outputs/modeling/franchise_baseline.md` / `.json` (files used fingerprinted); the existing backtest files are
  not touched. `src/14_share_statement.py` then adds the franchise row.
- Built-in check: fund every film on the same test films equals the backtest's $16.80B at s = 0.5.

## Version 2: Wikidata links + TMDB collections (written 2026-12-13, before the full Wikidata fetch)
Why: v1 (TMDB collections only) failed the bar in a preliminary score (recall about 0.80, 13 misses among the 50
largest test budgets): collections miss spin-offs, shared-universe films and remakes. At the user's request v1 was
not made official (no `--evaluate`, no result file); its sheet is kept as a record in
`outputs/verification/franchise_check_tmdb_only.csv`. The labeling rule (change log, "labeling rule fixed") and the
thresholds are unchanged.

**Source.** Wikidata (CC0), matched by IMDb id (`tconst`, present for all 5,005 films). Links used: follows (P155)
and based on (P144) to another film; part of the series (P179), media franchise (P8345) and takes place in fictional
universe (P1434) to a group, whose other member films count. Wikidata is not trusted on its own:
- It supplies only the link. The linked film must be in IMDb `title.basics` as titleType `movie` (this drops books,
  characters, TV series, shorts, TV films and videos), must not be the film itself, and must have been released
  strictly before the study film: TMDB release date (Kaggle file, matched by IMDb id) when present, else IMDb
  `startYear` earlier than the study film's year. Wikidata dates are not used.
- Groups: Wikimedia list articles are dropped automatically. Every other group that would flag a study film is listed
  in `outputs/verification/wikidata_groups.csv`; Claude proposes excluding catalogues defined by a studio, distributor
  or award rather than by shared story or characters (e.g. "Walt Disney Animation Studios feature film"), and the
  user approves the list (`config/wikidata_group_exclusions.csv`, with reasons) before any film is labeled.
- Each direct link records whether its Wikidata statement carries a reference. Query results are cached with their
  date in `data/raw/wikidata/` (Wikidata changes over time).

**Flag.** Franchise film = TMDB collection rule (section 2) OR the Wikidata rule above. Columns `flag_tmdb`,
`flag_wikidata`, link type, linked films, reference status. Built-in checks: no film counts itself; agreement table
TMDB vs Wikidata; share flagged by year and by original language; title-rule sequels covered; count of flags resting
only on unreferenced statements.

**Validation (fixed now; user's choice: fresh samples).** Sheet `outputs/verification/franchise_check.csv` (v2),
seed 43; random samples exclude every film on the v1 sheet and every probed film (change log).
- Flagged: up to 30 random films from each stratum (both sources / Wikidata only / TMDB only). Precision weighted by
  stratum size: P = sum_s (N_s / F) x p_s.
- Unflagged: 60 random films; recall = P x F / (P x F + m x U) as in section 4.
- The 50 largest test budgets (the original set; v1 proposed labels carried over, user review still open) and the
  test budgets ranked 51-100 (new).
- Labels by the logged rule, proposed by Claude with a source note citing Wikipedia, IMDb or Box Office Mojo (never
  Wikidata itself); the user reviews (`user_label` overrides).
- Bar: weighted precision >= 0.95, estimated recall >= 0.90, <= 2 misses among the top 50, and <= 2 misses among
  ranks 51-100 (new, only stricter). If it fails: drop and explain (section 4).

**Code.** `src/00e_fetch_wikidata_links.py` (fetch); `src/13_franchise_baseline.py`: `build_flag()` adds the
Wikidata rule, `--groups` writes the group review sheet, `evaluate()` uses the strata weights and the ranks 51-100
group, `BAR` gains `next50_misses`; `weighted_precision()` tested in `tests/test_franchise.py`. The `--baseline`
stage is unchanged.

## Change log
- 2026-12-13: plan written. No API call made, no franchise figure computed.
- 2026-12-13: scripts written (`src/00d_fetch_tmdb_collections.py`, `src/13_franchise_baseline.py`, tests
  `tests/test_franchise.py`). The baseline stage was dry-run in a scratch folder with the title rule as a stand-in
  flag, only to test the code paths and built-in checks (fund every film matches the backtest at every s; the saved
  headline decisions are reproduced). This ran after sections 2-5 were fixed; its figures are not results and were
  not written to the project. No API call made yet (waiting for the user's key).
- 2026-12-13, labeling rule fixed before any label was written (after the fetch: 5,005 films, 9 not found, 1,129 in a
  collection, 748 collections; flag: 602 franchise films). A sheet film's true label is 1 if, before its release, an
  earlier theatrical feature film existed of which it is a sequel, prequel, spin-off, remake or reboot, or with which
  it shares a named film universe (e.g. the MonsterVerse); 0 for first films of a series and first film adaptations of
  books, TV series, games, comics or rides, and for films that only share a director, cast or title word. This is the
  broader sense of "franchise film" in the paper; it is stricter on the flag than TMDB's collections (remakes and
  spin-offs often sit outside them), so it can only lower the measured recall. Unsure cases are marked "unsure" in
  the source note for the user to decide; the user's `user_label` overrides any proposed label.
- 2026-12-13: fetch done (5,005 films, 9 not found by the API, 1,129 in a collection, 748 collections; key not
  written anywhere in the project). Flag: 602 franchise films (train 358, validation 91, test 153); 142 of the 144
  title-rule sequels flagged (not flagged: Hamlet 2, Super 8, both correctly). Proposed labels written to the sheet,
  each with a tag ([sequel] [prequel] [spin-off] [remake] [shared universe] [none]) and a source note; user_label
  blank. Preliminary score (not the official --evaluate): the flag fails the bar under the logged rule (precision
  0.98, estimated recall 0.80, 13 misses among the 50 largest test budgets) and under the two narrower readings
  checked alongside it (same series: recall 0.89, 8 misses; sequel or prequel only: recall 0.89, 3 misses).
  Waiting for the user's review.
- 2026-12-13: v1 not made official at the user's request; sheet renamed `franchise_check_tmdb_only.csv`. Version 2
  section written before the full Wikidata fetch. Disclosure: while choosing the source, read-only Wikidata queries
  were run on about 60 films: the 13 v1 top-50 misses, the v1 sheet's unsure and spot films (Dark Water, Death Note:
  The Last Name, Letters from Iwo Jima, New Year's Eve, Ted, The Endless, Arif V 216, Tenet, Jungle Cruise), 20
  films picked as likely false positives or small-country sequels (e.g. Onward, Luca, Turning Red, Housefull 2,
  Jolly LLB 2, Tiger Zinda Hai, Dolittle, Joker), and 16 original or first-instalment films (e.g. Frozen, Tangled,
  Coco, Star Trek, Logan, Wonder Woman); plus a type check of 12 group items. These probes shaped the choice of
  Wikidata, the titleType check and the catalogue exclusion. The probed films are listed in
  `outputs/verification/wikidata_probe_films.csv` and excluded from the v2 random samples (they stay in the fixed
  top-50 / ranks 51-100 sets if their budget puts them there).
- 2026-12-13, v2 run: Wikidata fetch (4,896 of 5,005 films found, 543 groups; cached rerun changes nothing). Group
  review: 400 groups flag a study film; 5 list articles dropped automatically; 11 catalogues / thematic trilogies
  excluded with the user's approval (`config/wikidata_group_exclusions.csv`). Flag: 903 franchise films (both sources
  525, Wikidata only 301, TMDB only 77); flagged share rises from 0.15 (2005) to 0.27 (2021-2022), the same direction
  as v1. All 13 v1 top-50 misses are now flagged; Onward, Luca, Frozen, Tenet are not. Labels proposed for the 200 new
  sheet rows (user_label blank). How the logged rule was applied in grey cases (same as for v1's Dolittle and The
  Little Prince): a new adaptation of a book, comic or game that had earlier films counts only if Wikipedia describes
  it as a remake, reboot, sequel or part of a film series; films that only share a title brand, director or star
  ("spiritual successors") count 0; earlier parts that are TV films or TV series do not count (rule: theatrical
  features). 16 rows are marked unsure. Preliminary score (not the official --evaluate): weighted precision 0.886
  (strata: both 30/30, Wikidata only 22/30, TMDB only 21/30), estimated recall 1.00 (0 of 60 unflagged missed),
  0 misses among the top 50 and 0 among ranks 51-100: FAIL on precision only. With every unsure row resolved in the
  flag's favour, precision would be 0.936, still below 0.95. Main error sources: Wikidata "follows" (P155) used for
  award or production order (Cell 211, Ethir Neechal, Ishkq in Paris, Badlapur), one wrong franchise assignment
  (DOA: Dead or Alive), and TMDB collections grouping unrelated films (Munafik, Kit Kittredge, Vysehrad). Waiting
  for the user's decision.
- 2026-12-13, decision (user): report the baseline although the flag failed the precision bar, with its measured
  accuracy and a strict-flag check (both sources agree). This departs from section 4's fallback ("drop and explain");
  logged in PAPER_CHANGES 2k. Official `--evaluate` on the proposed labels (user_label blank; 16 rows unsure): weighted
  precision 0.886, recall 1.00, top-50 / ranks 51-100 misses 0 / 0: FAIL. Strict flag: 525 films, precision 30/30,
  estimated recall 0.66, misses 13 / 7. `--baseline --accept-failed-bar` (the stage refuses without that switch):
  main flag, s = 0.5, franchise-only $15.98B (224 films, ROI 0.88) vs fund every film $16.80B: -0.82 [-3.75, +1.97];
  clearly better at s = 0.40 (+2.96), clearly worse at 0.60 (-4.61); models' headline minus franchise-only +0.82 to
  +2.11 at the three cutoffs, every interval includes 0. Strict flag: franchise-only -4.48 [-8.56, -0.77] vs fund
  every film; models +4.47 to +5.76, every interval above 0. Recheck (`tests/recheck_sensitivity.py`) 183 / 183;
  38 main-case files unchanged.
