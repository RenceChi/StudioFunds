# Included vs excluded films: comparison plan (written 2026-12-13, before any figure is computed)

Paper 3.2 promises: "The final sample size and year range will be reported after the data audit, together with a
comparison of included and excluded films." Paper 3.12 assumes the sample "tends to favor larger productions". This
plan fixes how that comparison is made, so the limitations text rests on a measured difference, not an assumption.

Scope: description only. Nothing in the sample, the models, the thresholds or any result changes. No reweighting or
correction of the results is attempted; the comparison tells the reader whom the results describe. The 38 main-case
files must stay byte-identical.

## 1. The two groups
**Included:** the 5,005 study films (`data/processed/eligible_2005_2022.csv`, frozen sha256 `6410f585...`).

**Excluded for money (the comparison pool):** feature films of the same years that pass the study's non-money rules
but have no usable budget and revenue. Built from the raw Kaggle TMDB file and IMDb `title.basics` with the same
rules as the sample, so the two groups differ only in their money:
- TMDB status "Released", TMDB release year 2005-2022, not adult (TMDB `adult` and IMDb `isAdult`).
- TMDB's own `imdb_id` points to an IMDb title with titleType `movie`.
- Runtime 40-400 minutes (TMDB runtime if >= 40, else IMDb `runtimeMinutes`; the study's rule).
- Title not matching the alternate-cut pattern (`common.ALT_CUT`).
- Not the same film as an included one (neither its TMDB id nor its IMDb id is in the sample). One record per IMDb
  id: the one with the most money fields filled, then the lowest TMDB id.
- Fails the money rules: budget or revenue missing or zero, below $10k, budget equal to revenue, or the
  $10,000 / $100,000 placeholder pair. Researcher exclusions for bad data (`config/manual_exclusions.csv`) are left
  out of the pool and counted separately.

Pool subgroups, reported as separate columns: **neither** budget nor revenue; **budget only**; **revenue only**;
**both present but implausible** (fails a floor, equal values or the placeholder pair).

Known asymmetry, reported as a check: the pool needs TMDB's own IMDb link, while the pipeline also matched some
sample films by title. The script counts how many sample films would fail the pool's screens.

## 2. What is compared (defined now; computed from the raw records for both groups, so definitions match)
1. Release year: median; share in 2005-2015, 2016-2017, 2018-2022.
2. Runtime (minutes): median.
3. Original language: share English; share for each of the 8 most common languages in the combined set; other.
4. Production country: share listing the United States; share with none listed.
5. Production companies: share with none listed; median number listed; share listing at least one of the 50 most
   frequent companies in the combined set (a size proxy; neither group alone defines the list).
6. Genres: share for each TMDB genre; share with none listed.
7. TMDB vote count and popularity: median, share with >= 100 votes. These are after-release visibility measures,
   used only to describe who is in the sample (they are never model inputs).
8. Money where it exists: median budget (budget-only and implausible subgroups) and median revenue (revenue-only),
   in 2022 dollars with the study's CPI series, against the sample.

**Size of a difference:** standardized mean difference (SMD), included minus pool: for shares
(p1 - p2) / sqrt((p1(1 - p1) + p2(1 - p2)) / 2); for year and runtime the same with means and SDs; for vote count
on log(1 + votes). |SMD| >= 0.1 is called a notable difference (the usual balance convention). No p-values: the pool
is large, so tests would flag trivial differences.

## 3. Coverage tables
Inclusion rate = included / (included + pool), overall and by: release year; language (English and the 8 largest
others); US vs non-US production; TMDB vote-count band (0-9, 10-99, 100-999, >= 1,000); genre.

**Well-known films:** the section 2 comparison repeated for films with >= 100 TMDB votes only. It shows whether
money is missing for visible films, not just obscure ones. Also listed: the 30 pool films with the most votes,
with their money status.

## 4. Outputs and checks
- Script `src/15_included_vs_excluded.py`, run with `python -I -X utf8` (raw data are untrusted).
- Outputs:
  - report `outputs/build/included_vs_excluded.md`;
  - all figures in `included_vs_excluded.json`;
  - the pool list (TMDB id, IMDb id, title, year, money status) in `included_vs_excluded_pool.csv`;
  - one figure, inclusion rate by year and by vote-count band, in `outputs/build/figures/`.
- Built-in checks:
  - The sample has 5,005 films and its sha256 matches.
  - The pool and the sample share no TMDB id and no IMDb id, and the pool has one row per IMDb id.
  - Every pool film fails at least one money rule.
  - Count of sample films that would fail the pool's non-money screens (expected: those matched by title only).
- After the run:
  - Draft the paper text: the sample-size and comparison sentence for 3.2, and the 3.12 limitation, worded from
    the measured differences. Add them as a new row in `docs/PAPER_CHANGES.md` and update row 2z.
  - Update `CLAUDE.md`, `DEVELOPMENT.md`, `docs/NEXT_SESSION.md` and `docs/SESSION_LOG.md`.
  - Verify with `sha256sum -c tests/main_case_fingerprints.sha256`.

## 5. What would change the plan
Nothing in sections 1-3 is changed after the figures are seen. If a rule turns out to be impossible to apply as
written (e.g. a field is absent), the change and its reason are logged below with the date before the report is
written.

## Change log
- 2026-12-13: plan written. No comparison figure computed. (The data build report already has a small table of
  included films vs films excluded despite having budget and revenue; that table is a different contrast and is
  not reused.)
- 2026-12-13, run (`src/15_included_vs_excluded.py`): rules applied as written. Points the plan left open were
  settled in the code before the first run: (a) raw TMDB records are first reduced to one per TMDB id, keeping the
  most complete, as the build does; (b) 17 researcher exclusions and 2 films whose money passes the rules but which
  the build excluded for another reason are left out of the pool and counted in the report; (c) visibility uses the
  snapshot's vote counts. Check as expected: 28 study films carry an IMDb id that differs from TMDB's own link
  (title or manual match by the pipeline), and 27 of them fail the pool's screens. A rerun reproduced the JSON byte
  for byte; the 38 main-case files are unchanged. One cosmetic fix after the first look: a bar label printed 0.4%
  as "0%". No figure changed.
- Result: 5,005 included of 135,273 eligible (3.7%); pool 130,268 (neither figure 116,191, budget only 10,020,
  revenue only 3,705, both implausible 352); 34 measures with |SMD| >= 0.1. Paper text: `docs/PAPER_CHANGES.md`
  rows 2dd (3.2) and 2z (3.12).
