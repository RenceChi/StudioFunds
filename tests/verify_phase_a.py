"""Phase A verification: independent re-checks of steps 0-6.

Does NOT import the pipeline (src/02_build_dataset.py). Each rule from CLAUDE.md is
re-implemented here and recomputed from the raw files, then compared with the tables the
pipeline wrote to data/processed. Track records are recomputed for EVERY eligible film.

Usage:  python -I -X utf8 tests/verify_phase_a.py
Output: outputs/verification/phase_a_verification.md (and printed lines)
"""
import calendar, csv, hashlib, json, re, unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, BUILD, CFG = ROOT / "data/raw", ROOT / "data/processed", ROOT / "outputs/build", ROOT / "config"
OUTDIR = ROOT / "outputs/verification"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ---- locked decisions (CLAUDE.md), written out again on purpose ----
Y0, Y1 = 2005, 2022
FLOOR = 10_000
SENS_FLOORS = (100_000, 1_000_000)
RT_MIN, RT_MAX = 40, 400
SPLITS = {"train": (2005, 2015), "validation": (2016, 2017), "test": (2018, 2022)}
CUTS = {"050": 0.5, "100": 1.0, "150": 1.5}
SHRINK_K = 3
TOP_CAST = 3
BASE_YEAR = 2022
LOST_IN_THAILAND = "151743"

R = []
def check(step, name, ok, detail=""):
    ok = bool(ok)
    R.append((step, name, "PASS" if ok else "FAIL", str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {step} | {name} | {detail}")
def note(step, name, detail):
    R.append((step, name, "NOTE", str(detail)))
    print(f"[NOTE] {step} | {name} | {detail}")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def ntitle(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)

def close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.isclose(a, b, rtol=1e-9, atol=1e-12) | (np.isnan(a) & np.isnan(b))

def imdb(path, cols):
    return pd.read_csv(path, sep="\t", dtype=str, na_values=["\\N"], keep_default_na=False,
                       quoting=csv.QUOTE_NONE, usecols=cols, chunksize=500_000)

# =============================== Step 0: raw files ===============================
man = json.load(open(RAW / "MANIFEST.json", encoding="utf-8"))
for f in man["files"]:
    p = RAW / f["file"]
    ok = p.exists() and p.stat().st_size == f["bytes"] and sha256(p) == f["sha256"]
    check("0 acquire", f"{f['file']} matches manifest (size + SHA-256)", ok)
rep = (BUILD / "merge_cleaning_report.md").read_text(encoding="utf-8")
man_sha = {Path(f["file"]).name: f["sha256"] for f in man["files"]}
rep_sha = dict(re.findall(r"^- (\S+): ([0-9a-f]{64})$", rep, re.M))
check("0 acquire", "build report used the same raw files as the manifest",
      rep_sha and all(man_sha.get(k) == v for k, v in rep_sha.items()), f"{len(rep_sha)} files compared")
check("0 acquire", "TMDB source is the Kaggle asaniczka dataset",
      any("asaniczka/tmdb-movies-dataset-2023-930k-movies" in f["source"] for f in man["files"]))

# =============================== Step 0c: CPI ===============================
cpi_m = pd.read_csv(RAW / "cpi/CPIAUCNS.csv")
cpi_m.columns = ["date", "cpi"]
cpi_m["cpi"] = pd.to_numeric(cpi_m.cpi, errors="coerce")
cpi_m["year"] = pd.to_datetime(cpi_m.date).dt.year
g = cpi_m.dropna().groupby("year").cpi
cpi = g.mean()[g.count() == 12]
bls = {2005: 195.3, 2010: 218.056, 2015: 237.017, 2020: 258.811, 2022: 292.655}   # BLS annual averages (2005 published to 1 decimal)
check("0c CPI", "annual averages match BLS published CPI-U (2005/10/15/20/22)",
      all(abs(cpi[y] - v) < 0.05 for y, v in bls.items()),
      ", ".join(f"{y}={cpi[y]:.3f}" for y in bls))

# =============================== load pipeline outputs ===============================
m = pd.read_csv(PROC / "master_films.csv", dtype=str, keep_default_na=False)
NUM = ["budget_nominal", "outcome_revenue_nominal", "budget_2022usd", "outcome_revenue_2022usd", "outcome_roi",
       "tmdb_runtime", "imdb_runtime", "runtime_min", "year", "imdb_startYear", "release_month", "holiday_window",
       "studio_max_prior", "n_companies", "n_production_countries", "country_us", "genres_missing"] + \
      [f"outcome_hit_{k}" for k in CUTS] + \
      [c for c in m.columns if re.match(r"(director|cast|actor\d)_(n_prior|has_history|med_roi|hit_rate)", c)] + \
      [c for c in m.columns if c.startswith("genre_")]
for c in NUM:
    m[c] = pd.to_numeric(m[c].replace("", np.nan), errors="coerce")
for c in ["eligible_primary", "usable_for_history", "eligible_budget_100000", "eligible_budget_1000000"]:
    m[c] = m[c].eq("True")
m["rd"] = pd.to_datetime(m.release_date, errors="coerce")
E = m[m.eligible_primary].copy()
P = m[m.usable_for_history].copy()
print(f"master {len(m):,}  eligible {len(E):,}  history pool {len(P):,}")

elig_csv = pd.read_csv(PROC / "eligible_2005_2022.csv", dtype=str, keep_default_na=False)
check("output", "eligible_2005_2022.csv has exactly the eligible films of master_films.csv",
      set(elig_csv.tmdb_id) == set(E.tmdb_id) and len(elig_csv) == len(E), f"{len(elig_csv):,} rows")
flist = json.load(open(BUILD / "feature_list.json", encoding="utf-8"))
check("output", "eligible CSV columns = identifiers + predictors + outcomes (feature_list.json)",
      list(elig_csv.columns) == flist["identifiers"] + flist["predictors"] + flist["outcomes_never_use_as_predictors"])

# =============================== Step 1 / checkpoint: window and split ===============================
check("1 window", "all eligible films released 2005-2022", E.year.between(Y0, Y1).all(),
      f"{int(E.year.min())}-{int(E.year.max())}")
check("1 window", "year column equals release_date year", (E.rd.dt.year == E.year).all())
exp_split = E.year.map(lambda y: next(k for k, (a, b) in SPLITS.items() if a <= y <= b))
check("split", "split label matches approved years (2005-15 / 16-17 / 18-22) for every film",
      (exp_split == E.split).all(), E.split.value_counts().reindex(list(SPLITS)).to_dict())
d = E.groupby("split").rd.agg(["min", "max"])
check("split", "periods do not overlap (train < validation < test)",
      d.loc["train", "max"] < d.loc["validation", "min"] and d.loc["validation", "max"] < d.loc["test", "min"])
exp_sub = E.year.map(lambda y: "" if y < 2018 else "2018-2019" if y <= 2019 else "2020-2021" if y <= 2021 else "2022")
check("split", "test_subperiod (2018-19 / COVID 2020-21 / 2022) correct", (exp_sub == E.test_subperiod).all(),
      E[E.split == "test"].test_subperiod.value_counts().to_dict())

# =============================== Step 2: cleaning rules ===============================
S = "2 clean"
check(S, "TMDB ids unique (eligible and master)", E.tmdb_id.is_unique and m.tmdb_id.is_unique)
check(S, "IMDb ids unique among eligible", E.tconst.is_unique and (E.tconst != "").all())
check(S, "status = Released", (E.status == "Released").all())
check(S, "not adult (TMDB and IMDb)", ((E.adult != "True") & (E.imdb_isAdult != "1")).all())
check(S, "budget >= $10k and revenue >= $10k (nominal)",
      ((E.budget_nominal >= FLOOR) & (E.outcome_revenue_nominal >= FLOOR)).all(),
      f"min budget {E.budget_nominal.min():,.0f}, min revenue {E.outcome_revenue_nominal.min():,.0f}")
check(S, "budget != revenue (placeholder rule)", (E.budget_nominal != E.outcome_revenue_nominal).all())
exp_rt = np.where(E.tmdb_runtime >= RT_MIN, E.tmdb_runtime, E.imdb_runtime)
check(S, "runtime = TMDB if >= 40 else IMDb", close(exp_rt, E.runtime_min).all(),
      E.runtime_source.value_counts().to_dict())
check(S, "runtime_source label consistent",
      ((E.tmdb_runtime >= RT_MIN) == (E.runtime_source == "tmdb")).all())
check(S, "40 <= runtime <= 400", E.runtime_min.between(RT_MIN, RT_MAX).all(),
      f"{E.runtime_min.min():.0f}-{E.runtime_min.max():.0f}")
check(S, "IMDb link required, titleType = movie",
      ((E.tconst != "") & (E.imdb_titleType == "movie")).all())
check(S, "match confidence is high / medium / manual only",
      E.match_confidence.isin(["high", "medium", "manual"]).all(), E.match_confidence.value_counts().to_dict())
hi = E[E.match_confidence == "high"]
check(S, "high-confidence matches use TMDB's own imdb_id", (hi.tconst == hi.tmdb_imdb_id).all())
auto = E[E.match_confidence != "manual"]
yd = (auto.imdb_startYear - auto.year).abs()
check(S, "IMDb start year within 1 of release year (automatic matches)", (yd.dropna() <= 1).all(),
      f"max diff {yd.max():.0f}")
noyr = auto[auto.imdb_startYear.isna()]
check(S, "IMDb start year known for every automatic match (else the year check cannot run)", noyr.empty,
      "; ".join(f"{a} [{b}, {c}, ROI {d:.1f}]" for a, b, c, d in
                zip(noyr.title, noyr.tmdb_id, noyr.tconst, noyr.outcome_roi)))
man_y = E[E.match_confidence == "manual"]
note(S, "manual matches: IMDb year difference", f"{len(man_y)} films, max |diff| "
     f"{(man_y.imdb_startYear - man_y.year).abs().max():.0f}")
med = E[E.match_confidence == "medium"]
med_ok = [(ntitle(r.imdb_primaryTitle) in (ntitle(r.title), ntitle(r.original_title)) or
           ntitle(r.imdb_originalTitle) in (ntitle(r.title), ntitle(r.original_title)))
          and abs(r.imdb_runtime - r.tmdb_runtime) <= 5 for r in med.itertuples()]
check(S, "medium matches: same title, year +/-1, runtime +/-5", all(med_ok), f"{len(med)} films")

mm = pd.read_csv(CFG / "manual_matches.csv", dtype=str)
mx = m.set_index("tmdb_id")
check(S, "manual_matches.csv applied", all(mx.loc[r.tmdb_id, "tconst"] == r.tconst for r in mm.itertuples()
                                           if r.tmdb_id in mx.index), f"{len(mm)} entries")
ex = pd.read_csv(CFG / "manual_exclusions.csv", dtype=str)
check(S, "manual exclusions (Taxiwala 520393, 506664) not in sample",
      not set(ex.tmdb_id) & set(E.tmdb_id) and {"520393", "506664"} <= set(ex.tmdb_id))
check(S, "every manual exclusion is out of the sample and the history pool",
      not set(ex.tmdb_id) & (set(E.tmdb_id) | set(m.tmdb_id[m.usable_for_history])), f"{len(ex)} entries")
check(S, "Lost in Thailand (151743) kept", LOST_IN_THAILAND in set(E.tmdb_id))
# 2026-12-12: unsourced-budget films from the ROI > 50 spot-check are kept and flagged, not changed
KEEP_FLAGGED = {"151743", "134380", "9687", "437109", "390497", "640344", "123377"}
kf = E[E.tmdb_id.isin(KEEP_FLAGGED)]
check(S, "Lost in Thailand + 6 unsourced-budget films kept in the sample with extreme_roi = 1",
      len(kf) == len(KEEP_FLAGGED) and (kf.extreme_roi == "1").all(), f"{len(kf)}/{len(KEEP_FLAGGED)}")
check(S, "extreme_roi = 1 exactly when ROI > 50", ((E.outcome_roi > 50) == (E.extreme_roi == "1")).all(),
      f"{int((E.extreme_roi == '1').sum())} films")
check(S, "The Book of Mormon stage musical (1814199) excluded from sample and history pool",
      "1814199" not in set(E.tmdb_id) and "1814199" not in set(m.tmdb_id[m.usable_for_history]))
ph = m[(m.budget_nominal == 10_000) & (m.outcome_revenue_nominal == 100_000)]
check(S, "no $10,000 / $100,000 placeholder films in sample or history pool",
      not (ph.eligible_primary | ph.usable_for_history).any(), f"{len(ph)} such records, all excluded")
pool_auto = m[m.usable_for_history & (m.match_confidence != "manual")]
check(S, "every automatic match in the history pool has a known IMDb year",
      pool_auto.imdb_startYear.notna().all(), f"{len(pool_auto):,} pool films")

ALT_CUT = re.compile(  # copied from common.ALT_CUT: verifies the rule was applied, not its wording
    r"extended (?:edition|cut|version)|director'?s cut|ultimate (?:edition|cut)|special (?:extended )?edition"
    r"|collector'?s edition|anniversary edition|\bremaster(?:ed)?\b|\bre-?release\b|black (?:&|and) chrome"
    r"|theatrical cut|alternat(?:e|ive) (?:edition|cut|version)|\bin imax\b|imax (?:edition|version)"
    r"|\bfan ?edit\b|\bedit$|\bedition\)?$|edition scenes|behind the scenes|the making of|making-of", re.I)
check(S, "no alternate cut / re-release titles", not E.title.str.contains(ALT_CUT).any())
broad = E[E.title.str.contains(r"\b(?:edition|cut|version|3d|imax|re-?issue|restored|4k|uncut|unrated)\b",
                               case=False, regex=True)]
note(S, "titles with edition-like words that remain (for a human glance)",
     "; ".join(f"{t} ({y:.0f})" for t, y in zip(broad.title, broad.year)) or "none")

E["tn"] = E.title.map(ntitle)
dup_ty = E[E.duplicated(["tn", "year"], keep=False)]
check(S, "no repeated (normalized title, year) among eligible", dup_ty.empty,
      "; ".join(f"{a} {b:.0f} [{c}]" for a, b, c in zip(dup_ty.title, dup_ty.year, dup_ty.tmdb_id)) or "")
copies, same_money = [], 0
for _, grp in E.groupby(["budget_nominal", "outcome_revenue_nominal"]):
    if len(grp) < 2:
        continue
    same_money += len(grp)
    t = list(zip(grp.tn, grp.title))
    copies += [f"{a[1]} / {b[1]}" for i, a in enumerate(t) for j, b in enumerate(t)
               if i != j and b[0] and b[0] in a[0]]
check(S, "no copied money (same budget+revenue, one title contains the other)", not copies, "; ".join(copies))
note(S, "films sharing exact budget+revenue with another eligible film (different titles)", same_money)
rep_money = E.groupby(["budget_nominal", "outcome_revenue_nominal"]).filter(lambda d: len(d) >= 3)
note(S, "money pairs repeated by 3+ films (possible placeholder values)",
     "; ".join(f"${b:,.0f} / ${v:,.0f}: {n} films ({', '.join(sorted(set(l)))})" for (b, v), n, l in
               zip(rep_money.groupby(["budget_nominal", "outcome_revenue_nominal"]).size().index,
                   rep_money.groupby(["budget_nominal", "outcome_revenue_nominal"]).size().values,
                   rep_money.groupby(["budget_nominal", "outcome_revenue_nominal"]).original_language.agg(list))))
seq = E[E.title.str.contains(r"\bpart (?:1|2|one|two|i|ii)\b", case=False)]
seq_pairs = seq.groupby(["budget_nominal", "outcome_revenue_nominal"]).filter(lambda d: len(d) > 1)
note(S, "multi-part films carrying identical money (likely one combined figure)",
     "; ".join(seq_pairs.title) or "none")

# --- fidelity to raw TMDB and completeness of the funnel ---
tcols = ["id", "title", "status", "release_date", "budget", "revenue", "runtime", "adult", "imdb_id"]
t = pd.read_csv(RAW / "tmdb/TMDB_movie_dataset_v11.csv", usecols=tcols, dtype=str, keep_default_na=False)
n_raw = len(t)
for c in ("budget", "revenue"):
    t[c] = pd.to_numeric(t[c], errors="coerce")
raw_keys = set(zip(t.id, t.budget, t.revenue, t.release_date, t.title))
# researcher budget corrections (2026-12-12): the only allowed edit, each from a published source
bc = pd.read_csv(CFG / "budget_corrections.csv", dtype={"tmdb_id": str})
bc_new = dict(zip(bc.tmdb_id, bc.corrected_budget.astype(float)))
bc_old = dict(zip(bc.tmdb_id, bc.tmdb_budget.astype(float)))
raw_budget = dict(zip(t.id, t.budget))
fid = [(r.tmdb_id, bc_old.get(r.tmdb_id, r.budget_nominal), r.outcome_revenue_nominal, r.release_date[:10], r.title)
       in raw_keys for r in E.itertuples()]
check(S, "every eligible film's title, date, budget, revenue equal a raw TMDB record (only edits: budget_corrections.csv)",
      all(fid), f"{len(fid) - sum(fid)} mismatches")
mi = m.set_index("tmdb_id")
bc_ok = [i in mi.index and raw_budget.get(i) == bc_old[i] and mi.loc[i, "budget_nominal"] == bc_new[i]
         and float(mi.loc[i, "budget_tmdb_original"]) == bc_old[i] and mi.loc[i, "budget_source"].startswith("corrected")
         for i in bc.tmdb_id]
check(S, "budget corrections applied: raw TMDB budget as listed, corrected figure used, original kept",
      all(bc_ok), f"{sum(bc_ok)}/{len(bc)} films")
check(S, "every film without a correction uses its raw TMDB budget (budget_source = tmdb)",
      (m.budget_source[~m.tmdb_id.isin(bc.tmdb_id)] == "tmdb").all())
check(S, "budget corrections have a source and a URL", bc.source.notna().all() and bc.source_url.str.startswith("http").all())
t["y"] = pd.to_datetime(t.release_date, errors="coerce").dt.year
cand = t[(t.budget >= FLOOR) & (t.revenue >= FLOOR) & (t.budget != t.revenue) & (t.status == "Released")
         & (t.adult != "True") & t.y.between(Y0, Y1)]
cand_ids = set(cand.id)
check(S, "every eligible film is a raw candidate (floors, Released, non-adult, window)", set(E.tmdb_id) <= cand_ids)
miss = cand_ids - set(m.tmdb_id)
check(S, "every raw candidate reached master_films.csv (none silently lost)", not miss, f"{len(miss)} missing")
out_c = m[m.tmdb_id.isin(cand_ids) & ~m.eligible_primary]
check(S, "every candidate not in the sample has a recorded exclusion reason",
      (out_c.exclusion_reason != "").all(), f"{len(out_c):,} excluded candidates")
pos_ids = set(t.id[(t.budget > 0) & (t.revenue > 0)])
check(S, "master_films.csv holds every TMDB id with budget > 0 and revenue > 0",
      pos_ids <= set(m.tmdb_id) or len(pos_ids - set(m.tmdb_id)) == 0, f"{len(pos_ids - set(m.tmdb_id))} missing")
exc = pd.read_csv(PROC / "excluded_records.csv.gz", usecols=["tmdb_id"], dtype=str)
check(S, "funnel adds up: raw records = eligible + excluded_records", n_raw == len(E) + len(exc),
      f"{n_raw:,} = {len(E):,} + {len(exc):,}")
check(S, "no excluded record is also eligible", not set(exc.tmdb_id) & set(E.tmdb_id) or
      exc[exc.tmdb_id.isin(E.tmdb_id)].shape[0] == 0,
      f"{exc[exc.tmdb_id.isin(E.tmdb_id)].shape[0]} overlap rows (repeated raw records of eligible ids are expected)")
del t

# --- CPI applied ---
fac = cpi[BASE_YEAR] / E.year.map(cpi)
check(S, "budget and revenue in 2022 $ = nominal x CPI(2022)/CPI(year)",
      close(E.budget_2022usd, E.budget_nominal * fac).all() and
      close(E.outcome_revenue_2022usd, E.outcome_revenue_nominal * fac).all())

# --- sensitivity floors ---
for b in SENS_FLOORS:
    check(S, f"sensitivity sample ${b:,} = main sample with budget >= ${b:,}",
          (m[f"eligible_budget_{b}"] == (m.eligible_primary & (m.budget_nominal >= b))).all(),
          f"{int(m[f'eligible_budget_{b}'].sum()):,} films")

# =============================== Step 3: IMDb credits ===============================
S = "3 credits"
tcs = set(m.tconst[m.tconst != ""])
dirs = {}
for ch in imdb(RAW / "imdb/title.crew.tsv.gz", ["tconst", "directors"]):
    ch = ch[ch.tconst.isin(tcs) & ch.directors.notna()]
    dirs.update({a: b.split(",") for a, b in zip(ch.tconst, ch.directors)})
pr = pd.concat([ch[ch.tconst.isin(tcs) & ch.category.isin(["actor", "actress"])]
                for ch in imdb(RAW / "imdb/title.principals.tsv.gz", ["tconst", "ordering", "nconst", "category"])])
pr["ordering"] = pr.ordering.astype(int)
pr = pr.sort_values(["tconst", "ordering"]).drop_duplicates(["tconst", "nconst"])
cast_all = pr.groupby("tconst").nconst.agg(list).to_dict()
both = m[m.tconst != ""]
d_ok = (both.tconst.map(lambda x: ";".join(dirs.get(x, []))) == both.director_ids)
c_ok = (both.tconst.map(lambda x: ";".join(cast_all.get(x, [])[:TOP_CAST])) == both.cast_ids)
check(S, "director ids equal IMDb title.crew (every linked film)", d_ok.all(), f"{(~d_ok).sum()} differ of {len(both):,}")
check(S, "top-3 cast equal IMDb title.principals actor/actress by billing order", c_ok.all(),
      f"{(~c_ok).sum()} differ")
note(S, "eligible films with >= 1 director / >= 1 cast credit",
     f"{(E.director_ids != '').mean():.3f} / {(E.cast_ids != '').mean():.3f}")

# =============================== Step 4: track records (all eligible films) ===============================
S = "4 track records"
check(S, "history pool passes the same quality rules (floors, runtime, movie, linked) and ends 2022",
      ((P.budget_nominal >= FLOOR) & (P.outcome_revenue_nominal >= FLOOR) & P.runtime_min.between(RT_MIN, RT_MAX)
       & (P.imdb_titleType == "movie") & (P.tconst != "") & (P.year <= Y1)).all())
check(S, "pool contains pre-2005 films", (P.year < Y0).sum() > 0, f"{int((P.year < Y0).sum()):,} pre-2005 films")
check(S, "every eligible film is in the pool", set(E.tmdb_id) <= set(P.tmdb_id))

pool_date = dict(zip(P.tconst, P.rd))
pool_roi = dict(zip(P.tconst, P.outcome_roi))
by_dir, by_act, by_co = defaultdict(set), defaultdict(set), defaultdict(set)
SUFFIX = re.compile(r"^(inc|ltd|llc|llp|co|corp|s\.?a|s\.?l|gmbh|limited|incorporated)\.?$", re.I)
def companies(s):
    out = []
    for part in [x.strip() for x in s.split(",") if x.strip()]:
        if out and SUFFIX.match(part):
            out[-1] += ", " + part
        else:
            out.append(part)
    return out
for r in P.itertuples():
    for p in dirs.get(r.tconst, []):
        by_dir[p].add(r.tconst)
    for p in cast_all.get(r.tconst, []):
        by_act[p].add(r.tconst)
    for c in companies(r.production_companies):
        by_co[c].add(r.tconst)
pd_sorted = np.sort(P.rd.values)
roi_by_date = P.sort_values("rd").outcome_roi.to_numpy(float)

def recompute(keys, table, cutoff, own):
    films = set().union(*[table.get(k, set()) for k in keys]) if keys else set()
    return [f for f in films if f != own and pool_date[f] <= cutoff]

rows, latest_gap = [], []
for r in E.itertuples():
    cutoff = r.rd - pd.DateOffset(years=1)
    n = int(np.searchsorted(pd_sorted, np.datetime64(cutoff), side="right"))
    base_roi = np.median(roi_by_date[:n])
    base_hit = {k: (roi_by_date[:n] > c).mean() for k, c in CUTS.items()}
    out = {"tmdb_id": r.tmdb_id}
    ds, cs = dirs.get(r.tconst, []), cast_all.get(r.tconst, [])[:TOP_CAST]
    groups = [("director", ds, by_dir), ("cast", cs, by_act)] + \
             [(f"actor{j + 1}", cs[j:j + 1], by_act) for j in range(TOP_CAST)]
    for name, keys, table in groups:
        prior = recompute(keys, table, cutoff, r.tconst)
        if prior:
            latest_gap.append((r.rd - max(pool_date[f] for f in prior)).days)
        rois = np.array([pool_roi[f] for f in prior], float)
        k = len(prior)
        out[f"{name}_n_prior"] = k if keys else np.nan
        out[f"{name}_has_history"] = int(k > 0)
        out[f"{name}_med_roi"] = base_roi if k == 0 else (k * np.median(rois) + SHRINK_K * base_roi) / (k + SHRINK_K)
        for kk, c in CUTS.items():
            out[f"{name}_hit_rate_{kk}"] = (base_hit[kk] if k == 0 else
                                            (k * (rois > c).mean() + SHRINK_K * base_hit[kk]) / (k + SHRINK_K))
    cos = companies(r.production_companies)
    out["studio_max_prior"] = max(len(recompute([c], by_co, cutoff, r.tconst)) for c in cos) if cos else np.nan
    rows.append(out)
T = pd.DataFrame(rows).set_index("tmdb_id")
Ei = E.set_index("tmdb_id").loc[T.index]
bad = {c: int((~close(T[c], Ei[c])).sum()) for c in T.columns}
check(S, "all track-record features recomputed independently for every eligible film match",
      sum(bad.values()) == 0, f"{len(T):,} films x {len(T.columns)} columns; "
      + (", ".join(f"{c}: {v}" for c, v in bad.items() if v) or "0 differences"))
check(S, "no prior film is less than 12 months before the target (min gap, days)",
      min(latest_gap) >= 365, f"min gap {min(latest_gap)} days over {len(latest_gap):,} feature groups")
ex_film = E[(E.director_n_prior > 0)].iloc[0]
note(S, "example", f"{ex_film.title} ({ex_film.release_date}): director_n_prior={ex_film.director_n_prior:.0f}")

# leakage probe: the film's own outcome must not move its own features
probe = E.sample(200, random_state=1)
changed = 0
for r in probe.itertuples():
    cutoff = r.rd - pd.DateOffset(years=1)
    own_in = any(r.tconst in recompute(k, tb, cutoff, "") for k, tb in
                 [(dirs.get(r.tconst, []), by_dir), (cast_all.get(r.tconst, [])[:TOP_CAST], by_act)])
    changed += own_in
check(S, "a film never appears in its own track record (probe, 200 films)", changed == 0)

# =============================== Step 5: labels ===============================
S = "5 labels"
check(S, "ROI = (revenue - budget) / budget, nominal",
      close(E.outcome_roi, (E.outcome_revenue_nominal - E.budget_nominal) / E.budget_nominal).all())
check(S, "ROI identical in 2022 dollars (inflation cancels)",
      close(E.outcome_roi, E.outcome_revenue_2022usd / E.budget_2022usd - 1).all())
for k, c in CUTS.items():
    check(S, f"hit_{k} = 1 iff ROI > {c}", ((E.outcome_roi > c).astype(int) == E[f"outcome_hit_{k}"]).all(),
          f"hit rate {E[f'outcome_hit_{k}'].mean():.3f}")
tie = {c: int(np.isclose(E.outcome_roi, c).sum()) for c in CUTS.values()}
note(S, "films with ROI exactly at a cutoff (only these change if hit means > instead of >=)", tie)
note(S, "extreme ROI > 50 (kept, listed in spot_check.csv)", int((E.outcome_roi > 50).sum()))
sc = pd.read_csv(BUILD / "spot_check.csv", dtype=str)
check(S, "Lost in Thailand is listed for the spot-check", LOST_IN_THAILAND in set(sc.tmdb_id))
check(S, "every ROI > 50 film is in spot_check.csv", set(E.tmdb_id[E.outcome_roi > 50]) <= set(sc.tmdb_id))

# =============================== Step 6: features and leakage ===============================
S = "6 features"
preds = flist["predictors"]
FORBID = re.compile(r"vote|popular|rating|revenue|outcome|^roi|^hit|gross", re.I)
check(S, "predictors exclude revenue, votes, popularity, ROI, hit labels", not [p for p in preds if FORBID.search(p)])
check(S, "vote_average / vote_count / popularity absent from every output table",
      not [c for c in m.columns if re.search(r"vote|popular", c)])
check(S, "outcomes listed separately and not among predictors",
      not set(flist["outcomes_never_use_as_predictors"]) & set(preds))
check(S, "release_month = month of release date", (E.rd.dt.month == E.release_month).all())
seas = E.release_month.map(lambda x: ["winter", "spring", "summer", "autumn"][int(x) % 12 // 3])
check(S, "release_season from month (DJF winter, MAM spring, JJA summer, SON autumn)", (seas == E.release_season).all())

def nth_weekday(y, mo, wd, nth):   # nth=-1: last
    days = [d for d in range(1, calendar.monthrange(y, mo)[1] + 1) if calendar.weekday(y, mo, d) == wd]
    return pd.Timestamp(y, mo, days[nth])
def holiday(dt):
    y = dt.year
    mem = nth_weekday(y, 5, calendar.MONDAY, -1)
    tg = nth_weekday(y, 11, calendar.THURSDAY, 3)
    return int(mem - pd.Timedelta(days=5) <= dt <= mem
               or pd.Timestamp(y, 6, 28) <= dt <= pd.Timestamp(y, 7, 7)
               or abs((dt - tg).days) <= 3
               or dt >= pd.Timestamp(y, 12, 15) or dt <= pd.Timestamp(y, 1, 3))
hw = E.rd.map(holiday)
check(S, "holiday_window = Memorial Day week (Wed-Mon), Jun 28-Jul 7, Thanksgiving +/-3 d, Dec 15-Jan 3",
      (hw == E.holiday_window).all(), f"share in window {E.holiday_window.mean():.3f}")
gl = E.genres.map(lambda s: {g.strip() for g in s.split(",") if g.strip()})
gcols = [c for c in preds if c.startswith("genre_") and c != "genres_missing"]
def gname(c):
    return c[6:].replace("_", " ")
g_ok = all(((gl.map(lambda v, n=gname(c): int(n in {x.lower() for x in v}))) == E[c]).all() for c in gcols)
check(S, "genre dummies match TMDB genres", g_ok and (gl.map(lambda v: int(not v)) == E.genres_missing).all(),
      f"{len(gcols)} genres, missing {int(E.genres_missing.sum())}")
check(S, "country_us / n_production_countries match TMDB",
      (E.production_countries.str.contains("United States of America").astype(int) == E.country_us).all() and
      (E.production_countries.map(lambda s: len([x for x in s.split(",") if x.strip()])) == E.n_production_countries).all())
check(S, "budget predictor is the CPI-adjusted budget (2022 $)", "budget_2022usd" in preds)

# single-feature AUC on train: a leaked outcome would show as a near-perfect single predictor
tr = E[E.split == "train"]
auc = {}
for p in preds:
    x = pd.to_numeric(tr[p], errors="coerce")
    if x.notna().sum() < 100 or x.nunique() < 2:
        continue
    a = roc_auc_score(tr.outcome_hit_100, x.fillna(x.median()))
    auc[p] = max(a, 1 - a)
top = sorted(auc.items(), key=lambda kv: -kv[1])[:5]
check(S, "no single predictor separates hits almost perfectly on train (max AUC < 0.80)", top[0][1] < 0.80,
      ", ".join(f"{k}={v:.3f}" for k, v in top))
check(S, "sequel_title_rule not a predictor (franchise flag deferred; kept in master_films only)",
      "sequel_title_rule" not in flist["predictors"] and "sequel_title_rule" not in elig_csv.columns,
      f"{int(E.sequel_title_rule.astype(int).sum())} films flagged in master")

# =============================== open items and doc consistency ===============================
S = "open items"
amb = pd.read_csv(BUILD / "ambiguous_matches.csv", dtype=str)
amb_m = m[m.tmdb_id.isin(amb.tmdb_id)]
in_win = amb_m[amb_m.year.between(Y0, Y1) & (amb_m.budget_nominal >= FLOOR) & (amb_m.outcome_revenue_nominal >= FLOOR)
               & (amb_m.match_confidence == "review") & ~amb_m.tmdb_id.isin(ex.tmdb_id)]   # manual rejects are decided
note(S, "ambiguous_matches.csv", f"{len(amb)} rows; {len(in_win)} would-be study films (2005-22, above floors) "
     f"held out pending manual review")
claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
counts = E.split.value_counts()
stated = re.search(r"([\d,]+) / ([\d,]+) / ([\d,]+) = [\d,]+ films", claude)
note(S, "CLAUDE.md split counts vs current data",
     f"CLAUDE.md says {stated.group(0) if stated else '?'}; current {counts['train']:,} / "
     f"{counts['validation']:,} / {counts['test']:,}")

# =============================== report ===============================
res = pd.DataFrame(R, columns=["step", "check", "result", "detail"])
n_pass, n_fail, n_note = (res.result == "PASS").sum(), (res.result == "FAIL").sum(), (res.result == "NOTE").sum()
md = [f"# Phase A verification\n", f"Run on {pd.Timestamp.now():%Y-%m-%d %H:%M}. Script: `tests/verify_phase_a.py` "
      f"(independent of the pipeline).\n", f"**{n_pass} PASS, {n_fail} FAIL, {n_note} notes.** "
      f"Sample: {len(E):,} films ({counts['train']:,} / {counts['validation']:,} / {counts['test']:,}).\n",
      "| step | check | result | detail |", "|---|---|---|---|"]
md += [f"| {a} | {b} | {c} | {str(d).replace('|', '/')} |" for a, b, c, d in R]
(OUTDIR / "phase_a_verification.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"\n{n_pass} PASS, {n_fail} FAIL, {n_note} NOTE -> {OUTDIR / 'phase_a_verification.md'}")
