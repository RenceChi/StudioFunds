"""Steps 2-6 - Film ROI dataset pipeline (study window 2005-2022).

Based on the partner's build_dataset.py (Downloads/film_roi, 2026-12-09), adopted as the single
pipeline on 2026-12-11. Changes from the partner's version (see CLAUDE.md, decisions 2026-12-11):
  * floors: budget >= $10k and revenue >= $10k (sensitivity floors $100k and $1M)
  * CPI: FRED CPIAUCNS annual average (data/raw/cpi), base year 2022
  * runtime: TMDB if >= 40 min, else IMDb runtimeMinutes (was: only when TMDB is 0)
  * alternate cuts / re-releases dropped by title pattern (common.ALT_CUT)
  * TMDB records claiming the same IMDb title: keep one (plausible money, then match
    confidence, then lowest TMDB id) instead of sending all of them to review
  * money copied from another film (same budget and revenue, title contains the other's title)
    dropped, keeping the original
  * Lost in Thailand kept (manual exclusions in config/manual_exclusions.csv)
  * IMDb title with no year sent to review; $10,000 / $100,000 placeholder money dropped
    (both 2026-12-11, after tests/verify_phase_a.py found The Book of Mormon stage musical)
  * budget corrections from a published source (config/budget_corrections.csv) and 5 more manual
    exclusions (2026-12-12, after the spot-check of films with ROI > 50)
  * hit = ROI > cutoff (was >=); sequel_title_rule kept in master_films but removed from the
    predictors until a validated franchise flag exists; Seediq Bale Parts 1-2 excluded (2026-12-12)
  * paths: raw files from data/raw, tables to data/processed, reports to outputs/build

Usage:  python -I -X utf8 src/02_build_dataset.py
Needs:  pandas, numpy.
No randomness except the seeded spot-check / leakage-check samples.
"""
import csv, gzip, hashlib, json, re, sys, unicodedata
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ALT_CUT, ROOT, SPLITS  # noqa: E402
from common import norm as norm_compact  # noqa: E402  (letters and digits only, for copy detection)

# ---------------- settings (every methodological choice) ----------------
START_YEAR, END_YEAR = 2005, 2022
BUDGET_MIN, REVENUE_MIN = 10_000, 10_000          # nominal US$ (decided 2026-12-11)
BUDGET_SENSITIVITY = (100_000, 1_000_000)
MIN_RUNTIME = 40
MAX_RUNTIME = 400          # above this the value is treated as invalid (e.g. 999 placeholders)
# exact (budget, revenue) pairs judged to be placeholder values, dropped from sample and history pool
# (decided 2026-12-11: 22 mostly Iranian records carry exactly $10,000 / $100,000)
PLACEHOLDER_MONEY = {(10_000, 100_000)}
CPI_REFERENCE_YEAR = 2022
USD = f"{CPI_REFERENCE_YEAR}usd"
HIT_CUTOFFS = {"050": 0.5, "100": 1.0, "150": 1.5}  # hit if ROI > cutoff (paper 3.3 "exceeds"; decided 2026-12-12)
GAP = pd.DateOffset(months=12)
TOP_CAST = 3
SHRINK_K = 3              # weight of the baseline, in prior films (decided 2026-12-11)
SEED = 42

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"          # data tables (never committed)
REP = ROOT / "outputs" / "build"           # reports and review lists
CONFIG = ROOT / "config"
OUT.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)
LOG = []

def log(step, detail, n):
    LOG.append({"step": step, "detail": detail, "rows": int(n)})
    print(f"[{step}] {detail}: {n:,}")

def find(*names):
    for n in names:
        if (RAW / n).exists():
            return RAW / n
    raise SystemExit(f"Missing file, expected one of {names} in {RAW}")

def imdb_chunks(path, **kw):
    return pd.read_csv(path, sep="\t", dtype=str, na_values=["\\N"], keep_default_na=False,
                       quoting=csv.QUOTE_NONE, chunksize=500_000, **kw)

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).casefold().replace("&", " and ")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", s))

files = {
    "tmdb": find("tmdb/TMDB_movie_dataset_v11.csv", "tmdb/TMDB_movie_dataset_v11.csv.gz"),
    "basics": find("imdb/title.basics.tsv.gz"),
    "crew": find("imdb/title.crew.tsv.gz"),
    "names": find("imdb/name.basics.tsv.gz"),
    "principals": find("imdb/title.principals.tsv.gz"),
    "cpi": find("cpi/CPIAUCNS.csv"),
}

# ---------------- 1. TMDB ----------------
# Post-release fields (vote_average, vote_count, popularity) are never loaded.
cols = ["id", "title", "original_title", "status", "release_date", "revenue", "budget", "runtime",
        "adult", "imdb_id", "original_language", "genres", "production_companies", "production_countries"]
t = pd.read_csv(files["tmdb"], usecols=cols, dtype=str, keep_default_na=False)
t["source_row"] = np.arange(2, len(t) + 2)   # record number in the CSV (header = 1)
log("tmdb", "records read", len(t))
dup_exact = t.duplicated(subset=cols)
excluded = [t[dup_exact].assign(reason="exact duplicate record")]
t = t[~dup_exact]
log("dedupe", "exact duplicate records removed", dup_exact.sum())
for c in ("budget", "revenue", "runtime"):
    t[c] = pd.to_numeric(t[c], errors="coerce")
# same TMDB id with differing values: keep the most complete record, flag it
t["_complete"] = (t.budget > 0).astype(int) + (t.revenue > 0).astype(int) + t[cols].ne("").sum(axis=1) / 100
t["flag_duplicate_tmdb_id"] = t.duplicated("id", keep=False)
t = t.sort_values(["_complete", "source_row"], ascending=[False, True], kind="stable")
dup_id = t.duplicated("id")
excluded.append(t[dup_id].assign(reason="repeated TMDB id (less complete record)"))
t = t[~dup_id].drop(columns="_complete")
log("dedupe", "repeated TMDB ids removed", dup_id.sum())

# Researcher budget corrections from a published source (decided 2026-12-12 after the ROI > 50
# spot-check). Not imputation: each replaces a wrong TMDB figure with a sourced one, and the
# original TMDB value is kept in budget_tmdb_original. Applied before every rule, so floors, ROI,
# labels and track records all use the corrected budget.
t["budget_tmdb_original"] = t.budget
t["budget_source"] = "tmdb"
corr_path = CONFIG / "budget_corrections.csv"   # columns: tmdb_id,title,tmdb_budget,corrected_budget,source,...
if corr_path.exists():
    corr = pd.read_csv(corr_path, dtype={"tmdb_id": str})
    for r in corr.itertuples():
        hit = t.id == r.tmdb_id
        if hit.sum() != 1 or t.loc[hit, "budget"].iloc[0] != r.tmdb_budget:
            raise SystemExit(f"budget correction for {r.tmdb_id} ({r.title}) no longer matches the raw TMDB record")
        t.loc[hit, "budget"] = float(r.corrected_budget)
        t.loc[hit, "budget_source"] = "corrected: " + r.source
    log("manual", "budgets corrected from a published source", len(corr))

fin = (t.budget > 0) & (t.revenue > 0)
excluded.append(t[~fin].assign(reason="missing or zero budget/revenue"))
log("exclude", "missing or zero budget/revenue", (~fin).sum())
m = t[fin].copy().reset_index(drop=True)
del t
m["release_date"] = pd.to_datetime(m.release_date, errors="coerce")
m["year"] = m.release_date.dt.year.astype("Int64")

# ---------------- 2. IMDb title matching ----------------
ids = set(m.imdb_id[m.imdb_id.str.match(r"^tt\d{7,}$")])
need = m[~m.imdb_id.isin(ids)]
wanted_titles = set(need.title.map(norm)) | set(need.original_title.map(norm))
wanted_titles.discard("")
by_id, by_title = [], []
for ch in imdb_chunks(files["basics"], usecols=["tconst", "titleType", "primaryTitle", "originalTitle",
                                                 "startYear", "runtimeMinutes", "genres", "isAdult"]):
    by_id.append(ch[ch.tconst.isin(ids)])
    mv = ch[ch.titleType == "movie"]
    p, o = mv.primaryTitle.map(norm), mv.originalTitle.map(norm)
    hit = p.isin(wanted_titles) | o.isin(wanted_titles)
    by_title.append(mv[hit].assign(np_=p[hit], no_=o[hit]))
by_id = pd.concat(by_id).set_index("tconst")
by_title = pd.concat(by_title)
index = defaultdict(set)
info = {}
for r in by_title.itertuples():
    info[r.tconst] = r
    for k in (r.np_, r.no_):
        if isinstance(k, str) and k:
            index[k].add(r.tconst)

def num(x):
    return float(x) if isinstance(x, str) and x else np.nan

match, review = [], []
def add_review(r, reason, cands):
    review.append({"tmdb_id": r.id, "title": r.title, "release_date": r.release_date, "runtime": r.runtime,
                   "tmdb_imdb_id": r.imdb_id, "candidate_tconsts": ";".join(sorted(cands)), "reason": reason})

for r in m.itertuples():
    tc, method, conf = None, "none", "unmatched"
    if r.imdb_id in by_id.index:
        b = by_id.loc[r.imdb_id]
        sy = num(b.startYear)
        if pd.notna(r.year) and not np.isnan(sy) and abs(sy - r.year) > 1:
            method, conf = "imdb_id", "review"
            add_review(r, "IMDb ID found but release years differ by more than 1", [r.imdb_id])
        elif np.isnan(sy):      # year unknown on IMDb: the year check cannot run (decided 2026-12-11)
            method, conf = "imdb_id", "review"
            add_review(r, "IMDb ID found but the IMDb title has no year", [r.imdb_id])
        else:
            tc, method, conf = r.imdb_id, "imdb_id", "high"
    elif pd.notna(r.year):
        cands = set()
        for k in {norm(r.title), norm(r.original_title)} - {""}:
            cands |= index.get(k, set())
        cands = [c for c in cands if abs(num(info[c].startYear) - r.year) <= 1]
        strong = [c for c in cands if r.runtime > 0 and abs(num(info[c].runtimeMinutes) - r.runtime) <= 5]
        if len(strong) == 1:
            tc, method, conf = strong[0], "title_year_runtime", "medium"
        elif cands:
            method, conf = "title_year", "review"
            add_review(r, "several candidates" if len(cands) > 1 else "runtime missing or differs", cands)
    match.append((tc, method, conf))
m[["tconst", "match_method", "match_confidence"]] = pd.DataFrame(match, index=m.index)

# optional human decisions: manual_matches.csv with columns tmdb_id,tconst
manual = CONFIG / "manual_matches.csv"
if manual.exists():
    mm = pd.read_csv(manual, dtype=str).dropna()
    missing = set(mm.tconst) - set(by_id.index)
    if missing:   # one pass over title.basics for every manually chosen IMDb id not already loaded
        extra = pd.concat([c[c.tconst.isin(missing)] for c in imdb_chunks(files["basics"],
                usecols=["tconst"] + list(by_id.columns))]).set_index("tconst")
        by_id = pd.concat([by_id, extra])
    for r in mm.itertuples():
        hit = m.id == r.tmdb_id
        m.loc[hit, ["tconst", "match_method", "match_confidence"]] = [r.tconst, "manual_review", "manual"]
        log("match", f"manual decision applied for TMDB id {r.tmdb_id}", hit.sum())

# one IMDb title claimed by several TMDB records: keep one, drop the others as duplicates.
# Preference: plausible money (both floors met), then match confidence, then lowest TMDB id.
m["duplicate_of"] = ""
clash = m.tconst.notna() & m.duplicated("tconst", keep=False)
if clash.any():
    c = m[clash].assign(
        _money=~((m.budget >= BUDGET_MIN) & (m.revenue >= REVENUE_MIN)),
        _conf=m.match_confidence.map({"manual": 0, "high": 1, "medium": 2}).fillna(3),
        _id=pd.to_numeric(m.id)).sort_values(["tconst", "_money", "_conf", "_id"])
    keepers = c.drop_duplicates("tconst")
    keeper_of = dict(zip(keepers.tconst, keepers.id))
    drop = c.index.difference(keepers.index)
    for r in m.loc[drop].itertuples():
        add_review(r, f"duplicate of TMDB id {keeper_of[r.tconst]} (same IMDb title); dropped", [r.tconst])
    m.loc[drop, "duplicate_of"] = m.loc[drop, "tconst"].map(keeper_of)
    m.loc[drop, "match_confidence"] = "duplicate"
    m.loc[drop, "tconst"] = None
    log("dedupe", "TMDB records dropped as duplicates of another record with the same IMDb title", len(drop))
log("match", "high confidence (IMDb ID)", (m.match_confidence == "high").sum())
log("match", "medium confidence (title+year+runtime)", (m.match_confidence == "medium").sum())
log("match", "sent to manual review", (m.match_confidence == "review").sum())
log("match", "unmatched", (m.match_confidence == "unmatched").sum())

# attach IMDb title fields (one row per film)
all_b = pd.concat([by_id.reset_index(), by_title[by_id.reset_index().columns]]).drop_duplicates("tconst")
all_b = all_b.rename(columns={"titleType": "imdb_titleType", "primaryTitle": "imdb_primaryTitle",
    "originalTitle": "imdb_originalTitle", "startYear": "imdb_startYear", "runtimeMinutes": "imdb_runtime",
    "genres": "imdb_genres", "isAdult": "imdb_isAdult"})
n0 = len(m)
m = m.merge(all_b, on="tconst", how="left", validate="many_to_one")
assert len(m) == n0
m["imdb_runtime"] = pd.to_numeric(m.imdb_runtime, errors="coerce")
use_tmdb = m.runtime >= MIN_RUNTIME      # TMDB runtime if >= 40, else IMDb's (CLAUDE.md rule)
m["runtime_source"] = np.where(use_tmdb, "tmdb", np.where(m.imdb_runtime > 0, "imdb", "missing"))
m["runtime_min"] = m.runtime.where(use_tmdb, m.imdb_runtime)
m["flag_runtime_conflict"] = (m.runtime > 0) & ((m.runtime - m.imdb_runtime).abs() > 5)
m["flag_budget_equals_revenue"] = m.budget == m.revenue

# ---------------- 3. people ----------------
tcs = set(m.tconst.dropna())
crew = pd.concat([c[c.tconst.isin(tcs)] for c in imdb_chunks(files["crew"], usecols=["tconst", "directors"])])
directors = {r.tconst: r.directors.split(",") for r in crew.itertuples() if isinstance(r.directors, str)}
pr = pd.concat([c[c.tconst.isin(tcs) & c.category.isin(["actor", "actress"])]
                for c in imdb_chunks(files["principals"], usecols=["tconst", "ordering", "nconst", "category"])])
pr["ordering"] = pr.ordering.astype(int)
pr = pr.sort_values(["tconst", "ordering"]).drop_duplicates(["tconst", "nconst"])
all_cast = pr.groupby("tconst").nconst.agg(list).to_dict()
top_cast = {k: v[:TOP_CAST] for k, v in all_cast.items()}
people = {p for v in directors.values() for p in v} | {p for v in top_cast.values() for p in v}
nm = pd.concat([c[c.nconst.isin(people)] for c in imdb_chunks(files["names"], usecols=["nconst", "primaryName"])])
names = dict(zip(nm.nconst, nm.primaryName))
m["director_ids"] = m.tconst.map(lambda x: ";".join(directors.get(x, [])))
m["director_names"] = m.tconst.map(lambda x: ";".join(str(names.get(p, p)) for p in directors.get(x, [])))
m["cast_ids"] = m.tconst.map(lambda x: ";".join(top_cast.get(x, [])))
m["cast_names"] = m.tconst.map(lambda x: ";".join(str(names.get(p, p)) for p in top_cast.get(x, [])))

# ---------------- 4. money and targets ----------------
# FRED CPIAUCNS (CPI-U, all items, not seasonally adjusted): annual average of complete years
cpi_m = pd.read_csv(files["cpi"])
cpi_m.columns = ["date", "cpi"]
cpi_m["cpi"] = pd.to_numeric(cpi_m.cpi, errors="coerce")
cpi_m["year"] = pd.to_datetime(cpi_m.date).dt.year
g = cpi_m.groupby("year").cpi
cpi = g.mean()[g.count() == 12]
factor = cpi[CPI_REFERENCE_YEAR] / m.year.map(cpi.to_dict()).astype(float)
m[f"budget_{USD}"] = m.budget * factor
m[f"revenue_{USD}"] = m.revenue * factor
m["roi"] = (m.revenue - m.budget) / m.budget      # same year factor, so inflation cancels
for k, c in HIT_CUTOFFS.items():
    m[f"hit_{k}"] = (m.roi > c).astype(int)
# kept but flagged for the spot-check and robustness runs (never a predictor; it is built from revenue)
m["extreme_roi"] = (m.roi > 50).astype(int)

# ---------------- 5. eligibility ----------------
excl_path = CONFIG / "manual_exclusions.csv"      # columns: tmdb_id,title,reason
MANUAL_EXCLUDE = set(pd.read_csv(excl_path, dtype=str).tmdb_id) if excl_path.exists() else set()
log("manual", "films excluded by researcher decision", len(MANUAL_EXCLUDE))
m["copied_money_from"] = ""
ALT = m.title.str.contains(ALT_CUT, na=False)
PLACEHOLDER = pd.Series(False, index=m.index)
for _b, _r in PLACEHOLDER_MONEY:
    PLACEHOLDER |= (m.budget == _b) & (m.revenue == _r)

def reasons(budget_min):
    checks = [
        ("alternate cut or re-release (title pattern)", ALT),
        ("duplicate TMDB record of the same IMDb title", m.duplicate_of != ""),
        ("money copied from another film", m.copied_money_from != ""),
        ("budget equals revenue (placeholder pattern)", m.budget == m.revenue),
        ("placeholder money pair ($10,000 / $100,000)", PLACEHOLDER),
        ("excluded by researcher decision", m.id.isin(MANUAL_EXCLUDE)),
        ("not released", m.status != "Released"),
        ("missing release date", m.release_date.isna()),
        (f"released after {END_YEAR}", (m.year > END_YEAR).fillna(False)),
        ("adult title", (m.adult == "True") | (m.imdb_isAdult == "1")),
        ("IMDb match needs manual review", m.match_confidence == "review"),
        ("no IMDb match", m.match_confidence == "unmatched"),
        ("IMDb type is not movie", m.tconst.notna() & (m.imdb_titleType != "movie")),
        (f"runtime missing or under {MIN_RUNTIME} min", ~(m.runtime_min >= MIN_RUNTIME)),
        (f"runtime above {MAX_RUNTIME} min", m.runtime_min > MAX_RUNTIME),
        (f"budget below {budget_min}", m.budget < budget_min),
        (f"revenue below {REVENUE_MIN}", m.revenue < REVENUE_MIN),
    ]
    out = pd.Series("", index=m.index)
    for label, mask in checks:
        out = out.where(~mask.astype(bool), out + label + "; ")
    return out.str.rstrip("; ")

# Copied money: among films that pass every other rule, a film with exactly the same budget and
# revenue as another film whose title is contained in its own title is a copy (e.g. Hot Tub
# Time Machine 2 carrying part 1's figures). Copies share their original's budget, so detecting
# them at the lowest floor covers every sensitivity floor too.
_pass = m[reasons(min(BUDGET_MIN, *BUDGET_SENSITIVITY)) == ""].assign(
    _conf=lambda d: d.match_confidence.map({"manual": 0, "high": 1, "medium": 2}).fillna(3),
    _id=lambda d: pd.to_numeric(d.id), tnorm=lambda d: d.title.map(norm_compact))
# The film whose title contains the other's is the copy, whatever its match confidence (a manual
# match must not protect a copy, e.g. "The Exam" carrying "Exam"'s figures). Equal titles: the
# lower-ranked record (match confidence, then TMDB id) is the copy.
for _, grp in _pass.sort_values(["_conf", "_id"]).groupby(["budget", "revenue"], sort=False):
    if len(grp) < 2:
        continue
    rows = list(grp[["id", "tnorm"]].itertuples())
    for i, a in enumerate(rows):
        orig = next((b for j, b in enumerate(rows) if j != i and b.tnorm and b.tnorm in a.tnorm
                     and (len(b.tnorm) < len(a.tnorm) or j < i)), None)
        if orig is not None:
            m.loc[a.Index, "copied_money_from"] = orig.id
log("dedupe", "films dropped for money copied from another film", (m.copied_money_from != "").sum())
log("exclude", "alternate cuts or re-releases (title pattern)", ALT.sum())
log("exclude", "placeholder money pair ($10,000 / $100,000)", PLACEHOLDER.sum())

m["quality_exclusions"] = reasons(BUDGET_MIN)
ok = m.quality_exclusions == ""
m["usable_for_history"] = ok
m["eligible_primary"] = ok & m.year.between(START_YEAR, END_YEAR).fillna(False)
for b in BUDGET_SENSITIVITY:
    m[f"eligible_budget_{b}"] = (reasons(b) == "") & m.year.between(START_YEAR, END_YEAR).fillna(False)
m["exclusion_reason"] = m.quality_exclusions.where(
    ~(ok & (m.year < START_YEAR).fillna(False)), f"before {START_YEAR}: history only")

# ---------------- 6. pre-release features ----------------
SUFFIX = re.compile(r"^(inc|ltd|llc|llp|co|corp|s\.?a|s\.?l|gmbh|limited|incorporated)\.?$", re.I)
def companies(s):
    out = []
    for part in [p.strip() for p in s.split(",") if p.strip()]:
        if out and SUFFIX.match(part):
            out[-1] += ", " + part
        else:
            out.append(part)
    return out
m["co_list"] = m.production_companies.map(companies)

hist = m[m.usable_for_history].copy()
H = {r.tconst: (r.release_date, r.roi) for r in hist.itertuples()}
by_dir, by_act, by_co = defaultdict(set), defaultdict(set), defaultdict(set)
for r in hist.itertuples():
    for p in directors.get(r.tconst, []):
        by_dir[p].add(r.tconst)
    for p in all_cast.get(r.tconst, []):          # any listed role counts as experience
        by_act[p].add(r.tconst)
    for c in r.co_list:
        by_co[c].add(r.tconst)

def record(keys, table, date, own):
    cut = date - GAP
    prior = set().union(*[table.get(k, set()) for k in keys]) if keys else set()
    return sorted(x for x in prior if x != own and H[x][0] <= cut)

# Baseline for shrinkage: median ROI and hit rates of ALL pool films released at least 12 months
# before the target film (never includes the film itself or anything later; decided 2026-12-11).
_hd = hist.sort_values("release_date")
_hdates = _hd.release_date.values
_hrois = _hd.roi.to_numpy(dtype=float)
_hcum = {k: np.cumsum(_hrois > c) for k, c in HIT_CUTOFFS.items()}

def baseline(date):
    n = int(np.searchsorted(_hdates, np.datetime64(date - GAP), side="right"))
    return {"med_roi": float(np.median(_hrois[:n])),
            **{f"hit_rate_{k}": _hcum[k][n - 1] / n for k in HIT_CUTOFFS}}

def shrink(value, n, base):
    """(n * own value + K * baseline) / (n + K); with no prior films this is the baseline."""
    return base if n == 0 else (n * value + SHRINK_K * base) / (n + SHRINK_K)

def stats(prefix, prior, known, base):
    """Track record: median ROI and hit rates of prior films, shrunk toward the baseline."""
    n = len(prior)
    d = {f"{prefix}_n_prior": n if known else np.nan, f"{prefix}_has_history": int(n > 0)}
    rois = np.array([H[x][1] for x in prior], dtype=float)
    d[f"{prefix}_med_roi"] = shrink(np.median(rois) if n else 0.0, n, base["med_roi"])
    for k, c in HIT_CUTOFFS.items():
        d[f"{prefix}_hit_rate_{k}"] = shrink((rois > c).mean() if n else 0.0, n, base[f"hit_rate_{k}"])
    return d

def studio(cos, date, own):
    """Prior films of the most experienced listed company (12-month gap), and the company count."""
    if not cos:
        return {"studio_max_prior": np.nan, "studio_max_prior_log": np.nan, "n_companies": 0}
    best = max(len(record([c], by_co, date, own)) for c in cos)
    return {"studio_max_prior": best, "studio_max_prior_log": np.log1p(best), "n_companies": len(cos)}

feats = {}
SENS_COLS = [f"eligible_budget_{b}" for b in BUDGET_SENSITIVITY]
for i, r in m[m.eligible_primary | m[SENS_COLS].any(axis=1)].iterrows():
    d = {}
    base = baseline(r.release_date)
    dirs, cast = directors.get(r.tconst, []), top_cast.get(r.tconst, [])
    d.update(stats("director", record(dirs, by_dir, r.release_date, r.tconst), bool(dirs), base))
    d.update(stats("cast", record(cast, by_act, r.release_date, r.tconst), bool(cast), base))
    for j in range(TOP_CAST):
        one = cast[j:j + 1]
        d.update(stats(f"actor{j+1}", record(one, by_act, r.release_date, r.tconst), bool(one), base))
    d.update(studio(r.co_list, r.release_date, r.tconst))
    feats[i] = d
F = pd.DataFrame.from_dict(feats, orient="index")
hist_feature_cols = list(F.columns)
m = m.join(F)

m["release_month"] = m.release_date.dt.month.astype("Int64")
m["release_season"] = m.release_month.map(lambda x: np.nan if pd.isna(x) else
    ["winter", "spring", "summer", "autumn"][(int(x) % 12) // 3])

def holiday(d):
    """US holiday windows."""
    if pd.isna(d):
        return np.nan
    y = d.year
    may31 = pd.Timestamp(y, 5, 31)
    memorial = may31 - pd.Timedelta(days=may31.weekday())
    nov1 = pd.Timestamp(y, 11, 1)
    thanks = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7 + 21)
    return int(memorial - pd.Timedelta(days=5) <= d <= memorial
               or pd.Timestamp(y, 6, 28) <= d <= pd.Timestamp(y, 7, 7)
               or thanks - pd.Timedelta(days=3) <= d <= thanks + pd.Timedelta(days=3)
               or (d.month == 12 and d.day >= 15) or (d.month == 1 and d.day <= 3))
m["holiday_window"] = m.release_date.map(holiday).astype("Int64")

genre_lists = m.genres.map(lambda s: [g.strip() for g in s.split(",") if g.strip()])
genre_cols = []
for g in sorted({g for v in genre_lists for g in v}):
    c = "genre_" + norm(g).replace(" ", "_")
    m[c] = genre_lists.map(lambda v: int(g in v))
    genre_cols.append(c)
m["genres_missing"] = genre_lists.map(lambda v: int(not v))
m["n_production_countries"] = m.production_countries.map(lambda s: len([x for x in s.split(",") if x.strip()]))
m["country_us"] = m.production_countries.str.contains("United States of America").astype(int)

# title-based sequel rule: numbered title whose base title was released earlier
NUMBERED = re.compile(r"^(.*?)\s+(?:part\s+|chapter\s+)?(?:[2-9]|1[0-9]|ii|iii|iv|v|vi|vii|viii|ix|x)$")
earlier = defaultdict(list)
for r in m[m.release_date.notna()].itertuples():
    full = norm(r.title)
    for k in {full, norm(r.title.split(":")[0])}:
        earlier[k].append(r.release_date)
def sequel(title, date):
    if pd.isna(date):
        return 0
    x = NUMBERED.match(norm(title.split(":")[0]))
    if not x:
        return 0
    base = x.group(1)
    return int(any(d < date for d in earlier.get(base, [])))
m["sequel_title_rule"] = [sequel(a, b) for a, b in zip(m.title, m.release_date)]

def split(y):
    if pd.isna(y) or y < START_YEAR or y > END_YEAR:
        return ""
    return next(name for name, (a, b) in SPLITS.items() if a <= y <= b)   # common.SPLITS (approved 2026-12-10)
m["split"] = m.year.map(split)
m["test_subperiod"] = m.year.map(lambda y: "" if pd.isna(y) or not 2018 <= y <= END_YEAR else
    "2018-2019" if y <= 2019 else "2020-2021" if y <= 2021 else "2022")

# ---------------- 7. outputs ----------------
m = m.rename(columns={"id": "tmdb_id", "runtime": "tmdb_runtime", "imdb_id": "tmdb_imdb_id",
                      "budget": "budget_nominal", "revenue": "revenue_nominal"}).drop(columns="co_list")
outcome = ["revenue_nominal", f"revenue_{USD}", "roi"] + [f"hit_{k}" for k in HIT_CUTOFFS]
m = m.rename(columns={c: "outcome_" + c for c in outcome})
outcome = ["outcome_" + c for c in outcome]
m = m.sort_values(["release_date", "tmdb_id"], kind="stable")

PREDICTORS = ([f"budget_{USD}", "runtime_min", "release_month", "release_season", "holiday_window",
               "original_language", "production_countries", "country_us", "n_production_countries",
               "genres_missing"] + genre_cols + hist_feature_cols)
IDS = ["tmdb_id", "tconst", "title", "release_date", "year", "split", "test_subperiod",
       "match_method", "match_confidence", "budget_source", "extreme_roi"]
elig = m[m.eligible_primary]
m.to_csv(OUT / "master_films.csv", index=False)
elig[IDS + PREDICTORS + outcome].to_csv(OUT / "eligible_2005_2022.csv", index=False)
m[m[SENS_COLS].any(axis=1)][IDS + ["eligible_primary"] + SENS_COLS + ["budget_nominal"] + PREDICTORS + outcome].to_csv(
    OUT / "sensitivity_budget_floors.csv", index=False)
m[m.usable_for_history][["tmdb_id", "tconst", "title", "release_date", "year", "director_ids", "director_names",
    "cast_ids", "cast_names", "production_companies", "budget_nominal", "outcome_revenue_nominal",
    "outcome_roi"]].to_csv(OUT / "history_films.csv", index=False)

fin_ex = m[~m.eligible_primary]
ex_cols = ["tmdb_id", "source_row", "title", "release_date", "budget_nominal", "revenue_nominal", "reason"]
raw_ex = pd.concat(excluded).rename(columns={"id": "tmdb_id", "budget": "budget_nominal", "revenue": "revenue_nominal"})
pd.concat([raw_ex[ex_cols], fin_ex.rename(columns={"outcome_revenue_nominal": "revenue_nominal",
          "exclusion_reason": "reason"})[ex_cols]]).to_csv(OUT / "excluded_records.csv.gz", index=False)
pd.DataFrame(review).to_csv(REP / "ambiguous_matches.csv", index=False)

sc = pd.concat([elig[elig.outcome_roi > 50].assign(why="ROI above 50"),
                elig[elig.flag_budget_equals_revenue].assign(why="budget equals revenue"),
                elig.sample(50, random_state=SEED).assign(why="random sample")])
sc[["why", "tmdb_id", "tconst", "title", "release_date", "budget_nominal", "outcome_revenue_nominal",
    "outcome_roi"]].to_csv(REP / "spot_check.csv", index=False)
json.dump({"predictors": PREDICTORS, "outcomes_never_use_as_predictors": outcome,
           "identifiers": IDS}, open(REP / "feature_list.json", "w", encoding="utf-8"), indent=1)

# ---------------- 8. validation ----------------
checks = {}
checks["eligible TMDB ids unique"] = elig.tmdb_id.is_unique
checks["eligible IMDb ids unique"] = elig.tconst.is_unique
checks["master TMDB ids unique"] = m.tmdb_id.is_unique
checks["budgets and revenues above floors"] = bool((elig.budget_nominal >= BUDGET_MIN).all()
    and (elig.outcome_revenue_nominal >= REVENUE_MIN).all())
checks[f"ROI recomputes (nominal and {CPI_REFERENCE_YEAR} dollars)"] = bool(
    np.allclose(elig.outcome_roi, elig.outcome_revenue_nominal / elig.budget_nominal - 1)
    and np.allclose(elig.outcome_roi, elig[f"outcome_revenue_{USD}"] / elig[f"budget_{USD}"] - 1))
checks["release dates inside window"] = bool(elig.year.between(START_YEAR, END_YEAR).all())
checks["no post-release or outcome columns in predictors"] = not any(
    re.search(r"vote|popular|rating|revenue|^roi|outcome|^hit", p) for p in PREDICTORS)
bad = 0
hm = m[m.usable_for_history]
sample = elig.sample(300, random_state=SEED)
for r in sample.itertuples():          # independent brute-force recomputation
    ds = set(r.director_ids.split(";")) - {""}
    if not ds:
        continue
    mask = hm.director_ids.map(lambda s: bool(ds & set(s.split(";")))) & (hm.release_date <= r.release_date - GAP)
    p = hm[mask & (hm.tconst != r.tconst)]
    pool = hm[hm.release_date <= r.release_date - GAP].outcome_roi      # baseline, recomputed independently
    want = (len(p) * p.outcome_roi.median() + SHRINK_K * pool.median()) / (len(p) + SHRINK_K) if len(p) else pool.median()
    bad += len(p) != r.director_n_prior or not np.isclose(want, r.director_med_roi)
checks["director history matches brute force, no future films (300 films)"] = bad == 0
checks["track-record features have no blanks when credits exist"] = bool(
    elig.loc[elig.director_n_prior.notna(), ["director_med_roi", "director_hit_rate_100"]].notna().all().all())
d = elig.groupby("split").release_date.agg(["min", "max"])
checks["splits are in time order"] = bool(d.loc["train", "max"] < d.loc["validation", "min"]
                                          and d.loc["validation", "max"] < d.loc["test", "min"])

# ---------------- 9. report ----------------
def table(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)

summary = elig.groupby("split").agg(films=("tmdb_id", "size"), hit_rate=("outcome_hit_100", "mean"),
    median_roi=("outcome_roi", "median")).round(3).loc[["train", "validation", "test"]].reset_index()
years = elig.groupby("year").size().reset_index(name="films")
window = m[(m.status == "Released") & m.year.between(START_YEAR, END_YEAR).fillna(False)]
def profile(df):
    return [len(df), int(df.budget_nominal.median()), int(df.outcome_revenue_nominal.median()),
            round(float((df.original_language == "en").mean()), 3), float(df.runtime_min.median()),
            round(float(df.genres_missing.mean()), 3)]
comp = pd.DataFrame({"measure": ["films", "median budget", "median revenue", "share English",
                                 "median runtime", "share missing genres"],
                     "included": profile(window[window.eligible_primary]),
                     "excluded (had budget and revenue)": profile(window[~window.eligible_primary])}, dtype=object)
why = m[~m.eligible_primary & m.year.between(START_YEAR, END_YEAR).fillna(False)].exclusion_reason.str.split("; ").explode()
why = why.value_counts().rename_axis("reason").reset_index(name="films (can overlap)")
cover = pd.DataFrame([{"feature": f, "share missing": round(float(elig[f].isna().mean()), 3)}
                      for f in ["director_med_roi", "cast_med_roi", "director_n_prior", "cast_n_prior", "studio_max_prior"]])
cover_hist = pd.DataFrame([{"feature": f, "share with history": round(float(elig[f].mean()), 3)}
                           for f in ["director_has_history", "cast_has_history", "actor1_has_history"]])

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

rep = f"""# Dataset merging and cleaning report

Study window {START_YEAR}-{END_YEAR}. Floors: budget >= ${BUDGET_MIN:,}, revenue >= ${REVENUE_MIN:,} (nominal).
Inflation: CPI-U all items, not seasonally adjusted (FRED CPIAUCNS), annual average, constant {CPI_REFERENCE_YEAR} dollars.

## Final sample
{table(summary)}
{table(years)}
## Validation checks
{table(pd.DataFrame([{"check": k, "result": "PASS" if v else "FAIL"} for k, v in checks.items()]))}
## Processing log
{table(pd.DataFrame(LOG))}
## Why {START_YEAR}-{END_YEAR} films with budget and revenue were excluded
{table(why)}
## Included vs excluded
{table(comp)}
## Missing history features (eligible films)
{table(cover)}
## Films with a track record (eligible films)
{table(cover_hist)}
## Rules applied
- Hit label: ROI > cutoff (0.5, 1.0, 1.5), as in paper 3.3 ("exceeds"). Exactly 1.0 is zero profit at s = 0.5.
- History: films released at least 12 months before the target, from films that pass the quality filters. Includes pre-{START_YEAR} films.
- Director features pool all credited directors; cast features pool the top {TOP_CAST} billed (IMDb ordering), plus one set per actor. Any listed acting role counts as prior experience.
- Track records use the MEDIAN prior ROI and the prior hit rates, shrunk toward a baseline: (n x own + {SHRINK_K} x baseline) / (n + {SHRINK_K}), where the baseline is the median ROI / hit rate of all pool films released at least 12 months before the target film. No prior films: the baseline, with has_history = 0. No credit data: count blank.
- Studio: studio_max_prior = prior films of the most experienced listed production company (log1p version too); n_companies = number of listed companies.
- Runtime: TMDB if at least {MIN_RUNTIME} min, else IMDb (see runtime_source).
- Alternate cuts and re-releases (title pattern) are dropped. Of several TMDB records with the same IMDb title, one is kept (plausible money, then match confidence, then lowest TMDB id). A film whose budget and revenue copy another film with a contained title is dropped (see copied_money_from).
- Manual exclusions: config/manual_exclusions.csv. Manual IMDb matches: config/manual_matches.csv.
- Budget corrections: config/budget_corrections.csv replaces a wrong TMDB budget with a published figure (source recorded; original kept in budget_tmdb_original, budget_source says which was used).
- IMDb link checks: release years more than 1 apart, or an IMDb title with no year, go to manual review.
- Placeholder money: records with exactly $10,000 budget and $100,000 revenue are dropped from the sample and the history pool.
- Holiday window (US): Memorial Day week, 28 Jun-7 Jul, Thanksgiving week, 15 Dec-3 Jan.
- Sequel flag: numbered title whose base title was released earlier. It misses subtitled sequels and has not been manually validated.
- IMDb ratings are never read; TMDB vote_average, vote_count and popularity are never loaded.

## Limitations
- TMDB is a crowd-edited current snapshot; fake or wrong financials can pass the filters (see spot_check.csv).
- Title, genre, runtime, company and cast metadata reflect what is known today, not at the funding decision.
- US CPI is applied to worldwide gross. ROI is unaffected by inflation adjustment.
- TMDB release date may not be the US release date.
- TMDB's terms restrict machine learning use of TMDB content; permission should be confirmed.

## Source files (SHA-256)
""" + "".join(f"- {p.name}: {sha(p)}\n" for p in files.values())
(REP / "merge_cleaning_report.md").write_text(rep, encoding="utf-8")
pd.DataFrame(LOG).to_csv(REP / "cleaning_log.csv", index=False)

# data dictionary
D = {"tmdb_id": "TMDB movie id", "tconst": "Matched IMDb title id", "source_row": "Record number in the TMDB CSV",
 "split": "Chronological split", "test_subperiod": "Drift sub-period within test", "year": "Release year",
 "match_method": "How IMDb was matched", "match_confidence": "high / medium / review / unmatched",
 "budget_nominal": "Reported budget, US$", f"budget_{USD}": f"Budget in {CPI_REFERENCE_YEAR} US$", "runtime_min": "Runtime in minutes",
 "runtime_source": "tmdb / imdb / missing", "holiday_window": "1 if released in a US holiday window",
 "sequel_title_rule": "1 if numbered sequel by title rule", "country_us": "1 if US among production countries",
 "outcome_roi": "(revenue - budget) / budget", "usable_for_history": "Passes quality filters; can feed track records",
 "eligible_primary": "In the main 2005-2022 sample", "exclusion_reason": "Why not in main sample",
 "studio_max_prior": "Prior films of the most experienced listed company, 12-month gap",
 "studio_max_prior_log": "log(1 + studio_max_prior)", "n_companies": "Number of listed production companies",
 "copied_money_from": "TMDB id of the film whose budget and revenue this record copies",
 "duplicate_of": "TMDB id of the kept record with the same IMDb title"}
rows = []
for c in m.columns:
    desc = D.get(c, "")
    x = re.match(r"(director|cast|actor\d)_(n_prior|has_history|med_roi|hit_rate_(\d+))", c)
    if x:
        desc = f"{x[1]}: " + ("number of prior films" if x[2] == "n_prior" else "1 if any prior film" if x[2] == "has_history"
                              else "median prior ROI, shrunk to baseline" if x[2] == "med_roi"
                              else f"share of prior films with ROI > {int(x[3]) / 100}, shrunk to baseline") + " (12-month gap)"
    elif c.startswith("genre_"):
        desc = "Genre indicator from TMDB"
    elif re.fullmatch(r"outcome_hit_\d+", c):
        desc = f"1 if ROI > {int(c[-3:]) / 100}, else 0. Outcome; never a predictor"
    elif c.startswith("outcome_") and not desc:
        desc = "Outcome; never a predictor"
    elif c.startswith("imdb_"):
        desc = "IMDb title.basics value, kept for audit"
    elif c.startswith("flag_"):
        desc = "Data quality flag"
    elif not desc:
        desc = c.replace("_", " ")
    role = "predictor" if c in PREDICTORS else "outcome" if c in outcome else "id/audit"
    rows.append({"column": c, "type": str(m[c].dtype), "role": role, "description": desc})
pd.DataFrame(rows).to_csv(REP / "data_dictionary.csv", index=False)

print(summary.to_string(index=False)); print(checks); print(why.to_string(index=False))
print(cover.to_string(index=False)); print(comp.to_string(index=False)); print(years.T.to_string())
print("review", len(review), "spot", len(sc), "history", int(m.usable_for_history.sum()),
      "hist pre-2005", int((m.usable_for_history & (m.year < 2005)).sum()), "sequels", int(elig.sequel_title_rule.sum()),
      "medium eligible", int((elig.match_confidence == "medium").sum()), "roi>50", int((elig.outcome_roi > 50).sum()),
      "b=r", int(elig.flag_budget_equals_revenue.sum()))
assert all(checks.values()), checks
