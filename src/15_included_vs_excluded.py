"""Phase C - Included vs excluded films (paper 3.2 and 3.12; plan docs/EXCLUDED_COMPARISON_PLAN.md).

Compares the 5,005 study films with feature films of the same years that pass the study's non-money rules but have
no usable budget and revenue (the "pool"). Description only: nothing in the sample or the results changes.
Both groups are described from the raw records (Kaggle TMDB file and IMDb title.basics) with the same definitions.

Outputs: outputs/build/included_vs_excluded.md / .json, included_vs_excluded_pool.csv,
         outputs/build/figures/included_vs_excluded_coverage.png

Usage:  python -I -X utf8 src/15_included_vs_excluded.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ALT_CUT, RAW, ROOT  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = ROOT / "outputs/build"
FIG = OUT / "figures"
Y0, Y1, FLOOR, MIN_RT, MAX_RT = 2005, 2022, 10_000, 40, 400
US = "United States of America"
SUFFIX = re.compile(r"^(inc|ltd|llc|llp|co|corp|s\.?a|s\.?l|gmbh|limited|incorporated)\.?$", re.I)   # as in 02
SUBGROUPS = ("neither", "budget_only", "revenue_only", "both_implausible")
SUB_NAMES = {"neither": "neither figure", "budget_only": "budget only", "revenue_only": "revenue only",
             "both_implausible": "both, implausible"}
VOTE_BANDS = [(0, 10, "0-9"), (10, 100, "10-99"), (100, 1000, "100-999"), (1000, np.inf, ">= 1,000")]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split_list(s):
    return [p.strip() for p in s.split(",") if p.strip()] if isinstance(s, str) else []


def companies(s):          # the build's rule: re-attach legal suffixes such as ", Inc."
    out = []
    for part in split_list(s):
        if out and SUFFIX.match(part):
            out[-1] += ", " + part
        else:
            out.append(part)
    return out


def smd_share(p1, p2):
    d = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return (p1 - p2) / d if d > 0 else 0.0


def smd_mean(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    d = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / d if d > 0 else 0.0


# ---------- load ----------
sha = sha_file(DATA)
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen (sha256 {sha})")
samp = pd.read_csv(DATA, usecols=["tmdb_id", "tconst", "year", "budget_2022usd", "outcome_revenue_2022usd"])
assert len(samp) == 5005 and samp.tmdb_id.is_unique and samp.tconst.is_unique

tm_path = sorted((RAW / "tmdb").glob("*.csv"))[0]
cols = ["id", "title", "vote_count", "status", "release_date", "revenue", "runtime", "adult", "budget", "imdb_id",
        "original_language", "popularity", "genres", "production_companies", "production_countries"]
t = pd.read_csv(tm_path, usecols=cols, low_memory=False, dtype={"id": str, "imdb_id": str})
n_raw = len(t)
for c in ("budget", "revenue", "runtime", "vote_count", "popularity"):
    t[c] = pd.to_numeric(t[c], errors="coerce")
t["id"] = pd.to_numeric(t.id, errors="coerce")
t = t[t.id.notna()].copy()
t["id"] = t.id.astype(int)
# one record per TMDB id: the most complete (same rule as src/02_build_dataset.py)
txt = ["title", "status", "release_date", "adult", "imdb_id", "original_language", "genres", "production_companies",
       "production_countries"]
t["_complete"] = (t.budget > 0).astype(int) + (t.revenue > 0).astype(int) + t[txt].notna().sum(axis=1) / 100
t["_row"] = np.arange(len(t))
t = t.sort_values(["_complete", "_row"], ascending=[False, True], kind="stable").drop_duplicates("id")
t["release_date"] = pd.to_datetime(t.release_date, errors="coerce")
t["year"] = t.release_date.dt.year

imdb = pd.read_csv(RAW / "imdb/title.basics.tsv.gz", sep="\t", na_values="\\N", quoting=3, low_memory=False,
                   usecols=["tconst", "titleType", "isAdult", "runtimeMinutes"], compression="gzip")
imdb = imdb[imdb.titleType == "movie"]
imdb_rt = dict(zip(imdb.tconst, pd.to_numeric(imdb.runtimeMinutes, errors="coerce")))
imdb_adult = dict(zip(imdb.tconst, pd.to_numeric(imdb.isAdult, errors="coerce").fillna(0).astype(int)))
manual_ex = set(pd.read_csv(ROOT / "config/manual_exclusions.csv", dtype=str).tmdb_id.astype(int))

cpi_m = pd.read_csv(RAW / "cpi/CPIAUCNS.csv")
cpi_m.columns = ["date", "cpi"]
cpi_m["cpi"] = pd.to_numeric(cpi_m.cpi, errors="coerce")
cpi_m["y"] = pd.to_datetime(cpi_m.date).dt.year
g = cpi_m.groupby("y").cpi
cpi = g.mean()[g.count() == 12]


def runtime(df, tconst_col):
    rt = df.runtime.where(df.runtime >= MIN_RT)
    return rt.fillna(df[tconst_col].map(imdb_rt))


def money_ok(df):
    b, r = df.budget.fillna(0), df.revenue.fillna(0)
    return (b >= FLOOR) & (r >= FLOOR) & (b != r) & ~((b == 10_000) & (r == 100_000))


def money_status(df):
    b, r = df.budget.fillna(0) > 0, df.revenue.fillna(0) > 0
    return np.select([~b & ~r, b & ~r, ~b & r], ["neither", "budget_only", "revenue_only"], "both_implausible")


# ---------- the two groups ----------
inc = samp.merge(t.drop(columns=["year"]), left_on="tmdb_id", right_on="id", how="left", validate="1:1")
assert inc.id.notna().all(), "a sample film has no raw TMDB record"
inc["runtime_min"] = runtime(inc, "tconst")

# non-money screens (plan section 1), applied to every raw record
w = t[(t.status == "Released") & t.year.between(Y0, Y1)].copy()
w["adult_flag"] = w.adult.astype(str).str.lower().eq("true") | (w.imdb_id.map(imdb_adult) == 1)
w["imdb_movie"] = w.imdb_id.isin(imdb_rt.keys())
w["runtime_min"] = runtime(w, "imdb_id")
w["alt_cut"] = w.title.str.contains(ALT_CUT, na=False)
screens = ~w.adult_flag & w.imdb_movie & w.runtime_min.between(MIN_RT, MAX_RT) & ~w.alt_cut
# asymmetry check: sample films whose own raw record fails these screens (e.g. IMDb id matched by title)
screen_ok = pd.Series(screens.values, index=w.id.values)
inc_fail_screens = int((~samp.tmdb_id.map(screen_ok).fillna(False).astype(bool)).sum())

c = w[screens].copy()
c = c[~c.id.isin(set(samp.tmdb_id)) & ~c.imdb_id.isin(set(samp.tconst))]
n_manual = int(c.id.isin(manual_ex).sum())
c = c[~c.id.isin(manual_ex)]
c["_money"] = (c.budget.fillna(0) > 0).astype(int) + (c.revenue.fillna(0) > 0).astype(int)
c = c.sort_values(["_money", "id"], ascending=[False, True], kind="stable").drop_duplicates("imdb_id")
ok = money_ok(c)
n_money_ok_not_in_sample = int(ok.sum())          # excluded for a reason other than money (reported, not compared)
pool = c[~ok].copy()
pool["money_status"] = money_status(pool)
pool["tconst"] = pool.imdb_id
fac = pool.year.map(lambda y: cpi[2022] / cpi[int(y)])
pool["budget_2022usd"] = pool.budget.where(pool.budget > 0) * fac
pool["revenue_2022usd"] = pool.revenue.where(pool.revenue > 0) * fac

# checks (plan section 4)
assert not set(pool.id) & set(samp.tmdb_id) and not set(pool.tconst) & set(samp.tconst)
assert pool.tconst.is_unique and not money_ok(pool).any()


# ---------- variables (plan section 2), same code for both groups ----------
def describe(df):
    v = pd.DataFrame(index=df.index)
    v["year"] = df.year.astype(float)
    for k, (a, b) in {"2005-2015": (2005, 2015), "2016-2017": (2016, 2017), "2018-2022": (2018, 2022)}.items():
        v[f"years {k}"] = df.year.between(a, b).astype(float)
    v["runtime"] = df.runtime_min.astype(float)
    v["lang"] = df.original_language.fillna("?")
    ctry = df.production_countries.map(split_list)
    v["US production"] = ctry.map(lambda x: US in x).astype(float)
    v["no country listed"] = ctry.map(len).eq(0).astype(float)
    co = df.production_companies.map(companies)
    v["co"] = co
    v["no company listed"] = co.map(len).eq(0).astype(float)
    v["companies listed"] = co.map(len).astype(float)
    gen = df.genres.map(split_list)
    v["gen"] = gen
    v["no genre listed"] = gen.map(len).eq(0).astype(float)
    v["votes"] = df.vote_count.fillna(0).astype(float)
    v["log votes"] = np.log1p(v.votes)
    v[">= 100 votes"] = (v.votes >= 100).astype(float)
    v["popularity"] = df.popularity.astype(float)
    return v


A, P = describe(inc), describe(pool)
both = pd.concat([A, P])
top_lang = both.lang.value_counts().drop("en", errors="ignore").head(8).index.tolist()
top_co = both.co.explode().dropna().value_counts().head(50).index
genres = sorted(set(both.gen.explode().dropna()))
for v in (A, P):
    v["English"] = v.lang.eq("en").astype(float)
    for lg in top_lang:
        v[f"language {lg}"] = v.lang.eq(lg).astype(float)
    v["other language"] = (~v.lang.isin(["en", *top_lang])).astype(float)
    v["lists a top-50 company"] = v.co.map(lambda x: any(k in set(top_co) for k in x)).astype(float)
    for gname in genres:
        v[f"genre {gname}"] = v.gen.map(lambda x: gname in x).astype(float)

SHARES = ([f"years {k}" for k in ("2005-2015", "2016-2017", "2018-2022")] + ["English"]
          + [f"language {lg}" for lg in top_lang] + ["other language", "US production", "no country listed",
          "no company listed", "lists a top-50 company"] + [f"genre {gname}" for gname in genres]
          + ["no genre listed", ">= 100 votes"])
MEANS = {"year": "year", "runtime": "runtime (min)", "companies listed": "companies listed",
         "log votes": "log(1 + TMDB votes)"}
MEDIANS = {"year": "median year", "runtime": "median runtime (min)", "companies listed": "median companies listed",
           "votes": "median TMDB votes", "popularity": "median TMDB popularity"}


def compare(a, p, groups):
    """Rows: measure | included | pool | pool subgroups ... | SMD included vs pool."""
    rows = [{"measure": "films", "included": len(a), "pool": len(p),
             **{SUB_NAMES[k]: int((groups == k).sum()) for k in SUBGROUPS}, "SMD": np.nan}]
    for col, name in MEDIANS.items():
        rows.append({"measure": name, "included": a[col].median(), "pool": p[col].median(),
                     **{SUB_NAMES[k]: p.loc[groups == k, col].median() for k in SUBGROUPS},
                     "SMD": smd_mean(a[col], p[col]) if col in MEANS else np.nan})
    for col in ("log votes",):
        rows.append({"measure": MEANS[col] + " (mean)", "included": a[col].mean(), "pool": p[col].mean(),
                     **{SUB_NAMES[k]: p.loc[groups == k, col].mean() for k in SUBGROUPS},
                     "SMD": smd_mean(a[col], p[col])})
    for col in SHARES:
        rows.append({"measure": f"share {col}", "included": a[col].mean(), "pool": p[col].mean(),
                     **{SUB_NAMES[k]: p.loc[groups == k, col].mean() for k in SUBGROUPS},
                     "SMD": smd_share(a[col].mean(), p[col].mean())})
    return pd.DataFrame(rows)


main = compare(A, P, pool.money_status.values)
vis_a, vis_p = A.votes >= 100, P.votes >= 100
visible = compare(A[vis_a], P[vis_p.values], pool.money_status.values[vis_p.values])

# money where it exists (2022 dollars)
money = {"sample median budget": float(samp.budget_2022usd.median()),
         "sample median revenue": float(samp.outcome_revenue_2022usd.median())}
for k in ("budget_only", "both_implausible"):
    money[f"pool {SUB_NAMES[k]}: median budget"] = float(pool.loc[pool.money_status == k, "budget_2022usd"].median())
for k in ("revenue_only", "both_implausible"):
    money[f"pool {SUB_NAMES[k]}: median revenue"] = float(pool.loc[pool.money_status == k, "revenue_2022usd"].median())


# ---------- coverage (plan section 3) ----------
def rate(a_mask, p_mask):
    n_a, n_p = int(a_mask.sum()), int(p_mask.sum())
    return {"included": n_a, "pool": n_p, "inclusion rate": n_a / (n_a + n_p) if n_a + n_p else np.nan}


cov = {"overall": rate(np.ones(len(A), bool), np.ones(len(P), bool)),
       "by year": {int(y): rate(A.year == y, P.year == y) for y in range(Y0, Y1 + 1)},
       "by language": {lg: rate(A.lang == lg, P.lang == lg) for lg in ["en", *top_lang]}
       | {"other": rate(~A.lang.isin(["en", *top_lang]), ~P.lang.isin(["en", *top_lang]))},
       "by US production": {"US": rate(A["US production"] == 1, P["US production"] == 1),
                            "non-US": rate(A["US production"] == 0, P["US production"] == 0)},
       "by vote band": {lab: rate(A.votes.between(lo, hi, inclusive="left"), P.votes.between(lo, hi, inclusive="left"))
                        for lo, hi, lab in VOTE_BANDS},
       "by genre": {gname: rate(A[f"genre {gname}"] == 1, P[f"genre {gname}"] == 1) for gname in genres}}

top30 = pool.assign(votes=P.votes.values).nlargest(30, "votes")[
    ["id", "tconst", "title", "year", "votes", "money_status", "budget", "revenue"]]
pool[["id", "tconst", "title", "year", "money_status", "budget", "revenue", "vote_count"]].rename(
    columns={"id": "tmdb_id", "budget": "budget_nominal", "revenue": "revenue_nominal"}).to_csv(
    OUT / "included_vs_excluded_pool.csv", index=False)

# ---------- JSON ----------
notable = main[(main.SMD.abs() >= 0.1)].sort_values("SMD", key=abs, ascending=False)
res = {"plan": "docs/EXCLUDED_COMPARISON_PLAN.md", "data_sha256": FROZEN_SHA,
       "inputs_sha256": {p.name: sha_file(p) for p in (tm_path, RAW / "imdb/title.basics.tsv.gz",
                                                        RAW / "cpi/CPIAUCNS.csv", ROOT / "config/manual_exclusions.csv")},
       "raw_tmdb_records": n_raw, "pool_films": len(pool),
       "pool_by_money_status": pool.money_status.value_counts().to_dict(),
       "left_out": {"researcher exclusions (bad data)": n_manual,
                    "money passes the rules but film not in the sample (other reasons)": n_money_ok_not_in_sample},
       "check_sample_films_failing_pool_screens": inc_fail_screens,
       "top_languages": top_lang, "main": main.to_dict("records"), "visible_100_votes": visible.to_dict("records"),
       "money_2022usd": money, "coverage": cov, "top30_pool_by_votes": top30.to_dict("records"),
       "notable_smd": notable[["measure", "SMD"]].to_dict("records")}
(OUT / "included_vs_excluded.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


# ---------- report ----------
def fmt(v, measure):
    if isinstance(v, (int, np.integer)) or measure == "films":
        return f"{int(v):,}"
    if pd.isna(v):
        return "-"
    if measure.startswith("share"):
        return f"{v:.3f}"
    if "year" in measure:
        return f"{v:.0f}" if "median" in measure else f"{v:.1f}"
    if "votes" in measure and "log" not in measure:
        return f"{v:,.0f}"
    return f"{v:,.1f}" if abs(v) < 1000 else f"{v:,.0f}"


def md(df):
    cols_ = list(df.columns)
    out = ["| " + " | ".join(cols_) + " |", "|" + "---|" * len(cols_)]
    for r in df.itertuples(index=False):
        cells = [str(r[0])] + [fmt(x, r[0]) for x in r[1:-1]] + ["" if pd.isna(r[-1]) else f"{r[-1]:+.2f}"]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def cov_md(d, key="group"):
    out = [f"| {key} | included | pool | inclusion rate |", "|---|---|---|---|"]
    out += [f"| {k} | {v['included']:,} | {v['pool']:,} | {v['inclusion rate']:.3f} |" for k, v in d.items()]
    return "\n".join(out)


L = ["# Included vs excluded films (paper 3.2, 3.12; plan `docs/EXCLUDED_COMPARISON_PLAN.md`)\n",
     f"**Included:** the {len(A):,} study films. **Pool:** {len(P):,} feature films released {Y0}-{Y1} that pass the "
     "study's non-money rules (released, not adult, IMDb title of type movie, runtime 40-400 minutes, not an "
     "alternate cut, not a duplicate of a study film) but have no usable budget and revenue. Both groups are "
     "described from the raw TMDB and IMDb records with the same definitions. Description only: nothing in the "
     "sample or the results changes.\n",
     f"Pool by money status: " + ", ".join(f"{SUB_NAMES[k]} {int((pool.money_status == k).sum()):,}" for k in SUBGROUPS)
     + f". Left out of the pool: {n_manual} researcher exclusions (bad data) and {n_money_ok_not_in_sample:,} films "
     "whose money passes the rules but which the pipeline excluded for another reason (for example an IMDb year "
     f"mismatch). Check: {inc_fail_screens} study films would fail the pool's non-money screens (their IMDb link "
     "came from the pipeline's title match, not from TMDB).\n",
     "SMD = standardized mean difference, included minus pool; |SMD| >= 0.1 is a notable difference. No p-values "
     "(the pool is large). Vote count and popularity are after-release measures, used here only to describe who is "
     "in the sample.\n",
     "## Notable differences (|SMD| >= 0.1)\n",
     "| measure | included | pool | SMD |", "|---|---|---|---|"]
L += [f"| {r.measure} | {fmt(r.included, r.measure)} | {fmt(r.pool, r.measure)} | {r.SMD:+.2f} |"
      for r in notable.itertuples()]
L += ["", "## All measures\n", md(main), "",
      "## Money where it exists (2022 US$)\n", "| measure | median |", "|---|---|"]
L += [f"| {k} | ${v / 1e6:,.2f}M |" for k, v in money.items()]
L += ["", "## Inclusion rate\n", f"Overall: {cov['overall']['inclusion rate']:.3f} "
      f"({cov['overall']['included']:,} of {cov['overall']['included'] + cov['overall']['pool']:,}).\n",
      "### By TMDB vote count\n", cov_md(cov["by vote band"], "votes"), "",
      "### By US production\n", cov_md(cov["by US production"]), "",
      "### By language\n", cov_md(cov["by language"], "language"), "",
      "### By release year\n", cov_md(cov["by year"], "year"), "",
      "### By genre (a film counts in every genre it lists)\n", cov_md(cov["by genre"], "genre"), "",
      "## Well-known films only (>= 100 TMDB votes)\n", md(visible), "",
      "## The 30 pool films with the most TMDB votes\n",
      "| title | year | votes | money status | budget (nominal) | revenue (nominal) |", "|---|---|---|---|---|---|"]
L += [f"| {r.title} | {int(r.year)} | {int(r.votes):,} | {SUB_NAMES[r.money_status]} | "
      f"{'-' if not r.budget > 0 else f'{r.budget:,.0f}'} | {'-' if not r.revenue > 0 else f'{r.revenue:,.0f}'} |"
      for r in top30.itertuples()]
L += ["", "Inputs (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in res["inputs_sha256"].items())
      + f"; sample `{DATA.name}` {FROZEN_SHA[:12]}."]
(OUT / "included_vs_excluded.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# ---------- figure: inclusion rate by year and by vote band ----------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRIDC, C1 = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#bdbdbd"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]})
fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.17, wspace=0.25)
ys = list(cov["by year"])
a1.plot(ys, [cov["by year"][y]["inclusion rate"] for y in ys], color=C1, lw=2, marker="o", ms=3.5)
a1.set_title("By release year", loc="left", fontsize=10)
a1.set_xticks(ys[::2])
bands = list(cov["by vote band"])
vals = [cov["by vote band"][b]["inclusion rate"] for b in bands]
a2.bar(range(len(bands)), vals, color=C1, width=0.6)
for i, v in enumerate(vals):
    a2.text(i, v + 0.01, f"{v:.1%}" if v < 0.1 else f"{v:.0%}", ha="center", va="bottom", fontsize=8.5, color=INK)
a2.set_xticks(range(len(bands)), bands)
a2.set_xlabel("TMDB votes")
a2.set_title("By TMDB vote count", loc="left", fontsize=10)
for a in (a1, a2):
    a.set_ylim(0, max(1.0, max(vals) * 1.1) if a is a2 else None)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.grid(axis="y", color=GRIDC, lw=0.6)
    a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.tick_params(length=0)
a1.set_ylim(0, None)
fig.text(0.02, 0.93, "Share of eligible feature films with usable budget and revenue (included in the study)",
         fontsize=11, weight="bold")
fig.text(0.02, 0.87, f"Feature films released {Y0}-{Y1} that pass the study's non-money rules; "
         f"{len(A):,} included, {len(P):,} without usable money", fontsize=8.5, color=INK2)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "included_vs_excluded_coverage.png", facecolor="white")
print(f"included {len(A):,}; pool {len(P):,} ({res['pool_by_money_status']}); inclusion rate "
      f"{cov['overall']['inclusion rate']:.3f}; sample films failing pool screens {inc_fail_screens}; "
      f"notable SMDs {len(notable)}")
