"""Step 2 - Clean, deduplicate and CPI-adjust (paper Sections 3.2-3.4).

Builds one cleaned film table used by every later step:
  * the study sample (2005-2022, split = train / validation / test), and
  * the pre-study pool (released up to 2004), used only for director and cast track records.
Both go through the same rules, so track records are computed from films held to the same standard.

Rules, in order:
  1. Released, non-adult, release year known and <= 2022.
  2. Plausibility: budget >= $10k and revenue >= $10k (no imputation).
  3. Link to IMDb (direct imdb_id, else title + year fallback), fill runtime from IMDb when TMDB's
     is missing or < 40, keep runtime >= 40.
  4. Remove alternate cuts and re-release entries (title patterns; they repeat the original film's money).
  5. Deduplicate: one row per IMDb id (prefer direct match, then lowest TMDB id), then one row per
     (normalized title, year, budget) for the rest.
  6. Release month, summer window (May-Aug) and holiday window (Nov 15 - Dec 31).
  7. CPI adjustment to 2022 dollars with the annual average of CPI-U (CPIAUCNS). ROI is unchanged.
  8. Flags: split, linked, budget_lt_1m (sensitivity), extreme_roi (> 50, for manual review).

Outputs: data/interim/films_clean.parquet, outputs/clean_report.md
Usage:   python -I src/02_clean.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ALT_CUT, INTERIM, MIN_RUNTIME, OUTPUTS, RAW, SPLITS, Y1, link_imdb,  # noqa: E402
                    load_imdb_movies, load_tmdb, money_filter, norm, released_filter, split_of)

OUT_PARQUET = INTERIM / "films_clean.parquet"
OUT_REPORT = OUTPUTS / "clean_report.md"
CPI_CSV = RAW / "cpi" / "CPIAUCNS.csv"
CPI_BASE_YEAR = Y1
SENS_BUDGET = 1_000_000
EXTREME_ROI = 50


FEATURE_SOURCE_COLS = ("genres", "production_companies", "production_countries")


def load_cpi() -> pd.Series:
    c = pd.read_csv(CPI_CSV)
    c.columns = ["date", "cpi"]
    c["cpi"] = pd.to_numeric(c["cpi"], errors="coerce")
    c["year"] = pd.to_datetime(c["date"]).dt.year
    counts = c.groupby("year")["cpi"].count()
    annual = c.groupby("year")["cpi"].mean()
    return annual[counts == 12]  # complete years only


def dedupe(df: pd.DataFrame):
    rank = df["match_method"].map({"direct": 0, "fallback": 1}).fillna(2)
    df = df.assign(_rank=rank).sort_values(["_rank", "id"])
    linked = df["imdb_id_final"].notna()
    dup_imdb = linked & df.duplicated("imdb_id_final", keep="first")
    df1 = df[~dup_imdb]
    key = df1["title"].map(norm) + "|" + df1["year"].astype(int).astype(str) + "|" + df1["budget"].astype(str)
    dup_key = key.duplicated(keep="first")
    df2 = df1[~dup_key]
    # Copies under a longer title (e.g. "John Wick - Titans of Cult Edition"): identical budget and
    # revenue to an earlier-ranked row whose normalized title is contained in this row's title.
    copy_of = {}
    for _, g in df2.groupby(["budget", "revenue"], sort=False):
        if len(g) < 2:
            continue
        kept = []
        for rid, title in zip(g["id"], g["title"]):
            t = norm(title)
            match = next((kt for k, kt in kept if k and k != t and k in t), None) if t else None
            if match is not None:
                copy_of[rid] = match
            else:
                kept.append((t, title))
    is_copy = df2["id"].isin(copy_of)
    removed = pd.concat([df[dup_imdb].assign(reason="same IMDb id"),
                         df1[dup_key].assign(reason="same title, year, budget"),
                         df2[is_copy].assign(reason=lambda d: "money copied from: " + d["id"].map(copy_of))])
    return df2[~is_copy].drop(columns="_rank"), removed.drop(columns="_rank")


def md_table(df: pd.DataFrame, cols, fmt=None) -> list:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(fmt.get(c, str)(v) for c, v in zip(cols, r)) + " |")
    return lines


def money(v) -> str:
    return f"{v:,.0f}"


def main() -> None:
    tm = load_tmdb(extra_cols=FEATURE_SOURCE_COLS)
    imdb = load_imdb_movies(None, Y1 + 1)

    funnel = []
    pool = tm[released_filter(tm) & (tm["year"] <= Y1)]
    funnel.append(("Released, non-adult, year <= 2022", pool))
    pool = pool[money_filter(pool)]
    funnel.append(("Budget and revenue >= $10k", pool))
    pool = link_imdb(pool, imdb)
    pool = pool[pool["runtime_final"] >= MIN_RUNTIME]
    funnel.append((f"Runtime >= {MIN_RUNTIME} (TMDB, else IMDb)", pool))
    alt = pool["title"].fillna("").str.contains(ALT_CUT)
    alt_removed = pool[alt]
    pool = pool[~alt]
    funnel.append(("Alternate cuts / re-releases removed", pool))
    pool, dup_removed = dedupe(pool)
    funnel.append(("Duplicates removed (final)", pool))

    df = pool.copy()
    df["year"] = df["year"].astype(int)
    df["release_month"] = df["release_date"].dt.month
    df["summer_window"] = df["release_month"].between(5, 8)
    md = df["release_date"].dt.month * 100 + df["release_date"].dt.day
    df["holiday_window"] = md >= 1115

    cpi = load_cpi()
    base = cpi[CPI_BASE_YEAR]
    df["cpi_factor"] = df["year"].map(base / cpi)
    df["budget_real"] = df["budget"] * df["cpi_factor"]
    df["revenue_real"] = df["revenue"] * df["cpi_factor"]
    df["roi"] = (df["revenue"] - df["budget"]) / df["budget"]

    df["split"] = split_of(df["year"])
    df["in_study"] = df["split"].isin(list(SPLITS))
    df["linked"] = df["imdb_id_final"].notna()
    df["budget_lt_1m"] = df["budget"] < SENS_BUDGET
    df["extreme_roi"] = df["roi"] > EXTREME_ROI

    keep = ["id", "imdb_id", "imdb_id_final", "match_method", "linked", "title", "original_title",
            "release_date", "year", "release_month", "summer_window", "holiday_window",
            "runtime_final", "runtime_source", "budget", "revenue", "cpi_factor", "budget_real",
            "revenue_real", "roi", "original_language", *FEATURE_SOURCE_COLS,
            "split", "in_study", "budget_lt_1m", "extreme_roi"]
    df = df[keep].sort_values(["release_date", "id"]).reset_index(drop=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    # ---------------- report ----------------
    study = df[df["in_study"]]
    L = ["# Step 2 - Clean, deduplicate, CPI-adjust", "",
         f"Output: `data/interim/films_clean.parquet`, {len(df):,} films "
         f"({len(study):,} in the 2005-2022 study sample, {int((df.split == 'pre-study').sum()):,} "
         "pre-2005 films for track records only).", "",
         "## Funnel (all years up to 2022)", "",
         "| Step | All years | Study years 2005-2022 |", "|---|---|---|"]
    for name, d in funnel:
        L.append(f"| {name} | {len(d):,} | {int(d['year'].between(2005, Y1).sum()):,} |")

    L += ["", "## Study sample by split (approved 2026-12-10)", "",
          "| Split | Years | Films | IMDb-linked | Budget < $1M | Extreme ROI | Median real budget ($M, 2022) |",
          "|---|---|---|---|---|---|---|"]
    for name, (a, b) in SPLITS.items():
        s = study[study["split"] == name]
        L.append(f"| {name} | {a}-{b} | {len(s):,} | {int(s.linked.sum()):,} | {int(s.budget_lt_1m.sum()):,} "
                 f"| {int(s.extreme_roi.sum())} | {s.budget_real.median() / 1e6:.1f} |")

    pre = df[df["split"] == "pre-study"]
    dec = (pre["year"] // 10 * 10).value_counts().sort_index()
    L += ["", "## Pre-study pool (track records only)", "",
          f"{len(pre):,} films released before 2005, {int(pre.linked.sum()):,} linked to IMDb. By decade: "
          + ", ".join(f"{int(k)}s: {v:,}" for k, v in dec.items()) + ".", ""]

    L += ["## CPI adjustment", "",
          f"CPI-U all items, US city average, not seasonally adjusted (FRED CPIAUCNS), annual average. "
          f"Base year {CPI_BASE_YEAR} (CPI {base:.3f}). Films released before "
          f"{int(cpi.index.min())} have no real values ({int(df.cpi_factor.isna().sum())} films). "
          "ROI is the same in nominal and real terms because budget and revenue share a release year.", "",
          "| Year | Annual CPI | Factor to 2022 $ |", "|---|---|---|"]
    for y in (1980, 1990, 2000, 2005, 2010, 2015, 2018, 2020, 2022):
        L.append(f"| {y} | {cpi[y]:.3f} | {base / cpi[y]:.3f} |")

    L += ["", "## Release timing", "",
          "Release date is TMDB's primary release date (usually the earliest release worldwide, which can "
          "be a festival premiere). `summer_window` = May-August, `holiday_window` = November 15 - "
          "December 31.", "",
          f"Study sample: summer {study.summer_window.mean():.1%}, holiday {study.holiday_window.mean():.1%}.", ""]

    L += [f"## Alternate cuts / re-releases removed ({len(alt_removed)})", "",
          "Title pattern match. Review for false positives.", ""]
    L += md_table(alt_removed.sort_values("year"), ["year", "title", "budget", "revenue", "match_method"],
                  {"year": lambda v: str(int(v)), "budget": money, "revenue": money})
    L += ["", f"## Duplicates removed ({len(dup_removed)})", "", "The kept row is the direct IMDb match, "
          "else the lowest TMDB id.", ""]
    L += md_table(dup_removed.sort_values("year"),
                  ["year", "title", "id", "imdb_id_final", "budget", "revenue", "reason"],
                  {"year": lambda v: str(int(v)), "budget": money, "revenue": money})

    ex = study[study["extreme_roi"]].sort_values("roi", ascending=False)
    L += ["", f"## Extreme ROI in the study sample ({len(ex)}, kept, for the spot-check)", ""]
    L += md_table(ex, ["year", "title", "budget", "revenue", "roi", "match_method"],
                  {"budget": money, "revenue": money, "roi": lambda v: f"{v:,.1f}"})
    L.append("")

    OUT_REPORT.parent.mkdir(exist_ok=True)
    OUT_REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]).encode("ascii", "replace").decode())
    print(f"[done] {OUT_PARQUET}\n[done] {OUT_REPORT}")


if __name__ == "__main__":
    main()
