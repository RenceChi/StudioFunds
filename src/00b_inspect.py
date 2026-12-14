"""Step 0b - Inspect the raw data and write outputs/acquisition_report.md.

Reports: TMDB columns and row count (and whether cast/crew columns exist),
films per release year (2005-2024) with budget > 0 and revenue > 0, the share of those
with an imdb_id, and the IMDb movie count / match rate against title.basics.

Usage:  python -I src/00b_inspect.py
"""
import gzip
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "acquisition_report.md"


def main() -> None:
    csvs = sorted((RAW / "tmdb").glob("*.csv"))
    if not csvs:
        sys.exit("No TMDB csv found; run src/00_acquire.py first")
    tmdb_path = csvs[0]
    df = pd.read_csv(tmdb_path, low_memory=False)
    cols = list(df.columns)
    lines = [f"# Acquisition report", "",
             f"TMDB file: `{tmdb_path.name}` - {len(df):,} rows, {len(cols)} columns", "",
             "Columns: " + ", ".join(f"`{c}`" for c in cols), ""]
    credit_cols = [c for c in cols if c.lower() in {"cast", "crew", "director", "directors", "actors"}]
    lines.append(f"Credit columns present: {credit_cols or 'NONE (IMDb join required for director/cast)'}")
    lines.append("")

    df["release_date"] = pd.to_datetime(df.get("release_date"), errors="coerce")
    df["year"] = df["release_date"].dt.year
    for c in ("budget", "revenue"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    usable = df[(df["budget"] > 0) & (df["revenue"] > 0) & df["year"].between(2005, 2024)]
    status = df["status"].value_counts().to_dict() if "status" in df else {}
    lines += [f"Status values: {status}", "",
              f"Films with budget>0 and revenue>0 and year 2005-2024: {len(usable):,}", "",
              "| Year | Films (budget>0 & revenue>0) | with imdb_id |", "|---|---|---|"]
    has_imdb = usable["imdb_id"].notna() if "imdb_id" in usable else pd.Series(False, index=usable.index)
    by_year = usable.assign(has_imdb=has_imdb).groupby("year").agg(n=("year", "size"), imdb=("has_imdb", "sum"))
    for y, r in by_year.iterrows():
        lines.append(f"| {int(y)} | {int(r.n)} | {int(r.imdb)} |")
    lines.append("")
    share = has_imdb.mean() if len(usable) else float("nan")
    lines.append(f"Share of usable films with imdb_id: {share:.1%}")

    basics = RAW / "imdb" / "title.basics.tsv.gz"
    if basics.exists():
        movies = pd.read_csv(basics, sep="\t", usecols=["tconst", "titleType"], na_values="\\N",
                             compression="gzip", low_memory=False)
        movies = movies[movies["titleType"] == "movie"]
        matched = usable["imdb_id"].isin(movies["tconst"]).mean() if "imdb_id" in usable else float("nan")
        lines += ["", f"IMDb title.basics movies: {len(movies):,}",
                  f"Usable TMDB films whose imdb_id is a movie in IMDb: {matched:.1%}"]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[done] {OUT}")


if __name__ == "__main__":
    main()
