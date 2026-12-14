"""Shared loaders and rules used by steps 1 (audit) and 2 (clean).

Keeping these in one place means the audit and the cleaning step apply identical rules.
Scripts import this with sys.path.insert(0, <src dir>) because `python -I` does not add
the script directory to sys.path.
"""
import hashlib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
OUTPUTS = ROOT / "outputs"

Y0, Y1 = 2005, 2022      # study window (paper 3.2 said 2005-2024; cut to 2022, see CLAUDE.md)
MIN_RUNTIME = 40          # minutes
MIN_MONEY = 10_000        # plausibility rule: budget and revenue must both be >= this
RUNTIME_TOL = 15          # max |runtime diff| for an accepted fallback match
TIEBREAK_TOL = 5          # runtime window used to break ties between candidates
SPLITS = {"train": (2005, 2015), "validation": (2016, 2017), "test": (2018, 2022)}  # approved 2026-12-10

# Alternate cuts, re-releases and bonus material that carry the original film's budget and revenue.
ALT_CUT = re.compile(
    r"extended (?:edition|cut|version)|director'?s cut|ultimate (?:edition|cut)|special (?:extended )?edition"
    r"|collector'?s edition|anniversary edition|\bremaster(?:ed)?\b|\bre-?release\b|black (?:&|and) chrome"
    r"|theatrical cut|alternat(?:e|ive) (?:edition|cut|version)|\bin imax\b|imax (?:edition|version)"
    r"|\bfan ?edit\b|\bedit$|\bedition\)?$|edition scenes|behind the scenes|the making of|making-of",
    re.IGNORECASE)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(s) -> str:
    """Lowercase ASCII letters and digits only, for title matching."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_tmdb(extra_cols=()) -> pd.DataFrame:
    """TMDB rows deduplicated on id, with parsed dates and numbers. Runtime <= 0 becomes NaN."""
    csv = sorted((RAW / "tmdb").glob("*.csv"))[0]
    cols = ["id", "title", "original_title", "status", "release_date", "runtime", "adult",
            "budget", "revenue", "imdb_id", "original_language", *extra_cols]
    df = pd.read_csv(csv, usecols=cols, low_memory=False)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["year"] = df["release_date"].dt.year
    for c in ("budget", "revenue", "runtime", "vote_count"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df["runtime"] <= 0, "runtime"] = float("nan")
    df["adult"] = df["adult"].astype(str).str.lower().eq("true")
    return df.drop_duplicates("id")


def load_imdb_movies(y_min=None, y_max=None) -> pd.DataFrame:
    """IMDb title.basics rows with titleType == movie, optionally limited to a start-year range."""
    b = pd.read_csv(RAW / "imdb" / "title.basics.tsv.gz", sep="\t", na_values="\\N",
                    usecols=["tconst", "titleType", "primaryTitle", "originalTitle",
                             "startYear", "runtimeMinutes"],
                    compression="gzip", low_memory=False, quoting=3)
    b = b[b["titleType"] == "movie"].copy()
    b["startYear"] = pd.to_numeric(b["startYear"], errors="coerce")
    b["runtimeMinutes"] = pd.to_numeric(b["runtimeMinutes"], errors="coerce")
    b = b[b["startYear"].notna()]
    if y_min is not None:
        b = b[b["startYear"] >= y_min]
    if y_max is not None:
        b = b[b["startYear"] <= y_max]
    return b


def build_index(imdb: pd.DataFrame):
    idx = defaultdict(set)
    rt = dict(zip(imdb["tconst"], imdb["runtimeMinutes"]))
    for t, p, o, y in zip(imdb["tconst"], imdb["primaryTitle"], imdb["originalTitle"], imdb["startYear"]):
        for name in {norm(p), norm(o)}:
            if name:
                idx[(name, int(y))].add(t)
    return idx, rt


def fallback_match(row, idx, rt):
    cands = set()
    for name in {norm(row.title), norm(row.original_title)}:
        if not name:
            continue
        for dy in (-1, 0, 1):
            cands |= idx.get((name, int(row.year) + dy), set())
    if not cands:
        return None, "unmatched"
    if len(cands) > 1:
        close = [c for c in cands if pd.notna(rt.get(c)) and pd.notna(row.runtime)
                 and abs(rt[c] - row.runtime) <= TIEBREAK_TOL]
        if len(close) != 1:
            return None, "ambiguous"
        cands = set(close)
    c = next(iter(cands))
    if pd.notna(rt.get(c)) and pd.notna(row.runtime) and abs(rt[c] - row.runtime) > RUNTIME_TOL:
        return None, "unmatched"
    return c, "fallback"


def link_imdb(df: pd.DataFrame, imdb: pd.DataFrame) -> pd.DataFrame:
    """Add imdb_id_final and match_method (direct / fallback / ambiguous / unmatched)."""
    movie_ids = set(imdb["tconst"])
    idx, rt = build_index(imdb)
    final_id, method = [], []
    for r in df.itertuples():
        if isinstance(r.imdb_id, str) and r.imdb_id in movie_ids:
            final_id.append(r.imdb_id)
            method.append("direct")
        else:
            c, m = fallback_match(r, idx, rt)
            final_id.append(c)
            method.append(m)
    df = df.copy()
    df["imdb_id_final"] = final_id
    df["match_method"] = method
    return add_runtime(df, rt)


def add_runtime(df: pd.DataFrame, rt: dict) -> pd.DataFrame:
    """runtime_final: TMDB runtime if >= MIN_RUNTIME, else IMDb runtimeMinutes of the linked film."""
    df["runtime_imdb"] = df["imdb_id_final"].map(rt)
    use_tmdb = df["runtime"] >= MIN_RUNTIME
    df["runtime_final"] = df["runtime"].where(use_tmdb, df["runtime_imdb"])
    df["runtime_source"] = "tmdb"
    df.loc[~use_tmdb, "runtime_source"] = "imdb"
    df.loc[df["runtime_final"].isna(), "runtime_source"] = "none"
    return df


def money_filter(df: pd.DataFrame) -> pd.Series:
    return (df["budget"] >= MIN_MONEY) & (df["revenue"] >= MIN_MONEY)


def released_filter(df: pd.DataFrame) -> pd.Series:
    return df["status"].eq("Released") & ~df["adult"] & df["year"].notna()


def split_of(year: pd.Series) -> pd.Series:
    out = pd.Series("pre-study", index=year.index, dtype=object)
    for name, (a, b) in SPLITS.items():
        out[year.between(a, b)] = name
    out[year > Y1] = "post-study"
    return out
