"""Step 1 - Data audit with IMDb id recovery (paper Sections 3.2 and 3.5).

Study window is 2005-2022, not the paper's 2005-2024. The Kaggle TMDB snapshot does not
refresh records after they are added, so 2023-2024 budgets, revenues and statuses are
stale (see the data freshness section of the report).

1. Filter TMDB to candidate study films: Released, non-adult, release year 2005-2022,
   budget >= $10k and revenue >= $10k (plausibility rule), deduplicated on TMDB id.
2. Link each film to IMDb:
     direct   - TMDB imdb_id is an IMDb movie (title.basics titleType == movie)
     fallback - normalized title (primary or original) + year within +/-1, accepted only if the
                candidate is unique (after a runtime tie-break) and runtimes differ by <= 15 min
     ambiguous / unmatched otherwise (never guessed)
3. Runtime: TMDB runtime if >= 40, else IMDb runtimeMinutes of the linked film. Keep runtime >= 40.
4. Report the exclusion funnel, per-year linkage, data freshness, included-vs-excluded comparison,
   extreme ROI values for manual review and the film counts for the working split proposal.

Outputs: outputs/audit_report.md, data/interim/audit_films.parquet,
         outputs/audit_films_view.csv (view copy only)
Usage:   python -I src/01_audit.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (INTERIM, MIN_MONEY, MIN_RUNTIME, OUTPUTS, SPLITS as _SPLITS, Y0, Y1,  # noqa: E402
                    link_imdb, load_imdb_movies, load_tmdb, money_filter, released_filter)

OUT = OUTPUTS / "audit_report.md"
VIEW = OUTPUTS / "audit_films_view.csv"
SENS_BUDGET = 1_000_000  # sensitivity check: budget floor of $1M
EXTREME_ROI = 50         # ROI above this is listed for manual review (not removed)
SPLITS = {f"{k} {a}-{b}": (a, b) for k, (a, b) in _SPLITS.items()}


def split_counts(df: pd.DataFrame) -> list:
    rows = []
    for name, (a, b) in SPLITS.items():
        s = df[df["year"].between(a, b)]
        rows.append((name, len(s), int(s["imdb_id_final"].notna().sum())))
    return rows


def main() -> None:
    tm = load_tmdb(extra_cols=("vote_count",))  # vote_count: freshness report only, never a predictor
    imdb = load_imdb_movies(Y0 - 2, Y1 + 1)

    base = tm[released_filter(tm) & tm["year"].between(Y0, Y1)].copy()
    money = link_imdb(base[money_filter(base)], imdb)

    study = money[money["runtime_final"] >= MIN_RUNTIME].copy()
    study["year"] = study["year"].astype(int)
    study["budget_lt_1m"] = study["budget"] < SENS_BUDGET
    study["roi"] = (study["revenue"] - study["budget"]) / study["budget"]

    keep = ["id", "title", "year", "release_date", "runtime", "runtime_imdb", "runtime_final",
            "runtime_source", "budget", "revenue", "imdb_id", "imdb_id_final", "match_method",
            "budget_lt_1m", "original_language"]
    INTERIM.mkdir(parents=True, exist_ok=True)
    study[keep].to_parquet(INTERIM / "audit_films.parquet", index=False)
    VIEW.parent.mkdir(exist_ok=True)
    study[keep].to_csv(VIEW, index=False, encoding="utf-8-sig")

    L = ["# Data audit", "",
         f"Study window **{Y0}-{Y1}** (paper Section 3.2 says 2005-2024; see Data freshness). "
         f"Candidate films: Released, non-adult, budget >= ${MIN_MONEY:,} and revenue >= ${MIN_MONEY:,}, "
         f"runtime >= {MIN_RUNTIME} min (TMDB, else IMDb): **{len(study):,}**.", ""]

    # exclusion funnel
    rec = int((study["runtime_source"] == "imdb").sum())
    L += ["## Exclusion funnel", "",
          "| Step | Films |", "|---|---|",
          f"| Released, non-adult, {Y0}-{Y1} | {len(base):,} |",
          f"| ... with budget > 0 and revenue > 0 | {int(((base.budget > 0) & (base.revenue > 0)).sum()):,} |",
          f"| ... with budget and revenue >= ${MIN_MONEY:,} | {len(money):,} |",
          f"| ... with runtime >= {MIN_RUNTIME} (final sample) | {len(study):,} |", "",
          f"Runtime source in the final sample: TMDB {int((study.runtime_source == 'tmdb').sum()):,}, "
          f"IMDb {rec:,} (films recovered by the IMDb runtime fill). "
          f"Dropped at the runtime step: {len(money) - len(study):,} "
          f"(no runtime in either source: {int((money.runtime_source == 'none').sum()):,}).", ""]

    # data freshness
    fr = tm[tm["year"].between(2015, 2025)].groupby("year").agg(
        max_votes=("vote_count", "max"), over_100=("vote_count", lambda s: int((s > 100).sum())))
    L += ["## Data freshness (why the window ends at 2022)", "",
          "| Year | Max vote_count | Films with > 100 votes |", "|---|---|---|"]
    for y, r in fr.iterrows():
        L.append(f"| {int(y)} | {int(r.max_votes):,} | {int(r.over_100):,} |")
    L += ["", "The snapshot does not refresh records after they are added: Dune: Part Two (2024) is still "
          "'Post Production' with budget and revenue 0, no 2024 film has more than 10 votes, and 2023 "
          "has far fewer well-voted films than earlier years. 2023-2024 money figures are therefore "
          "unreliable, and the study ends at 2022. Report this as a data limitation.", ""]

    # per-year linkage
    t = study.pivot_table(index="year", columns="match_method", values="id", aggfunc="count", fill_value=0)
    for c in ("direct", "fallback", "ambiguous", "unmatched"):
        if c not in t:
            t[c] = 0
    t["total"] = t[["direct", "fallback", "ambiguous", "unmatched"]].sum(axis=1)
    t["linked"] = t["direct"] + t["fallback"]
    t["linked_%"] = (100 * t["linked"] / t["total"]).round(1)
    L += ["## IMDb linkage per year", "",
          "| Year | Total | Direct | Fallback | Ambiguous | Unmatched | Linked % |", "|---|---|---|---|---|---|---|"]
    for y, r in t.iterrows():
        L.append(f"| {y} | {int(r.total)} | {int(r.direct)} | {int(r.fallback)} | {int(r.ambiguous)} "
                 f"| {int(r.unmatched)} | {r['linked_%']} |")
    tot = t[["total", "direct", "fallback", "ambiguous", "unmatched", "linked"]].sum()
    L += ["", f"Overall linked: **{tot.linked / tot.total:.1%}** "
              f"(direct {int(tot.direct)}, fallback {int(tot.fallback)}, ambiguous {int(tot.ambiguous)}, "
              f"unmatched {int(tot.unmatched)}).", ""]

    # included vs excluded
    base["included"] = base["id"].isin(study["id"])
    cmp_ = base.groupby("included").agg(
        films=("id", "size"), median_runtime=("runtime", "median"),
        english_share=("original_language", lambda s: (s == "en").mean()))
    L += ["## Included vs excluded", "",
          f"Relative to all released non-adult films {Y0}-{Y1}.", "",
          "| | Films | Median TMDB runtime | English share |", "|---|---|---|---|"]
    for k, r in cmp_.iterrows():
        L.append(f"| {'included' if k else 'excluded'} | {int(r.films):,} | {r.median_runtime:.0f} | {r.english_share:.1%} |")
    L += ["", f"Included films are {len(study) / len(base):.1%} of all released non-adult films, "
          "consistent with the paper's note (3.12) that the budget/revenue requirement favors larger productions.", ""]

    # extreme ROI
    ex = study[study["roi"] > EXTREME_ROI].sort_values("roi", ascending=False)
    L += [f"## Extreme ROI (> {EXTREME_ROI}) for manual review", "",
          f"**{len(ex)}** films. Kept for now; check against The Numbers / Box Office Mojo (pending spot-check).", "",
          "| Year | Title | Budget | Revenue | ROI | Match |", "|---|---|---|---|---|---|"]
    for r in ex.itertuples():
        L.append(f"| {r.year} | {r.title} | {r.budget:,.0f} | {r.revenue:,.0f} | {r.roi:,.1f} | {r.match_method} |")
    L.append("")

    # split proposal
    L += ["## Working split proposal (paper 3.5, provisional, needs approval)", "",
          "| Period | All candidates | IMDb-linked |", "|---|---|---|"]
    for name, n, linked in split_counts(study):
        L.append(f"| {name} | {n:,} | {linked:,} |")
    L += ["", f"Sensitivity, budget >= ${SENS_BUDGET:,}:", "",
          "| Period | All candidates | IMDb-linked |", "|---|---|---|"]
    for name, n, linked in split_counts(study[~study["budget_lt_1m"]]):
        L.append(f"| {name} | {n:,} | {linked:,} |")
    cum = study.groupby("year").size().cumsum()
    L += ["", "Cumulative candidates by year: " + ", ".join(f"{y}: {n:,}" for y, n in cum.items()), "",
          "Note: the test period includes the COVID years 2020-2021.", ""]

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L).encode("ascii", "replace").decode())
    print(f"[done] {OUT}")


if __name__ == "__main__":
    main()
