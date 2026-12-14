"""Phase C - Franchise flag and the "fund franchise films only" baseline (docs/FRANCHISE_PLAN.md, Version 2).

Stages (run in order; each refuses to run before the one it depends on):
  --groups      list every Wikidata group (series / franchise / fictional universe) that would flag a study film, with
                proposed catalogue exclusions -> outputs/verification/wikidata_groups.csv (the user approves the list,
                saved as config/wikidata_group_exclusions.csv)
  --flag        build the flag (TMDB collections OR Wikidata links) -> outputs/modeling/franchise_flag.csv, and the
                hand-check sheet outputs/verification/franchise_check.csv (labels proposed by Claude, user reviews)
  --evaluate    score the reviewed sheet against the bar fixed in the plan (weighted precision >= 95%, estimated
                recall >= 90%, at most 2 misses among the 50 largest test budgets and among ranks 51-100)
                -> outputs/verification/franchise_check_result.json
  --baseline    only if the flag passed: the baseline on 2011-2015 and on the test 2018-2022 (s = 0.40-0.60), paired
                95% bootstrap against funding every film and against each model's headline policy
                -> outputs/modeling/franchise_baseline.md / .json

Franchise film: (a) in a TMDB collection with another part released earlier than the film's own study release date
(src/00d_fetch_tmdb_collections.py), or (b) linked in Wikidata (src/00e_fetch_wikidata_links.py), by follows (P155) or
based on (P144), or through a kept series / franchise / fictional-universe group (P179, P8345, P1434), to another
film that IMDb lists as titleType "movie" and that was released strictly earlier (TMDB release date matched by IMDb
id, else IMDb startYear earlier than the film's year). Wikidata supplies only the link; existence and dates come from
IMDb and TMDB. Used only for this baseline, never as a model input.

Usage:  python -I -X utf8 src/13_franchise_baseline.py --groups | --flag | --evaluate | --baseline
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS, RAW, ROOT  # noqa: E402
from evaluation import bootstrap_portfolio, portfolio  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
API, WDD = RAW / "tmdb_api", RAW / "wikidata"
OUT, VER = OUTPUTS / "modeling", OUTPUTS / "verification"
FLAG_CSV = OUT / "franchise_flag.csv"
SHEET = VER / "franchise_check.csv"
SHEET_V1 = VER / "franchise_check_tmdb_only.csv"          # v1, parked unofficial (plan change log)
PROBE = VER / "wikidata_probe_films.csv"                   # films looked at while choosing the source
GROUP_SHEET = VER / "wikidata_groups.csv"
EXCLUSIONS = ROOT / "config/wikidata_group_exclusions.csv"
RESULT = VER / "franchise_check_result.json"
B, R = "budget_2022usd", "outcome_revenue_2022usd"
MODELS = ("logit_plain", "logit_regularized", "random_forest", "lightgbm")
NAMES = {"logit_plain": "Plain logistic regression", "logit_regularized": "Regularized logistic regression",
         "random_forest": "Random Forest", "lightgbm": "LightGBM"}
CUTS = {"050": 0.5, "100": 1.0, "150": 1.5}
S_GRID = ("0.40", "0.45", "0.50", "0.55", "0.60")
BAR = {"precision": 0.95, "recall": 0.90, "top50_misses": 2, "next50_misses": 2}   # docs/FRANCHISE_PLAN.md
N_STRATUM, N_UNFLAGGED, N_TOP, SEED = 30, 60, 50, 43       # Version 2 design (seed 42 was v1)
DIRECT, GROUP = ("P155", "P144"), ("P179", "P8345", "P1434")
LIST_ARTICLE = "Q13406463"                                  # Wikimedia list article: dropped automatically
STRATA = ("flagged_both", "flagged_wikidata_only", "flagged_tmdb_only")


# ---------- pure rules (tested in tests/test_franchise.py) ----------
def earlier_parts(film_id, film_date, parts):
    """Parts of the film's collection released strictly before film_date (ISO strings); undated parts ignored."""
    return [p for p in parts if p.get("id") != film_id and p.get("release_date") and p["release_date"] < film_date]


def earlier_films(tconst, film_date, film_year, candidates, movies):
    """Candidate IMDb ids that are feature films (in `movies`: tconst -> (TMDB date or None, IMDb year)), are not the
    film itself and were released strictly before it: TMDB date if known, else IMDb year < film_year."""
    out = []
    for c in candidates:
        if c == tconst or c not in movies:
            continue
        date, year = movies[c]
        if (date < film_date) if date else (year < film_year):
            out.append(c)
    return sorted(set(out))


def weighted_precision(strata):
    """strata: (population size, films checked, films truly franchise) per stratum -> precision over all flagged."""
    total = sum(n for n, _, _ in strata)
    return sum(n / total * (t / k) for n, k, t in strata if n) if total else float("nan")


def estimate_recall(precision, n_flagged, miss_rate, n_unflagged):
    """Recall from the flagged precision and the miss rate among unflagged films, scaled to the population."""
    tp, fn = precision * n_flagged, miss_rate * n_unflagged
    return tp / (tp + fn) if tp + fn > 0 else float("nan")


def passes(precision, recall, top_misses, next_misses=0, bar=BAR):
    return (precision >= bar["precision"] and recall >= bar["recall"] and top_misses <= bar["top50_misses"]
            and next_misses <= bar["next50_misses"])


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_jsonl(p, key):
    return {r[key]: r for r in (json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip())}


def study():
    sha = sha_file(DATA)
    if sha != FROZEN_SHA:
        raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
    return pd.read_csv(DATA)


def wikidata():
    films, groups = load_jsonl(WDD / "film_links.jsonl", "tconst"), load_jsonl(WDD / "groups.jsonl", "group")
    return films, groups


def movie_dates(tconsts):
    """tconst -> (earliest TMDB release date or None, IMDb startYear) for the IMDb titleType 'movie' among tconsts."""
    tconsts = set(tconsts)
    b = pd.read_csv(RAW / "imdb/title.basics.tsv.gz", sep="\t", na_values="\\N", quoting=3, low_memory=False,
                    usecols=["tconst", "titleType", "primaryTitle", "startYear"], compression="gzip")
    b = b[b.tconst.isin(tconsts) & (b.titleType == "movie")]
    b["startYear"] = pd.to_numeric(b.startYear, errors="coerce")
    b = b[b.startYear.notna()]
    tm = pd.read_csv(sorted((RAW / "tmdb").glob("*.csv"))[0], usecols=["imdb_id", "release_date"], low_memory=False)
    tm = tm[tm.imdb_id.isin(set(b.tconst)) & tm.release_date.notna()]
    first = tm.groupby("imdb_id").release_date.min().to_dict()
    movies = {t: (first.get(t), int(y)) for t, y in zip(b.tconst, b.startYear)}
    titles = dict(zip(b.tconst, b.primaryTitle))
    return movies, titles


def candidate_ids(films, groups):
    ids = set()
    for f in films.values():
        for ln in f["links"]:
            if ln["prop"] in DIRECT:
                ids.update(ln["target_imdb"])
            elif ln["target"] in groups:
                ids.update(i for m in groups[ln["target"]]["members"] for i in m["imdb"])
    return ids


def wikidata_links(d, films, groups, movies, excluded):
    """Per study film: the Wikidata statements that reach an earlier feature film, and those films."""
    out = {}
    for r in d.itertuples():
        hits = []
        for ln in films[r.tconst]["links"]:
            g = groups.get(ln["target"]) if ln["prop"] in GROUP else None
            if g is not None and (ln["target"] in excluded or LIST_ARTICLE in g["types"]):
                continue
            cand = ln["target_imdb"] if ln["prop"] in DIRECT else [i for m in g["members"] for i in m["imdb"]] if g else []
            e = earlier_films(r.tconst, r.release_date, r.year, cand, movies)
            if e:
                hits.append({"prop": ln["prop"], "target": ln["target"], "label": g["label"] if g else None,
                             "has_ref": ln["has_ref"], "earlier": e})
        out[r.tconst] = hits
    return out


# ---------- stage 0: group review ----------
def review_groups():
    d = study()
    films, groups = wikidata()
    assert not set(d.tconst) - set(films), "run src/00e_fetch_wikidata_links.py first"
    movies, titles = movie_dates(candidate_ids(films, groups))
    links = wikidata_links(d, films, groups, movies, excluded=set())
    rows = {}
    for t, hits in links.items():
        props = {h["prop"] for h in hits}
        for h in hits:
            if h["prop"] not in GROUP:
                continue
            r = rows.setdefault(h["target"], {"group": h["target"], "label": h["label"], "study_films_flagged": set(),
                                              "only_via_groups": set()})
            r["study_films_flagged"].add(t)
            if not props & set(DIRECT):
                r["only_via_groups"].add(t)
    title_of = dict(zip(d.tconst, d.title + " (" + d.year.astype(str) + ")"))
    sheet = []
    for g, r in rows.items():
        mem = sorted({i for m in groups[g]["members"] for i in m["imdb"] if i in movies}, key=lambda i: movies[i][1])
        sheet.append({"group": g, "label": r["label"], "types": ";".join(groups[g]["types"]),
                      "member_films": len(mem), "study_films_flagged": len(r["study_films_flagged"]),
                      "flagged_only_via_groups": len(r["only_via_groups"]),
                      "first_members": "; ".join(f"{titles[i]} ({movies[i][1]})" for i in mem[:6]),
                      "example_study_films": "; ".join(sorted(title_of[t] for t in r["study_films_flagged"])[:6]),
                      "proposed_exclude": "", "reason": "", "user_decision": ""})
    gs = pd.DataFrame(sheet).sort_values(["member_films", "study_films_flagged"], ascending=False)
    if GROUP_SHEET.exists():
        raise SystemExit(f"{GROUP_SHEET.name} exists; it may hold review work. Move it away to rebuild it.")
    gs.to_csv(GROUP_SHEET, index=False)
    dropped = sorted({g["label"] or g["group"] for g in groups.values() if LIST_ARTICLE in g["types"]})
    print(f"group review sheet written: {len(gs)} groups flag at least one study film; list articles dropped "
          f"automatically: {len(dropped)} ({'; '.join(dropped[:8])})")


# ---------- stage 1: flag + hand-check sheet ----------
def build_flag():
    if not EXCLUSIONS.exists():
        raise SystemExit(f"run --groups and save the approved exclusions as {EXCLUSIONS.relative_to(ROOT)} first")
    ex = pd.read_csv(EXCLUSIONS)
    assert {"group", "label", "reason"} <= set(ex.columns) and ex.reason.notna().all()
    excluded = set(ex.group)
    d = study()
    mv, co = load_jsonl(API / "movies.jsonl", "tmdb_id"), load_jsonl(API / "collections.jsonl", "collection_id")
    missing = set(d.tmdb_id) - set(mv)
    assert not missing, f"{len(missing)} study films have no cached API response: run src/00d_fetch_tmdb_collections.py"
    films, groups = wikidata()
    assert not set(d.tconst) - set(films), "run src/00e_fetch_wikidata_links.py first"
    assert excluded <= set(groups), "an excluded group is not in the Wikidata cache"
    movies, titles = movie_dates(candidate_ids(films, groups))
    links = wikidata_links(d, films, groups, movies, excluded)
    seq = pd.read_csv(ROOT / "data/processed/master_films.csv", usecols=["tmdb_id", "sequel_title_rule"])
    rows, not_in_parts = [], 0
    for r in d.itertuples():
        m = mv[r.tmdb_id]
        cid = m["collection_id"]
        parts = co[cid]["parts"] if cid and co.get(cid, {}).get("status") == 200 else []
        if cid and not any(p.get("id") == r.tmdb_id for p in parts):
            not_in_parts += 1
        e = sorted(earlier_parts(r.tmdb_id, r.release_date, parts), key=lambda p: p["release_date"])
        h = links[r.tconst]
        assert all(r.tconst not in x["earlier"] for x in h)
        wd_films = sorted({i for x in h for i in x["earlier"]}, key=lambda i: movies[i][1])
        rows.append({"tmdb_id": r.tmdb_id, "tconst": r.tconst, "title": r.title, "year": r.year,
                     "release_date": r.release_date, "split": r.split, "original_language": r.original_language,
                     "api_status": m["status"], "collection_id": cid, "collection_name": m["collection_name"],
                     "n_earlier_parts": len(e),
                     "earlier_parts": "; ".join(f"{p['title']} ({p['release_date'][:4]})" for p in e[-5:]),
                     "flag_tmdb": int(len(e) > 0), "wd_found": int(bool(films[r.tconst]["items"])),
                     "flag_wikidata": int(bool(h)),
                     "wd_link_types": ";".join(sorted({x["prop"] for x in h})),
                     "wd_groups": "; ".join(sorted({x["label"] or x["target"] for x in h if x["prop"] in GROUP})),
                     "wd_linked": "; ".join(f"{titles[i]} ({movies[i][1]})" for i in wd_films[-5:]),
                     "wd_referenced": int(any(x["has_ref"] for x in h))})
    f = pd.DataFrame(rows).merge(seq, on="tmdb_id", how="left")
    f["franchise_flag"] = (f.flag_tmdb | f.flag_wikidata).astype(int)
    assert len(f) == len(d) and f.tmdb_id.is_unique
    f.to_csv(FLAG_CSV, index=False)

    # built-in checks and diagnostics
    print(f"films {len(f)}; TMDB: not found {int((f.api_status == 404).sum())}, missing from own collection "
          f"{not_in_parts}; Wikidata: item found {int(f.wd_found.sum())}; groups excluded {len(excluded)}")
    print("agreement (rows TMDB flag, columns Wikidata flag):\n" + pd.crosstab(f.flag_tmdb, f.flag_wikidata).to_string())
    print(f"franchise films {int(f.franchise_flag.sum())} (train {int(f[f.split == 'train'].franchise_flag.sum())}, "
          f"validation {int(f[f.split == 'validation'].franchise_flag.sum())}, "
          f"test {int(f[f.split == 'test'].franchise_flag.sum())})")
    print("share flagged by year: " + ", ".join(f"{y} {v:.2f}" for y, v in f.groupby("year").franchise_flag.mean().items()))
    lang = f.groupby("original_language").franchise_flag.agg(["size", "mean"]).sort_values("size", ascending=False).head(8)
    print("share flagged by language (8 largest): " + ", ".join(f"{k} {v['mean']:.2f} (n {int(v['size'])})"
                                                                 for k, v in lang.iterrows()))
    tr = f[f.sequel_title_rule == 1]
    print(f"title-rule sequels {len(tr)}: flagged {int(tr.franchise_flag.sum())}; Wikidata-flagged films resting only on "
          f"unreferenced statements {int(((f.flag_wikidata == 1) & (f.wd_referenced == 0)).sum())} of "
          f"{int(f.flag_wikidata.sum())}")

    # hand-check sheet (Version 2 design)
    v1 = pd.read_csv(SHEET_V1)
    seen = set(v1.tmdb_id) | set(pd.read_csv(PROBE).tmdb_id)
    rng = np.random.default_rng(SEED)
    pick = lambda g, n: g.iloc[np.sort(rng.choice(len(g), size=min(n, len(g)), replace=False))]
    pool = f[~f.tmdb_id.isin(seen)]
    strata = {"flagged_both": pool[(pool.flag_tmdb == 1) & (pool.flag_wikidata == 1)],
              "flagged_wikidata_only": pool[(pool.flag_tmdb == 0) & (pool.flag_wikidata == 1)],
              "flagged_tmdb_only": pool[(pool.flag_tmdb == 1) & (pool.flag_wikidata == 0)]}
    test_rank = d[d.split == "test"].sort_values(B, ascending=False, kind="mergesort").tmdb_id.tolist()
    parts = [(n, pick(g, N_STRATUM)) for n, g in strata.items()]
    parts += [("unflagged", pick(pool[pool.franchise_flag == 0], N_UNFLAGGED)),
              ("top50_test_budget", f[f.tmdb_id.isin(test_rank[:N_TOP])]),
              ("rank51_100_test_budget", f[f.tmdb_id.isin(test_rank[N_TOP:2 * N_TOP])])]
    sh = pd.concat([g.assign(group=n) for n, g in parts], ignore_index=True).merge(d[["tmdb_id", B]], on="tmdb_id")
    sh["budget_2022usd_m"] = (sh[B] / 1e6).round(1)
    old = v1[v1.group == "top50_test_budget"].set_index("tmdb_id")
    assert set(old.index) == set(test_rank[:N_TOP]), "top-50 set differs from v1"
    carry = sh.group == "top50_test_budget"
    sh["proposed_label"] = ""
    sh["source_note"] = ""
    sh.loc[carry, "proposed_label"] = sh.loc[carry, "tmdb_id"].map(old.proposed_label).astype("Int64").astype(str)
    sh.loc[carry, "source_note"] = sh.loc[carry, "tmdb_id"].map(old.source_note) + " (v1 label carried over)"
    cols = ["group", "tmdb_id", "tconst", "title", "year", "release_date", "budget_2022usd_m", "franchise_flag",
            "flag_tmdb", "flag_wikidata", "collection_name", "earlier_parts", "wd_link_types", "wd_groups", "wd_linked",
            "wd_referenced", "sequel_title_rule", "proposed_label", "source_note"]
    sh = sh[cols].assign(user_label="", user_note="")
    if SHEET.exists():
        raise SystemExit(f"{SHEET.name} exists; it may hold review work. Move it away to rebuild it.")
    sh.to_csv(SHEET, index=False)
    sizes = {n: len(g) for n, g in strata.items()}
    print(f"hand-check sheet written: {len(sh)} rows ({', '.join(f'{n} {len(g)}' for n, g in parts)}); stratum "
          f"sizes in the sampling pool {sizes}")


# ---------- stage 2: evaluate the reviewed sheet ----------
def evaluate():
    f = pd.read_csv(FLAG_CSV)
    sh = pd.read_csv(SHEET, dtype={"proposed_label": str, "user_label": str})
    lab = sh.user_label.fillna("").str.strip()
    lab = lab.where(lab != "", sh.proposed_label.fillna("").str.strip())
    bad = sh[~lab.isin(["0", "1"])]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have no label (0 or 1); first: {bad.title.head(3).tolist()}")
    sh["label"] = lab.astype(int)
    pop = {"flagged_both": int(((f.flag_tmdb == 1) & (f.flag_wikidata == 1)).sum()),
           "flagged_wikidata_only": int(((f.flag_tmdb == 0) & (f.flag_wikidata == 1)).sum()),
           "flagged_tmdb_only": int(((f.flag_tmdb == 1) & (f.flag_wikidata == 0)).sum())}
    per = {s: {"population": pop[s], "checked": int((sh.group == s).sum()),
               "true": int(sh[sh.group == s].label.sum())} for s in STRATA}
    prec = weighted_precision([(v["population"], v["checked"], v["true"]) for v in per.values()])
    un = sh[sh.group == "unflagged"]
    miss = un.label.mean()
    F, U = int(f.franchise_flag.sum()), int((f.franchise_flag == 0).sum())
    assert F == sum(pop.values())
    rec = estimate_recall(prec, F, miss, U)
    big = {g: sh[sh.group == g] for g in ("top50_test_budget", "rank51_100_test_budget")}
    miss_n = {g: int(((x.label == 1) & (x.franchise_flag == 0)).sum()) for g, x in big.items()}
    fp_n = {g: int(((x.label == 0) & (x.franchise_flag == 1)).sum()) for g, x in big.items()}
    ok = passes(prec, rec, miss_n["top50_test_budget"], miss_n["rank51_100_test_budget"])
    res = {"bar": BAR, "strata": per, "weighted_precision": prec, "unflagged_miss_rate": miss, "n_flagged": F,
           "n_unflagged": U, "estimated_recall": rec, "top50_misses": miss_n["top50_test_budget"],
           "rank51_100_misses": miss_n["rank51_100_test_budget"], "false_positives_big_budget": fp_n,
           "user_changed_labels": int((sh.user_label.fillna("").str.strip() != "").sum()), "passed": bool(ok),
           "sheet_sha256": sha_file(SHEET), "flag_sha256": sha_file(FLAG_CSV),
           "misses": sh[(sh.label == 1) & (sh.franchise_flag == 0)][["group", "title", "year"]].to_dict("records"),
           "false_positives": sh[(sh.label == 0) & (sh.franchise_flag == 1)][["group", "title", "year"]].to_dict("records")}
    # strict flag = both sources agree: precision from that stratum; recall counts the true franchise films of the
    # other two flagged strata (estimated from their checked rows) and the unflagged miss rate as misses
    pb = per["flagged_both"]
    p_s = pb["true"] / pb["checked"]
    tp_s = p_s * pb["population"]
    fn_s = sum(per[k]["population"] * per[k]["true"] / per[k]["checked"]
               for k in ("flagged_wikidata_only", "flagged_tmdb_only") if per[k]["checked"]) + miss * U
    strict = (f.flag_tmdb == 1) & (f.flag_wikidata == 1)
    sflag = sh.tmdb_id.map(dict(zip(f.tmdb_id, strict.astype(int))))
    res["strict_flag"] = {"n_flagged": int(strict.sum()), "precision": p_s, "true": pb["true"], "checked": pb["checked"],
                          "estimated_recall": tp_s / (tp_s + fn_s),
                          "top50_misses": int(((sh.label == 1) & (sflag == 0) & (sh.group == "top50_test_budget")).sum()),
                          "rank51_100_misses": int(((sh.label == 1) & (sflag == 0)
                                                    & (sh.group == "rank51_100_test_budget")).sum())}
    res["unsure_rows"] = int(sh.source_note.fillna("").str.contains("unsure").sum())
    RESULT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("precision by stratum: " + ", ".join(f"{s} {v['true']}/{v['checked']} (N {v['population']})"
                                               for s, v in per.items()))
    print(f"weighted precision {prec:.3f} (bar {BAR['precision']}), estimated recall {rec:.3f} (bar {BAR['recall']}), "
          f"misses top 50 {miss_n['top50_test_budget']} and ranks 51-100 {miss_n['rank51_100_test_budget']} "
          f"(bar <= {BAR['top50_misses']} each): {'PASS' if ok else 'FAIL'}")


# ---------- stage 3: the baseline ----------
# Decision recorded when the flag fails the bar but is reported anyway (docs/FRANCHISE_PLAN.md change log).
REPORT_DESPITE_FAIL = ("User decision 2026-12-13: report the franchise-only baseline with its measured flag accuracy "
                       "although the flag failed the pre-set precision bar, with a strict-flag check (both sources "
                       "agree) to show whether the conclusion depends on flag errors.")


def baseline(accept_failed=False):
    if not RESULT.exists():
        raise SystemExit("run --evaluate first")
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    if not res["passed"] and not accept_failed:
        raise SystemExit("the flag failed the pre-set bar: the baseline is not run unless --accept-failed-bar is given "
                         "(a recorded user decision; docs/FRANCHISE_PLAN.md)")
    if res["sheet_sha256"] != sha_file(SHEET) or res["flag_sha256"] != sha_file(FLAG_CSV):
        raise SystemExit("the sheet or the flag changed after --evaluate: rerun --evaluate")
    fl = pd.read_csv(FLAG_CSV)[["tmdb_id", "franchise_flag", "flag_tmdb", "flag_wikidata"]]
    d = study().merge(fl, on="tmdb_id", how="left", validate="1:1")
    assert d.franchise_flag.notna().all()
    d["strict_flag"] = (d.flag_tmdb == 1) & (d.flag_wikidata == 1)
    share = json.loads((OUT / "sensitivity_share.json").read_text(encoding="utf-8"))
    used = {p.name: sha_file(p) for p in (FLAG_CSV, SHEET, RESULT, EXCLUSIONS, OUT / "sensitivity_share.json",
                                          *(OUT / f"backtest_test_predictions_hit{c}.csv" for c in CUTS),
                                          *(OUT / f"thresholds_hit{c}.json" for c in CUTS))}

    def summarize(part, funded, ref, s):
        po = portfolio(part[B], part[R], part.outcome_hit_100, funded, s)
        bs = bootstrap_portfolio(part[B], part[R], funded, reference=ref, s=s)
        po0 = portfolio(part[B], part[R], part.outcome_hit_100, ref, s)
        return {**po, "profit_ci": bs["total_profit_ci"], "portfolio_roi_ci": bs["portfolio_roi_ci"],
                "diff_vs_all": po["total_profit"] - po0["total_profit"], "diff_ci": bs["profit_diff_ci"],
                "roi_diff_ci": bs["roi_diff_ci"],
                "hit_rate_funded": {c: float(part.loc[np.asarray(funded, bool), f"outcome_hit_{c}"].mean()) for c in CUTS}}

    dev = d[d.year.between(2011, 2015)].reset_index(drop=True)
    te = d[d.split == "test"].reset_index(drop=True)
    allm = np.ones(len(te), bool)
    for s in S_GRID:
        ref = share["results"]["100"][s]["business"]["fund_all"]["total_profit"]
        assert abs(portfolio(te[B], te[R], te.outcome_hit_100, allm, float(s))["total_profit"] - ref) < 1, s
    bt = json.loads((OUT / "backtest_hit100.json").read_text(encoding="utf-8"))["fixed_origin"]["business"]["2018-2022"]["fund_all"]
    fa = portfolio(te[B], te[R], te.outcome_hit_100, allm)["total_profit"]
    assert abs(fa - bt["total_profit"]) < 1, (fa, bt["total_profit"])          # the backtest's $16.80B, same films
    heads = {}
    for c in CUTS:
        tp = te[["tmdb_id"]].merge(pd.read_csv(OUT / f"backtest_test_predictions_hit{c}.csv"), on="tmdb_id",
                                   how="left", validate="1:1")
        th = json.loads((OUT / f"thresholds_hit{c}.json").read_text(encoding="utf-8"))["thresholds"]
        for m in MODELS:
            head = (tp[f"{m}_cal"] > th[m]["validation_optimal"]).to_numpy()
            assert (head == tp[f"{m}_fund_headline"].astype(bool).to_numpy()).all(), (c, m)
            heads[c, m] = head

    def run(col):
        o = {"dev_2011_2015": {s: summarize(dev, (dev[col] == 1).to_numpy(), np.ones(len(dev), bool), float(s))
                               for s in ("0.40", "0.50", "0.60")}}
        fr = (te[col] == 1).to_numpy()
        o["share"] = {s: summarize(te, fr, allm, float(s)) for s in S_GRID}
        o["vs_headline"] = {}
        for c in CUTS:
            o["vs_headline"][c] = {}
            for m in MODELS:
                head = heads[c, m]
                bs = bootstrap_portfolio(te[B], te[R], head, reference=fr)
                diff = portfolio(te[B], te[R], te.outcome_hit_100, head)["total_profit"] - \
                    portfolio(te[B], te[R], te.outcome_hit_100, fr)["total_profit"]
                o["vs_headline"][c][m] = {"headline_minus_franchise": diff, "diff_ci": bs["profit_diff_ci"],
                                          "roi_diff_ci": bs["roi_diff_ci"]}
        return o

    out = {"plan": "docs/FRANCHISE_PLAN.md", "data_sha256": FROZEN_SHA, "files_used_sha256": used, "flag_check": res,
           "bar_passed": res["passed"], "decision": None if res["passed"] else REPORT_DESPITE_FAIL,
           "flag": "franchise_flag (TMDB collection OR Wikidata link)", **run("franchise_flag"),
           "strict": {"flag": "TMDB collection AND Wikidata link", **run("strict_flag")}}
    (OUT / "franchise_baseline.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    bn = lambda v: f"{v / 1e9:+.2f}"
    ci = lambda c_: f"[{c_[0] / 1e9:+.2f}, {c_[1] / 1e9:+.2f}]"
    st = res["strict_flag"]
    status = ("passed" if res["passed"] else
              "**failed the precision bar** (set in advance); reported anyway at the user's decision (2026-12-13), "
              "with its measured accuracy and a strict-flag check")
    L = ["# Fund franchise films only (paper 3.9; plan `docs/FRANCHISE_PLAN.md`)\n",
         "Franchise film = in a TMDB collection with an earlier released part, or linked in Wikidata to an earlier "
         "feature film (sequel, prequel, spin-off, remake or shared universe). Money in 2022 US$; paired 95% bootstrap "
         "(2,000 resamples of films, seed 42). The flag is not a model input; nothing in the model results changes.\n",
         "## Flag accuracy (hand-check, `outputs/verification/franchise_check.csv`)\n",
         f"Main flag ({int(d.franchise_flag.sum())} films): weighted precision {res['weighted_precision']:.2f} "
         f"(strata: " + ", ".join(f"{k.replace('flagged_', '').replace('_', ' ')} {v['true']}/{v['checked']} of "
                                  f"{v['population']}" for k, v in res["strata"].items()) +
         f"), estimated recall {res['estimated_recall']:.2f}, misses among the 50 largest test budgets "
         f"{res['top50_misses']} and among ranks 51-100 {res['rank51_100_misses']}. Bar: precision >= {BAR['precision']}, "
         f"recall >= {BAR['recall']}, <= {BAR['top50_misses']} misses each: {status}.\n",
         f"Strict flag (both sources agree, {int(d.strict_flag.sum())} films): precision {st['precision']:.2f} "
         f"({st['true']}/{st['checked']} checked), estimated recall {st['estimated_recall']:.2f}, misses among the 50 "
         f"largest test budgets {st['top50_misses']} and ranks 51-100 {st['rank51_100_misses']}"
         + (": it errs the other way, with few wrong films but many missed ones.\n"
            if st["precision"] >= BAR["precision"] and st["estimated_recall"] < BAR["recall"] else ".\n")]
    for key, name in (("main", "Main flag"), ("strict", "Strict flag (check)")):
        o = out if key == "main" else out["strict"]
        m5 = o["share"]["0.50"]
        L += [f"## {name}: test 2018-2022\n",
              f"s = 0.5: funds {m5['n_funded']} of {len(te)} films (budget ${m5['total_budget'] / 1e9:.2f}B), profit "
              f"${m5['total_profit'] / 1e9:.2f}B {ci(m5['profit_ci'])}, portfolio ROI {m5['portfolio_roi']:.3f}; hit rate "
              "among funded films " + ", ".join(f"{m5['hit_rate_funded'][c]:.2f} (ROI > {v})" for c, v in CUTS.items())
              + ".\n",
              "| s | franchise-only profit $B | minus fund every film $B [95%] | portfolio ROI | fund every film ROI |",
              "|---|---|---|---|---|"]
        for s in S_GRID:
            v = o["share"][s]
            fa_s = portfolio(te[B], te[R], te.outcome_hit_100, allm, float(s))
            L.append(f"| {s} | {v['total_profit'] / 1e9:.2f} | {bn(v['diff_vs_all'])} {ci(v['diff_ci'])} | "
                     f"{v['portfolio_roi']:.3f} | {fa_s['portfolio_roi']:.3f} |")
        L += ["", f"Each model's headline policy minus franchise-only ({name.lower()}, test, s = 0.5), $B [95%]:\n",
              "| Model | ROI > 0.5 | ROI > 1.0 | ROI > 1.5 |", "|---|---|---|---|"]
        for m in MODELS:
            L.append(f"| {NAMES[m]} | " + " | ".join(
                f"{bn(o['vs_headline'][c][m]['headline_minus_franchise'])} {ci(o['vs_headline'][c][m]['diff_ci'])}"
                for c in CUTS) + " |")
        L += ["", f"Development years 2011-2015 ({name.lower()}):\n",
              "| s | films funded | profit $B | minus fund every film $B [95%] | portfolio ROI |", "|---|---|---|---|---|"]
        for s, v in o["dev_2011_2015"].items():
            L.append(f"| {s} | {v['n_funded']} | {v['total_profit'] / 1e9:.2f} | {bn(v['diff_vs_all'])} "
                     f"{ci(v['diff_ci'])} | {v['portfolio_roi']:.3f} |")
        L.append("")
    L += ["Files used (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in used.items()) + "."]
    (OUT / "franchise_baseline.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written franchise_baseline.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--groups", action="store_true")
    g.add_argument("--flag", action="store_true")
    g.add_argument("--evaluate", action="store_true")
    g.add_argument("--baseline", action="store_true")
    ap.add_argument("--accept-failed-bar", action="store_true",
                    help="run --baseline although the flag failed the bar (only as a recorded user decision)")
    a = ap.parse_args()
    if a.accept_failed_bar and not a.baseline:
        ap.error("--accept-failed-bar goes with --baseline")
    (review_groups() if a.groups else build_flag() if a.flag else evaluate() if a.evaluate
     else baseline(a.accept_failed_bar))
