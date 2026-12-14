"""Step 0e - Fetch Wikidata film links for the study films (docs/FRANCHISE_PLAN.md, "Version 2").

Wikidata (CC0) is matched by IMDb id (P345). For every study film (data/processed/eligible_2005_2022.csv, `tconst`):
its Wikidata item(s) and the non-deprecated statements
  follows (P155), based on (P144)                              -> a target item, with the target's IMDb id(s)
  part of the series (P179), media franchise (P8345),
  takes place in fictional universe (P1434)                    -> a group item
with whether each statement carries a reference. Then, for each group: its English label, its types (P31) and every
member item that has an IMDb id (members = items with P179 / P8345 / P1434 pointing at the group).

Wikidata supplies only the links. Whether a linked film is a feature film and when it was released is decided later
from the IMDb and TMDB files (src/13_franchise_baseline.py), never from Wikidata.

Cache (JSON lines, resumable, one line per film / group, with the fetch time), in data/raw/wikidata/:
  film_links.jsonl  {"tconst", "items", "links": [{"prop", "target", "target_imdb", "has_ref"}], "fetched_utc"}
  groups.jsonl      {"group", "label", "types", "members": [{"item", "imdb"}], "fetched_utc"}
Both files are added to data/raw/MANIFEST.json (only when they change).

Usage:  python -I -X utf8 src/00e_fetch_wikidata_links.py
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, ROOT, sha256  # noqa: E402

ENDPOINT = "https://query.wikidata.org/sparql"
UA = "research-data-fetch/0.1"
DEST = RAW / "wikidata"
FILMS, GROUPS = DEST / "film_links.jsonl", DEST / "groups.jsonl"
MANIFEST = RAW / "MANIFEST.json"
DIRECT, GROUP = ("P155", "P144"), ("P179", "P8345", "P1434")
FILM_BATCH, GROUP_BATCH, PAUSE, RETRIES = 150, 40, 1.0, 6
WD = "http://www.wikidata.org/entity/"

Q_FILMS = """SELECT ?imdb ?film ?prop ?target ?targetImdb ?hasRef WHERE {
  VALUES ?imdb { %s }
  ?film wdt:P345 ?imdb .
  OPTIONAL {
    VALUES (?prop ?p ?ps) { %s }
    ?film ?p ?st . ?st ?ps ?target . ?st wikibase:rank ?rank .
    FILTER(?rank != wikibase:DeprecatedRank)
    OPTIONAL { ?target wdt:P345 ?targetImdb }
    BIND(EXISTS { ?st prov:wasDerivedFrom ?ref } AS ?hasRef)
  }
}"""
Q_GROUP_INFO = """SELECT ?g ?label ?type WHERE {
  VALUES ?g { %s }
  OPTIONAL { ?g rdfs:label ?label FILTER(LANG(?label) = "en") }
  OPTIONAL { ?g wdt:P31 ?type }
}"""
Q_GROUP_MEMBERS = """SELECT ?g ?m ?mImdb WHERE {
  VALUES ?g { %s }
  ?m wdt:P179|wdt:P8345|wdt:P1434 ?g .
  ?m wdt:P345 ?mImdb .
}"""


def sparql(query):
    data = urllib.parse.urlencode({"query": query}).encode()
    hdr = {"User-Agent": UA, "Accept": "application/sparql-results+json",
           "Content-Type": "application/x-www-form-urlencoded"}
    for attempt in range(RETRIES):
        time.sleep(PAUSE)
        try:
            with urllib.request.urlopen(urllib.request.Request(ENDPOINT, data=data, headers=hdr), timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))["results"]["bindings"]
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(float(e.headers.get("Retry-After", 5 * 2 ** attempt)))
                continue
            raise SystemExit(f"Wikidata query error {e.code}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5 * 2 ** attempt)
    raise SystemExit(f"Wikidata query failed after {RETRIES} attempts")


def qid(uri):
    return uri.rsplit("/", 1)[1] if uri.startswith(WD) else uri


def cached(path, key):
    if not path.exists():
        return {}
    rows, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:          # a line cut off by an interrupted run: refetched
                bad += 1
    if bad:
        print(f"  {path.name}: {bad} incomplete line(s) skipped", flush=True)
    return {r[key]: r for r in rows}


def append(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def fetch_films(todo):
    props = " ".join(f"(\"{p}\" p:{p} ps:{p})" for p in DIRECT + GROUP)
    for k in range(0, len(todo), FILM_BATCH):
        batch = todo[k:k + FILM_BATCH]
        rows = sparql(Q_FILMS % (" ".join(f'"{t}"' for t in batch), props))
        out = {t: {"tconst": t, "items": set(), "links": {}} for t in batch}
        for b in rows:
            o = out[b["imdb"]["value"]]
            o["items"].add(qid(b["film"]["value"]))
            if "prop" in b:
                key = (b["prop"]["value"], qid(b["target"]["value"]))
                ln = o["links"].setdefault(key, {"prop": key[0], "target": key[1], "target_imdb": set(),
                                                 "has_ref": False})
                if "targetImdb" in b:
                    ln["target_imdb"].add(b["targetImdb"]["value"])
                ln["has_ref"] |= b["hasRef"]["value"] == "true"
        t = now()
        append(FILMS, [{"tconst": o["tconst"], "items": sorted(o["items"]),
                        "links": [ln | {"target_imdb": sorted(ln["target_imdb"])}
                                  for _, ln in sorted(o["links"].items())], "fetched_utc": t}
                       for o in out.values()])
        print(f"  films {min(k + FILM_BATCH, len(todo))}/{len(todo)}", flush=True)


def fetch_groups(todo):
    for k in range(0, len(todo), GROUP_BATCH):
        batch = todo[k:k + GROUP_BATCH]
        vals = " ".join(f"wd:{g}" for g in batch)
        info = {g: {"group": g, "label": None, "types": set(), "members": {}} for g in batch}
        for b in sparql(Q_GROUP_INFO % vals):
            o = info[qid(b["g"]["value"])]
            if "label" in b:
                o["label"] = b["label"]["value"]
            if "type" in b:
                o["types"].add(qid(b["type"]["value"]))
        for b in sparql(Q_GROUP_MEMBERS % vals):
            o = info[qid(b["g"]["value"])]
            o["members"].setdefault(qid(b["m"]["value"]), set()).add(b["mImdb"]["value"])
        t = now()
        append(GROUPS, [{"group": o["group"], "label": o["label"], "types": sorted(o["types"]),
                         "members": [{"item": m, "imdb": sorted(i)} for m, i in sorted(o["members"].items())],
                         "fetched_utc": t} for o in info.values()])
        print(f"  groups {min(k + GROUP_BATCH, len(todo))}/{len(todo)}", flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(ROOT / "data/processed/eligible_2005_2022.csv", usecols=["tconst"]).tconst.tolist()
    assert len(ids) == len(set(ids)) and all(isinstance(t, str) and t.startswith("tt") for t in ids)
    done = cached(FILMS, "tconst")
    todo = [t for t in ids if t not in done]
    print(f"films: {len(ids)}, cached: {len(ids) - len(todo)}, to fetch: {len(todo)}", flush=True)
    t0 = time.time()
    if todo:
        fetch_films(todo)
    films = cached(FILMS, "tconst")
    assert not set(ids) - set(films), "some study films have no cached response"
    groups = sorted({ln["target"] for t in ids for ln in films[t]["links"] if ln["prop"] in GROUP})
    have = cached(GROUPS, "group")
    todo_g = [g for g in groups if g not in have]
    print(f"groups: {len(groups)}, to fetch: {len(todo_g)}", flush=True)
    if todo_g:
        fetch_groups(todo_g)
    have = cached(GROUPS, "group")
    assert not set(groups) - set(have), "some groups have no cached response"
    n_item = sum(bool(films[t]["items"]) for t in ids)
    n_link = sum(bool(films[t]["links"]) for t in ids)
    print(f"done in {time.time() - t0:,.0f}s: {n_item} of {len(ids)} films found in Wikidata, {n_link} with a link; "
          f"{len(groups)} groups")

    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    changed = False
    for p, src in ((FILMS, "P155/P144/P179/P8345/P1434 links by IMDb id"), (GROUPS, "group labels, types, members")):
        rel = p.relative_to(RAW).as_posix()
        if any(e["file"] == rel and e["sha256"] == sha256(p) for e in m["files"]):
            continue
        changed = True
        m["files"] = [e for e in m["files"] if e["file"] != rel] + [{
            "file": rel, "bytes": p.stat().st_size, "sha256": sha256(p),
            "source": f"{ENDPOINT} ({src}; queries in src/00e_fetch_wikidata_links.py)", "modified_utc": now()}]
    if changed:
        m["generated_utc"] = now()
        MANIFEST.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print("manifest updated" if changed else "manifest unchanged (cache unchanged)")


if __name__ == "__main__":
    main()
