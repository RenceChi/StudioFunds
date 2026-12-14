"""Step 0d - Fetch TMDB collection membership for the study films (docs/FRANCHISE_PLAN.md section 3).

For every film in data/processed/eligible_2005_2022.csv: TMDB API v3 /movie/{id} -> belongs_to_collection; then
/collection/{id} once per collection -> its parts with release dates. Only the fields the franchise rule needs are
cached (JSON lines, one per request, with the HTTP status), in data/raw/tmdb_api/:
  movies.jsonl       {"tmdb_id", "status", "title", "release_date", "collection_id", "collection_name"}
  collections.jsonl  {"collection_id", "status", "name", "parts": [{"id", "title", "release_date"}]}
Resumable: ids already cached are skipped. 404 (merged or deleted ids) is recorded, not fatal. Adds both files to
data/raw/MANIFEST.json (sha256, source, fetch time).

API key: the user's own, read from env TMDB_API_KEY or the file ~/.tmdb_api_key (outside the project).
A v4 read-access token (starts with "eyJ") is sent as a Bearer header, a v3 key as the api_key query parameter. The
key is never printed, logged or written to the cache, and error messages carry the path only, never the full URL.

This product uses the TMDB API but is not endorsed or certified by TMDB.

Usage:  python -I -X utf8 src/00d_fetch_tmdb_collections.py
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, ROOT, sha256  # noqa: E402

API = "https://api.themoviedb.org/3"
KEY_FILE = Path.home() / ".tmdb_api_key"
DEST = RAW / "tmdb_api"
MOVIES, COLLS = DEST / "movies.jsonl", DEST / "collections.jsonl"
MANIFEST = RAW / "MANIFEST.json"
UA = "research-data-fetch"
RATE = 20.0                      # requests per second over all workers, below TMDB's limit
WORKERS = 8                      # parallel requests: one at a time waits about 1 s per request on the network
RETRIES = 6


def read_key():
    k = os.environ.get("TMDB_API_KEY", "").strip()
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text(encoding="utf-8").strip()
    if not k:
        raise SystemExit(f"No TMDB API key: set TMDB_API_KEY or save the key in {KEY_FILE}")
    return k


KEY = read_key()
BEARER = KEY.startswith("eyJ")
_last = [0.0]
_rate_lock, _write_lock = threading.Lock(), threading.Lock()


def _pace():
    """Space request starts at least 1 / RATE apart across all threads."""
    with _rate_lock:
        wait = 1 / RATE - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()


def get(path):
    """(status, json or None) for an API path such as /movie/550. Never exposes the key."""
    q = {} if BEARER else {"api_key": KEY}
    url = API + path + ("?" + urllib.parse.urlencode(q) if q else "")
    hdr = {"User-Agent": UA, "Accept": "application/json"} | ({"Authorization": f"Bearer {KEY}"} if BEARER else {})
    for attempt in range(RETRIES):
        _pace()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=30) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, None
            if e.code == 401:
                raise SystemExit("TMDB refused the key (401): check the key file or TMDB_API_KEY") from None
            if e.code == 429 or e.code >= 500:
                time.sleep(float(e.headers.get("Retry-After", 2 ** attempt)))
                continue
            raise SystemExit(f"TMDB error {e.code} on {path}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 ** attempt)
    raise SystemExit(f"TMDB request failed after {RETRIES} attempts: {path}")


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


def append(path, row):
    with _write_lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(ROOT / "data/processed/eligible_2005_2022.csv", usecols=["tmdb_id"]).tmdb_id.astype(int).tolist()
    done = cached(MOVIES, "tmdb_id")
    todo = [i for i in ids if i not in done]
    print(f"films: {len(ids)}, cached: {len(ids) - len(todo)}, to fetch: {len(todo)}", flush=True)
    t0 = time.time()
    count = [0]

    def one_movie(i):
        st, js = get(f"/movie/{i}")
        c = (js or {}).get("belongs_to_collection") or {}
        append(MOVIES, {"tmdb_id": i, "status": st, "title": (js or {}).get("title"),
                        "release_date": (js or {}).get("release_date"),
                        "collection_id": c.get("id"), "collection_name": c.get("name")})
        with _write_lock:
            count[0] += 1
            if count[0] % 500 == 0:
                print(f"  movies {count[0]}/{len(todo)} ({time.time() - t0:,.0f}s)", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one_movie, todo))
    movies = cached(MOVIES, "tmdb_id")
    coll_ids = sorted({r["collection_id"] for r in movies.values() if r["collection_id"]})
    have = cached(COLLS, "collection_id")
    todo_c = [c for c in coll_ids if c not in have]
    print(f"collections: {len(coll_ids)}, to fetch: {len(todo_c)}", flush=True)

    def one_collection(c):
        st, js = get(f"/collection/{c}")
        append(COLLS, {"collection_id": c, "status": st, "name": (js or {}).get("name"),
                       "parts": [{"id": p.get("id"), "title": p.get("title"), "release_date": p.get("release_date")}
                                 for p in (js or {}).get("parts", [])]})

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one_collection, todo_c))
    movies, colls = cached(MOVIES, "tmdb_id"), cached(COLLS, "collection_id")
    missing = set(ids) - set(movies)
    assert not missing, f"{len(missing)} study films have no cached response"
    n404 = sum(r["status"] == 404 for r in movies.values())
    print(f"done in {time.time() - t0:,.0f}s: {len(movies)} films ({n404} not found), "
          f"{sum(1 for r in movies.values() if r['collection_id'])} in a collection, {len(colls)} collections")

    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc).isoformat()
    changed = False
    for p, ep in ((MOVIES, "/movie/{id}"), (COLLS, "/collection/{id}")):
        rel = p.relative_to(RAW).as_posix()
        if any(e["file"] == rel and e["sha256"] == sha256(p) for e in m["files"]):
            continue                                   # cache unchanged: keep the entry and its date
        changed = True
        m["files"] = [e for e in m["files"] if e["file"] != rel] + [{
            "file": rel, "bytes": p.stat().st_size, "sha256": sha256(p), "source": f"{API}{ep} (selected fields)",
            "modified_utc": now}]
    if changed:
        MANIFEST.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print("manifest updated" if changed else "manifest unchanged (cache unchanged)")


if __name__ == "__main__":
    main()
