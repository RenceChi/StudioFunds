"""Step 0 - Acquire raw data (paper Section 3.2).

Downloads:
  * Kaggle Full TMDB Movies Dataset 2024 (asaniczka/tmdb-movies-dataset-2023-930k-movies)
  * IMDb non-commercial datasets (title.basics, title.crew, title.principals, name.basics)

Idempotent: files that already exist with the expected size are skipped.
Writes data/raw/MANIFEST.json (file, size, sha256, source, modified time).

Usage:  python -I src/00_acquire.py
"""
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TMDB_DIR = RAW / "tmdb"
IMDB_DIR = RAW / "imdb"
MANIFEST = RAW / "MANIFEST.json"

KAGGLE_SLUG = "asaniczka/tmdb-movies-dataset-2023-930k-movies"
IMDB_BASE = "https://datasets.imdbws.com/"
IMDB_FILES = ["title.basics.tsv.gz", "title.crew.tsv.gz",
              "title.principals.tsv.gz", "name.basics.tsv.gz"]
UA = {"User-Agent": "research-data-fetch"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_size(url: str):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def download(url: str, dest: Path) -> None:
    size = remote_size(url)
    if dest.exists() and size and dest.stat().st_size == size:
        print(f"[skip] {dest.name} already complete ({size:,} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {url} -> {dest}")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    if size and tmp.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: size mismatch {tmp.stat().st_size} != {size}")
    tmp.replace(dest)


def fetch_tmdb() -> None:
    TMDB_DIR.mkdir(parents=True, exist_ok=True)
    if any(TMDB_DIR.glob("*.csv")):
        print(f"[skip] TMDB csv already present in {TMDB_DIR}")
        return
    kaggle = shutil.which("kaggle")
    if not kaggle:
        sys.exit("kaggle CLI not found; pip install kaggle and put kaggle.json in ~/.kaggle")
    print(f"[get ] kaggle {KAGGLE_SLUG}")
    subprocess.run([kaggle, "datasets", "download", "-d", KAGGLE_SLUG,
                    "-p", str(TMDB_DIR), "--unzip"], check=True)


def write_manifest() -> None:
    entries = []
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.name != MANIFEST.name and not p.name.endswith(".part"):
            rel = p.relative_to(RAW).as_posix()
            if rel.startswith("tmdb/"):
                source = f"https://www.kaggle.com/datasets/{KAGGLE_SLUG}"
            elif rel.startswith("cpi/"):  # fetched by src/00c_fetch_cpi.py
                source = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS"
            else:
                source = IMDB_BASE + p.name
            entries.append({
                "file": rel,
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
                "source": source,
                "modified_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
            })
    MANIFEST.write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(),
                                    "files": entries}, indent=2), encoding="utf-8")
    print(f"[done] manifest with {len(entries)} files -> {MANIFEST}")


def main() -> None:
    IMDB_DIR.mkdir(parents=True, exist_ok=True)
    fetch_tmdb()
    for name in IMDB_FILES:
        download(IMDB_BASE + name, IMDB_DIR / name)
    write_manifest()


if __name__ == "__main__":
    main()
