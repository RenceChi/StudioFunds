"""Step 0c - Fetch US CPI for inflation adjustment (paper Section 3.2).

Series: CPIAUCNS (CPI-U, all items, US city average, 1982-84=100, not seasonally adjusted,
monthly, from 1913) from FRED. The not-seasonally-adjusted series is the one BLS uses for its
official annual averages. Step 2 averages it by calendar year.

Writes data/raw/cpi/CPIAUCNS.csv and adds/updates its entry in data/raw/MANIFEST.json.
Usage:  python -I src/00c_fetch_cpi.py
"""
import json
import shutil
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, sha256  # noqa: E402

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS"
DEST = RAW / "cpi" / "CPIAUCNS.csv"
MANIFEST = RAW / "MANIFEST.json"
UA = {"User-Agent": "research-data-fetch"}


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".part")
    with urllib.request.urlopen(urllib.request.Request(URL, headers=UA), timeout=120) as r, \
            open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    head = tmp.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
    if not head or "CPIAUCNS" not in head[0]:
        raise RuntimeError(f"unexpected CPI file header: {head}")
    tmp.replace(DEST)

    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rel = DEST.relative_to(RAW).as_posix()
    m["files"] = [e for e in m["files"] if e["file"] != rel] + [{
        "file": rel, "bytes": DEST.stat().st_size, "sha256": sha256(DEST), "source": URL,
        "modified_utc": datetime.fromtimestamp(DEST.stat().st_mtime, timezone.utc).isoformat()}]
    m["generated_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"[done] {DEST} ({DEST.stat().st_size:,} bytes); manifest updated")


if __name__ == "__main__":
    main()
