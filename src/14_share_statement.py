"""Phase C - Studio-share statement (paper 3.8, 3.11; decided 2026-12-13).

A policy "holds" at a studio share s when its paired 95% bootstrap interval against funding every film lies above 0.
Reads only outputs/modeling/sensitivity_share.json (from src/09_share.py) and, if it exists,
outputs/modeling/franchise_baseline.json (src/13_franchise_baseline.py); nothing is refit or resampled.

Usage:  python -I -X utf8 src/14_share_statement.py
Writes  outputs/modeling/share_statement.md, outputs/modeling/share_statement.json
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUTPUTS  # noqa: E402

OUT = OUTPUTS / "modeling"
SRC = OUT / "sensitivity_share.json"
FRANCHISE = OUT / "franchise_baseline.json"
MODELS = {"logit_plain": "Plain logit", "logit_regularized": "Regularized logit", "random_forest": "Random Forest",
          "lightgbm": "LightGBM"}
POLICIES = {"validation_optimal": "validation-optimal (headline)", "theoretical": "theoretical",
            "theoretical_no_extremes": "theoretical, no extremes", "conventional": "0.5 rule"}
BASELINES = {"largest_10": "Largest 10% budgets", "largest_25": "Largest 25% budgets", "largest_50": "Largest 50% budgets"}
TXT = {"logit_plain": "the plain logit", "logit_regularized": "the regularized logit", "random_forest": "Random Forest",
       "lightgbm": "LightGBM"}                                  # names inside a sentence
CUT = {"050": "0.5", "100": "1.0", "150": "1.5"}
MARK = {1: "▲", 0: "·", -1: "▼"}


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sign(ci):
    return 1 if ci[0] > 0 else (-1 if ci[1] < 0 else 0)


def s_phrase(ss, grid):
    """'every share', 'none', or a compact list such as '0.40-0.50, 0.60'."""
    if not ss:
        return "no share"
    if ss == grid:
        return "every share from %s to %s" % (grid[0], grid[-1])
    idx = [grid.index(s) for s in ss]
    runs, start = [], idx[0]
    for a, b in zip(idx, idx[1:] + [None]):
        if b != a + 1:
            runs.append(grid[start] if start == a else f"{grid[start]}-{grid[a]}")
            start = b
    return "s = " + ", ".join(runs)


j = json.loads(SRC.read_text(encoding="utf-8"))
grid = j["s_grid"] if isinstance(j["s_grid"][0], str) else [f"{s:.2f}" for s in j["s_grid"]]
res = j["results"]
assert list(res) == list(CUT) and all(list(res[c]) == grid for c in res), "unexpected layout"
fr = json.loads(FRANCHISE.read_text(encoding="utf-8")) if FRANCHISE.exists() else None
used = {SRC.name: sha_file(SRC)} | ({FRANCHISE.name: sha_file(FRANCHISE)} if fr else {})

# ---------- signs ----------
cells = {}      # (row label, cutoff or None) -> {s: (diff, sign)}
for c in CUT:
    for m in MODELS:
        for p in POLICIES:
            cells[(f"{m}|{p}", c)] = {s: (res[c][s]["business"][f"{m}|{p}"]["diff_vs_all"],
                                          sign(res[c][s]["business"][f"{m}|{p}"]["diff_ci"])) for s in grid}
for b in BASELINES:          # money rules do not depend on the hit cutoff: identical in every cutoff (checked)
    v = {s: (res["100"][s]["business"][b]["diff_vs_all"], sign(res["100"][s]["business"][b]["diff_ci"])) for s in grid}
    for c in CUT:
        w = {s: (res[c][s]["business"][b]["diff_vs_all"], sign(res[c][s]["business"][b]["diff_ci"])) for s in grid}
        assert all(abs(w[s][0] - v[s][0]) < 1 and w[s][1] == v[s][1] for s in grid), (b, c)
    cells[(b, None)] = v
if fr:
    cells[("franchise_only", None)] = {s: (fr["share"][s]["diff_vs_all"], sign(fr["share"][s]["diff_ci"])) for s in grid}
matched = {c: [s for s in grid if res[c][s]["matched"]] for c in CUT}

summary = {}
for (row, c), v in cells.items():
    summary.setdefault(row, {})[c or "all"] = {k: [s for s in grid if v[s][1] == k] for k in (1, 0, -1)}

# ---------- report ----------
L = ["# Studio-share statement (paper 3.8; decided 2026-12-13)\n",
     "A policy **holds** at a studio share s when its paired 95% bootstrap interval against funding every film lies "
     "above 0 (2,000 resamples of the 929 test films, 2018-2022, seed 42). Source: `sensitivity_share.json` "
     "(`src/09_share.py`); nothing was refit or resampled here. Cell = profit minus funding every film, $B, with "
     "▲ interval above 0, · interval includes 0, ▼ interval below 0. * = matched pair (break-even ROI 1/s - 1 "
     "closest to the hit cutoff). A sensitivity: the headline (ROI > 1.0, s = 0.5) is unchanged.\n"]
for c in CUT:
    hdr = [f"s = {s}{'*' if s in matched[c] else ''}" for s in grid]
    L += [f"## Hit = ROI > {CUT[c]}\n", "| Policy | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(grid)]
    for m, mn in MODELS.items():
        for p, pn in POLICIES.items():
            v = cells[(f"{m}|{p}", c)]
            L.append(f"| {mn}, {pn} | " + " | ".join(f"{v[s][0] / 1e9:+.2f} {MARK[v[s][1]]}" for s in grid) + " |")
    L.append("")
L += ["## Money rules (the same for every hit cutoff)\n", "| Policy | " + " | ".join(f"s = {s}" for s in grid) + " |",
      "|---|" + "---|" * len(grid)]
for b, bn in BASELINES.items():
    v = cells[(b, None)]
    L.append(f"| {bn} | " + " | ".join(f"{v[s][0] / 1e9:+.2f} {MARK[v[s][1]]}" for s in grid) + " |")
if fr:
    v = cells[("franchise_only", None)]
    L.append("| Franchise films only | " + " | ".join(f"{v[s][0] / 1e9:+.2f} {MARK[v[s][1]]}" for s in grid) + " |")
else:
    L.append("\nFranchise films only: not yet available (`src/13_franchise_baseline.py`, pending the flag check).")

L += ["", "## Where each policy holds (cells with the interval above 0)\n",
      "| Policy | cells above 0 / below 0 | ROI > 0.5 | ROI > 1.0 | ROI > 1.5 |", "|---|---|---|---|---|"]
for m, mn in MODELS.items():
    for p, pn in POLICIES.items():
        sm = summary[f"{m}|{p}"]
        up = sum(len(sm[c][1]) for c in CUT)
        dn = sum(len(sm[c][-1]) for c in CUT)
        L.append(f"| {mn}, {pn} | {up} / {dn} of 15 | " + " | ".join(s_phrase(sm[c][1], grid) for c in CUT) + " |")
for b, bn in list(BASELINES.items()) + ([("franchise_only", "Franchise films only")] if fr else []):
    sm = summary[b]["all"]
    L.append(f"| {bn} | {len(sm[1])} / {len(sm[-1])} of 5 shares | " + " | ".join([s_phrase(sm[1], grid)] * 3) + " |")


# ---------- drafted statement (generated from the counts above) ----------
def holds(m, p):
    return {c: summary[f"{m}|{p}"][c][1] for c in CUT}


def n_up(m, p):
    return sum(len(v) for v in holds(m, p).values())


def where(m, p):
    h = holds(m, p)
    parts = [f"{s_phrase(h[c], grid)} at ROI > {CUT[c]}" for c in CUT]
    return "; ".join(parts)


head = sorted(MODELS, key=lambda m: -n_up(m, "validation_optimal"))
conv_up = [(c, s, m) for c in CUT for m in MODELS for s in summary[f"{m}|conventional"][c][1]]
conv_dn = [(c, s, m) for c in CUT for m in MODELS for s in summary[f"{m}|conventional"][c][-1]]
conv_dn_cuts = sorted({c for c, _, _ in conv_dn})
big = summary["largest_25"]["all"]
mp = [(c, s) for c in CUT for s in matched[c]]
mp_up = {(c, s): [TXT[m] for m in MODELS if s in summary[f"{m}|validation_optimal"][c][1]] for c, s in mp}

L += ["", "## Drafted statement for the results section\n",
      "Generated from the table; edit the wording, not the numbers.\n",
      f"1. With the validation-optimal threshold, {TXT[head[0]]} beats funding every film in "
      f"{n_up(head[0], 'validation_optimal')} of the 15 cutoff and share combinations ({where(head[0], 'validation_optimal')}). "
      + "; ".join(f"{TXT[m]} does so in {n_up(m, 'validation_optimal')}" for m in head[1:]) + ".",
      f"2. With the theoretical threshold (Equation 6), the number of combinations in which each model beats funding "
      f"every film is: " + "; ".join(f"{TXT[m]} {n_up(m, 'theoretical')}" for m in MODELS)
      + ". Without the ROI > 50 films in g and l: "
      + "; ".join(f"{TXT[m]} {n_up(m, 'theoretical_no_extremes')}" for m in MODELS) + " (each of 15).",
      f"3. The conventional 0.5 rule is clearly better than funding every film in only {len(conv_up)} of the 60 "
      f"model, cutoff and share combinations"
      + (" (" + "; ".join(f"{TXT[m]} at ROI > {CUT[c]}, s = {s}" for c, s, m in conv_up) + ")" if conv_up else "")
      + f", and clearly worse in {len(conv_dn)}"
      + (" (" + "; ".join(
          f"ROI > {CUT[c]}: " + ", ".join(sorted({f'{TXT[m]} at s = {s}' for cc, s, m in conv_dn if cc == c}))
          for c in conv_dn_cuts) + ")" if conv_dn else "") + "."
      + (f" Every clearly worse case is at s >= {min(s for _, s, _ in conv_dn)}, consistent with the rule declining "
         "films that are profitable when the studio keeps a larger share." if conv_dn else ""),
      f"4. Funding the largest 25% of budgets never beats funding every film; it is clearly worse at "
      f"{s_phrase(big[-1], grid)}. The largest 10% and 50% rules never beat it either and are clearly worse at "
      f"{s_phrase(summary['largest_10']['all'][-1], grid)} and at {s_phrase(summary['largest_50']['all'][-1], grid)} respectively.",
      "5. In the matched combinations, where the hit cutoff equals the break-even ROI (" +
      "; ".join(f"ROI > {CUT[c]} with s = {s}" for c, s in mp) + "), the headline policy holds for " +
      "; ".join(f"{', '.join(mp_up[k]) or 'no model'} (ROI > {CUT[k[0]]})" for k in mp) + "."]
if fr:
    fs = summary["franchise_only"]["all"]
    better = f"is clearly better than funding every film at {s_phrase(fs[1], grid)}" if fs[1] else \
        "is never clearly better than funding every film"
    worse = f"clearly worse at {s_phrase(fs[-1], grid)}" if fs[-1] else "never clearly worse"
    L.append(f"6. Funding franchise films only {better}, and {worse}.")
L += ["", "Files used (sha256): " + ", ".join(f"`{k}` {v[:12]}" for k, v in used.items()) + "."]
(OUT / "share_statement.md").write_text("\n".join(L) + "\n", encoding="utf-8")
(OUT / "share_statement.json").write_text(json.dumps(
    {"criterion": "paired 95% interval against funding every film above 0", "files_used_sha256": used, "s_grid": grid,
     "matched": matched, "signs": {f"{r}|{c or 'all'}": {s: v[s][1] for s in grid} for (r, c), v in cells.items()},
     "holds": {r: {c: v[1] for c, v in d.items()} for r, d in summary.items()}}, indent=1), encoding="utf-8")
print("written share_statement.md")
