"""Step 7 - Calibration on the validation period 2016-2017 (paper 3.7, docs/CALIBRATION_PLAN.md).

The four 2005-2015 models (outputs/modeling/models_hit{cutoff}/) predict the 673 validation films.
Platt and isotonic are compared by 5-fold cross-fitting inside 2016-2017 (pooled out-of-fold Brier
decides; ties within 0.0005 go to Platt), and the chosen method is refit on all 673 films.
Test rows (2018-2022) are dropped on load.

Usage:  python -I -X utf8 src/06_calibrate.py [--cutoff 100]
Writes  outputs/modeling/calibrators_hit{cutoff}/<model>.joblib, calibration_hit{cutoff}.md,
        calibration_val_predictions_hit{cutoff}.csv, calibration_bins_hit{cutoff}.csv,
        figures/reliability_hit{cutoff}.png
"""
import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration import METHODS, brier_diff_ci, cal_dir, cross_fit, ece, make_folds, reliability  # noqa: E402
from common import OUTPUTS, ROOT, SPLITS  # noqa: E402
from models import MODELS, NAMES, load, predict, versions  # noqa: E402

FROZEN_SHA = "6410f585e761048192d13849425f73e52657cec0bcf74850feb6753238784e7b"   # CLAUDE.md, 2026-12-12
DATA = ROOT / "data/processed/eligible_2005_2022.csv"
OUT = OUTPUTS / "modeling"
FIG = OUT / "figures"
TIE = 0.0005                                                     # docs/CALIBRATION_PLAN.md section 4

ap = argparse.ArgumentParser()
ap.add_argument("--cutoff", default="100", choices=["050", "100", "150"])
args = ap.parse_args()
TAG, Y = f"hit{args.cutoff}", f"outcome_hit_{args.cutoff}"

sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
if sha != FROZEN_SHA:
    raise SystemExit(f"{DATA.name} changed since it was frozen for modeling (sha256 {sha})")
lo, hi = SPLITS["validation"]
v = pd.read_csv(DATA)
v = v[v.split == "validation"].reset_index(drop=True)            # test (and train) rows dropped here
assert v.year.between(lo, hi).all() and len(v) == 673, len(v)
y = v[Y].to_numpy()

bundles = {m: load(m, args.cutoff) for m in MODELS}
assert all(b["data_sha256"] == sha and b["fit_years"] == list(SPLITS["train"]) for b in bundles.values())
train_rate = bundles["logit_plain"]["fit_hit_rate"]
raw = {m: predict(bundles[m], v) for m in MODELS}
fold = make_folds(v.year, y)


def scores(p):
    return {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
            "auc": roc_auc_score(y, p) if np.ptp(p) > 0 else 0.5,
            "ece": ece(p, y), "ece_count": ece(p, y, strategy="count"), "mean_p": float(np.mean(p))}


oof = {m: {k: cross_fit(raw[m], y, fold, k) for k in METHODS} for m in MODELS}
res, choice, final, cals = {}, {}, {}, {}
for m in MODELS:
    res[m] = {"raw": scores(raw[m]), **{k: scores(oof[m][k]) for k in METHODS}}
    diff, ci = brier_diff_ci(y, oof[m]["isotonic"], oof[m]["platt"])
    res[m]["iso_minus_platt"] = {"brier": diff, "ci": ci}
    choice[m] = "isotonic" if res[m]["isotonic"]["brier"] < res[m]["platt"]["brier"] - TIE else "platt"
    cals[m] = {k: METHODS[k]().fit(raw[m], y) for k in METHODS}           # both on all 673, for reporting
    final[m] = cals[m][choice[m]].predict(raw[m])

# ---------- save calibrators ----------
DIR = cal_dir(args.cutoff)
DIR.mkdir(parents=True, exist_ok=True)
for m in MODELS:
    joblib.dump({"model": m, "cutoff": args.cutoff, "outcome": Y, "method": choice[m],
                 "calibrator": cals[m][choice[m]], "fit_years": [lo, hi], "n_fit": len(v),
                 "model_fit_years": bundles[m]["fit_years"], "data_sha256": sha, "versions": versions(),
                 "plan": "docs/CALIBRATION_PLAN.md", "created": date.today().isoformat()},
                DIR / f"{m}.joblib")
for m in MODELS:                                                 # reload check
    c = joblib.load(DIR / f"{m}.joblib")
    assert np.array_equal(c["calibrator"].predict(raw[m]), final[m]), m

# ---------- validation predictions and bins ----------
pred = v[["tmdb_id", "title", "year", Y]].assign(fold=fold)
for m in MODELS:
    pred[f"{m}_raw"] = raw[m]
    for k in METHODS:
        pred[f"{m}_oof_{k}"] = oof[m][k]
    pred[f"{m}_final"] = final[m]
pred.to_csv(OUT / f"calibration_val_predictions_{TAG}.csv", index=False)

bins = []
for m in MODELS:
    for label, p in (("raw", raw[m]), ("platt_oof", oof[m]["platt"]), ("isotonic_oof", oof[m]["isotonic"])):
        for b, n, mp, hr in reliability(p, y):
            bins.append({"model": m, "probabilities": label, "k": b, "bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}",
                         "n": n, "mean_p": mp, "hit_rate": hr})
bins = pd.DataFrame(bins)
bins.to_csv(OUT / f"calibration_bins_{TAG}.csv", index=False)

# ---------- reliability figure (reference palette slots 1-3, validated all-pairs) ----------
COL = {"raw": "#257de0", "platt_oof": "#f47230", "isotonic_oof": "#00b894"}
MARK = {"raw": "o", "platt_oof": "s", "isotonic_oof": "^"}
LAB = {"raw": "Raw (2005-2015 model)", "platt_oof": "Platt, out-of-fold", "isotonic_oof": "Isotonic, out-of-fold"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#bdbdbd"})
SPARSE = 10                                                      # display only: bins with < 10 films hollow
fig = plt.figure(figsize=(8.2, 10), dpi=150)
gs = fig.add_gridspec(5, 2, height_ratios=[4, 1, 0.55, 4, 1], hspace=0.1, wspace=0.18,
                      left=0.09, right=0.98, top=0.90, bottom=0.09)
for i, m in enumerate(MODELS):
    r, c = divmod(i, 2)
    ax = fig.add_subplot(gs[3 * r, c])
    axh = fig.add_subplot(gs[3 * r + 1, c], sharex=ax)
    ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=1, color="#9c9c9c", zorder=1)
    for label in ("raw", "platt_oof", "isotonic_oof"):
        t = bins[(bins.model == m) & (bins.probabilities == label)]
        full, thin = t[t.n >= SPARSE], t[t.n < SPARSE]
        ax.plot(full.mean_p, full.hit_rate, color=COL[label], lw=1.5, marker=MARK[label], ms=6,
                mec="white", mew=1, label=LAB[label], zorder=3, clip_on=False)
        ax.plot(thin.mean_p, thin.hit_rate, ls="none", marker=MARK[label], ms=6, mfc="white",
                mec=COL[label], mew=1.2, zorder=3, clip_on=False)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelbottom=False, length=0)
    ax.set_title(f"{NAMES[m]}  (chosen: {choice[m].capitalize()})", loc="left", fontsize=10, color=INK)
    if c == 0:
        ax.set_ylabel("Observed hit rate in bin")
    t = bins[(bins.model == m) & (bins.probabilities == "raw")]
    axh.bar((t.k + 0.5) / 10, t.n, width=0.085, color="#b6d5f8",
            edgecolor="none")
    axh.set_ylim(0, bins[bins.probabilities == "raw"].n.max() * 1.15)
    axh.set_box_aspect(0.25)
    axh.grid(axis="y", color=GRID, lw=0.6)
    axh.set_axisbelow(True)
    for s in ("top", "right"):
        axh.spines[s].set_visible(False)
    axh.tick_params(length=0, labelbottom=(r == 1))
    axh.set_xlabel("Mean predicted P(hit) in bin" if r == 1 else "")
    if c == 0:
        axh.set_ylabel("Films\n(raw P)", fontsize=8)
h, lab = fig.axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.07, 0.955))
fig.text(0.07, 0.975, f"Reliability on 2016-2017 validation films (n = {len(v)}), hit = ROI > "
         f"{int(args.cutoff) / 100}", fontsize=11, color=INK, weight="bold")
fig.text(0.07, 0.022, f"10 equal-width bins. Hollow markers: bins with fewer than {SPARSE} films (not joined).\n"
         "Bars: films per bin of the raw probability. Dashed line: perfect calibration.", fontsize=8, color=INK2)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / f"reliability_{TAG}.png", facecolor="white")


# ---------- report ----------
def table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.values)


f4 = "{:.4f}".format
ref = pd.DataFrame([{"reference": f"Constant {train_rate:.3f} (2005-2015 hit rate)",
                     "Brier": f4(brier_score_loss(y, np.full(len(y), train_rate))),
                     "log loss": f4(log_loss(y, np.full(len(y), train_rate), labels=[0, 1]))},
                    {"reference": f"Constant {y.mean():.3f} (2016-2017 hit rate, not knowable in advance)",
                     "Brier": f4(brier_score_loss(y, np.full(len(y), y.mean()))),
                     "log loss": f4(log_loss(y, np.full(len(y), y.mean()), labels=[0, 1]))}])

comp = []
for m in MODELS:
    for k, lab in (("raw", "raw"), ("platt", "Platt (OOF)"), ("isotonic", "isotonic (OOF)")):
        s = res[m][k]
        comp.append({"model": NAMES[m], "probabilities": lab, "Brier": f4(s["brier"]),
                     "ECE (width)": f"{s['ece']:.3f}", "ECE (count)": f"{s['ece_count']:.3f}",
                     "log loss": f4(s["log_loss"]), "AUC": f"{s['auc']:.3f}", "mean P": f"{s['mean_p']:.3f}"})
comp = pd.DataFrame(comp)

dec = pd.DataFrame([{
    "model": NAMES[m],
    "Brier isotonic - Platt": f"{res[m]['iso_minus_platt']['brier']:+.4f}",
    "95% interval": f"{res[m]['iso_minus_platt']['ci'][0]:+.4f} to {res[m]['iso_minus_platt']['ci'][1]:+.4f}",
    "chosen": choice[m],
    "Platt on all 673: slope": f"{cals[m]['platt'].slope_:.3f}",
    "intercept": f"{cals[m]['platt'].intercept_:+.3f}",
    "isotonic steps": len(np.unique(cals[m]["isotonic"].predict(raw[m])))} for m in MODELS])

per_year = []
for yr, g in v.groupby("year"):
    ix = g.index.to_numpy()
    row = {"year": yr, "films": len(ix), "hit rate": f"{y[ix].mean():.3f}"}
    for m in MODELS:
        row[f"{NAMES[m]}: raw / final"] = f"{raw[m][ix].mean():.3f} / {final[m][ix].mean():.3f}"
    per_year.append(row)
per_year = pd.DataFrame(per_year)

rep = f"""# Calibration on 2016-2017, hit = ROI > {int(args.cutoff) / 100}

Plan: `docs/CALIBRATION_PLAN.md` (written before any validation film was read). The four 2005-2015
models (`models_{TAG}/`, not refit) predict the {len(v)} validation films. Platt and isotonic are each
scored by 5-fold cross-fitting inside 2016-2017 (folds stratified by year x hit, seed 42, the same for
every model); the 673 out-of-fold predictions are pooled. **Brier decides**; isotonic must beat Platt
by more than {TIE} or Platt is chosen. ECE (10 bins), log loss and AUC are reported, not deciding.
Data sha256 matches the frozen file. Test films (2018-2022) were not read.

## Validation films
{table(per_year[["year", "films", "hit rate"]])}
The 2005-2015 hit rate was {train_rate:.3f}.

## References (no model)
{table(ref)}
## Scores on 2016-2017
Raw = the 2005-2015 model unchanged. OOF = out-of-fold (each film calibrated by a calibrator that
did not see it). ECE (width): 10 equal-width bins; ECE (count): 10 bins of about 67 films.
{table(comp)}
## Choice
{table(dec)}
- Negative "isotonic - Platt" favours isotonic. The interval resamples films with the out-of-fold
  predictions held fixed, so it shows how much the comparison could move with other films, not the
  uncertainty of refitting.
- Platt slope below 1 means the raw probabilities are too spread out (too confident); above 1, too
  timid. A positive intercept lifts all probabilities (more hits than the model expected).
- The chosen calibrator, fitted on all 673 films, is saved in `calibrators_{TAG}/<model>.joblib`.
  Test model = 2005-2015 fit + this calibrator.

## Mean P(hit) by year: raw / final calibrated (all-673 fit, in-sample)
{table(per_year.drop(columns=["films"]))}
## Reliability
![reliability](figures/reliability_{TAG}.png)

`figures/reliability_{TAG}.png`; bin values in `calibration_bins_{TAG}.csv`.

## Files
- `calibration_val_predictions_{TAG}.csv`: per validation film, the fold, the raw probability, the
  out-of-fold Platt and isotonic probabilities, and the final calibrated probability (in-sample).
- In the figure, bins with fewer than 10 films are drawn hollow and not joined (display only; the
  scores above use every film).
- `calibrators_{TAG}/<model>.joblib`: the chosen calibrator per model (load with
  `calibration.load_calibrator(model, "{args.cutoff}")`).

## For the threshold step
The final calibrated probabilities on 2016-2017 come from a calibrator fitted to those same films.
The out-of-fold probabilities of the chosen method avoid that; which one the threshold step uses is
decided there.
"""
(OUT / f"calibration_{TAG}.md").write_text(rep, encoding="utf-8")
(OUT / f"calibration_{TAG}.json").write_text(json.dumps(
    {"cutoff": args.cutoff, "data_sha256": sha, "n_validation": len(v), "tie_tolerance": TIE,
     "choice": choice, "scores": res,
     "platt_all673": {m: {"slope": cals[m]["platt"].slope_, "intercept": cals[m]["platt"].intercept_}
                      for m in MODELS}}, indent=2, default=float), encoding="utf-8")
print(rep)
