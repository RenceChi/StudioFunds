# Next session handoff

Rewritten at the end of the 2026-12-13 writing session. Read this after `CLAUDE.md` and before
`docs/SESSION_LOG.md`.

## Where things stand

- **Phase A (dataset) closed 2026-12-12.**
  - 5,005 films: train 3,403 (2005-2015), validation 673 (2016-2017), test 929 (2018-2022).
  - Frozen data sha256 is in `CLAUDE.md`. Checker: 82 PASS, 0 FAIL, 11 notes.
- **Phase B (modeling) closed 2026-12-13.**
  - Main case: hit = ROI > 1.0, s = 0.5, validation-optimal threshold, fixed origin. Report:
    `outputs/modeling/backtest_hit100.md`.
  - The test period has been read; nothing in the main case may change now.
  - Sensitivities: `outputs/modeling/sensitivity_summary.md`.
- **Phase C (write-up) is in progress. No analysis is left; only writing remains.**
  - Done: all Phase C decisions, the share statement, the franchise baseline and the included-vs-excluded
    comparison.
  - Drafted: Methods (Section 3), Results (Section 4, 2026-12-14) and Discussion (Section 5, with the limitations as
    5.9).
  - Drafted 2026-12-14: Conclusion (Section 6). Every section is now drafted.

## Main result in one paragraph

Funding every 2018-2022 film earns $16.80B at s = 0.5. The validation-optimal policy adds:
- lasso +$1.05B [0.66, 1.45];
- LightGBM +1.01 [0.45, 1.46];
- Random Forest +0.67 [0.07, 1.13];
- plain logit +0.09 [-1.68, 1.28].

Funding the largest budgets always loses. The regularized logit's gain holds at every hit cutoff, at both budget
floors and in 14 of 15 cutoff x share cells. Much of every model's gain comes from cutting losses in 2020-2022.
Rolling-origin updating adds nothing. Test AUC is 0.68-0.71.

## Next steps, in order

1. **Results section (Section 4). Drafted 2026-12-14 in `docs/RESULTS_DRAFT.md`.** It covers:
   - sample;
   - tuning and calibration outcomes;
   - thresholds, from "Held for the results" in `docs/METHODS_DRAFT.md`;
   - the main backtest table;
   - the budget and franchise baselines;
   - sub-periods and rolling origin;
   - sensitivities and the share statement;
   - odds ratios, SHAP, ablation and the budget U-shape;
   - figures.

   Write the Results before polishing the Discussion, which refers to it.
2. **Conclusion (Section 6). Drafted 2026-12-14 in `docs/CONCLUSION_DRAFT.md`.** Answers the general objective, the
   five gaps and the objectives they cover; scope; recommendations. **Next: the authors review Sections 3-6 together.**
3. **The authors review the drafts.** Nothing is approved yet. Still open:
   - the Zenodo DOI for 3.13: the code is in the private repository https://github.com/RenceChi/StudioFunds
     (set up 2026-12-14); Zenodo archives only public repositories, so the repository must be made public at
     submission before 3.13's placeholders can be filled.
   - Answered 2026-12-14: no page limit; sample description stays in 3.2; Figure 8 = SHAP group chart.
4. **Optional.** The user may review the 16 "unsure" franchise hand-check rows (`user_label` in
   `outputs/verification/franchise_check.csv`). Then rerun, in this order:
   - `src/13_franchise_baseline.py --evaluate`;
   - `src/13_franchise_baseline.py --baseline --accept-failed-bar`;
   - `src/14_share_statement.py`;
   - `tests/recheck_sensitivity.py`.

   No resolution of them makes the flag pass (best case 0.936).
5. **GitHub repository: set up 2026-12-14** (private, https://github.com/RenceChi/StudioFunds, branch `main`).
   - Holds code, settings, plans, docs, README and requirements. `.gitignore` keeps out `data/`, `outputs/`, the
     proposal PDF and any key file; `.gitattributes` turns off line-ending conversion so files keep their bytes.
   - Commit and push only when the user asks. Before the paper is submitted, the repository must be made public and
     archived on Zenodo to fill 3.13's URL and DOI.
6. **Final assembly.**
   - Remove the source brackets from the Results (the Discussion's were replaced by Section 4 references on
     2026-12-14).
   - Use the "Changes outside Section 3" section of `docs/METHODS_DRAFT.md`: Objective 2.2 now says "using
     LightGBM".
   - Check the equations against the proposal's images.

## Drafts

| Paper part | File | Status |
|---|---|---|
| 3 Methods (3.1-3.13) | `docs/METHODS_DRAFT.md` | Draft. Five drafting decisions applied: past tense, code sharing, grids in Appendix A, Objective 2.2, numbers placement. 3.12 is a scope statement only. Also holds "Changes outside Section 3" and "Held for the results". Wording not approved. |
| 4 Results (4.1-4.8) | `docs/RESULTS_DRAFT.md` | Draft 2026-12-14. Tables 3-11, Figures 3-9; every number from the named report (Table 3 computed from the frozen sample). Source files in brackets. Wording not approved. |
| 5 Discussion (5.1-5.9) | `docs/DISCUSSION_DRAFT.md` | Draft. One point per research gap; 5.9 = limitations, moved from 3.12. Four structure decisions applied. Source files in brackets. Wording not approved. |
| 6 Conclusion (6.1-6.4) | `docs/CONCLUSION_DRAFT.md` | Draft 2026-12-14. No new numbers; refers to Section 4. Wording not approved. |
| Decision record | `docs/PAPER_CHANGES.md` | Entry 1 and rows 2a-2ee. Rows naming 3.12 now land in 5.9. |

## Carry-overs the remaining text must respect

- **LightGBM at cutoff 1.5.** Wherever its interval (crossing 0) is reported, add the grid-edge caveat: one more step
  would have given +$0.97B [0.41, 1.42]. Already in 5.5 and 5.9; the Results must say it too
  (`grid_edge_check_hit150.md`).
- **Budget shape.** It is a U shape, not a steady weakening; the Results need 2cc's sentence (`interpret_hit100.md`).
- **Franchise baseline.** Report it with the flag's accuracy (0.886 against the 0.95 bar) and the departure from the
  plan (2k), plus the strict-flag check. With the main flag, no model beats franchise-only clearly; with the strict
  flag, every model does.
- **Hit rate in 2020-2022.** It is 0.343. PAPER_CHANGES 2c's "about 0.30" was from an earlier build.
- **Lead model.** The regularized logit is "most robust, not most profitable". At 0.5, LightGBM beats it
  (+$0.57B [0.17, 0.95]); at 1.5, Random Forest does (+$0.83B [0.09, 1.47]).
- **Payoffs and thresholds.** g, l and the theoretical thresholds go in the Results, next to the validation-optimal
  thresholds, not in 3.8.
- **The "holds" rule.** A policy holds at s when its paired 95% interval against funding every film lies above 0
  (`share_statement.md`).

## Where things are

| What | Where |
|---|---|
| Modeling table | `data/processed/eligible_2005_2022.csv` (floor samples: `sensitivity_budget_floors.csv`, 4,891 / 4,468 films) |
| Plans (each written before its run) | `docs/TUNING_PLAN.md`, `CALIBRATION_PLAN.md`, `THRESHOLD_PLAN.md`, `BACKTEST_PLAN.md`, `SENSITIVITY_PLAN.md`, `FRANCHISE_PLAN.md`, `EXCLUDED_COMPARISON_PLAN.md` |
| Per-cutoff pipeline | `src/04_tune.py` ... `src/08_backtest.py`, all with `--cutoff 050/100/150` (`04_tune.py --grids` for the 0.5 / 1.5 grids) |
| Sensitivities | `src/09_share.py`, `10_floors.py`, `11_ablation.py`, `12_interpret.py`; shared procedure `src/procedure.py` |
| Phase C scripts | `src/13_franchise_baseline.py` (+ fetches `00d`, `00e`), `src/14_share_statement.py`, `src/15_included_vs_excluded.py` |
| Models / calibrators | `models.load(name, cutoff)`, `calibration.load_calibrator(name, cutoff)` |
| Results reports | `outputs/modeling/*.md` (start with `sensitivity_summary.md`), `outputs/build/included_vs_excluded.md` |
| Figures | `outputs/modeling/figures/`, `outputs/build/figures/included_vs_excluded_coverage.png` |
| Paper drafts | `docs/METHODS_DRAFT.md`, `docs/DISCUSSION_DRAFT.md`; decision record `docs/PAPER_CHANGES.md` |

## If something must be rerun

- **Unit tests** (all pass 2026-12-13):
  - `python -I tests/test_features.py`
  - `test_evaluation.py`
  - `test_calibration.py`
  - `test_franchise.py`
- **Main-case fingerprints:** `sha256sum -c tests/main_case_fingerprints.sha256` (38 files, OK at the end of
  2026-12-13).
- **If the data changes:**
  1. Rerun `src/02_build_dataset.py`.
  2. Run `tests/verify_phase_a.py` (expect 82 PASS).
  3. Rerun every modeling step.

  The frozen sha256 would no longer match, and scripts 04-12 refuse to run until it is updated.
- **Tuning time.** One cutoff takes about 22 minutes. Run cutoffs one after the other: parallel runs ran out of
  memory on 2026-12-13.
- **Independent rechecks:**
  - `python -I -X utf8 tests/recheck_sensitivity.py` (183 PASS on 2026-12-13, about 5 s);
  - `python -I -X utf8 tests/recheck_tuning.py 050` / `100` / `150` (all pass 2026-12-13).
- **Included-vs-excluded comparison.** `python -I -X utf8 src/15_included_vs_excluded.py` reproduces its JSON byte
  for byte.
