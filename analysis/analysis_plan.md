# Pre-specified analysis plan — revision of "Forecasting Assessment Instability in Dynamic Circular Intuitionistic
Fuzzy Soft Sets: Admissibility, Accuracy and Decision Value"

Written 2026-12-03 (Asia/Karachi), before any new outcome was computed. The SHA-256 of this
file is stored in `analysis_plan.sha256`. Any departure from it is recorded in the
deviation log at the end of `REVISION_NOTES.md`; this file is not edited after hashing.

## Purpose

Address four reviewer-style concerns with new computations, using the existing pipeline code
(`bay_rolling_origin_pipeline.py`, `bay_extensions.py` from the repository
f2025109004-creator/dcifss-radius-forecasting) without changing any existing setting:

1. A HAR-style dispersion baseline is missing.
2. The window-length sweep (m = 3, 4, 5) omits the corrected plug-ins, so the
   METR-LA (m = 5) versus PEMS-BAY (m = 3) contrast cannot be separated from the comparator set.
3. The block-length sensitivity table comes from run A while the text says run B.
4. The supplement's fixed-settings table contradicts the per-fold tuning in the code.

## Data

Kwak, "PEMS-BAY and METR-LA in csv", Zenodo record 5146275 (the record the repository notebook
downloads). Files: `PEMS-BAY.csv`, `PEMS-BAY-META.csv` (metadata is taken from the repository's
`data/pems_bay_meta_clean.csv`). Cleaning exactly as notebook cells 7–8: 293 sensors with
`use_in_analysis = True`, zero speeds treated as missing, complete weekdays only (288 readings).

**Data-identity check (before any new outcome):** rebuild run B's seven-fold design (m = 3) and
confirm that the rebuilt target `y`, cap `limit`, `persistence`, `plug_in` and
`plugin_bc_fixed` match `outputs/outputsmain_accuracy/ext_m3_cells.csv` for every test and
validation cell (max absolute difference < 1e-5). If they do not match, stop and report.

## A. HAR baseline (new comparator)

Definition, fixed now. Let D_{u,e,s} be the uncapped equal-weight temporal dispersion (κ = 1) of
cell (u,e) at period s. At origin t (target t+1):

    â_HAR = b0 + b1·D_t + b5·mean(D_{t-4..t}) + b10·mean(D_{t-9..t})

Means use the available periods when fewer than 5 or 10 exist (nanmean). Coefficients are fitted by
ordinary least squares, pooled across corridors and criteria, on each fold's **training** cells
only, with the uncapped target dispersion a⋆_{t+1} as the response. Prediction:
r̂_HAR = min{max(â_HAR, 0), R(c̃_{t+1|t})} — the same forecast-center cap as every other method.
Lags 1/5/10 weekdays (not Corsi's 1/5/22) because the first fold has only 40 training weekdays.
No hyperparameter is tuned. HAR is not added to the stacked learner (the stacked learner is left
exactly as in run B).

**A1 (main seven-fold run B, m = 3):** HAR predictions for the run-B cells, joined to the saved
neural and comparator predictions in `ext_m3_cells.csv`. Report pooled compatible-target MAE
(all / cap-active / cap-inactive), MAE against r⋆, and the paired daily MAE difference
neural − HAR with a 95% circular-block-bootstrap percentile interval (B = 20,000, L = 5,
seed 2026), d_z, and a bootstrap p-value computed exactly as `bay_extensions.stats_table`.
Holm adjustment over the enlarged family of 12 comparators (the 11 existing + HAR); the
existing 11 rows are recomputed in the same call so all Holm values share one family.

## B. Matched window sweep (replaces supplement window table)

Design fixed now: the 19-fold rolling origin of the existing sweep (init 20, val 5, test 5,
step 5, five seeds, Huber δ ∈ {0.01, 0.05} selected per fold on validation), run with
`bay_extensions.run_fold_ext` so that the corrected plug-ins (fixed and validated), residual and
stacked learners are included, plus HAR (definition A). **Common first target index**
t0 = max(6, 5 + 2) = 7 for all three windows, so m = 3, 4, 5 share identical test days
(this is a stated change from the old sweep, where t0 varied with m).
For each m ∈ {3, 4, 5}: pooled compatible-target MAE for every method; paired daily
neural − comparator differences for persistence, plug-in, fixed and validated corrected plug-ins,
residual learner, stacked learner and HAR, with intervals as in A1 and Holm adjustment
within each m over these seven comparisons. Also report persistence − fixed corrected plug-in
at each m (does the simple corrected plug-in also beat persistence where the neural model loses?).

**Questions (no directional prediction is made for any comparison):**
- B1. Does the sign of neural − persistence change between m = 3 and m = 5 (as in the old sweep)?
- B2. At each m, is a neural − corrected plug-in difference detected (interval excludes zero)?
- B3. At each m, is a neural − HAR difference detected?

## C. Regenerated tables from saved outputs (no new model fitting of the neural network)

- C1. Block-length sensitivity (L = 3, 5, 10; B = 20,000; seed 2026): MAE rows from run B
  `ext_m3_daily_mae.csv` (persistence, plug-in, fixed and validated corrected plug-ins, stacked
  learner) plus HAR from A1; capture@3 rows (λ = 1, 3 versus λ = 0) from run A
  `decisions_daily.csv`. The caption will say which run each row comes from.
- C2. Per-fold selected settings for run B: Huber δ, residual δ, ζ̂ and stacking weights from
  `ext_m3_fold_info.csv`; ridge α, boosting (depth, learning rate), EWMA decays and GARCH (a, b)
  re-derived by re-running `P.baselines` on the rebuilt run-B folds (deterministic; checked by
  matching the saved ridge and boosting predictions within 1e-5).

## Inference rules (fixed)

"Difference detected" = 95% interval excludes zero. Holm-adjusted p < 0.05 is reported alongside.
An interval containing zero is reported as "no difference detected", never as equivalence
(no equivalence margin is specified). All numbers in the manuscript come from files written by
this code; none are typed by hand.

## Not done (out of scope, stated as limitations)

METR-LA is not re-run (it is moved to the supplement as a secondary single-split check).
No HAR for METR-LA. No intersected-disk experiment. No independent transport-outcome validation.
