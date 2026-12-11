# Analysis plan — addendum 1 (written 2026-12-03, before any of these outcomes were computed)

Extends `analysis_plan.md` (SHA-256 b00cd7d169b9a288621179f7c7a6b88b04600b2e9dc4892545ccb3eb36a551fb).
Its SHA-256 is stored in `analysis_plan_addendum_1.sha256`; deviations go to the deviation log in `REVISION_NOTES.md`.
Data, folds, seeds, bootstrap (B = 20,000, block length 5, seed 2026) and inference rules are those of the main plan.

## D1. Output map that can reach the cap (reviewer concern: the sigmoid output can never equal the cap)

Main seven-fold design of run B (m = 3; 40 initial training weekdays, 10 validation, 10 test, step 10; Huber
threshold chosen per fold from {0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05}; seeds 0–4; five-model average;
all other settings as `bay_rolling_origin_pipeline.fit_one`). Two estimators are trained in the same software
environment, with identical inputs, seeds, loss and early stopping:

- **original**: r̂ = R̃ · σ(z) (as in the paper);
- **reachable**: r̂ = R̃ · min{1, (1 + 0.05) σ(z)}, which can equal the cap and never exceeds it.

Reported: pooled, cap-active and cap-inactive compatible-target MAE; paired daily differences with 95% intervals for
reachable − original, reachable − fixed corrected plug-in and original (retrained) − fixed corrected plug-in, overall and
by cap stratum. Also reported: the MAE of the retrained original against the saved run-B neural predictions (a
reproduction check). No directional prediction is made. Question: does removing the ceiling reduce cap-active error,
and does it remove the gap to the corrected plug-in?

## D2. Radius added to the previous-day rule (reviewer concern: the score rule tested was weaker than the previous-day rule)

Cells of run B (seven folds; validation and test weekdays). For target day t and corridor u, with B_{u,t-1} the observed
burden of the previous weekday (the previous-day rule) and r̄_{u,t} the mean over the three criteria of a radius source:

    A_{u,t} = B_{u,t-1} + λ · r̄_{u,t},   flag the k corridors with the largest A_{u,t}.

λ = 0 is exactly the previous-day rule. Grid λ ∈ {−3, −1, −0.5, 0, 0.5, 1, 3} (positive: dispersed corridors are flagged
more readily). Radius sources: the neural forecast and the fixed corrected plug-in (operational), and the retrospective
radius r⋆ (diagnostic, uses target-period data). Burden outcome as in the paper (fold-specific free-flow reference).
Primary: capture@3 on the 70 test weekdays; paired daily change versus λ = 0 with 95% intervals, for each source and λ;
and a λ selected per fold on that fold's validation weekdays (largest mean validation capture@3; ties broken toward
the smallest |λ|). Secondary: k = 2 and k = 4. Question: does any radius term improve on the previous-day rule?

## D3. Supplement tables regenerated with the repository's own code (no change of method)

- METR-LA (repository notebook Part 2: cleaning cell 10 and `run_metrla` with its defaults) → the METR-LA errors table,
  Kendall table, certificate counts and diagnostics in the supplement.
- Exploratory κ/threshold sensitivity (notebook cell 59, its 19-fold design, two seeds, Huber δ = 0.01).
- Synthetic capture study (notebook cell 66, seed 2026).

Values produced by this code replace the typed values in the supplement; any difference from the old typed values is
reported in the deviation log (expected sources: library versions).
