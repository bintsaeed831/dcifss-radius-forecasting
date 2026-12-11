# Deviation log and results summary (December 2026)

This file records how the analyses added after the initial runs were carried out, where they departed from the written analysis plans, and
what they found. Every number below is read from the verification run's output (`verification/verification_results_2026-12-11.zip`,
file `tables/results_macros.tex`); the manuscript uses the same values through LaTeX macros.

## Analysis plans

- `analysis_plan.md` (SHA-256 in `analysis_plan.sha256`): written and hashed before any new outcome was computed.
  Covers A1 (HAR baseline and paired statistics), B (matched window sweep) and C (block-length and settings tables).
- `analysis_plan_addendum_1.md` (SHA-256 in `analysis_plan_addendum_1.sha256`): written and hashed before any of
  its outcomes was computed. Covers D1 (an output map that can reach the cap), D2 (radius added to the previous-day
  alert rule) and D3 (regenerating the METR-LA, sensitivity and synthetic tables with code).

The notebook checks both hashes before running. Both plans were written during manuscript preparation, after an
internal review of the draft, and are kept exactly as hashed; their wording ("revision", "reviewer concern",
`REVISION_NOTES.md`) refers to that internal review and to the working title of this log.

## Deviations from the plans

1. **Data source.** Zenodo was unreachable from the first analysis machine, so a local copy of `PEMS-BAY.csv` was
   used there. Its identity was confirmed before any new outcome was computed: the rebuilt targets, caps,
   persistence, plug-in and fixed corrected plug-in matched the saved run-B cells (5,040 cells, largest difference
   9e-9). The notebook itself downloads the file from Zenodo and checks its SHA-256.
2. **Software versions.** Newer versions than the original repository (torch 2.15 and scikit-learn 1.9.1, against
   torch 2.11 and scikit-learn 1.6.1). Re-derived gradient-boosting predictions differed from the saved ones by up
   to 6.5e-3, so in the settings table the boosting setting of each fold is the grid point whose predictions are
   closest to the saved run (depth 3 with learning rate 0.1 in every fold, closest by an order of magnitude).
3. **Extra regeneration beyond plan section C.** The decision table, oracle table, certificate counts,
   theorem-bound numbers and diagnostic tables were also regenerated from the saved run-A outputs, so that every
   number in the manuscript comes from code.
4. **Old 19-fold robustness table** (supplement) is superseded by the matched sweep's m = 3 column. The sweep uses
   a common first target day of 7 for all windows, as planned, so its test days differ slightly from the old sweep.
5. **Verification run.** The authors re-ran the notebook (then titled `revision_experiments.ipynb`) on Google Colab on
   11 December 2026; the
   manuscript's numbers come from that run. In it, the retrained original network reproduced the saved run
   exactly, and the METR-LA, sensitivity and synthetic tables reproduced the earlier values in every cell. An
   earlier run in a different computing environment agreed on 179 of 238 numbers; the other 59 came from retrained
   neural networks and differed mostly in the fifth decimal place. One reading changed: in that earlier run the D1
   cap-active change was 0.00000, and the manuscript text was corrected after the verification run (see D1 below).

## Corrections made during preparation (relative to an earlier draft)

- Certificate at λ = 1: 22 pairs certified with 0 reversals (an earlier draft said 40 pairs with one reversal).
- Block-length table: regenerated from run B, as its note requires, with the corrected plug-ins included.
- Fixed-settings table: replaced by the per-fold values actually selected (Huber δ, ridge α and the boosting
  settings are tuned in each fold).
- Variability outcome: described as the within-window coefficient of variation of speed, as in the code.
- Validated-correction grid: {0, 0.05, …, 0.30, 0.40, 0.50, 1.0}, as in the code.
- Removed because no script in the repository produces them: a post-hoc "clipped output" variant, an "alternative
  radius target" analysis and a "radius as a tie-breaker" analysis.
- The file `outputs/outputsdecision_run/oracle_radius.csv` does not match the oracle table; the manuscript's oracle
  table is produced by the decision code applied to the saved run-A cells.

## Results

**A1 — HAR on the main seven-fold run.** Pooled compatible-target MAE: HAR 0.01292, neural 0.01084.
Neural minus HAR: −0.00208 [−0.00296, −0.00108], Holm-adjusted p <0.001.

**B — matched window sweep** (19 folds, 95 shared test weekdays; neural minus comparator, 95% interval;
\* Holm-adjusted p < 0.05 within the window):

| Comparator | m = 3 | m = 4 | m = 5 |
|---|---|---|---|
| Persistence | −0.00176 [−0.00245, −0.00110]* | −0.00075 [−0.00128, −0.00019]* | +0.00079 [+0.00044, +0.00116]* |
| Plug-in (plain) | −0.00274 [−0.00369, −0.00184]* | −0.00053 [−0.00112, +0.00010] | +0.00079 [+0.00022, +0.00136]* |
| Corrected plug-in, fixed | −0.00012 [−0.00097, +0.00066] | +0.00049 [−0.00011, +0.00111] | +0.00081 [+0.00037, +0.00125]* |
| Corrected plug-in, validated | +0.00012 [−0.00082, +0.00093] | +0.00062 [−0.00024, +0.00138] | +0.00116 [+0.00068, +0.00163]* |
| Residual learner | +0.00005 [−0.00058, +0.00066] | +0.00068 [+0.00021, +0.00120]* | +0.00093 [+0.00053, +0.00134]* |
| Stacked learner | +0.00015 [−0.00062, +0.00085] | +0.00068 [+0.00009, +0.00126] | +0.00140 [+0.00095, +0.00182]* |
| HAR | −0.00159 [−0.00229, −0.00090]* | −0.00103 [−0.00160, −0.00040]* | +0.00033 [−0.00015, +0.00081] |

**D1 — output map that can reach the cap.** Pooled MAE 0.01084 (original map, retrained; identical to the
saved run) against 0.01063 (reachable map); paired difference −0.00021 [−0.00030, −0.00011]. Cap-inactive cells
−0.00029 [−0.00053, −0.00006]; cap-active cells −0.00016 [−0.00024, −0.00007]. On cap-active cells the fixed corrected plug-in stayed more
accurate (reachable minus plug-in +0.00061 [+0.00020, +0.00103], against +0.00076 [+0.00035, +0.00120] for the original map). The output
ceiling explains only a small part of the cap-active gap.

**D2 — radius added to the previous-day rule** (capture@3, 70 test weekdays). Previous-day rule 0.686.
With λ chosen on validation weekdays: neural radius 0.710 (change +0.024 [+0.005,
+0.048]), fixed corrected plug-in 0.719 (change +0.033 [+0.005,
+0.062]), retrospective radius 0.719. The chosen λ was negative in 5 of 7 folds
for the neural radius and 6 of 7 for the plug-in. With two or four alerts per day the selected rule
did not help (k = 2: 0.000 [−0.029, +0.029]; k = 4: −0.014 [−0.032, +0.004]).

**D3 — code-generated tables.** The METR-LA, sensitivity and synthetic tables are produced by the repository's own
code inside the notebook and match the values of the initial runs.

## Figures

Figures 1-10 are drawn by `circular_figures/make_all_figures.ipynb` (Figures 1-5 are schematics; Figures 6-9 use
`outputs/outputsmain_accuracy/ext_m3_cells.csv`; Figure 10 uses the decision-run outputs). The manuscript uses the PNG
files in `circular_figures/figures.zip`, whose SHA-256 values are listed in its `figures_manifest.csv`.

Re-running the figure notebook (matplotlib 3.11.2) reproduces the content of every figure: the numbers behind
Figure 6 (`fig06_data.csv`) are identical to every printed decimal, and the plotted lines, markers and shading match.
The PNG files are **not byte-identical**: 1.4-3.4% of pixels differ, all in the anti-aliasing of text and legend
glyphs, which depends on the matplotlib and FreeType versions. Byte-identical files require the same versions as the
original run, which the original notebook did not record.

Figure 6 uses the figure notebook's own block-bootstrap routine. Its intervals differ from those of the strata table
(computed by the analysis notebook) in the fifth decimal place (for example 0.00034 against 0.00035); the means are
identical.

## Repository

The analyses were prepared against the authors' earlier repository `f2025109004-creator/dcifss-radius-forecasting`,
which is the repository named in `analysis_plan.md`. The repository's contents were then placed in
`bintsaeed831/dcifss-radius-forecasting` (first commit `004e105831ad0704729f67ceda2b9cc0625b48c8`), and the notebook
now downloads the saved results of the initial runs from that commit instead of commit `83a67aa` of the earlier
repository. The four files it downloads have, in this repository, exactly the SHA-256 fingerprints recorded in the
notebook for the files used in the manuscript, and the notebook checks them before use, so the computation is
unchanged.
