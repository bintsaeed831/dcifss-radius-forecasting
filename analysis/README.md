# Manuscript analyses (December 2026)

Run `reproduce_manuscript.ipynb` on Google Colab (*Runtime > Run all*). It is self-contained: it writes the
scripts in `code/`, downloads the data, runs every analysis and writes `tables/` (every results table and the
file `results_macros.tex` with every number quoted in the manuscript). Its second-to-last cell compares all
numbers with the manuscript; its last cell downloads `manuscript_results.zip`.

| Folder or file | Contents |
|---|---|
| `analysis_plan.md`, `.sha256` | Plan for A1 (HAR, paired statistics), B (window sweep), C (block length, settings) |
| `analysis_plan_addendum_1.md`, `.sha256` | Plan for D1 (output map), D2 (previous-day rule), D3 (code-generated tables) |
| `DEVIATION_LOG.md` | Deviations from the plans, corrections, results summary, notes on the figures |
| `code/` | Scripts written and run by the notebook (`pipe_core.py` is also created by the notebook at run time) |
| `results/tables/` | Tables and numbers used in the manuscript |
| `results/data_out/`, `results/d3/` | Result files from the verification run |
| `verification/verification_results_2026-12-11.zip` | Unaltered output of the verification run (Google Colab) |

The analysis plans were written during manuscript preparation, after an internal review of the draft, and are kept
exactly as hashed; their wording ("revision", "reviewer concern", `REVISION_NOTES.md`) refers to that internal review
and to the working title of `DEVIATION_LOG.md`, and the repository they name (`f2025109004-creator/...`) is the
authors' earlier repository (see "Repository" in `DEVIATION_LOG.md`).

The verification run used this notebook under an earlier working title (`revision_experiments.ipynb`, writing
`revision_results.zip`); since then only labels in the notebook were changed (title, Google Drive folder name, output
file name, comments) and the address from which it downloads the saved results of the initial runs, which now points
to this repository (see "Repository" in `DEVIATION_LOG.md`); the computation is unchanged. Three tables in `results/tables/` (`tab_folds`, `tab_oracle`,
`tab_prevday`) were later set to shrink to the journal's text width; their numbers are identical to the
verification run's.
