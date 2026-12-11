# Reproducibility bundle

**Benchmarking Learned Radius Forecasting in Dynamic Circular Intuitionistic Fuzzy Soft Sets:
Admissibility, Accuracy and Traffic-Priority Decisions**

Muhammad Saeed¹, Sania Saleem¹, Sidra Saeed², Dramane Thiombiano³, Zeshan Aslam Khan⁴ (2026)

¹ Department of Mathematics, University of Management and Technology, Lahore, Pakistan
² Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan
³ Department of Business Administration, National Yunlin University of Science and Technology, Douliu, Taiwan
⁴ International Graduate School of Artificial Intelligence, National Yunlin University of Science and
  Technology, Douliu, Taiwan (corresponding author)

This bundle reproduces **every table and figure** of the manuscript and its supplement from
public traffic-speed data (METR-LA and PEMS-BAY). The notebook
`DCIFSS_full_reproducible_manuscript_supplement.ipynb` runs the whole pipeline in order, writes
the CSV results and the LaTeX table bodies, and prints an `OK` or `DIFF` line that compares each
regenerated table with the value printed in the manuscript. Differences, if any, are reported,
not hidden.

> **Scope.** The assessments, dispersion targets, and decision outcomes are all constructed from
> the same speed observations. The decision experiment is an internal pipeline diagnostic, not
> validation against independent transport-management outcomes.

## Manuscript analyses (December 2026)

The analyses reported in the manuscript are reproduced by the [`analysis/`](analysis/) folder:

- `analysis/reproduce_manuscript.ipynb`: **one self-contained notebook** that regenerates every results table of
  the manuscript and its supplement, and every number quoted in the text. Upload it to Google Colab and choose
  *Runtime > Run all* (about 2-3 hours on a free CPU runtime; set `USE_DRIVE = True` in its first code cell so an
  interrupted run resumes). It checks the hashes of the analysis plans, downloads the data from Zenodo and the
  saved results of the initial runs from this repository (pinned commit, fingerprints checked), confirms that the
  data reproduce the saved run, runs the remaining analyses, and compares all 238 numbers with the manuscript.
- `analysis/analysis_plan.md` and `analysis/analysis_plan_addendum_1.md`: the analysis plans for the analyses
  added after the initial runs, each written and hashed (`.sha256` files) before any of its outcomes was computed.
  They were written during manuscript preparation, after an internal review of the draft; their wording
  ("revision", "reviewer concern") refers to that internal review. They are kept exactly as hashed. They name
  the deviation log by its working title `REVISION_NOTES.md`; it is published as `analysis/DEVIATION_LOG.md`.
- `analysis/DEVIATION_LOG.md`: deviations from the plans, corrections made during preparation, and a summary
  of the results.
- `analysis/code/`: the scripts the notebook writes and runs (for reading; the notebook contains them).
- `analysis/results/`: the tables (`tables/`) and result files; `analysis/verification/` holds the unaltered
  output of the authors' verification run (Google Colab, 11 December 2026).
- Figures: `circular_figures/make_all_figures.ipynb` draws Figures 1-10 (see "Figures" in
  `analysis/DEVIATION_LOG.md` for how the regenerated files compare with the published ones).

The sections below describe the original bundle, which the analysis notebook builds on.

## Quick start

Requires Python 3.10 or newer (the shipped outputs were produced with Python 3.13 on a CPU-only
Colab runtime).

**Option A: Google Colab (simplest).** Upload the notebook, open it, and choose
*Runtime > Run all*. The first cell installs the required packages and the data are downloaded
automatically from Zenodo.

**Option B: local Jupyter.** Open a terminal in this folder and run

```bash
python -m pip install -r requirements.txt     # once
jupyter notebook DCIFSS_full_reproducible_manuscript_supplement.ipynb
```

Set `QUICK = True` in cell 1 for a smoke test (one fold, few epochs; these are **not** the
manuscript numbers). The full run takes hours on a CPU Colab (PEMS-BAY: 7 folds x 5 seeds x
Huber grid x 2 runs, plus the 19-fold runs).

The notebook runs, in order:

| Part | What it does | Produces |
|---|---|---|
| 1 | Downloads and cleans the data | Table 2 |
| 2 | METR-LA pipeline (NumPy MLP), `dcifss_all_in_one.py` | Tables 3-6 |
| 3 | PEMS-BAY run A, `bay_rolling_origin_pipeline.py` (Huber delta from {0.01, 0.05}) | Tables 7, 8, 14, certificate, Appendix B counts, Appendix D diagnostics |
| 4 | PEMS-BAY run B, `bay_extensions.py` (corrected plug-ins, residual and stacked learners, seven-value Huber grid) | Tables 10-13 |
| 5 | Oracle diagnostic and Theorem 3 numbers | Tables 7, 8, 9, 15 and the Section 8.8 text |
| 6 | 19-fold robustness, kappa and threshold sensitivity, window sweep, dispersion link, synthetic study | Supplement B, D, E |
| 7 | Settings audit and verification summary | Reproducibility check only; no table or figure |

All randomness is fixed: neural seeds 0-4, bootstrap seed 2026 (circular block bootstrap,
B = 20,000, block length 5). Repeated runs on the same software versions give the same outputs.

## Layout

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── requirements.txt                 Python dependencies
├── DCIFSS_full_reproducible_manuscript_supplement.ipynb   runs every step
│
├── src/                             scripts written and run by the notebook
│
├── circular_figures/                manuscript figures and make_all_figures.ipynb
│
├── tikz_pictures/                   TikZ sources of the diagram figures
│
├── analysis/                        manuscript analyses (December 2026)
│   ├── reproduce_manuscript.ipynb   self-contained notebook for the manuscript
│   ├── analysis_plan*.md / .sha256  analysis plans and their hashes
│   ├── DEVIATION_LOG.md             deviations, corrections and results summary
│   ├── code/                        scripts written and run by the notebook
│   ├── results/                     regenerated tables and result files
│   └── verification/                output of the verification run
│
├── data/
│   ├── pems_bay_meta_clean.csv      corridor metadata (293 sensors, 12 corridors)
│   └── DOWNLOAD_INSTRUCTIONS.md     source, record, retrieval date and file sizes
│
└── outputs/
    ├── main_accuracy/               run B: accuracy tables (Tables 9-13)
    ├── decision_run/                run A: decision, capture and certificate results
    └── ablation_run/                Huber candidates 0.01 and 0.05: configuration and logs
```

## Where each manuscript item comes from

| Manuscript item | Source |
|---|---|
| Table 2 data sources and scope | Notebook Part 1 |
| Tables 3-6 (METR-LA protocol, errors, rankings, certificate) | Notebook Part 2 |
| Tables 7-8 (fold dates, PEMS-BAY protocol) | Notebook Part 5 |
| Table 9 headline PEMS-BAY MAE | `outputs/main_accuracy/regen_radius_tables.csv`, `ext_m3_cells.csv` |
| Table 10 radius errors | `outputs/main_accuracy/regen_radius_tables.csv` |
| Table 11 cap-stratum paired differences | `outputs/main_accuracy/table_cap_strata.csv`, `strata_table.csv` |
| Table 12 paired daily MAE with Holm | `outputs/main_accuracy/paired_daily_mae_holm.csv`, `ext_m3_table11.csv` |
| Table 13 block-length sensitivity | Notebook Part 4 |
| Table 14 decisions (capture@k) | `outputs/decision_run/` |
| Table 15 oracle-radius diagnostic | Notebook Part 5; `outputs/decision_run/corrected_neural_oracle_results.csv` |
| Theorem 3 numbers and operational certificate | Notebook Part 5 |
| Supplement tables (19 folds, kappa, thresholds, window length, dispersion link, synthetic study) | Notebook Part 6 |
| Selected hyperparameters per fold | `outputs/main_accuracy/ext_m3_fold_info.csv`, `fold_hyperparameters.csv` |
| Ablation run (Huber candidates 0.01 and 0.05) | `outputs/ablation_run/` (`run_config.json`, `selection_log.csv`, `training_log.csv`) |
| Figures | `circular_figures/`; `make_all_figures.ipynb` regenerates the manuscript figures |
| Diagram sources | `tikz_pictures/` |

The accuracy tables come from run B and the decision tables from run A, which are separate runs
of the same design, so their neural predictions are not identical (pooled neural MAE 0.01084 in
run B and 0.01075 in run A).

## Data

- **METR-LA:** 207 sensors, five-minute speeds, 1 March to 27 June 2012.
- **PEMS-BAY:** 293 of 325 sensors (12 freeway-direction corridors, HOV sensors excluded,
  at least 13 sensors per corridor), 1 January to 30 June 2017, 52,116 observations. Twelve
  timestamps on 12 March 2017 are missing (daylight-saving transition).

Source:

```text
Kwak, S. "PEMS-BAY and METR-LA in csv", Zenodo, v6, 2020
DOI: 10.5281/zenodo.5724362
https://zenodo.org/records/5724362
```

Files used: `METR-LA.csv`, `PEMS-BAY.csv`, `PEMS-BAY-META.csv`. The notebook downloads them from
the Zenodo record `5146275`. The source files were downloaded on : 01-10-2026. Upstream data may
be revised; `data/DOWNLOAD_INSTRUCTIONS.md` lists the files and sizes used. Raw files are not
stored in this repository (see `.gitignore`).

## Model settings (primary specification)

Three weekday criteria: AM (06:00-09:00), midday (10:00-15:00), PM (16:00-19:00). Zero readings
are treated as missing. Free-flow reference: sensor-wise 85th percentile of valid positive
speeds on each fold's training weekdays. Membership: share of valid readings at or above
0.9 times free-flow. Non-membership: share below 0.7 times free-flow, averaged over the sensors
of each group or corridor. Dispersion: weighted RMS over the last m days (m = 3 for PEMS-BAY,
m = 5 for METR-LA), kappa = 1. Forecast-center cap
R(c) = min{mu, nu, (1 - mu - nu)/sqrt(2)}. Neural model: two ReLU hidden layers (32, 16),
sigmoid output multiplied by the cap, Huber loss, five-seed averaging.

Rolling origin (PEMS-BAY): 7 folds; 40 initial training weekdays, 10 validation, 10 test,
step 10 (70 test weekdays, 2,520 cells, of which 1,332 are cap-active). METR-LA: 42 training,
14 validation and 15 test days.

Hyperparameters chosen on validation data in each fold: Huber delta (run A: {0.01, 0.05};
run B: seven-value grid), ridge penalty {0.01, 0.1, 1, 10, 100, 1000}, boosting depth {1, 2, 3}
and learning rate {0.03, 0.1} (100 trees), bias-correction coefficient
{0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0}, EWMA decay and stacking weights.
The METR-LA estimator is implemented in NumPy and the PEMS-BAY estimator in PyTorch.

## Environment

- Python: 3.13.18 (GCC 13.3.0)
- Operating system: Linux 6.6.159+ (x86_64, glibc 2.39)
- Hardware: CPU only, 2 cores (no GPU)
- Packages: torch 2.11.0 (CPU), numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, scipy, requests

## Licence

Code: MIT (see `LICENSE`). Third-party raw data remain under their providers' licences.

## Citation

The manuscript is currently under review. A formal citation and DOI will be added after
publication. See `CITATION.cff`.
