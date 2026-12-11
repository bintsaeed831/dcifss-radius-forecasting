# Download instructions

The raw traffic speed files are large (PEMS-BAY is about 86 MB, the cleaned full file about 77 MB), so they are not stored in this repository.

## Files needed

| File | Content |
|---|---|
| `PEMS-BAY.csv` (85.7 MB) | 5-minute speeds, 325 Bay Area sensors, January to June 2017 |
| | `METR-LA.csv` (72.8 MB) | 5-minute speeds, 207 Los Angeles sensors |
|| `PEMS-BAY-META.csv` | Sensor metadata. The notebook turns it into `data/pems_bay_meta_clean.csv`. |
| `pems_bay_meta_clean.csv` | Sensor metadata and corridor assignment (included in this repository, in `data/`) |

## Source

Both speed files come from the Kwak Zenodo release of the traffic CSV files.

```text
Source: Kwak, S. "PEMS-BAY and METR-LA in csv", Zenodo (version v6, 9 November 2020)
DOI: 10.5281/zenodo.5724362
URL: https://zenodo.org/records/5724362
Downloaded on: 01-10-2026
```

## Steps

1. Open the source link above and download `PEMS-BAY.csv` and `METR-LA.csv`.
2. Place both files in the same folder as `DCIFSS_full_reproducible_manuscript_supplement.ipynb`. Do not rename them.
3. Run the notebook from the first cell. It cleans the files and builds the cleaned versions it needs.

## Check

- PEMS-BAY: the analysis uses 293 sensors in 12 corridors (sensors with `use_in_analysis = True` in `pems_bay_meta_clean.csv`).
- METR-LA: the analysis uses 207 sensors in 12 groups.

If your row or sensor counts differ, you have a different version of the files.

## Terms of use

Use of the data is subject to the terms of the original source. Please cite the original data providers when reusing the data.
