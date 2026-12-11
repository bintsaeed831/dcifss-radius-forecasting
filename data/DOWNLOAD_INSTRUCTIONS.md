# Download instructions

The raw traffic speed files are large (PEMS-BAY is about 86 MB, METR-LA about 73 MB), so they are not stored in
this repository. Both notebooks download them automatically; this page records exactly which files were used.

## Files

| File | Content | MD5 |
|---|---|---|
| `PEMS-BAY.csv` (85.7 MB) | 5-minute speeds, 325 Bay Area sensors, January to June 2017 | `c8dea58987a5882e946217c22fdb8256` |
| `METR-LA.csv` (72.8 MB) | 5-minute speeds, 207 Los Angeles sensors, March to June 2012 | `d3adaa79856bf610f25558fc242c7190` |
| `PEMS-BAY-META.csv` (43.9 kB) | PEMS-BAY sensor metadata | `6427ca7d8b37140535886dd66d6f0211` |
| `data/pems_bay_meta_clean.csv` | Sensor metadata with the corridor assignment (included in this repository) | |

The MD5 values are those listed on the Zenodo record below; the files used for the manuscript have the same values.

## Source

All three raw files come from version v5 of the Kwak Zenodo release, which is the version cited in the manuscript.

```text
Source: Kwak, S. "PEMS-BAY and METR-LA in csv", Zenodo, version v5, 2020
DOI: 10.5281/zenodo.5146275
URL: https://zenodo.org/records/5146275
Downloaded on: 01-10-2026
```

Use version v5. The later version v6 (record 5724362) contains a different `METR-LA.csv` (MD5
`7c463fcbd28ecc6c9cd93e1ca120aaaa`) and no `PEMS-BAY-META.csv`.

## How the notebooks get the files

- `analysis/reproduce_manuscript.ipynb` downloads `PEMS-BAY.csv` and `METR-LA.csv` from the record above when they
  are not already in its working folder, and prints the SHA-256 of `PEMS-BAY.csv` with a note saying whether it is
  the file used for the manuscript.
- `DCIFSS_full_reproducible_manuscript_supplement.ipynb` downloads `METR-LA.csv`, `PEMS-BAY.csv` and
  `PEMS-BAY-META.csv` from the record above when they are not already in its folder.

To use copies you already have, place them in the notebook's working folder without renaming them.

## Check

- PEMS-BAY: the analysis uses 293 sensors in 12 corridors (sensors with `use_in_analysis = True` in
  `data/pems_bay_meta_clean.csv`).
- METR-LA: the analysis uses 207 sensors in 12 groups.

If your row or sensor counts differ, you have a different version of the files.

## Terms of use

Use of the data is subject to the terms of the original source. Please cite the original data providers when
reusing the data.
