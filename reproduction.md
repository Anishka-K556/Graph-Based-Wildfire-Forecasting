# Reproducing the Wildfire Forecasting Experiments

This guide covers everything needed to rebuild the datasets and run the notebooks for the graph-based wildfire forecasting study. For a project overview, see the [README](README.md).

- **Module 1 — wildfire ignition and danger-risk forecasting.** Forecasts wildfire occurrence over 8-day windows in four progressively enriched feature variants: FIRMS, FIRMS + ERA5, FIRMS + ERA5 + SRTM, and FIRMS + ERA5 + SRTM + WorldCover.
- **Module 2 — wildfire spread prediction.** Daily source-to-target prediction comparing three graph-connectivity experiments (8-neighbour, wind-directed long-range, and randomized long-range control), evaluated with classical baselines and graph models.

## Contents

1. [Before you start](#1-before-you-start)
2. [Repository layout](#2-repository-layout)
3. [Environment setup](#3-environment-setup)
4. [Supply raw inputs locally](#4-supply-raw-inputs-locally)
5. [Module 1: 8-day forecasting pipelines](#5-module-1-8-day-forecasting-pipelines)
6. [Module 2: daily source-to-target experiments](#6-module-2-daily-source-to-target-experiments)
7. [Optional quality checks](#7-optional-quality-checks)
8. [Run the notebooks](#8-run-the-notebooks)
9. [Repository hygiene](#9-repository-hygiene)

---

## 1. Before you start

- Run every command from the **repository root**, the directory that contains `Source_code/` and the locally created `data/` folder. Scripts read and write relative `data/...` paths.
- Commands use **Windows Command Prompt** syntax (backslash paths, `.venv\Scripts\activate`). In PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. On macOS or Linux, use forward slashes and `source .venv/bin/activate`.
- **No data is included in this repository.** Raw datasets, intermediate tables, generated tensors, graph files, and model outputs must all be produced locally. Everything generated is reproducible from the raw inputs and the scripts below.
- Module 2 is independent of Module 1: it is not a prerequisite for any of the four Module 1 variants, and vice versa. Some preparation scripts are shared (see [Section 2](#2-repository-layout)).

---

## 2. Repository layout

```text
Source_code/
├── requirements.txt
├── Data_Preparation/
│   ├── common/
│   │   ├── download_firms.py
│   │   ├── preprocess_firms.py
│   │   ├── aggregate_worldcover.py
│   │   ├── create_srtm_to_grid.py
│   │   ├── srtm_missing_cells.py
│   │   ├── srtm_land_check.py
│   │   └── srtm_qc_merge.py
│   ├── module1/
│   │   ├── shared/
│   │   │   ├── download_era5.py
│   │   │   ├── create_grid.py
│   │   │   ├── create_temporal_dataset.py
│   │   │   ├── create_cell_time_dataset.py
│   │   │   └── create_graph.py
│   │   ├── firms/
│   │   │   ├── create_forecasting_dataset.py
│   │   │   ├── create_splits.py
│   │   │   └── prepare_firms_gnn.py
│   │   ├── firms_era5/
│   │   │   ├── create_era5_8day_dataset.py
│   │   │   ├── merge_firms_era5.py
│   │   │   ├── create_firms_era5_forecasting.py
│   │   │   ├── create_firms_era5_split.py
│   │   │   └── create_firms_era5_tensors.py
│   │   ├── firms_era5_srtm/
│   │   │   └── create_firms_era5_srtm.py
│   │   └── firms_era5_srtm_worldcover/
│   │       └── create_firms_era5_srtm_worldcover.py
│   ├── module2/
│   │   ├── daily_inputs/
│   │   │   ├── module2_daily_firms.py
│   │   │   ├── module2_complete_daily_grid.py
│   │   │   └── module2_daily_era5_wind.py
│   │   ├── graphs/
│   │   │   ├── create_module2_graph.py
│   │   │   ├── module2_source_neighbour.py
│   │   │   ├── module2_daily_wind_graph.py
│   │   │   └── module2_daily_random_graph.py
│   │   ├── examples/
│   │   │   └── module2_build_extended_examples.py
│   │   ├── final_datasets/
│   │   │   └── module2_create_final_experiments.py
│   │   └── enrichment/
│   │       └── module2_prepare_final_datasets.py
│   └── quality_checks/
│       ├── worldcover_qc.py
│       └── module2_final_dataset_qc.py
└── Notebooks/
    ├── Module1/
    │   ├── Baseline/
    │   │   ├── 01_gnn_baseline.ipynb
    │   │   ├── 02_gnn_baseline.ipynb
    │   │   ├── 03_gnn_baseline.ipynb
    │   │   └── 04_gnn_baseline.ipynb
    │   └── Proposed/
    │       ├── 01_gatgru.ipynb
    │       ├── 02_gatgru.ipynb
    │       ├── 03_gatgru.ipynb
    │       └── 04_gatgru.ipynb
    └── Module2/
        ├── Baseline/
        │   ├── 01_exp{1,2,3}_logistic_regression.ipynb
        │   ├── 02_exp{1,2,3}_random_forest.ipynb
        │   ├── 03_exp{1,2,3}_xgboost.ipynb
        │   └── 04_exp{1,2,3}_ann_mlp.ipynb
        └── Graph/
            ├── gatv2.ipynb
            └── gatv2_gru.ipynb
```

> `exp{1,2,3}` is shorthand for three separate notebook files per model, for example `01_exp1_logistic_regression.ipynb`, `01_exp2_logistic_regression.ipynb`, and `01_exp3_logistic_regression.ipynb`.

| Folder | Purpose |
|---|---|
| `common/` | Source-data preparation and static-raster (SRTM, WorldCover) preparation shared by both modules |
| `module1/shared/` | Grid, time-window, and graph creation shared by all four Module 1 variants |
| `module1/firms*/` | One folder per Module 1 feature variant |
| `module2/` | Daily source-to-target pipeline (kept separate from Module 1) |
| `quality_checks/` | Validation scripts; not prerequisites for any pipeline |

---

## 3. Environment setup

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r Source_code\requirements.txt
```

Use a Python version supported by the PyTorch and geospatial package wheels available for your operating system. If you need a CUDA-enabled PyTorch build, install the matching build from the official PyTorch selector **after** installing the other requirements.

---

## 4. Supply raw inputs locally

### 4.1 Study region and temporal coverage

- **Region:** 74.0°E–87.0°E longitude and 15.5°N–26.5°N latitude on a 0.1° grid: 110 rows × 130 columns, 14,300 grid cells.
- **Time span:** FIRMS observations cover 1 January 2015 through 31 December 2025. Module 1 uses 8-day forecasting windows and Module 2 uses daily source-target transitions. Environmental data should be aligned with the corresponding fire-observation dates.

### 4.2 Dataset sources

1. **NASA FIRMS — VIIRS S-NPP active fire data** ([FIRMS](https://firms.modaps.eosdis.nasa.gov/) | [archive downloads](https://firms.modaps.eosdis.nasa.gov/download/)). Active-fire detections with locations, observation dates, and fire radiative power (FRP) where available. This is the primary source for fire-occurrence labels, historical fire features, and daily source-target records in both modules. Historical downloads require appropriate NASA FIRMS access.
2. **Copernicus ERA5-Land** ([dataset page](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land)). Hourly reanalysis data for variables such as 2 m temperature, 2 m dewpoint temperature, wind components, precipitation, and soil water. Variables are aggregated to each module's temporal resolution; daily wind components also define the wind-directed candidate edges in Module 2.
3. **NASA SRTM elevation** ([NASA Earthdata](https://www.earthdata.nasa.gov/) | [SRTM information](https://www.earthdata.nasa.gov/data/instruments/srtm)). Digital elevation data mapped to the project grid to derive static terrain features.
4. **ESA WorldCover 2021** ([data access](https://esa-worldcover.org/en/data-access) | [download](https://doi.org/10.5281/zenodo.7254221)). Global 2021 land-cover categories at 10 m resolution, mapped to the project grid.
5. **Natural Earth** ([downloads](https://www.naturalearthdata.com/downloads/)). Public geographic vector and raster data; only the 10 m land polygons are used here, during SRTM preprocessing (see below).

### 4.3 Local paths and formats

Place the files at the paths below. Do **not** add them to the public repository.

| Dataset | Local path | Expected format | Needed for |
|---|---|---|---|
| VIIRS SNPP FIRMS | `data/raw/firms/viirs_snpp/` | CSV files with the columns expected by `common/preprocess_firms.py` | Module 1, Module 2 |
| Hourly ERA5-Land | `data/raw/era5/hourly/` | Monthly NetCDF files named `era5_land_*.nc` (the included downloader writes this layout) | Module 1 (ERA5 variants), Module 2 |
| SRTM elevation | `data/raw/srtm/` | GeoTIFF tiles named like `n22_e084_1arc_v3.tif` | Module 1 (SRTM variants), Module 2 |
| ESA WorldCover | `data/raw/worldcover/` | 2021 v200 GeoTIFF tiles named like `ESA_WorldCover_10m_2021_v200_N15E072_Map.tif` | Module 1 (WorldCover variant), Module 2 |
| Natural Earth land polygons | `data/raw/natural_earth/ne_10m_land.shp` plus the shapefile's sidecar files | Shapefile | Module 1 SRTM variants only |

**Why Natural Earth is needed.** The land polygons are overlaid with the study-grid cells affected by missing SRTM tiles to estimate each cell's land fraction and classify it as land or ocean. This lets the SRTM quality-merge step distinguish missing elevation over land from cells with little or no land. Natural Earth features are **not** added to the model inputs, and Module 2 does not require them.

### 4.4 Credentials for the optional download helpers

- **NASA FIRMS** — store your map key in a `.env` file at the repository root as `FIRMS_MAP_KEY=...`. Never commit this file.
- **Copernicus Climate Data Store (ERA5)** — configure `cdsapi` as usual (typically `~/.cdsapirc`).

### 4.5 Optional downloads

Both helpers are optional if you already have the corresponding raw files.

```cmd
python Source_code\Data_Preparation\common\download_firms.py
python Source_code\Data_Preparation\module1\shared\download_era5.py
```

SRTM, ESA WorldCover, and Natural Earth must be downloaded separately and placed at the paths above. The processing scripts do not fetch these inputs.

---

## 5. Module 1: 8-day forecasting pipelines

The four variants share the same FIRMS observations, grid, temporal windows, and graph. Each later variant adds features and writes a separate tensor dataset; it does not replace or overwrite the previous variant.

The study grid is fixed: 110 × 130 cells at 0.1° resolution, 14,300 cells in total (see [Section 4.1](#41-study-region-and-temporal-coverage)).

**Dependencies between stages**

| Stage | Requires |
|---|---|
| Shared preparation (S1–S5) | Raw FIRMS |
| Pipeline A — FIRMS | Shared preparation |
| Pipeline B — FIRMS + ERA5 | Shared preparation, Pipeline A through Step A2 (the split), raw ERA5 |
| Pipeline C — FIRMS + ERA5 + SRTM | Pipeline B through Step B5, raw SRTM, Natural Earth |
| Pipeline D — FIRMS + ERA5 + SRTM + WorldCover | Pipeline C through Step C5, raw WorldCover |

### 5.1 Shared preparation

Run once, in order, before any of the four variants. Each step consumes the output of the preceding one.

#### Step S1 — Normalize and combine FIRMS

```cmd
python Source_code\Data_Preparation\common\preprocess_firms.py
```

- **Input:** `data/raw/firms/viirs_snpp/**/*.csv`
- **Output:** `data/interim/firms_snpp_clean.csv`

#### Step S2 — Create the spatial grid and assign FIRMS observations

```cmd
python Source_code\Data_Preparation\module1\shared\create_grid.py
```

- **Input:** `data/interim/firms_snpp_clean.csv`
- **Outputs:** `data/processed/spatial_grid.csv`, `data/processed/firms_snpp_with_grid.csv`

#### Step S3 — Aggregate FIRMS detections into 8-day windows

```cmd
python Source_code\Data_Preparation\module1\shared\create_temporal_dataset.py
```

- **Input:** `data/processed/firms_snpp_with_grid.csv`
- **Output:** `data/processed/firms_snpp_8day_aggregated.csv`

#### Step S4 — Build a complete cell × time-window table

```cmd
python Source_code\Data_Preparation\module1\shared\create_cell_time_dataset.py
```

- **Inputs:** `data/processed/spatial_grid.csv`, `data/processed/firms_snpp_8day_aggregated.csv`
- **Output:** `data/processed/cell_time_8day_dataset.csv`

#### Step S5 — Build the shared spatial graph

```cmd
python Source_code\Data_Preparation\module1\shared\create_graph.py
```

- **Input:** `data/processed/spatial_grid.csv`
- **Output:** `data/processed/graph/graph_edges.csv`

The FIRMS tensor pipeline uses this graph, and the SRTM quality merge (Step C4) also checks it against the full grid.

### 5.2 Pipeline A — FIRMS

Run after the shared preparation.

#### Step A1 — Form one-step forecasting examples

```cmd
python Source_code\Data_Preparation\module1\firms\create_forecasting_dataset.py
```

- **Input:** `data/processed/cell_time_8day_dataset.csv`
- **Output:** `data/processed/forecasting_dataset.csv`

#### Step A2 — Split chronologically

```cmd
python Source_code\Data_Preparation\module1\firms\create_splits.py
```

- **Input:** `data/processed/forecasting_dataset.csv`
- **Outputs:** `data/processed/splits/train.csv`, `data/processed/splits/validation.csv`, `data/processed/splits/test.csv`

#### Step A3 — Create FIRMS GNN tensors

```cmd
python Source_code\Data_Preparation\module1\firms\prepare_firms_gnn.py
```

- **Inputs:** `data/processed/forecasting_dataset.csv`, `data/processed/splits/*.csv`, `data/processed/graph/graph_edges.csv`
- **Output directory:** `data/processed/gnn_firms/`

The output directory contains the train/validation/test feature and target tensors, plus metadata describing the tensor feature schema.

### 5.3 Pipeline B — FIRMS + ERA5

Reuses the shared FIRMS tables and grid. Raw ERA5 data must already be present under `data/raw/era5/hourly/`.

#### Step B1 — Aggregate hourly ERA5-Land into the grid and 8-day windows

```cmd
python Source_code\Data_Preparation\module1\firms_era5\create_era5_8day_dataset.py
```

- **Inputs:** `data/raw/era5/hourly/era5_land_*.nc`, `data/processed/spatial_grid.csv`
- **Output:** `data/processed/era5/era5_8day_features.csv`

#### Step B2 — Join FIRMS and ERA5 cell/window records

```cmd
python Source_code\Data_Preparation\module1\firms_era5\merge_firms_era5.py
```

- **Inputs:** `data/processed/cell_time_8day_dataset.csv`, `data/processed/era5/era5_8day_features.csv`
- **Output:** `data/processed/firms_era5_cell_time_8day_dataset.csv`

#### Step B3 — Form FIRMS + ERA5 forecasting examples

```cmd
python Source_code\Data_Preparation\module1\firms_era5\create_firms_era5_forecasting.py
```

- **Input:** `data/processed/firms_era5_cell_time_8day_dataset.csv`
- **Output:** `data/processed/firms_era5_forecasting_dataset.csv`

#### Step B4 — Align the ERA5 split to the FIRMS split

Pipeline A Step A2 must have been run first.

```cmd
python Source_code\Data_Preparation\module1\firms_era5\create_firms_era5_split.py
```

- **Inputs:** `data/processed/firms_era5_forecasting_dataset.csv`, `data/processed/splits/*.csv`
- **Outputs:** `data/processed/splits_era5/train.csv`, `data/processed/splits_era5/validation.csv`, `data/processed/splits_era5/test.csv`

#### Step B5 — Create FIRMS + ERA5 GNN tensors

```cmd
python Source_code\Data_Preparation\module1\firms_era5\create_firms_era5_tensors.py
```

- **Inputs:** `data/processed/splits_era5/*.csv`
- **Output directory:** `data/processed/gnn_firms_era5/`

These tensors have **12 input features**: four lagged FIRMS features and eight ERA5-Land features.

### 5.4 Pipeline C — FIRMS + ERA5 + SRTM

Complete Pipeline B through Step B5 first. SRTM is static per grid cell and is appended to the FIRMS + ERA5 tensors; this creates a new output directory and leaves the 12-feature tensors unchanged.

#### Step C1 — Aggregate SRTM rasters by grid cell

```cmd
python Source_code\Data_Preparation\common\create_srtm_to_grid.py
```

- **Input:** `data/raw/srtm/*.tif`
- **Output:** `data/processed/srtm/srtm_0.1deg_features.csv`

#### Step C2 — Create the affected-cell table for known missing SRTM tiles

```cmd
python Source_code\Data_Preparation\common\srtm_missing_cells.py
```

- **Output:** `data/processed/srtm/srtm_missing_affected_cells.csv`

#### Step C3 — Classify affected cells as land or ocean

```cmd
python Source_code\Data_Preparation\common\srtm_land_check.py
```

- **Inputs:** `data/processed/srtm/srtm_missing_affected_cells.csv`, `data/raw/natural_earth/ne_10m_land.shp` (and its sidecar files)
- **Output:** `data/processed/srtm/srtm_affected_cells_land_fraction.csv`

#### Step C4 — QC and merge full-grid SRTM features

Shared Step S5 must have created `data/processed/graph/graph_edges.csv`.

```cmd
python Source_code\Data_Preparation\common\srtm_qc_merge.py
```

- **Inputs:** the SRTM feature table (C1), the affected-cell land table (C3), and the graph edges (S5)
- **Output:** `data/processed/srtm/srtm_grid_qc.csv`

#### Step C5 — Append SRTM to the FIRMS + ERA5 tensors

```cmd
python Source_code\Data_Preparation\module1\firms_era5_srtm\create_firms_era5_srtm.py
```

- **Inputs:** `data/processed/gnn_firms_era5/`, `data/processed/srtm/srtm_grid_qc.csv`
- **Output directory:** `data/processed/gnn_firms_era5_srtm/`

The feature count is **18**: the 12 FIRMS + ERA5 features plus six SRTM features. Missing terrain values are represented by an explicit SRTM-availability feature, added by the tensor-preparation script.

### 5.5 Pipeline D — FIRMS + ERA5 + SRTM + WorldCover

Complete Pipeline C through Step C5 first.

#### Step D1 — Aggregate ESA WorldCover tiles

```cmd
python Source_code\Data_Preparation\common\aggregate_worldcover.py
```

- **Input:** `data/raw/worldcover/`
- **Output:** `data/processed/worldcover/worldcover_0.1deg_features.csv`

#### Step D2 — Append WorldCover to the FIRMS + ERA5 + SRTM tensors

```cmd
python Source_code\Data_Preparation\module1\firms_era5_srtm_worldcover\create_firms_era5_srtm_worldcover.py
```

- **Inputs:** `data/processed/gnn_firms_era5_srtm/`, `data/processed/worldcover/worldcover_0.1deg_features.csv`
- **Output directory:** `data/processed/gnn_firms_era5_srtm_worldcover/`

The final variant has **30 raw feature channels** (12 FIRMS + ERA5, six SRTM, 12 WorldCover). The model input adds six derived features, including cyclical sine/cosine encodings, for **36 input features** in total.

### 5.6 Run all four variants

After the raw inputs and dependencies are ready, run the shared preparation once, then each pipeline. The commands are deliberately listed one per line so a failed stage is easy to identify and rerun.

```cmd
:: Shared preparation
python Source_code\Data_Preparation\common\preprocess_firms.py
python Source_code\Data_Preparation\module1\shared\create_grid.py
python Source_code\Data_Preparation\module1\shared\create_temporal_dataset.py
python Source_code\Data_Preparation\module1\shared\create_cell_time_dataset.py
python Source_code\Data_Preparation\module1\shared\create_graph.py

:: Pipeline A: FIRMS
python Source_code\Data_Preparation\module1\firms\create_forecasting_dataset.py
python Source_code\Data_Preparation\module1\firms\create_splits.py
python Source_code\Data_Preparation\module1\firms\prepare_firms_gnn.py

:: Pipeline B: FIRMS + ERA5
python Source_code\Data_Preparation\module1\firms_era5\create_era5_8day_dataset.py
python Source_code\Data_Preparation\module1\firms_era5\merge_firms_era5.py
python Source_code\Data_Preparation\module1\firms_era5\create_firms_era5_forecasting.py
python Source_code\Data_Preparation\module1\firms_era5\create_firms_era5_split.py
python Source_code\Data_Preparation\module1\firms_era5\create_firms_era5_tensors.py

:: Pipeline C: FIRMS + ERA5 + SRTM
python Source_code\Data_Preparation\common\create_srtm_to_grid.py
python Source_code\Data_Preparation\common\srtm_missing_cells.py
python Source_code\Data_Preparation\common\srtm_land_check.py
python Source_code\Data_Preparation\common\srtm_qc_merge.py
python Source_code\Data_Preparation\module1\firms_era5_srtm\create_firms_era5_srtm.py

:: Pipeline D: FIRMS + ERA5 + SRTM + WorldCover
python Source_code\Data_Preparation\common\aggregate_worldcover.py
python Source_code\Data_Preparation\module1\firms_era5_srtm_worldcover\create_firms_era5_srtm_worldcover.py
```

To build a single variant, run the shared preparation followed by that variant's commands and all of its prerequisites (see the dependency table at the top of this section).

### 5.7 Output summary

| Module 1 variant | Raw feature channels | Model input features | Main output |
|---|---:|---:|---|
| FIRMS | 4 | — | `data/processed/gnn_firms/` |
| FIRMS + ERA5 | 12 | — | `data/processed/gnn_firms_era5/` |
| FIRMS + ERA5 + SRTM | 18 | — | `data/processed/gnn_firms_era5_srtm/` |
| FIRMS + ERA5 + SRTM + WorldCover | 30 | 36 (adds six derived features) | `data/processed/gnn_firms_era5_srtm_worldcover/` |

The GNN folders contain serialized tensors, not source data.

---

## 6. Module 2: daily source-to-target experiments

Module 2 is a separate **daily** (not 8-day) source-to-target pipeline. It creates three experiments:

1. **Experiment 1** — 8-neighbour spatial graph.
2. **Experiment 2** — 8-neighbour graph plus wind-directed long-range edges.
3. **Experiment 3** — 8-neighbour graph plus a randomized long-range control.

The nine split datasets (three experiments × train/validation/test) are intermediate inputs. The final Module 2 feature tables are the nine CSVs written to `data/processed/module2/final_experiments_enriched/` by `module2/enrichment/module2_prepare_final_datasets.py`. This output is separate from Module 1's four tensor variants.

### 6.1 Module 2 script folders

| Folder | Scripts | Role |
|---|---|---|
| `module2/daily_inputs/` | `module2_daily_firms.py`, `module2_complete_daily_grid.py`, `module2_daily_era5_wind.py` | Create daily FIRMS cell states, the complete date × cell grid, and daily ERA5 wind features |
| `module2/graphs/` | `create_module2_graph.py`, `module2_source_neighbour.py`, `module2_daily_wind_graph.py`, `module2_daily_random_graph.py` | Create the spatial adjacency graph, baseline source-neighbour pairs, and wind/random long-range edge sets |
| `module2/examples/` | `module2_build_extended_examples.py` | Join the complete states to the wind and random-control edge sets |
| `module2/final_datasets/` | `module2_create_final_experiments.py` | Apply the frozen chronological split and write the nine base experiment files |
| `module2/enrichment/` | `module2_prepare_final_datasets.py` | Join daily fire labels, wind, SRTM, and WorldCover features onto those nine files |

### 6.2 Required inputs

| Input | Location | Used by |
|---|---|---|
| Raw FIRMS VIIRS SNPP CSVs | `data/raw/firms/viirs_snpp/` | `common/preprocess_firms.py` |
| Cleaned FIRMS table (generated) | `data/interim/firms_snpp_clean.csv` | `module2_daily_firms.py` |
| Hourly ERA5-Land NetCDF | `data/raw/era5/hourly/` | `module2_daily_era5_wind.py` |
| SRTM GeoTIFF tiles | `data/raw/srtm/` | `common/create_srtm_to_grid.py` |
| ESA WorldCover 2021 v200 GeoTIFF tiles | `data/raw/worldcover/` | `common/aggregate_worldcover.py` |

The two static-raster scripts generate the feature tables consumed by Module 2 enrichment:

- `common/create_srtm_to_grid.py` → `data/processed/srtm/srtm_0.1deg_features.csv`
- `common/aggregate_worldcover.py` → `data/processed/worldcover/worldcover_0.1deg_features.csv`

Module 2 enrichment uses these aggregated files directly. It does **not** require Module 1's SRTM missing-cell / land-classification / QC-merge sequence, nor Module 1's GNN tensors, so Natural Earth is not a Module 2 prerequisite.

If you need the optional FIRMS/ERA5 download helpers, see [Section 4.5](#45-optional-downloads); otherwise provide the raw files yourself.

### 6.3 Execution order

#### Step M2-1 — Prepare the shared cleaned FIRMS input

Skip if already done for Module 1 (Step S1).

```cmd
python Source_code\Data_Preparation\common\preprocess_firms.py
```

- **Input:** `data/raw/firms/viirs_snpp/**/*.csv`
- **Output:** `data/interim/firms_snpp_clean.csv`

#### Step M2-2 — Make daily FIRMS cell states

```cmd
python Source_code\Data_Preparation\module2\daily_inputs\module2_daily_firms.py
```

- **Input:** `data/interim/firms_snpp_clean.csv`
- **Output:** `data/processed/module2/daily_cell_states.csv`

#### Step M2-3 — Complete the daily grid

```cmd
python Source_code\Data_Preparation\module2\daily_inputs\module2_complete_daily_grid.py
```

- **Input:** `data/processed/module2/daily_cell_states.csv`
- **Output:** `data/processed/module2/complete_daily_cell_states.csv`

This creates a record for every study cell and date, including cell-days with no FIRMS detections. The source/target graph scripts require this complete grid rather than the sparse daily table.

#### Step M2-4 — Build the 8-neighbour adjacency

```cmd
python Source_code\Data_Preparation\module2\graphs\create_module2_graph.py
```

- **Output:** `data/processed/module2/adjacency_edges.csv`

This graph is built directly from the fixed 110 × 130 study grid. It is distinct from Module 1's `data/processed/graph/graph_edges.csv`.

#### Step M2-5 — Aggregate ERA5 wind by day and cell

Make sure the monthly ERA5-Land NetCDF files are in `data/raw/era5/hourly/`, then run:

```cmd
python Source_code\Data_Preparation\module2\daily_inputs\module2_daily_era5_wind.py
```

- **Input:** `data/raw/era5/hourly/`
- **Output:** `data/processed/module2/daily_era5_wind.csv`

This is a separate daily wind product for Module 2. It does not replace Module 1's 8-day ERA5 feature table.

#### Step M2-6 — Create baseline spatial source-neighbour examples

```cmd
python Source_code\Data_Preparation\module2\graphs\module2_source_neighbour.py
```

- **Input:** `data/processed/module2/complete_daily_cell_states.csv`
- **Output:** `data/processed/module2/source_neighbour_daily.csv`

This is the Experiment 1 base input.

#### Step M2-7 — Create the wind and randomized long-range graphs

Run the wind graph first:

```cmd
python Source_code\Data_Preparation\module2\graphs\module2_daily_wind_graph.py
```

- **Inputs:** complete daily grid, daily ERA5 wind, adjacency edges
- **Output:** `data/processed/module2/daily_wind_spotting_edges.csv`

Then build the matched randomized control:

```cmd
python Source_code\Data_Preparation\module2\graphs\module2_daily_random_graph.py
```

- **Inputs:** complete daily grid, wind graph, adjacency edges
- **Output:** `data/processed/module2/daily_random_long_range_edges.csv`

The random-control script uses the wind graph's per-source/day long-range edge counts, so it **must** run after the wind graph.

#### Step M2-8 — Form the wind and random source-target examples

```cmd
python Source_code\Data_Preparation\module2\examples\module2_build_extended_examples.py
```

- **Inputs:** complete daily grid, wind edge set, randomized edge set
- **Outputs:** `data/processed/module2/wind_source_neighbour_daily.csv`, `data/processed/module2/random_source_neighbour_daily.csv`

#### Step M2-9 — Create the nine base experiment split files

```cmd
python Source_code\Data_Preparation\module2\final_datasets\module2_create_final_experiments.py
```

- **Inputs:** `source_neighbour_daily.csv`, `wind_source_neighbour_daily.csv`, `random_source_neighbour_daily.csv`
- **Output directory:** `data/processed/module2/final_experiments/`

The script writes train/validation/test CSVs for experiments 1, 2, and 3 using one frozen chronological split.

#### Step M2-10 — Validate the base split files (recommended)

```cmd
python Source_code\Data_Preparation\quality_checks\module2_final_dataset_qc.py
```

Reads `data/processed/module2/final_experiments/`. Run it after M2-9 and before enrichment. This is a validation step; it does not generate inputs required by later steps.

#### Step M2-11 — Create the SRTM and WorldCover feature tables

These rasters are not needed for graph construction, but both feature tables are required for the final enriched datasets.

```cmd
python Source_code\Data_Preparation\common\create_srtm_to_grid.py
python Source_code\Data_Preparation\common\aggregate_worldcover.py
```

- **Outputs:** `data/processed/srtm/srtm_0.1deg_features.csv`, `data/processed/worldcover/worldcover_0.1deg_features.csv`

These commands can run earlier or in parallel with M2-2 through M2-10, as long as both output files exist before M2-12. If you already generated them for Module 1 (Steps C1 and D1), you can reuse them.

#### Step M2-12 — Add final features to all nine experiments

```cmd
python Source_code\Data_Preparation\module2\enrichment\module2_prepare_final_datasets.py
```

- **Inputs:**
  - `data/processed/module2/final_experiments/*.csv`
  - `data/processed/module2/daily_cell_states.csv`
  - `data/processed/module2/daily_era5_wind.csv`
  - `data/processed/srtm/srtm_0.1deg_features.csv`
  - `data/processed/worldcover/worldcover_0.1deg_features.csv`
- **Output directory:** `data/processed/module2/final_experiments_enriched/`

The enrichment adds the target fire labels, daily wind, source- and target-side SRTM features and differences, and target-side WorldCover class features. The base experiment files are left unchanged.

### 6.4 All Module 2 commands in order

For a full rebuild, run the following from the repository root after making sure all required raw inputs are available.

```cmd
python Source_code\Data_Preparation\common\preprocess_firms.py
python Source_code\Data_Preparation\module2\daily_inputs\module2_daily_firms.py
python Source_code\Data_Preparation\module2\daily_inputs\module2_complete_daily_grid.py
python Source_code\Data_Preparation\module2\graphs\create_module2_graph.py
python Source_code\Data_Preparation\module2\daily_inputs\module2_daily_era5_wind.py
python Source_code\Data_Preparation\module2\graphs\module2_source_neighbour.py
python Source_code\Data_Preparation\module2\graphs\module2_daily_wind_graph.py
python Source_code\Data_Preparation\module2\graphs\module2_daily_random_graph.py
python Source_code\Data_Preparation\module2\examples\module2_build_extended_examples.py
python Source_code\Data_Preparation\module2\final_datasets\module2_create_final_experiments.py
python Source_code\Data_Preparation\quality_checks\module2_final_dataset_qc.py
python Source_code\Data_Preparation\common\create_srtm_to_grid.py
python Source_code\Data_Preparation\common\aggregate_worldcover.py
python Source_code\Data_Preparation\module2\enrichment\module2_prepare_final_datasets.py
```

If the cleaned FIRMS table or either static feature table already exists and has been verified, its preparation command can be skipped. The daily ERA5 wind table and daily FIRMS table are required even when you reuse earlier graph outputs, because the final enrichment reads them directly.

---

## 7. Optional quality checks

These scripts validate outputs. Neither is a prerequisite for building the Module 1 variants or the Module 2 datasets.

| When to run | Command |
|---|---|
| After Module 1 Step D1 (validates the WorldCover grid table) | `python Source_code\Data_Preparation\quality_checks\worldcover_qc.py` |
| After Module 2 Step M2-9, before enrichment | `python Source_code\Data_Preparation\quality_checks\module2_final_dataset_qc.py` |

---

## 8. Run the notebooks

The research notebooks are in `Source_code/Notebooks/`.

| Folder | Contents |
|---|---|
| `Module1/Baseline/` | Baseline GNN notebooks for the four feature variants (FIRMS; FIRMS + ERA5; FIRMS + ERA5 + SRTM; FIRMS + ERA5 + SRTM + WorldCover) |
| `Module1/Proposed/` | Proposed GAT + GRU notebooks for the same four variants |
| `Module2/Baseline/` | Logistic regression, random forest, XGBoost, and ANN/MLP baselines, each for three experiments |
| `Module2/Graph/` | GATv2 and GATv2 + GRU graph models |

Prepare the input datasets first using the relevant pipeline above. Then, from the repository root, launch JupyterLab inside the virtual environment from [Section 3](#3-environment-setup):

```cmd
.venv\Scripts\activate
python -m pip install jupyterlab ipykernel scikit-learn xgboost optuna pyarrow
python -m ipykernel install --user --name wildfire-fyp --display-name "Python (wildfire-fyp)"
jupyter lab Source_code\Notebooks
```

Select the **Python (wildfire-fyp)** kernel, open a notebook under `Module1/` or `Module2/`, and run its cells in order. For notebooks that use graph models, install PyTorch and PyTorch Geometric versions compatible with your operating system and hardware.

### Colab paths

All notebooks currently use Google Colab imports and Google Drive paths.

- **Local Jupyter:** remove the Colab Drive-mount cells and set each notebook's data and output paths to the corresponding local directories.
- **Google Colab:** open the notebook in Colab, mount Google Drive when prompted, and update the path variables to match the prepared datasets in your Drive.

---

## 9. Repository hygiene

Raw data, generated intermediates, tensors, graph files, model outputs, credentials, and the virtual environment must stay out of version control. The repository's `.gitignore` covers this guide's layout: `data/raw/`, `data/interim/`, and `data/processed/` (everything the scripts write under `data/`), serialized model artifacts (`*.pt`, `*.pth`, `*.ckpt`, `*.pkl`, `*.joblib`), geospatial rasters and shapefiles (`*.nc`, `*.tif`, `*.shp` and its sidecar files), virtual environments, and `.env` files.

Keep your `FIRMS_MAP_KEY` only in a local `.env` file, and never commit credentials.
