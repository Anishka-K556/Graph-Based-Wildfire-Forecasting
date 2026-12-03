# Graph-Based Wildfire Forecasting for Indian Regions

This repository contains the source code and research notebooks for a
graph-based wildfire forecasting study over a common 0.1-degree grid
covering parts of India. The research is organised into two related but
separately implemented modules.

## Research modules

### Module 1 : Wildfire ignition and danger-risk forecasting

Module 1 forecasts wildfire occurrence over 8-day temporal windows. It
investigates progressively enriched feature sets, beginning with FIRMS
observations and adding meteorological, topographic, and land-cover
information.

  Variant                              Raw feature channels
  ---------------------------------- ----------------------
  FIRMS                                                   4
  FIRMS + ERA5                                           12
  FIRMS + ERA5 + SRTM                                    18
  FIRMS + ERA5 + SRTM + WorldCover                       30

The final enriched variant additionally uses six derived features,
including cyclical sine/cosine encodings. The resulting model input
contains **36 features** (30 raw and 6 derived).

### Module 2 : Wildfire spread prediction

Module 2 formulates daily source-to-target fire spread prediction and
compares three graph-connectivity experiments:

1.  An 8-neighbour spatial graph.
2.  An 8-neighbour graph augmented with wind-directed long-range edges.
3.  An 8-neighbour graph augmented with randomized long-range control
    edges.

The modules share the study grid but have separate temporal
formulations, data preparation pipelines, and model experiments.

## Study region and data

The study grid covers 74.0°E--87.0°E longitude and 15.5°N--26.5°N
latitude at 0.1-degree resolution. It contains 110 rows, 130 columns,
and 14,300 grid cells.

The project uses the following data sources:

-   **NASA FIRMS / VIIRS S-NPP:** active-fire observations and fire
    radiative power.
-   **Copernicus ERA5-Land:** meteorological variables, including
    temperature, precipitation, soil-water variables, and wind
    components.
-   **NASA SRTM:** elevation-derived terrain features.
-   **ESA WorldCover 2021:** land-cover information.
-   **Natural Earth:** geographic context used during selected
    preprocessing steps.

FIRMS observations cover 1 January 2015 through 31 December 2025.
Dataset access, input formats, and local directory requirements are
described in [`reproduction.md`](reproduction.md).

## Repository structure

``` text
wildfire-forecasting/
├── README.md
├── reproduction.md
├── .gitignore
└── Source_code/
    ├── requirements.txt
    ├── Data_Preparation/
    │   ├── common/
    │   ├── module1/
    │   ├── module2/
    │   └── quality_checks/
    └── Notebooks/
        ├── Module1/
        │   ├── Baseline/
        │   └── Proposed/
        └── Module2/
            ├── Baseline/
            └── Graph/
```

`Data_Preparation/` contains scripts for constructing processed datasets
and graph inputs. `Notebooks/` contains baseline and proposed model
experiments for both modules.

## Getting started

The repository does not include raw datasets or generated processing
outputs. Obtain the required data separately and place it in the local
paths specified in the reproduction guide.

For Windows Command Prompt, create and activate a virtual environment
and install the dependencies:

``` cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r Source_code\requirements.txt
```

See [`reproduction.md`](reproduction.md) for the full instructions,
including dataset placement, preparation order, expected outputs,
quality checks, and notebook execution.

## Data and reproducibility

Raw datasets, intermediate tables, processed CSV files, generated graph
artifacts, serialized tensors, model checkpoints, and other large
outputs are not included. The scripts and notebooks document the
processing and experimental workflows, subject to the availability and
access conditions of the original data sources.

Some acquisition steps require user-provided credentials, such as a NASA
FIRMS map key or Copernicus Climate Data Store configuration. 

