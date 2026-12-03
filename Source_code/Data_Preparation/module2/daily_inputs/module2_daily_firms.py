import os
import pandas as pd
import numpy as np


# ============================================================
# MODULE 2 - DAILY FIRMS CELL-STATE DATASET
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "interim",
    "firms_snpp_clean.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "daily_cell_states.csv"
)


# ------------------------------------------------------------
# GRID DEFINITION
# ------------------------------------------------------------

WEST = 74.0
EAST = 87.0
SOUTH = 15.5
NORTH = 26.5

GRID_SIZE = 0.1

N_LAT = 110
N_LON = 130
N_CELLS = 14300


# ------------------------------------------------------------
# CREATE OUTPUT DIRECTORY
# ------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


print("=" * 80)
print("MODULE 2 - DAILY FIRMS CELL-STATE DATASET")
print("=" * 80)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nInput:")
print(INPUT_FILE)

print("\nOutput:")
print(OUTPUT_FILE)


# ------------------------------------------------------------
# LOAD FIRMS
# ------------------------------------------------------------

print("\n" + "-" * 80)
print("Loading FIRMS data...")
print("-" * 80)

df = pd.read_csv(INPUT_FILE)

print("Rows loaded:", len(df))


# ------------------------------------------------------------
# DATE
# ------------------------------------------------------------

df["date"] = pd.to_datetime(
    df["acq_date"],
    format="%Y-%m-%d"
)


# ------------------------------------------------------------
# GRID INDEX
# ------------------------------------------------------------

print("\nAssigning observations to 0.1-degree grid...")


df["lat_index"] = np.floor(
    (df["latitude"] - SOUTH) / GRID_SIZE
).astype(int)

df["lon_index"] = np.floor(
    (df["longitude"] - WEST) / GRID_SIZE
).astype(int)


# ------------------------------------------------------------
# REMOVE OBSERVATIONS OUTSIDE GRID
# ------------------------------------------------------------

inside_grid = (
    (df["lat_index"] >= 0)
    & (df["lat_index"] < N_LAT)
    & (df["lon_index"] >= 0)
    & (df["lon_index"] < N_LON)
)

outside_count = (~inside_grid).sum()

print("Observations outside grid:", outside_count)

df = df.loc[inside_grid].copy()


# ------------------------------------------------------------
# CELL ID
# ------------------------------------------------------------

df["cell_id"] = (
    df["lat_index"] * N_LON
    + df["lon_index"]
)


# ------------------------------------------------------------
# CELL COORDINATES
# ------------------------------------------------------------

df["cell_lat"] = (
    SOUTH
    + df["lat_index"] * GRID_SIZE
)

df["cell_lon"] = (
    WEST
    + df["lon_index"] * GRID_SIZE
)


# ------------------------------------------------------------
# DAILY AGGREGATION
# ------------------------------------------------------------

print("\nAggregating FIRMS observations by date × cell...")

daily = (
    df.groupby(
        [
            "date",
            "cell_id",
            "cell_lat",
            "cell_lon"
        ],
        as_index=False
    )
    .agg(
        fire_count=("frp", "size"),
        mean_frp=("frp", "mean"),
        max_frp=("frp", "max")
    )
)


# ------------------------------------------------------------
# FIRE OBSERVED
# ------------------------------------------------------------

daily["fire_observed"] = 1


# ------------------------------------------------------------
# COLUMN ORDER
# ------------------------------------------------------------

daily = daily[
    [
        "date",
        "cell_id",
        "cell_lat",
        "cell_lon",
        "fire_count",
        "fire_observed",
        "mean_frp",
        "max_frp"
    ]
]


# ------------------------------------------------------------
# SORT
# ------------------------------------------------------------

daily = daily.sort_values(
    ["date", "cell_id"]
).reset_index(drop=True)


# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

print("\n" + "-" * 80)
print("VALIDATION")
print("-" * 80)

print("Daily cell-state rows:", len(daily))

print(
    "Date range:",
    daily["date"].min().date(),
    "to",
    daily["date"].max().date()
)

print(
    "Unique dates:",
    daily["date"].nunique()
)

print(
    "Unique cells:",
    daily["cell_id"].nunique()
)

print(
    "Minimum cell_id:",
    daily["cell_id"].min()
)

print(
    "Maximum cell_id:",
    daily["cell_id"].max()
)

print(
    "Total fire detections represented:",
    daily["fire_count"].sum()
)

print(
    "Expected FIRMS detections after grid filtering:",
    len(df)
)


# ------------------------------------------------------------
# CELL ID CHECK
# ------------------------------------------------------------

invalid_ids = (
    (daily["cell_id"] < 0)
    | (daily["cell_id"] >= N_CELLS)
).sum()

print(
    "Invalid cell IDs:",
    invalid_ids
)


# ------------------------------------------------------------
# COORDINATE CHECK
# ------------------------------------------------------------

print("\nSample cell checks:")

for cell_id in [0, 129, 130, 14299]:

    row = daily[daily["cell_id"] == cell_id]

    if len(row) > 0:

        print(
            f"cell_id={cell_id}: "
            f"lat={row.iloc[0]['cell_lat']:.1f}, "
            f"lon={row.iloc[0]['cell_lon']:.1f}"
        )


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

print("\nSaving dataset...")

daily.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nSaved successfully:")
print(OUTPUT_FILE)

print("\nFirst 10 rows:")
print(daily.head(10).to_string(index=False))

print("\n" + "=" * 80)
print("MODULE 2 DAILY DATASET COMPLETE")
print("=" * 80)