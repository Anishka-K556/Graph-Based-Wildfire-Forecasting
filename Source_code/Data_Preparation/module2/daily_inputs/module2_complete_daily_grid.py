import os
import pandas as pd
import numpy as np


# ============================================================
# MODULE 2 - COMPLETE DAILY CELL GRID
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "daily_cell_states.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "complete_daily_cell_states.csv"
)


# ------------------------------------------------------------
# GRID
# ------------------------------------------------------------

WEST = 74.0
SOUTH = 15.5
GRID_SIZE = 0.1

N_LAT = 110
N_LON = 130
N_CELLS = 14300


# ------------------------------------------------------------
# SETUP
# ------------------------------------------------------------

print("=" * 80)
print("MODULE 2 - COMPLETE DAILY CELL GRID")
print("=" * 80)

print("\nInput:")
print(INPUT_FILE)

print("\nOutput:")
print(OUTPUT_FILE)


# ------------------------------------------------------------
# LOAD OBSERVED CELL-DAYS
# ------------------------------------------------------------

print("\nLoading daily FIRMS cell states...")

daily = pd.read_csv(
    INPUT_FILE,
    parse_dates=["date"]
)

print("Observed cell-day rows:", len(daily))


# ------------------------------------------------------------
# DATE RANGE
# ------------------------------------------------------------

dates = pd.date_range(
    daily["date"].min(),
    daily["date"].max(),
    freq="D"
)

print("Number of dates:", len(dates))


# ------------------------------------------------------------
# CELL TABLE
# ------------------------------------------------------------

cells = pd.DataFrame({
    "cell_id": np.arange(N_CELLS)
})

cells["lat_index"] = (
    cells["cell_id"] // N_LON
)

cells["lon_index"] = (
    cells["cell_id"] % N_LON
)

cells["cell_lat"] = (
    SOUTH
    + cells["lat_index"] * GRID_SIZE
)

cells["cell_lon"] = (
    WEST
    + cells["lon_index"] * GRID_SIZE
)


# ------------------------------------------------------------
# CREATE DATE × CELL GRID
# ------------------------------------------------------------

print("\nCreating complete date × cell grid...")

date_df = pd.DataFrame({
    "date": dates
})

date_df["_key"] = 1
cells["_key"] = 1

complete = date_df.merge(
    cells,
    on="_key",
    how="outer"
)

complete.drop(columns="_key", inplace=True)

print(
    "Complete grid rows:",
    len(complete)
)

expected_rows = len(dates) * N_CELLS

print(
    "Expected rows:",
    expected_rows
)


# ------------------------------------------------------------
# MERGE OBSERVED FIRMS DATA
# ------------------------------------------------------------

print("\nMerging observed FIRMS cell-days...")

observed = daily[
    [
        "date",
        "cell_id",
        "fire_count",
        "fire_observed",
        "mean_frp",
        "max_frp"
    ]
]

complete = complete.merge(
    observed,
    on=["date", "cell_id"],
    how="left"
)


# ------------------------------------------------------------
# FILL NON-FIRE CELL-DAYS
# ------------------------------------------------------------

print("\nFilling non-fire cell-days with zero...")

complete["fire_count"] = (
    complete["fire_count"]
    .fillna(0)
    .astype(np.int32)
)

complete["fire_observed"] = (
    complete["fire_observed"]
    .fillna(0)
    .astype(np.int8)
)

complete["mean_frp"] = (
    complete["mean_frp"]
    .fillna(0.0)
)

complete["max_frp"] = (
    complete["max_frp"]
    .fillna(0.0)
)


# ------------------------------------------------------------
# FINAL COLUMN ORDER
# ------------------------------------------------------------

complete = complete[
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

complete = complete.sort_values(
    ["date", "cell_id"]
).reset_index(drop=True)


# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

print("\n" + "-" * 80)
print("VALIDATION")
print("-" * 80)

print("Rows:", len(complete))
print("Expected:", expected_rows)

print(
    "Unique dates:",
    complete["date"].nunique()
)

print(
    "Unique cells:",
    complete["cell_id"].nunique()
)

print(
    "Minimum cell ID:",
    complete["cell_id"].min()
)

print(
    "Maximum cell ID:",
    complete["cell_id"].max()
)

print(
    "Fire cell-days:",
    complete["fire_observed"].sum()
)

print(
    "Non-fire cell-days:",
    (complete["fire_observed"] == 0).sum()
)

print(
    "Total fire detections:",
    complete["fire_count"].sum()
)

print(
    "Total mean-FRP sum:",
    complete["mean_frp"].sum()
)


# ------------------------------------------------------------
# ASSERTIONS
# ------------------------------------------------------------

assert len(complete) == expected_rows

assert complete["date"].nunique() == len(dates)

assert complete["cell_id"].nunique() == N_CELLS

assert complete["cell_id"].min() == 0

assert complete["cell_id"].max() == N_CELLS - 1

assert complete["fire_observed"].isin([0, 1]).all()

assert (complete["fire_count"] >= 0).all()

assert (complete["mean_frp"] >= 0).all()

assert (complete["max_frp"] >= 0).all()


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

print("\nSaving complete daily dataset...")

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

complete.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nFirst 10 rows:")
print(
    complete.head(10).to_string(index=False)
)

print("\n" + "=" * 80)
print("COMPLETE DAILY GRID CREATED SUCCESSFULLY")
print("=" * 80)