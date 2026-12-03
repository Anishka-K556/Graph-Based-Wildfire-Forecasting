import os
import pandas as pd
import numpy as np


# ============================================================
# MODULE 2 - SOURCE -> NEIGHBOUR DATASET
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "complete_daily_cell_states.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "source_neighbour_daily.csv"
)


# ------------------------------------------------------------
# GRID
# ------------------------------------------------------------

N_LAT = 110
N_LON = 130
N_CELLS = 14300


# ------------------------------------------------------------
# SETUP
# ------------------------------------------------------------

print("=" * 80)
print("MODULE 2 - SOURCE -> NEIGHBOUR DATASET")
print("=" * 80)

print("\nInput:")
print(INPUT_FILE)

print("\nOutput:")
print(OUTPUT_FILE)


# ------------------------------------------------------------
# LOAD COMPLETE DAILY DATA
# ------------------------------------------------------------

print("\nLoading complete daily cell states...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["date"]
)

print("Rows loaded:", len(df))


# ------------------------------------------------------------
# SORT
# ------------------------------------------------------------

df = df.sort_values(
    ["date", "cell_id"]
).reset_index(drop=True)


# ------------------------------------------------------------
# CREATE LOOKUP
# ------------------------------------------------------------

print("\nCreating date × cell lookup...")

lookup = df.set_index(
    ["date", "cell_id"]
)[
    [
        "fire_count",
        "fire_observed",
        "mean_frp",
        "max_frp"
    ]
]


# ------------------------------------------------------------
# SOURCE CELLS
# ------------------------------------------------------------

# The final available date has no t+1 target.
# Therefore, exclude fires occurring on the final date.

last_date = df["date"].max()

print(
    "\nFinal available date:",
    last_date.date()
)

sources = df[
    (df["fire_observed"] == 1)
    & (df["date"] < last_date)
][
    [
        "date",
        "cell_id",
        "cell_lat",
        "cell_lon",
        "fire_count",
        "mean_frp",
        "max_frp"
    ]
].copy()

sources = sources.rename(
    columns={
        "date": "source_date",
        "cell_id": "source_cell_id",
        "cell_lat": "source_lat",
        "cell_lon": "source_lon",
        "fire_count": "source_fire_count",
        "mean_frp": "source_mean_frp",
        "max_frp": "source_max_frp"
    }
)

print(
    "Burning source cell-days:",
    len(sources)
)


# ------------------------------------------------------------
# TARGET DATE
# ------------------------------------------------------------

sources["target_date"] = (
    sources["source_date"]
    + pd.Timedelta(days=1)
)


# ------------------------------------------------------------
# SOURCE GRID INDICES
# ------------------------------------------------------------

sources["source_lat_index"] = (
    sources["source_cell_id"] // N_LON
)

sources["source_lon_index"] = (
    sources["source_cell_id"] % N_LON
)


# ------------------------------------------------------------
# MOORE 8-NEIGHBOUR OFFSETS
# ------------------------------------------------------------

neighbour_offsets = [
    (-1, -1),  # NW
    (-1,  0),  # N
    (-1,  1),  # NE
    ( 0, -1),  # W
    ( 0,  1),  # E
    ( 1, -1),  # SW
    ( 1,  0),  # S
    ( 1,  1),  # SE
]


# ------------------------------------------------------------
# GENERATE SOURCE -> NEIGHBOUR PAIRS
# ------------------------------------------------------------

print("\nGenerating 8-neighbour source-target pairs...")

records = []

for dlat, dlon in neighbour_offsets:

    target_lat_index = (
        sources["source_lat_index"] + dlat
    )

    target_lon_index = (
        sources["source_lon_index"] + dlon
    )

    valid = (
        (target_lat_index >= 0)
        & (target_lat_index < N_LAT)
        & (target_lon_index >= 0)
        & (target_lon_index < N_LON)
    )

    temp = sources.loc[valid].copy()

    temp["target_lat_index"] = (
        target_lat_index.loc[valid].values
    )

    temp["target_lon_index"] = (
        target_lon_index.loc[valid].values
    )

    temp["target_cell_id"] = (
        temp["target_lat_index"] * N_LON
        + temp["target_lon_index"]
    )

    temp["relative_dlat"] = dlat
    temp["relative_dlon"] = dlon

    records.append(temp)


pairs = pd.concat(
    records,
    ignore_index=True
)


# ------------------------------------------------------------
# TARGET CELL COORDINATES
# ------------------------------------------------------------

pairs["target_lat"] = (
    15.5
    + pairs["target_lat_index"] * 0.1
)

pairs["target_lon"] = (
    74.0
    + pairs["target_lon_index"] * 0.1
)


# ------------------------------------------------------------
# TARGET STATE LOOKUP
# ------------------------------------------------------------

print("Looking up target states at t+1...")


target_index = pd.MultiIndex.from_arrays(
    [
        pairs["target_date"],
        pairs["target_cell_id"]
    ],
    names=["date", "cell_id"]
)


target_values = lookup.reindex(
    target_index
)

target_values = target_values.reset_index(drop=True)


pairs["target_fire_count"] = (
    target_values["fire_count"].to_numpy()
)

pairs["target_fire_observed"] = (
    target_values["fire_observed"].to_numpy()
)

pairs["target_mean_frp"] = (
    target_values["mean_frp"].to_numpy()
)

pairs["target_max_frp"] = (
    target_values["max_frp"].to_numpy()
)


# ------------------------------------------------------------
# FINAL COLUMNS
# ------------------------------------------------------------

pairs = pairs[
    [
        "source_date",
        "target_date",

        "source_cell_id",
        "target_cell_id",

        "source_lat",
        "source_lon",
        "target_lat",
        "target_lon",

        "relative_dlat",
        "relative_dlon",

        "source_fire_count",
        "source_mean_frp",
        "source_max_frp",

        "target_fire_count",
        "target_fire_observed",
        "target_mean_frp",
        "target_max_frp"
    ]
]


# ------------------------------------------------------------
# SORT
# ------------------------------------------------------------

pairs = pairs.sort_values(
    [
        "source_date",
        "source_cell_id",
        "target_cell_id"
    ]
).reset_index(drop=True)


# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

print("\n" + "-" * 80)
print("VALIDATION")
print("-" * 80)

print(
    "Source fire cell-days:",
    len(sources)
)

print(
    "Source-neighbour examples:",
    len(pairs)
)

print(
    "Unique source dates:",
    pairs["source_date"].nunique()
)

print(
    "Unique source cells:",
    pairs["source_cell_id"].nunique()
)

print(
    "Unique target cells:",
    pairs["target_cell_id"].nunique()
)

print(
    "Target fire examples:",
    pairs["target_fire_observed"].sum()
)

print(
    "Non-fire target examples:",
    (
        pairs["target_fire_observed"] == 0
    ).sum()
)

print(
    "Target fire rate:",
    pairs["target_fire_observed"].mean()
)


# ------------------------------------------------------------
# CHECK NEIGHBOUR COUNTS
# ------------------------------------------------------------

neighbour_counts = (
    pairs
    .groupby(
        [
            "source_date",
            "source_cell_id"
        ]
    )
    .size()
)

print(
    "\nNeighbour count distribution:"
)

print(
    neighbour_counts.value_counts()
    .sort_index()
)


# ------------------------------------------------------------
# CHECK TARGET VALUES
# ------------------------------------------------------------

print(
    "\nMissing target fire values:",
    pairs["target_fire_observed"].isna().sum()
)

print(
    "Missing target FRP values:",
    pairs["target_mean_frp"].isna().sum()
)


# ------------------------------------------------------------
# ASSERTIONS
# ------------------------------------------------------------

assert pairs["target_fire_observed"].notna().all()

assert pairs["target_mean_frp"].notna().all()

assert pairs["target_max_frp"].notna().all()

assert pairs["target_fire_observed"].isin([0, 1]).all()

assert (
    pairs["source_cell_id"]
    != pairs["target_cell_id"]
).all()

assert (
    pairs["target_date"]
    ==
    pairs["source_date"]
    + pd.Timedelta(days=1)
).all()


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

print("\nSaving source-neighbour dataset...")

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

pairs.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nFirst 15 examples:")

print(
    pairs.head(15).to_string(index=False)
)


print("\n" + "=" * 80)
print("SOURCE -> NEIGHBOUR DATASET CREATED")
print("=" * 80)