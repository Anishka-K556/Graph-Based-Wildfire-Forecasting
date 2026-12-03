import os
import math
import numpy as np
import pandas as pd


# ==============================================================================
# MODULE 2 - EXPERIMENT 2
# DAILY 8-NEIGHBOUR + WIND-DIRECTED LONG-RANGE GRAPH
# ==============================================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

DAILY_GRID_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "complete_daily_cell_states.csv"
)

DAILY_WIND_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "daily_era5_wind.csv"
)

ADJACENCY_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "adjacency_edges.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "daily_wind_spotting_edges.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "daily_wind_spotting_graph_summary.csv"
)


# ------------------------------------------------------------------------------
# GRID
# ------------------------------------------------------------------------------

N_LAT = 110
N_LON = 130
N_CELLS = N_LAT * N_LON

EXPECTED_DATES = 4018

# ------------------------------------------------------------------------------
# WIND CONFIGURATION
# ------------------------------------------------------------------------------

WIND_THRESHOLD = 2.0

MIN_LONG_RANGE_DISTANCE = math.sqrt(2.0)
MAX_DISTANCE = 3.0

ANGLE_TOLERANCE = 45.0


# ------------------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------------------

def cell_to_grid(cell_id):
    lat_idx = cell_id // N_LON
    lon_idx = cell_id % N_LON
    return lat_idx, lon_idx


def grid_to_cell(lat_idx, lon_idx):
    return lat_idx * N_LON + lon_idx


def calculate_bearing(dlat, dlon):
    """
    Bearing from source to target.

    0   = North
    90  = East
    180 = South
    270 = West
    """

    return math.degrees(
        math.atan2(dlon, dlat)
    ) % 360.0


def angular_difference(a, b):

    difference = abs(a - b) % 360.0

    return min(
        difference,
        360.0 - difference
    )


# ==============================================================================
# HEADER
# ==============================================================================

print("=" * 80)
print("MODULE 2 - EXPERIMENT 2")
print("DAILY 8-NEIGHBOUR + WIND-DIRECTED LONG-RANGE GRAPH")
print("=" * 80)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nDaily fire grid:")
print(DAILY_GRID_FILE)

print("\nDaily ERA5 wind:")
print(DAILY_WIND_FILE)

print("\nBase adjacency:")
print(ADJACENCY_FILE)

print("\nOutput:")
print(OUTPUT_FILE)

print("\nSummary:")
print(SUMMARY_FILE)

print("\n" + "-" * 80)
print("LOCKED CONFIGURATION")
print("-" * 80)

print(f"Grid                   : {N_LAT} x {N_LON}")
print(f"Number of cells        : {N_CELLS:,}")
print(f"Expected dates         : {EXPECTED_DATES}")

print(f"\nWind threshold         : >= {WIND_THRESHOLD:.1f} m/s")

print(
    f"Long-range distance    : > {MIN_LONG_RANGE_DISTANCE:.4f} "
    f"and <= {MAX_DISTANCE:.1f} cells"
)

print(
    f"Angular tolerance      : +/-{ANGLE_TOLERANCE:.1f} degrees"
)

print("Edge direction         : source -> target")

print("\nGraph components:")
print("  1. 8-neighbour adjacency")
print("  2. Wind-directed long-range edges")


# ==============================================================================
# CHECK FILES
# ==============================================================================

for path in [
    DAILY_GRID_FILE,
    DAILY_WIND_FILE,
    ADJACENCY_FILE
]:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )


# ==============================================================================
# LOAD DAILY FIRE GRID
# ==============================================================================

print("\n" + "-" * 80)
print("LOADING DAILY FIRE GRID")
print("-" * 80)

fire_df = pd.read_csv(
    DAILY_GRID_FILE,
    usecols=[
        "date",
        "cell_id",
        "fire_observed"
    ]
)

fire_df["date"] = pd.to_datetime(
    fire_df["date"]
)

print(f"\nRows: {len(fire_df):,}")

print(
    f"Date range: "
    f"{fire_df['date'].min().date()} -> "
    f"{fire_df['date'].max().date()}"
)

unique_dates = sorted(
    fire_df["date"].unique()
)

print(
    f"Unique dates: {len(unique_dates):,}"
)

if len(unique_dates) != EXPECTED_DATES:

    raise ValueError(
        f"Expected {EXPECTED_DATES} dates, "
        f"found {len(unique_dates)}."
    )

# Only burning source cells are needed for the spread graph.
source_df = fire_df[
    fire_df["fire_observed"] == 1
][
    ["date", "cell_id"]
].copy()

source_df["cell_id"] = source_df["cell_id"].astype(
    np.int32
)

print(
    f"Burning source cell-days: "
    f"{len(source_df):,}"
)


# ==============================================================================
# LOAD DAILY WIND
# ==============================================================================

print("\n" + "-" * 80)
print("LOADING DAILY ERA5 WIND")
print("-" * 80)

wind_df = pd.read_csv(
    DAILY_WIND_FILE,
    usecols=[
        "date",
        "cell_id",
        "u10_mean",
        "v10_mean"
    ]
)

wind_df["date"] = pd.to_datetime(
    wind_df["date"]
)

print(
    f"\nRows: {len(wind_df):,}"
)

print(
    f"Date range: "
    f"{wind_df['date'].min().date()} -> "
    f"{wind_df['date'].max().date()}"
)

# Calculate wind speed.
wind_df["wind_speed"] = np.sqrt(
    wind_df["u10_mean"] ** 2 +
    wind_df["v10_mean"] ** 2
)

# Direction toward which the wind is moving.
wind_df["wind_direction"] = (
    np.degrees(
        np.arctan2(
            wind_df["u10_mean"],
            wind_df["v10_mean"]
        )
    ) % 360.0
)

# Keep only wind-active observations.
wind_df = wind_df[
    wind_df["wind_speed"] >= WIND_THRESHOLD
].copy()

print(
    f"Wind-active cell-days: "
    f"{len(wind_df):,}"
)


# ==============================================================================
# MERGE WIND WITH BURNING SOURCE CELLS
# ==============================================================================

print("\n" + "-" * 80)
print("MATCHING WIND TO BURNING SOURCE CELLS")
print("-" * 80)

source_wind = source_df.merge(
    wind_df[
        [
            "date",
            "cell_id",
            "wind_speed",
            "wind_direction"
        ]
    ],
    on=[
        "date",
        "cell_id"
    ],
    how="left"
)

missing_wind = source_wind[
    "wind_speed"
].isna().sum()

print(
    f"\nSource cell-days: "
    f"{len(source_wind):,}"
)

print(
    f"Source cell-days with wind: "
    f"{source_wind['wind_speed'].notna().sum():,}"
)

print(
    f"Source cell-days without wind: "
    f"{missing_wind:,}"
)

if missing_wind > 0:

    print(
        "\nNOTE: Source cells without valid ERA5 wind "
        "will receive no wind-spotting edges."
    )


# ==============================================================================
# LOAD BASE ADJACENCY
# ==============================================================================

print("\n" + "-" * 80)
print("LOADING 8-NEIGHBOUR ADJACENCY")
print("-" * 80)

adjacency_df = pd.read_csv(
    ADJACENCY_FILE
)

expected_adjacency_edges = 112_964

print(
    f"\nAdjacency edges: "
    f"{len(adjacency_df):,}"
)

if len(adjacency_df) != expected_adjacency_edges:

    raise ValueError(
        f"Expected {expected_adjacency_edges:,} "
        f"adjacency edges."
    )

print("Adjacency count: PASS")


# ==============================================================================
# PRE-COMPUTE LONG-RANGE GEOMETRY
# ==============================================================================

print("\n" + "-" * 80)
print("PRE-COMPUTING LONG-RANGE CANDIDATES")
print("-" * 80)

candidate_map = {}

total_candidates = 0

for source_cell in range(N_CELLS):

    source_lat, source_lon = cell_to_grid(
        source_cell
    )

    candidates = []

    for dlat in range(-3, 4):

        for dlon in range(-3, 4):

            if dlat == 0 and dlon == 0:
                continue

            distance = math.sqrt(
                dlat ** 2 +
                dlon ** 2
            )

            if distance <= MIN_LONG_RANGE_DISTANCE:
                continue

            if distance > MAX_DISTANCE:
                continue

            target_lat = source_lat + dlat
            target_lon = source_lon + dlon

            if not (
                0 <= target_lat < N_LAT
                and
                0 <= target_lon < N_LON
            ):
                continue

            target_cell = grid_to_cell(
                target_lat,
                target_lon
            )

            bearing = calculate_bearing(
                dlat,
                dlon
            )

            candidates.append(
                (
                    target_cell,
                    bearing,
                    distance
                )
            )

    candidate_map[source_cell] = candidates

    total_candidates += len(candidates)


print(
    f"\nTotal candidate source-target pairs: "
    f"{total_candidates:,}"
)

print(
    f"Average candidates/source: "
    f"{total_candidates / N_CELLS:.2f}"
)


# ==============================================================================
# CREATE DAILY WIND EDGES
# ==============================================================================

print("\n" + "=" * 80)
print("CREATING DAILY WIND-DIRECTED EDGES")
print("=" * 80)

wind_edges = []

summary_rows = []

total_wind_edges = 0


for date in unique_dates:

    date_str = pd.Timestamp(date).strftime(
        "%Y-%m-%d"
    )

    day_df = source_wind[
        source_wind["date"] == date
    ]

    day_df = day_df[
        day_df["wind_speed"].notna()
    ]

    day_edges = 0

    for row in day_df.itertuples(
        index=False
    ):

        source_cell = int(
            row.cell_id
        )

        wind_direction = float(
            row.wind_direction
        )

        for (
            target_cell,
            bearing,
            distance
        ) in candidate_map[source_cell]:

            difference = angular_difference(
                wind_direction,
                bearing
            )

            if difference <= ANGLE_TOLERANCE:

                wind_edges.append(
                    (
                        date_str,
                        source_cell,
                        target_cell,
                        "wind_spotting"
                    )
                )

                day_edges += 1

    total_wind_edges += day_edges

    summary_rows.append(
        {
            "date": date_str,
            "source_fire_cells": int(
                len(day_df)
            ),
            "wind_spotting_edges": int(
                day_edges
            )
        }
    )

    if (
        len(summary_rows) == 1
        or
        len(summary_rows) % 100 == 0
        or
        len(summary_rows) == EXPECTED_DATES
    ):

        print(
            f"{date_str} | "
            f"source fire cells={len(day_df):,} | "
            f"wind edges={day_edges:,}"
        )


# ==============================================================================
# CREATE DATAFRAME
# ==============================================================================

print("\n" + "-" * 80)
print("CREATING WIND EDGE DATAFRAME")
print("-" * 80)

wind_edges_df = pd.DataFrame(
    wind_edges,
    columns=[
        "date",
        "source",
        "target",
        "edge_type"
    ]
)

summary_df = pd.DataFrame(
    summary_rows
)

print(
    f"\nTotal wind edges: "
    f"{len(wind_edges_df):,}"
)


# ==============================================================================
# VALIDATION
# ==============================================================================

print("\n" + "=" * 80)
print("WIND GRAPH VALIDATION")
print("=" * 80)


# 1. Date coverage

print("\n1. Date coverage")

graph_dates = sorted(
    wind_edges_df["date"].unique()
) if len(wind_edges_df) > 0 else []

print(
    f"Expected dates: {EXPECTED_DATES}"
)

print(
    f"Dates represented by wind edges: "
    f"{len(graph_dates):,}"
)

print(
    "NOTE: dates with zero wind edges do not "
    "appear in the edge file."
)


# 2. Self loops

print("\n2. Self-loop check")

if len(wind_edges_df) > 0:

    self_loops = (
        wind_edges_df["source"] ==
        wind_edges_df["target"]
    ).sum()

else:

    self_loops = 0

print(
    f"Self-loops: {self_loops:,}"
)

if self_loops != 0:

    raise ValueError(
        "Self-loops detected."
    )

print("PASS")


# 3. Node range

print("\n3. Node range")

if len(wind_edges_df) > 0:

    bad_source = (
        (wind_edges_df["source"] < 0) |
        (wind_edges_df["source"] >= N_CELLS)
    ).sum()

    bad_target = (
        (wind_edges_df["target"] < 0) |
        (wind_edges_df["target"] >= N_CELLS)
    ).sum()

else:

    bad_source = 0
    bad_target = 0

print(
    f"Invalid source IDs: {bad_source:,}"
)

print(
    f"Invalid target IDs: {bad_target:,}"
)

if bad_source != 0 or bad_target != 0:

    raise ValueError(
        "Invalid node IDs detected."
    )

print("PASS")


# 4. Edge type

print("\n4. Edge type")

if len(wind_edges_df) > 0:

    print(
        wind_edges_df["edge_type"].unique()
    )

    if list(
        wind_edges_df["edge_type"].unique()
    ) != ["wind_spotting"]:

        raise ValueError(
            "Unexpected edge type."
        )

print("PASS")


# 5. Distance

print("\n5. Distance check")

if len(wind_edges_df) > 0:

    sources = wind_edges_df[
        "source"
    ].to_numpy(
        dtype=np.int32
    )

    targets = wind_edges_df[
        "target"
    ].to_numpy(
        dtype=np.int32
    )

    source_lat = sources // N_LON
    source_lon = sources % N_LON

    target_lat = targets // N_LON
    target_lon = targets % N_LON

    distances = np.sqrt(
        (
            target_lat -
            source_lat
        ) ** 2
        +
        (
            target_lon -
            source_lon
        ) ** 2
    )

    too_close = (
        distances <=
        MIN_LONG_RANGE_DISTANCE
    ).sum()

    too_far = (
        distances >
        MAX_DISTANCE
    ).sum()

else:

    too_close = 0
    too_far = 0

print(
    f"Too close: {too_close:,}"
)

print(
    f"Too far: {too_far:,}"
)

if too_close != 0 or too_far != 0:

    raise ValueError(
        "Distance rule violated."
    )

print("PASS")


# 6. Duplicate source-target-date records

print("\n6. Duplicate check")

duplicate_count = wind_edges_df.duplicated(
    subset=[
        "date",
        "source",
        "target"
    ]
).sum()

print(
    f"Duplicate daily wind edges: "
    f"{duplicate_count:,}"
)

if duplicate_count != 0:

    raise ValueError(
        "Duplicate daily wind edges detected."
    )

print("PASS")


# ==============================================================================
# SUMMARY
# ==============================================================================

print("\n" + "=" * 80)
print("FINAL DAILY WIND GRAPH SUMMARY")
print("=" * 80)

print(
    f"\nDates                    : "
    f"{EXPECTED_DATES:,}"
)

print(
    f"Nodes                    : "
    f"{N_CELLS:,}"
)

print(
    f"Permanent adjacency edges: "
    f"{expected_adjacency_edges:,}"
)

print(
    f"Total wind edges         : "
    f"{total_wind_edges:,}"
)

print(
    f"Mean wind edges/day      : "
    f"{summary_df['wind_spotting_edges'].mean():,.2f}"
)

print(
    f"Median wind edges/day    : "
    f"{summary_df['wind_spotting_edges'].median():,.2f}"
)

print(
    f"Minimum wind edges/day   : "
    f"{summary_df['wind_spotting_edges'].min():,}"
)

print(
    f"Maximum wind edges/day   : "
    f"{summary_df['wind_spotting_edges'].max():,}"
)


# ==============================================================================
# SAVE
# ==============================================================================

print("\n" + "=" * 80)
print("SAVING")
print("=" * 80)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

wind_edges_df.to_csv(
    OUTPUT_FILE,
    index=False
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

print(
    f"\nWind graph saved:\n{OUTPUT_FILE}"
)

print(
    f"\nSummary saved:\n{SUMMARY_FILE}"
)


print("\n" + "=" * 80)
print("DAILY WIND GRAPH CONSTRUCTION COMPLETE")
print("=" * 80)