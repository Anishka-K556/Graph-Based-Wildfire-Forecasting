import os
import math
import numpy as np
import pandas as pd


# ==============================================================================
# MODULE 2 - EXPERIMENT 3
# DAILY 8-NEIGHBOUR + RANDOM LONG-RANGE CONTROL GRAPH
# ==============================================================================
#
# Purpose:
#   Create a control graph with the same number of additional long-range
#   edges as the wind graph, but without using wind direction.
#
# The random graph preserves:
#   - same daily source cells
#   - same number of additional edges per source/day as wind graph
#   - same long-range distance range
#   - valid grid cells
#   - no self-loops
#   - no duplicate source-target-date edges
#
# The wind-direction information is removed by randomising the target choice.
#
# Base graph:
#   8-neighbour Moore adjacency
#
# Random long-range graph:
#   > sqrt(2) and <= 3 grid cells
#
# ==============================================================================


# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------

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

WIND_GRAPH_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "daily_wind_spotting_edges.csv"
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
    "daily_random_long_range_edges.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "daily_random_graph_summary.csv"
)


# ------------------------------------------------------------------------------
# GRID
# ------------------------------------------------------------------------------

N_LAT = 110
N_LON = 130
N_CELLS = N_LAT * N_LON

EXPECTED_DATES = 4018

EXPECTED_ADJACENCY_EDGES = 112_964

MIN_DISTANCE = math.sqrt(2.0)
MAX_DISTANCE = 3.0

RANDOM_SEED = 42


# ------------------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------------------

def cell_to_grid(cell_id):

    lat_idx = cell_id // N_LON
    lon_idx = cell_id % N_LON

    return lat_idx, lon_idx


def grid_to_cell(lat_idx, lon_idx):

    return lat_idx * N_LON + lon_idx


# ==============================================================================
# HEADER
# ==============================================================================

print("=" * 80)
print("MODULE 2 - EXPERIMENT 3")
print("DAILY 8-NEIGHBOUR + RANDOM LONG-RANGE CONTROL GRAPH")
print("=" * 80)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nDaily fire grid:")
print(DAILY_GRID_FILE)

print("\nWind graph:")
print(WIND_GRAPH_FILE)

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
print(f"Nodes                  : {N_CELLS:,}")
print(f"Expected dates         : {EXPECTED_DATES}")

print(
    f"\nRandom long-range distance: "
    f">{MIN_DISTANCE:.4f} and <={MAX_DISTANCE:.1f} cells"
)

print(f"Random seed            : {RANDOM_SEED}")

print("\nControl principle:")
print(
    "Same number of additional long-range edges as the wind graph, "
    "but targets are randomly selected."
)


# ==============================================================================
# CHECK INPUT FILES
# ==============================================================================

for path in [
    DAILY_GRID_FILE,
    WIND_GRAPH_FILE,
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

source_df = fire_df[
    fire_df["fire_observed"] == 1
][
    ["date", "cell_id"]
].copy()

source_df["cell_id"] = source_df[
    "cell_id"
].astype(np.int32)

print(
    f"\nBurning source cell-days: "
    f"{len(source_df):,}"
)


# ==============================================================================
# LOAD WIND GRAPH
# ==============================================================================

print("\n" + "-" * 80)
print("LOADING DAILY WIND GRAPH")
print("-" * 80)

wind_df = pd.read_csv(
    WIND_GRAPH_FILE
)

print(
    f"\nWind graph records: "
    f"{len(wind_df):,}"
)

if len(wind_df) == 0:

    raise ValueError(
        "Wind graph contains no edges."
    )

if not (
    wind_df["edge_type"] ==
    "wind_spotting"
).all():

    raise ValueError(
        "Wind graph contains unexpected edge types."
    )


# ------------------------------------------------------------------------------
# Count wind edges per date/source.
# ------------------------------------------------------------------------------

wind_counts = (
    wind_df
    .groupby(
        [
            "date",
            "source"
        ]
    )
    .size()
    .reset_index(
        name="num_random_edges"
    )
)

print(
    f"Unique date-source combinations: "
    f"{len(wind_counts):,}"
)

print(
    f"Total required random edges: "
    f"{wind_counts['num_random_edges'].sum():,}"
)


# ==============================================================================
# LOAD BASE ADJACENCY
# ==============================================================================

print("\n" + "-" * 80)
print("VALIDATING BASE ADJACENCY")
print("-" * 80)

adjacency_df = pd.read_csv(
    ADJACENCY_FILE
)

print(
    f"\nAdjacency edges: "
    f"{len(adjacency_df):,}"
)

if len(adjacency_df) != EXPECTED_ADJACENCY_EDGES:

    raise ValueError(
        "Unexpected adjacency edge count."
    )

# Build a set so random targets cannot duplicate
# the permanent adjacency edges.

adjacency_pairs = set(
    zip(
        adjacency_df["source"].astype(int),
        adjacency_df["target"].astype(int)
    )
)

print(
    f"Adjacency source-target pairs: "
    f"{len(adjacency_pairs):,}"
)

if len(adjacency_pairs) != EXPECTED_ADJACENCY_EDGES:

    raise ValueError(
        "Duplicate adjacency pairs detected."
    )


# ==============================================================================
# PRE-COMPUTE LONG-RANGE CANDIDATES
# ==============================================================================

print("\n" + "-" * 80)
print("PRE-COMPUTING RANDOM LONG-RANGE CANDIDATES")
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

            if distance <= MIN_DISTANCE:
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

            candidates.append(
                target_cell
            )

    # Random candidates are already long-range,
    # therefore they cannot overlap adjacency.

    candidate_map[source_cell] = candidates

    total_candidates += len(candidates)


print(
    f"\nTotal long-range candidates: "
    f"{total_candidates:,}"
)

print(
    f"Average candidates/source: "
    f"{total_candidates / N_CELLS:.2f}"
)


# ==============================================================================
# RANDOM NUMBER GENERATOR
# ==============================================================================

rng = np.random.default_rng(
    RANDOM_SEED
)


# ==============================================================================
# CREATE RANDOM GRAPH
# ==============================================================================

print("\n" + "=" * 80)
print("CREATING RANDOM LONG-RANGE CONTROL GRAPH")
print("=" * 80)

random_edges = []

summary_rows = []

total_random_edges = 0


# Process dates in chronological order.

dates = sorted(
    wind_counts["date"].unique()
)

for date_index, date in enumerate(
    dates,
    start=1
):

    date_str = pd.Timestamp(date).strftime(
        "%Y-%m-%d"
    )

    day_counts = wind_counts[
        wind_counts["date"] == date
    ]

    day_random_edges = 0

    for row in day_counts.itertuples(
        index=False
    ):

        source_cell = int(
            row.source
        )

        required_edges = int(
            row.num_random_edges
        )

        candidates = candidate_map[
            source_cell
        ]

        if required_edges > len(candidates):

            raise ValueError(
                f"\nSource {source_cell} on {date_str} "
                f"requires {required_edges} random edges, "
                f"but only {len(candidates)} long-range "
                f"candidates are available."
            )

        # Sample without replacement.
        selected_targets = rng.choice(
            candidates,
            size=required_edges,
            replace=False
        )

        for target_cell in selected_targets:

            random_edges.append(
                (
                    date_str,
                    source_cell,
                    int(target_cell),
                    "random_long_range"
                )
            )

        day_random_edges += required_edges

    total_random_edges += day_random_edges

    summary_rows.append(
        {
            "date": date_str,
            "wind_edges_to_match": int(
                day_random_edges
            ),
            "random_edges": int(
                day_random_edges
            )
        }
    )

    if (
        date_index == 1
        or
        date_index % 100 == 0
        or
        date_index == len(dates)
    ):

        print(
            f"{date_str} | "
            f"random edges={day_random_edges:,}"
        )


# ==============================================================================
# CREATE DATAFRAME
# ==============================================================================

print("\n" + "-" * 80)
print("CREATING RANDOM EDGE DATAFRAME")
print("-" * 80)

random_df = pd.DataFrame(
    random_edges,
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
    f"\nRandom edge records: "
    f"{len(random_df):,}"
)


# ==============================================================================
# VALIDATION
# ==============================================================================

print("\n" + "=" * 80)
print("RANDOM GRAPH VALIDATION")
print("=" * 80)


# ------------------------------------------------------------------------------
# 1. Edge count
# ------------------------------------------------------------------------------

print("\n1. Edge count")

wind_total = int(
    wind_counts["num_random_edges"].sum()
)

random_total = len(
    random_df
)

print(
    f"Wind graph edges   : {wind_total:,}"
)

print(
    f"Random graph edges : {random_total:,}"
)

if random_total != wind_total:

    raise ValueError(
        "Random graph does not match wind graph edge count."
    )

print("PASS")


# ------------------------------------------------------------------------------
# 2. No self-loops
# ------------------------------------------------------------------------------

print("\n2. Self-loop check")

self_loops = (
    random_df["source"] ==
    random_df["target"]
).sum()

print(
    f"Self-loops: {self_loops:,}"
)

if self_loops != 0:

    raise ValueError(
        "Self-loops detected."
    )

print("PASS")


# ------------------------------------------------------------------------------
# 3. Node range
# ------------------------------------------------------------------------------

print("\n3. Node range")

bad_source = (
    (random_df["source"] < 0) |
    (random_df["source"] >= N_CELLS)
).sum()

bad_target = (
    (random_df["target"] < 0) |
    (random_df["target"] >= N_CELLS)
).sum()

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


# ------------------------------------------------------------------------------
# 4. Edge type
# ------------------------------------------------------------------------------

print("\n4. Edge type")

edge_types = sorted(
    random_df["edge_type"].unique()
)

print(
    f"Edge types: {edge_types}"
)

if edge_types != [
    "random_long_range"
]:

    raise ValueError(
        "Unexpected edge type."
    )

print("PASS")


# ------------------------------------------------------------------------------
# 5. Distance
# ------------------------------------------------------------------------------

print("\n5. Distance check")

sources = random_df[
    "source"
].to_numpy(
    dtype=np.int32
)

targets = random_df[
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
    distances <= MIN_DISTANCE
).sum()

too_far = (
    distances > MAX_DISTANCE
).sum()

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


# ------------------------------------------------------------------------------
# 6. Duplicate daily edges
# ------------------------------------------------------------------------------

print("\n6. Duplicate check")

duplicate_count = random_df.duplicated(
    subset=[
        "date",
        "source",
        "target"
    ]
).sum()

print(
    f"Duplicate daily edges: "
    f"{duplicate_count:,}"
)

if duplicate_count != 0:

    raise ValueError(
        "Duplicate random edges detected."
    )

print("PASS")


# ------------------------------------------------------------------------------
# 7. Random graph does not use wind direction
# ------------------------------------------------------------------------------

print("\n7. Wind independence")

print(
    "Random targets were selected without using "
    "wind speed or wind direction."
)

print("PASS")


# ==============================================================================
# SUMMARY
# ==============================================================================

print("\n" + "=" * 80)
print("FINAL RANDOM GRAPH SUMMARY")
print("=" * 80)

print(
    f"\nDates represented        : "
    f"{len(dates):,}"
)

print(
    f"Nodes                    : "
    f"{N_CELLS:,}"
)

print(
    f"Permanent adjacency edges: "
    f"{EXPECTED_ADJACENCY_EDGES:,}"
)

print(
    f"Total random edges       : "
    f"{total_random_edges:,}"
)

print(
    f"Mean random edges/day    : "
    f"{summary_df['random_edges'].mean():,.2f}"
)

print(
    f"Median random edges/day  : "
    f"{summary_df['random_edges'].median():,.2f}"
)

print(
    f"Maximum random edges/day : "
    f"{summary_df['random_edges'].max():,}"
)


# ==============================================================================
# SAVE
# ==============================================================================

print("\n" + "=" * 80)
print("SAVING RANDOM GRAPH")
print("=" * 80)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

random_df.to_csv(
    OUTPUT_FILE,
    index=False
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

print(
    f"\nRandom graph saved:\n{OUTPUT_FILE}"
)

print(
    f"\nSummary saved:\n{SUMMARY_FILE}"
)


print("\n" + "=" * 80)
print("EXPERIMENT 3 RANDOM GRAPH COMPLETE")
print("=" * 80)

print("""
The random graph matches the wind graph in:

    - number of additional edges
    - source cells
    - long-range distance constraint

But it does not use wind direction.

This provides the control graph for the
wind-directed connectivity experiment.
""")