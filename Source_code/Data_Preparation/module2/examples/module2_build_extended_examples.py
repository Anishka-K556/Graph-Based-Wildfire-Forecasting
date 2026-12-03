import os
import math
import pandas as pd
import numpy as np


# ==============================================================================
# MODULE 2
# BUILD EXTENDED SOURCE -> TARGET EXAMPLES
#
# Creates:
#   1. Wind graph source-target examples
#   2. Random graph source-target examples
#
# Target definition:
#
#   source cell is burning on day t
#   target state is observed on day t+1
#
# ==============================================================================


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

GRID_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "complete_daily_cell_states.csv"
)

WIND_EDGES_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "daily_wind_spotting_edges.csv"
)

RANDOM_EDGES_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2",
    "daily_random_long_range_edges.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2"
)

WIND_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "wind_source_neighbour_daily.csv"
)

RANDOM_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "random_source_neighbour_daily.csv"
)


# ------------------------------------------------------------------------------
# GRID
# ------------------------------------------------------------------------------

N_LAT = 110
N_LON = 130
N_CELLS = 14_300


# ------------------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------------------

def cell_to_grid(cell_id):

    return (
        cell_id // N_LON,
        cell_id % N_LON
    )


def calculate_distance(
    source,
    target
):

    source_lat, source_lon = cell_to_grid(
        source
    )

    target_lat, target_lon = cell_to_grid(
        target
    )

    return math.sqrt(
        (target_lat - source_lat) ** 2
        +
        (target_lon - source_lon) ** 2
    )


def calculate_bearing(
    source,
    target
):

    source_lat, source_lon = cell_to_grid(
        source
    )

    target_lat, target_lon = cell_to_grid(
        target
    )

    dlat = target_lat - source_lat
    dlon = target_lon - source_lon

    return (
        math.degrees(
            math.atan2(
                dlon,
                dlat
            )
        )
        % 360.0
    )


# ==============================================================================
# HEADER
# ==============================================================================

print("=" * 80)
print("MODULE 2 - EXTENDED SOURCE-TARGET EXAMPLES")
print("=" * 80)

print("\nGrid:")
print(GRID_FILE)

print("\nWind edges:")
print(WIND_EDGES_FILE)

print("\nRandom edges:")
print(RANDOM_EDGES_FILE)

print("\nOutputs:")
print(WIND_OUTPUT)
print(RANDOM_OUTPUT)


# ==============================================================================
# CHECK INPUTS
# ==============================================================================

for path in [
    GRID_FILE,
    WIND_EDGES_FILE,
    RANDOM_EDGES_FILE
]:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )


# ==============================================================================
# LOAD COMPLETE DAILY GRID
# ==============================================================================

print("\n" + "-" * 80)
print("LOADING COMPLETE DAILY GRID")
print("-" * 80)

grid = pd.read_csv(
    GRID_FILE
)

grid["date"] = pd.to_datetime(
    grid["date"]
)

grid["cell_id"] = grid[
    "cell_id"
].astype(np.int32)

print(
    f"\nRows: {len(grid):,}"
)

print(
    f"Dates: "
    f"{grid['date'].min().date()} -> "
    f"{grid['date'].max().date()}"
)


# ==============================================================================
# CREATE TARGET LOOKUP
# ==============================================================================

print("\n" + "-" * 80)
print("PREPARING TARGET LOOKUP")
print("-" * 80)

target_grid = grid[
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
].copy()

target_grid["date"] = (
    target_grid["date"]
    - pd.Timedelta(days=1)
)

target_grid = target_grid.rename(
    columns={
        "date": "source_date",
        "cell_id": "target_cell_id",
        "cell_lat": "target_lat",
        "cell_lon": "target_lon",
        "fire_count": "target_fire_count",
        "fire_observed": "target_fire_observed",
        "mean_frp": "target_mean_frp",
        "max_frp": "target_max_frp"
    }
)

print(
    "Target lookup prepared."
)

print(
    f"Rows: {len(target_grid):,}"
)


# ==============================================================================
# SOURCE GRID
# ==============================================================================

source_grid = grid[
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
].copy()

source_grid = source_grid[
    source_grid["fire_observed"] == 1
].copy()

source_grid = source_grid.rename(
    columns={
        "date": "source_date",
        "cell_id": "source_cell_id",
        "cell_lat": "source_lat",
        "cell_lon": "source_lon",
        "fire_count": "source_fire_count",
        "fire_observed": "source_fire_observed",
        "mean_frp": "source_mean_frp",
        "max_frp": "source_max_frp"
    }
)

print(
    f"\nBurning source cell-days: "
    f"{len(source_grid):,}"
)


# ==============================================================================
# FUNCTION TO BUILD ONE EXPERIMENT
# ==============================================================================

def build_examples(
    edge_file,
    output_file,
    experiment_name
):

    print("\n" + "=" * 80)
    print(
        f"BUILDING {experiment_name.upper()} EXAMPLES"
    )
    print("=" * 80)

    edges = pd.read_csv(
        edge_file
    )

    edges["date"] = pd.to_datetime(
        edges["date"]
    )

    edges["source"] = edges[
        "source"
    ].astype(np.int32)

    edges["target"] = edges[
        "target"
    ].astype(np.int32)

    # Final day has no t+1 target, so exclude it
    edges = edges[edges["date"] < pd.Timestamp("2025-12-31")].copy()

    print(
        f"\nEdge records: {len(edges):,}"
    )

    print(
        f"Unique dates: "
        f"{edges['date'].nunique():,}"
    )

    # --------------------------------------------------------------------------
    # Attach source state
    # --------------------------------------------------------------------------

    print("\nMerging source states...")

    edges = edges.rename(
        columns={
            "date": "source_date",
            "source": "source_cell_id",
            "target": "target_cell_id"
        }
    )

    result = edges.merge(
        source_grid,
        on=[
            "source_date",
            "source_cell_id"
        ],
        how="left",
        validate="many_to_one"
    )

    missing_source = result[
        "source_fire_observed"
    ].isna().sum()

    print(
        f"Missing source states: "
        f"{missing_source:,}"
    )

    if missing_source != 0:

        raise ValueError(
            "Some graph sources do not have a valid "
            "burning source state."
        )

    # --------------------------------------------------------------------------
    # Attach target state at t+1
    # --------------------------------------------------------------------------

    print(
        "\nMerging target states at t+1..."
    )

    result = result.merge(
        target_grid,
        on=[
            "source_date",
            "target_cell_id"
        ],
        how="left",
        validate="many_to_one"
    )

    missing_target = result[
        "target_fire_observed"
    ].isna().sum()

    print(
        f"Missing target states: "
        f"{missing_target:,}"
    )

    if missing_target != 0:

        raise ValueError(
            "Some target cells do not have a "
            "valid t+1 state."
        )

    # --------------------------------------------------------------------------
    # Target date
    # --------------------------------------------------------------------------

    result["target_date"] = (
        result["source_date"]
        + pd.Timedelta(days=1)
    )

    # --------------------------------------------------------------------------
    # Geometry
    # --------------------------------------------------------------------------

    print(
        "\nCalculating source-target geometry..."
    )

    result["distance_cells"] = [
        calculate_distance(
            int(source),
            int(target)
        )
        for source, target in zip(
            result["source_cell_id"],
            result["target_cell_id"]
        )
    ]

    result["bearing_degrees"] = [
        calculate_bearing(
            int(source),
            int(target)
        )
        for source, target in zip(
            result["source_cell_id"],
            result["target_cell_id"]
        )
    ]

    # --------------------------------------------------------------------------
    # Target class
    # --------------------------------------------------------------------------

    result["target_fire_observed"] = (
        result["target_fire_observed"]
        .astype(np.int8)
    )

    # --------------------------------------------------------------------------
    # Reorder columns
    # --------------------------------------------------------------------------

    result = result[
        [
            "source_date",
            "target_date",
            "source_cell_id",
            "target_cell_id",
            "source_lat",
            "source_lon",
            "target_lat",
            "target_lon",
            "bearing_degrees",
            "distance_cells",
            "source_fire_count",
            "source_fire_observed",
            "source_mean_frp",
            "source_max_frp",
            "target_fire_count",
            "target_fire_observed",
            "target_mean_frp",
            "target_max_frp",
            "edge_type"
        ]
    ]

    # --------------------------------------------------------------------------
    # Validation
    # --------------------------------------------------------------------------

    print("\n" + "-" * 80)
    print("VALIDATION")
    print("-" * 80)

    print(
        f"\nRows: {len(result):,}"
    )

    duplicate_count = result.duplicated(
        subset=[
            "source_date",
            "source_cell_id",
            "target_cell_id"
        ]
    ).sum()

    print(
        f"Duplicate source-target-date rows: "
        f"{duplicate_count:,}"
    )

    if duplicate_count != 0:

        raise ValueError(
            "Duplicate source-target-date examples."
        )

    missing_values = result[
        [
            "source_fire_observed",
            "target_fire_observed"
        ]
    ].isna().sum().sum()

    print(
        f"Missing fire-state values: "
        f"{missing_values:,}"
    )

    if missing_values != 0:

        raise ValueError(
            "Missing fire-state values."
        )

    invalid_distance = (
        (result["distance_cells"] <= math.sqrt(2))
        |
        (result["distance_cells"] > 3.0)
    ).sum()

    print(
        f"Invalid long-range distances: "
        f"{invalid_distance:,}"
    )

    if invalid_distance != 0:

        raise ValueError(
            "Invalid long-range distance detected."
        )

    positive_count = int(
        result["target_fire_observed"].sum()
    )

    negative_count = (
        len(result)
        -
        positive_count
    )

    print(
        f"\nTarget positives: "
        f"{positive_count:,}"
    )

    print(
        f"Target negatives: "
        f"{negative_count:,}"
    )

    print(
        f"Target positive rate: "
        f"{positive_count / len(result):.6f}"
    )

    # --------------------------------------------------------------------------
    # Save
    # --------------------------------------------------------------------------

    print("\nSaving...")

    result.to_csv(
        output_file,
        index=False
    )

    print(
        f"Saved:\n{output_file}"
    )

    return result


# ==============================================================================
# BUILD WIND EXAMPLES
# ==============================================================================

wind_result = build_examples(
    WIND_EDGES_FILE,
    WIND_OUTPUT,
    "Wind"
)


# ==============================================================================
# BUILD RANDOM EXAMPLES
# ==============================================================================

random_result = build_examples(
    RANDOM_EDGES_FILE,
    RANDOM_OUTPUT,
    "Random"
)


# ==============================================================================
# FINAL COMPARISON
# ==============================================================================

print("\n" + "=" * 80)
print("WIND vs RANDOM EXAMPLE COMPARISON")
print("=" * 80)

print(
    f"\nWind examples  : "
    f"{len(wind_result):,}"
)

print(
    f"Random examples: "
    f"{len(random_result):,}"
)

if len(wind_result) != len(random_result):

    raise ValueError(
        "Wind and random example counts differ."
    )

wind_dates = sorted(
    wind_result["source_date"].unique()
)

random_dates = sorted(
    random_result["source_date"].unique()
)

print(
    f"\nWind dates represented  : "
    f"{len(wind_dates):,}"
)

print(
    f"Random dates represented: "
    f"{len(random_dates):,}"
)

print(
    f"\nWind target positive rate  : "
    f"{wind_result['target_fire_observed'].mean():.6f}"
)

print(
    f"Random target positive rate: "
    f"{random_result['target_fire_observed'].mean():.6f}"
)

print("\n" + "=" * 80)
print("EXTENDED SOURCE-TARGET EXAMPLES COMPLETE")
print("=" * 80)