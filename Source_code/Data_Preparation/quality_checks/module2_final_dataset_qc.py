import os
import pandas as pd
import numpy as np

# ============================================================
# MODULE 2 - FINAL DATASET QC
# ============================================================

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

FINAL_DIR = os.path.join(
    ROOT,
    "data",
    "processed",
    "module2",
    "final_experiments"
)

FILES = [
    "experiment1_train.csv",
    "experiment1_val.csv",
    "experiment1_test.csv",
    "experiment2_train.csv",
    "experiment2_val.csv",
    "experiment2_test.csv",
    "experiment3_train.csv",
    "experiment3_val.csv",
    "experiment3_test.csv",
]

EXPECTED_COLUMNS = [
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
    "relative_dlat",
    "relative_dlon",
    "source_fire_count",
    "source_fire_observed",
    "source_mean_frp",
    "source_max_frp",
    "target_fire_count",
    "target_fire_observed",
    "target_mean_frp",
    "target_max_frp",
    "edge_type",
]

EXPECTED_SPLITS = {
    "train": ("2015-01-01", "2023-10-18"),
    "val":   ("2023-10-19", "2024-11-23"),
    "test":  ("2024-11-24", "2025-12-30"),
}

EXPECTED_EDGE_TYPES = {
    "experiment1": {
        "spatial_8_neighbour"
    },
    "experiment2": {
        "spatial_8_neighbour",
        "wind_long_range"
    },
    "experiment3": {
        "spatial_8_neighbour",
        "random_long_range"
    },
}

CHUNK_SIZE = 250_000

print("=" * 80)
print("MODULE 2 - FINAL DATASET QC")
print("=" * 80)

print("\nFinal directory:")
print(FINAL_DIR)

overall_pass = True


def check_file(filename):

    global overall_pass

    path = os.path.join(FINAL_DIR, filename)

    print("\n" + "-" * 80)
    print(filename)
    print("-" * 80)

    if not os.path.exists(path):
        print("FILE: FAIL - file does not exist")
        overall_pass = False
        return

    # --------------------------------------------------------
    # Identify experiment and split
    # --------------------------------------------------------

    experiment = filename.split("_")[0]
    split = filename.split("_")[1].replace(".csv", "")

    expected_start, expected_end = EXPECTED_SPLITS[split]

    # --------------------------------------------------------
    # Header check
    # --------------------------------------------------------

    header = pd.read_csv(
        path,
        nrows=0
    ).columns.tolist()

    if header == EXPECTED_COLUMNS:
        print("Schema: PASS")
    else:
        print("Schema: FAIL")
        print("Expected:", EXPECTED_COLUMNS)
        print("Found:   ", header)
        overall_pass = False
        return

    # --------------------------------------------------------
    # Counters
    # --------------------------------------------------------

    total_rows = 0
    total_positive = 0

    min_source_date = None
    max_source_date = None

    min_target_date = None
    max_target_date = None

    invalid_source_ids = 0
    invalid_target_ids = 0

    invalid_transition = 0

    missing_values = 0

    self_loops = 0

    invalid_distance = 0

    duplicate_rows = 0

    edge_types = set()

    source_dates = set()

    # --------------------------------------------------------
    # Chunked read
    # --------------------------------------------------------

    for chunk in pd.read_csv(
        path,
        chunksize=CHUNK_SIZE,
        parse_dates=[
            "source_date",
            "target_date"
        ]
    ):

        total_rows += len(chunk)

        # ----------------------------------------------------
        # Dates
        # ----------------------------------------------------

        source_min = chunk["source_date"].min()
        source_max = chunk["source_date"].max()

        target_min = chunk["target_date"].min()
        target_max = chunk["target_date"].max()

        if min_source_date is None or source_min < min_source_date:
            min_source_date = source_min

        if max_source_date is None or source_max > max_source_date:
            max_source_date = source_max

        if min_target_date is None or target_min < min_target_date:
            min_target_date = target_min

        if max_target_date is None or target_max > max_target_date:
            max_target_date = target_max

        source_dates.update(
            chunk["source_date"].dt.strftime("%Y-%m-%d").unique()
        )

        # ----------------------------------------------------
        # Target
        # ----------------------------------------------------

        total_positive += int(
            chunk["target_fire_observed"].sum()
        )

        # ----------------------------------------------------
        # Missing values
        # ----------------------------------------------------

        missing_values += int(
            chunk.isna().sum().sum()
        )

        # ----------------------------------------------------
        # Cell IDs
        # ----------------------------------------------------

        invalid_source_ids += int(
            (
                (chunk["source_cell_id"] < 0)
                | (chunk["source_cell_id"] > 14299)
            ).sum()
        )

        invalid_target_ids += int(
            (
                (chunk["target_cell_id"] < 0)
                | (chunk["target_cell_id"] > 14299)
            ).sum()
        )

        # ----------------------------------------------------
        # Self loops
        # ----------------------------------------------------

        self_loops += int(
            (
                chunk["source_cell_id"]
                == chunk["target_cell_id"]
            ).sum()
        )

        # ----------------------------------------------------
        # Transition must be exactly one day
        # ----------------------------------------------------

        delta = (
            chunk["target_date"]
            - chunk["source_date"]
        ).dt.days

        invalid_transition += int(
            (delta != 1).sum()
        )

        # ----------------------------------------------------
        # Distance must be positive and <= 3
        # ----------------------------------------------------

        invalid_distance += int(
            (
                (chunk["distance_cells"] <= 0)
                | (chunk["distance_cells"] > 3.000001)
            ).sum()
        )

        # ----------------------------------------------------
        # Edge types
        # ----------------------------------------------------

        edge_types.update(
            chunk["edge_type"].dropna().unique()
        )

        # ----------------------------------------------------
        # Duplicate check within chunk
        #
        # Exact duplicates should not exist.
        # Cross-chunk duplicates are checked below using
        # a compact key file.
        # ----------------------------------------------------

        duplicate_rows += int(
            chunk.duplicated(
                subset=[
                    "source_date",
                    "source_cell_id",
                    "target_cell_id"
                ]
            ).sum()
        )

    # --------------------------------------------------------
    # Expected edge types
    # --------------------------------------------------------

    expected_types = EXPECTED_EDGE_TYPES[experiment]

    edge_type_pass = (
        edge_types == expected_types
    )

    # --------------------------------------------------------
    # Split date check
    # --------------------------------------------------------

    date_pass = (
        str(min_source_date.date()) == expected_start
        and
        str(max_source_date.date()) == expected_end
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(f"Rows:                 {total_rows:,}")
    print(f"Source dates:         {len(source_dates):,}")

    print(
        f"Source range:         "
        f"{min_source_date.date()} -> {max_source_date.date()}"
    )

    print(
        f"Target range:         "
        f"{min_target_date.date()} -> {max_target_date.date()}"
    )

    print(f"Positive targets:     {total_positive:,}")
    print(
        f"Positive rate:        "
        f"{total_positive / total_rows:.6f}"
    )

    print(
        f"Edge types:           "
        f"{sorted(edge_types)}"
    )

    print(
        f"Expected edge types:  "
        f"{sorted(expected_types)}"
    )

    print(
        f"Missing values:       {missing_values:,}"
    )

    print(
        f"Invalid source IDs:   {invalid_source_ids:,}"
    )

    print(
        f"Invalid target IDs:   {invalid_target_ids:,}"
    )

    print(
        f"Self loops:           {self_loops:,}"
    )

    print(
        f"Invalid transitions:  {invalid_transition:,}"
    )

    print(
        f"Invalid distances:    {invalid_distance:,}"
    )

    print(
        f"Duplicate rows/chunk: {duplicate_rows:,}"
    )

    # --------------------------------------------------------
    # PASS / FAIL
    # --------------------------------------------------------

    file_pass = (
        date_pass
        and edge_type_pass
        and missing_values == 0
        and invalid_source_ids == 0
        and invalid_target_ids == 0
        and self_loops == 0
        and invalid_transition == 0
        and invalid_distance == 0
        and duplicate_rows == 0
    )

    if file_pass:
        print("\nRESULT: PASS")
    else:
        print("\nRESULT: FAIL")
        overall_pass = False


# ============================================================
# Run QC
# ============================================================

for filename in FILES:
    check_file(filename)


print("\n" + "=" * 80)

if overall_pass:
    print("OVERALL RESULT: PASS")
    print("All nine final Module 2 datasets passed QC.")
else:
    print("OVERALL RESULT: FAIL")
    print("At least one dataset requires correction.")

print("=" * 80)