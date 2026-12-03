import os
import pandas as pd
import numpy as np

# ============================================================
# MODULE 2 - CREATE FINAL EXPERIMENT DATASETS
# ============================================================
# Experiment 1: 8-neighbour spatial graph
# Experiment 2: 8-neighbour + wind-directed long-range edges
# Experiment 3: 8-neighbour + random long-range control
#
# All experiments use the same chronological split.
# All output files use exactly the same column schema.
# ============================================================

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

MODULE2_DIR = os.path.join(ROOT, "data", "processed", "module2")
FINAL_DIR = os.path.join(MODULE2_DIR, "final_experiments")

BASE_FILE = os.path.join(
    MODULE2_DIR, "source_neighbour_daily.csv"
)

WIND_FILE = os.path.join(
    MODULE2_DIR, "wind_source_neighbour_daily.csv"
)

RANDOM_FILE = os.path.join(
    MODULE2_DIR, "random_source_neighbour_daily.csv"
)

os.makedirs(FINAL_DIR, exist_ok=True)

# ------------------------------------------------------------
# Frozen chronological split
# ------------------------------------------------------------

SPLITS = {
    "train": ("2015-01-01", "2023-10-18"),
    "val":   ("2023-10-19", "2024-11-23"),
    "test":  ("2024-11-24", "2025-12-30"),
}

# ------------------------------------------------------------
# Canonical output schema
# Every input is converted to this exact column order.
# ------------------------------------------------------------

OUTPUT_COLUMNS = [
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

CHUNK_SIZE = 250_000


# ============================================================
# Helper functions
# ============================================================

def calculate_relation_features(df):
    """
    Create relative displacement, distance and bearing
    from source cell to target cell.

    Grid coordinates:
        relative_dlat = target_lat - source_lat
        relative_dlon = target_lon - source_lon

    Bearing is measured clockwise from north:
        0   = north
        90  = east
        180 = south
        270 = west
    """

    df["relative_dlat"] = (
        df["target_lat"] - df["source_lat"]
    )

    df["relative_dlon"] = (
        df["target_lon"] - df["source_lon"]
    )

    # Convert 0.1-degree displacement into grid-cell units
    dlat_cells = df["relative_dlat"] / 0.1
    dlon_cells = df["relative_dlon"] / 0.1

    df["distance_cells"] = np.sqrt(
        dlat_cells ** 2 + dlon_cells ** 2
    )

    # Bearing clockwise from north
    df["bearing_degrees"] = (
        np.degrees(
            np.arctan2(dlon_cells, dlat_cells)
        ) + 360
    ) % 360

    return df


def normalize_chunk(df, edge_type):
    """
    Convert any input chunk to the canonical schema.
    """

    # --------------------------------------------------------
    # Make sure dates are strings
    # --------------------------------------------------------

    df["source_date"] = df["source_date"].astype(str)
    df["target_date"] = df["target_date"].astype(str)

    # --------------------------------------------------------
    # Edge type
    # --------------------------------------------------------

    df["edge_type"] = edge_type

    # --------------------------------------------------------
    # Base source-neighbour data does not contain
    # source_fire_observed.
    #
    # Every source in these examples is burning, so:
    # source_fire_observed = 1
    # --------------------------------------------------------

    if "source_fire_observed" not in df.columns:
        df["source_fire_observed"] = 1

    # --------------------------------------------------------
    # Remove any old relation columns.
    # They will be calculated consistently below.
    # --------------------------------------------------------

    for col in [
        "relative_dlat",
        "relative_dlon",
        "bearing_degrees",
        "distance_cells",
    ]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # --------------------------------------------------------
    # Recalculate relation features from coordinates.
    # --------------------------------------------------------

    df = calculate_relation_features(df)

    # --------------------------------------------------------
    # Ensure every expected column exists.
    # --------------------------------------------------------

    missing = [
        col for col in OUTPUT_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # --------------------------------------------------------
    # EXACT column order
    # --------------------------------------------------------

    df = df[OUTPUT_COLUMNS]

    return df


def process_input(
    input_file,
    output_file,
    edge_type,
    split_name,
    append=False,
):
    """
    Read one input file in chunks, filter the requested
    chronological split, normalize schema and write output.
    """

    start_date, end_date = SPLITS[split_name]

    total_rows = 0
    total_positive = 0
    date_values = set()

    first_write = not append

    for chunk in pd.read_csv(
        input_file,
        chunksize=CHUNK_SIZE
    ):

        chunk["source_date"] = (
            pd.to_datetime(
                chunk["source_date"]
            ).dt.strftime("%Y-%m-%d")
        )

        mask = (
            (chunk["source_date"] >= start_date)
            & (chunk["source_date"] <= end_date)
        )

        chunk = chunk.loc[mask].copy()

        if chunk.empty:
            continue

        chunk = normalize_chunk(
            chunk,
            edge_type
        )

        total_rows += len(chunk)

        total_positive += int(
            chunk["target_fire_observed"].sum()
        )

        date_values.update(
            chunk["source_date"].unique()
        )

        # ----------------------------------------------------
        # Always write EXACTLY the same columns.
        # ----------------------------------------------------

        chunk.to_csv(
            output_file,
            mode="w" if first_write else "a",
            header=first_write,
            index=False,
        )

        first_write = False

    return {
        "rows": total_rows,
        "positives": total_positive,
        "dates": len(date_values),
    }


def create_experiment(
    experiment_name,
    base_edge_type,
    long_range_file=None,
    long_range_edge_type=None,
):
    """
    Create one final experiment dataset.

    Base spatial edges are always included.

    If long_range_file is provided, its rows are appended
    after being normalized to the exact same schema.
    """

    print("\n" + "=" * 80)
    print(f"CREATING {experiment_name}")
    print("=" * 80)

    for split_name in SPLITS:

        output_file = os.path.join(
            FINAL_DIR,
            f"{experiment_name}_{split_name}.csv"
        )

        if os.path.exists(output_file):
            os.remove(output_file)

        # ----------------------------------------------------
        # Base 8-neighbour edges
        # ----------------------------------------------------

        base_stats = process_input(
            BASE_FILE,
            output_file,
            base_edge_type,
            split_name,
            append=False,
        )

        total_rows = base_stats["rows"]
        total_positive = base_stats["positives"]
        total_dates = base_stats["dates"]

        # ----------------------------------------------------
        # Long-range edges
        # ----------------------------------------------------

        if long_range_file is not None:

            long_stats = process_input(
                long_range_file,
                output_file,
                long_range_edge_type,
                split_name,
                append=True,
            )

            total_rows += long_stats["rows"]
            total_positive += long_stats["positives"]

            total_dates = max(
                total_dates,
                long_stats["dates"]
            )

        negative = total_rows - total_positive

        print(f"\n{split_name.upper()}")
        print(f"Rows:       {total_rows:,}")
        print(f"Dates:      {total_dates:,}")
        print(f"Positives:  {total_positive:,}")
        print(f"Negatives:  {negative:,}")

        if total_rows > 0:
            print(
                f"Positive rate: "
                f"{total_positive / total_rows:.6f}"
            )

        # ----------------------------------------------------
        # Immediate schema check
        # ----------------------------------------------------

        header = pd.read_csv(
            output_file,
            nrows=0
        ).columns.tolist()

        if header != OUTPUT_COLUMNS:
            raise ValueError(
                f"Schema mismatch in {output_file}\n"
                f"Expected:\n{OUTPUT_COLUMNS}\n"
                f"Found:\n{header}"
            )

        print("Schema: PASS")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print("=" * 80)
    print("MODULE 2 - FINAL EXPERIMENT DATASET CREATION")
    print("=" * 80)

    print("\nProject root:")
    print(ROOT)

    print("\nFinal directory:")
    print(FINAL_DIR)

    print("\nCanonical columns:")
    for i, col in enumerate(OUTPUT_COLUMNS, start=1):
        print(f"{i:2d}. {col}")

    # --------------------------------------------------------
    # Experiment 1
    # --------------------------------------------------------

    create_experiment(
        experiment_name="experiment1",
        base_edge_type="spatial_8_neighbour",
    )

    # --------------------------------------------------------
    # Experiment 2
    # --------------------------------------------------------

    create_experiment(
        experiment_name="experiment2",
        base_edge_type="spatial_8_neighbour",
        long_range_file=WIND_FILE,
        long_range_edge_type="wind_long_range",
    )

    # --------------------------------------------------------
    # Experiment 3
    # --------------------------------------------------------

    create_experiment(
        experiment_name="experiment3",
        base_edge_type="spatial_8_neighbour",
        long_range_file=RANDOM_FILE,
        long_range_edge_type="random_long_range",
    )

    print("\n" + "=" * 80)
    print("FINAL EXPERIMENT DATASETS CREATED SUCCESSFULLY")
    print("=" * 80)