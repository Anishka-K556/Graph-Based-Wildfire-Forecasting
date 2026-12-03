from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

GRID_FILE = Path(
    "data/processed/spatial_grid.csv"
)

FIRE_FILE = Path(
    "data/processed/firms_snpp_8day_aggregated.csv"
)

OUTPUT_DIR = Path("data/processed")

OUTPUT_FILE = (
    OUTPUT_DIR /
    "cell_time_8day_dataset.csv"
)


# --------------------------------------------------
# Load grid
# --------------------------------------------------

print("Loading spatial grid...")

grid = pd.read_csv(GRID_FILE)

cell_ids = grid["cell_id"].unique()

print(
    "Total spatial cells:",
    len(cell_ids)
)


# --------------------------------------------------
# Load fire aggregation
# --------------------------------------------------

print("Loading aggregated FIRMS...")

fire = pd.read_csv(
    FIRE_FILE,
    parse_dates=[
        "window_start",
        "window_end"
    ]
)

print(
    "Fire aggregation rows:",
    len(fire)
)


# --------------------------------------------------
# Create complete temporal window list
# --------------------------------------------------

WINDOW_DAYS = 8

MIN_DATE = pd.Timestamp("2015-01-01")
MAX_DATE = pd.Timestamp("2025-12-31")

total_days = (
    MAX_DATE - MIN_DATE
).days

num_windows = (
    total_days // WINDOW_DAYS
) + 1

windows = pd.DataFrame({
    "window_id": range(num_windows)
})

windows["window_start"] = (
    MIN_DATE
    + pd.to_timedelta(
        windows["window_id"] * WINDOW_DAYS,
        unit="D"
    )
)

windows["window_end"] = (
    windows["window_start"]
    + pd.Timedelta(days=WINDOW_DAYS - 1)
)

# Do not allow the final window to extend beyond
# the study period.

windows["window_end"] = windows[
    "window_end"
].clip(
    upper=MAX_DATE
)

print(
    "Number of temporal windows:",
    len(windows)
)

print(
    "First window:",
    windows.iloc[0]["window_start"],
    "→",
    windows.iloc[0]["window_end"]
)

print(
    "Window around known gap:"
)

print(
    windows[
        (windows["window_id"] >= 343)
        &
        (windows["window_id"] <= 349)
    ].to_string(index=False)
)

print(
    "Last window:",
    windows.iloc[-1]["window_start"],
    "→",
    windows.iloc[-1]["window_end"]
)

# --------------------------------------------------
# Create cell × window combinations
# --------------------------------------------------

print("Creating complete cell × time table...")

cell_df = pd.DataFrame({
    "cell_id": cell_ids
})

cell_df["key"] = 1
windows["key"] = 1

cell_time = cell_df.merge(
    windows,
    on="key"
).drop(columns="key")


print(
    "Total cell-time rows:",
    len(cell_time)
)


# --------------------------------------------------
# Merge fire observations
# --------------------------------------------------

cell_time = cell_time.merge(
    fire[
        [
            "cell_id",
            "window_id",
            "fire_count",
            "mean_frp",
            "max_frp",
            "day_detections",
            "night_detections",
            "fire_observed",
        ]
    ],
    on=[
        "cell_id",
        "window_id"
    ],
    how="left"
)


# --------------------------------------------------
# Fill zero-fire periods
# --------------------------------------------------

zero_columns = [
    "fire_count",
    "mean_frp",
    "max_frp",
    "day_detections",
    "night_detections",
    "fire_observed",
]

cell_time[zero_columns] = (
    cell_time[zero_columns]
    .fillna(0)
)


cell_time["fire_observed"] = (
    cell_time["fire_observed"]
    .astype(int)
)


# --------------------------------------------------
# Sort
# --------------------------------------------------

cell_time = cell_time.sort_values(
    [
        "window_id",
        "cell_id"
    ]
).reset_index(drop=True)

# --------------------------------------------------
# Validation
# --------------------------------------------------

EXPECTED_CELLS = 14300
EXPECTED_WINDOWS = 503
EXPECTED_ROWS = (
    EXPECTED_CELLS * EXPECTED_WINDOWS
)

assert cell_time["cell_id"].nunique() == EXPECTED_CELLS

assert cell_time["window_id"].nunique() == EXPECTED_WINDOWS

assert cell_time["window_id"].tolist()[
    ::EXPECTED_CELLS
] == list(range(EXPECTED_WINDOWS))

# --------------------------------------------------
# Save
# --------------------------------------------------

cell_time.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print()
print("=" * 55)
print("COMPLETE CELL-TIME DATASET CREATED")
print("=" * 55)

print(
    "Rows:",
    len(cell_time)
)

print(
    "Cells:",
    cell_time["cell_id"].nunique()
)

print(
    "Windows:",
    cell_time["window_id"].nunique()
)

print(
    "Positive:",
    cell_time["fire_observed"].sum()
)

print(
    "Negative:",
    (cell_time["fire_observed"] == 0).sum()
)

print(
    "Positive ratio:",
    cell_time["fire_observed"].mean()
)

print(
    "Output:",
    OUTPUT_FILE
)