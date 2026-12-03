from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_FILE = Path(
    "data/processed/firms_snpp_with_grid.csv"
)

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR /
    "firms_snpp_8day_aggregated.csv"
)

WINDOW_DAYS = 8


# --------------------------------------------------
# Load FIRMS
# --------------------------------------------------

print("Loading FIRMS dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["acq_date"]
)

print("Rows:", len(df))


# --------------------------------------------------
# Create temporal windows
# --------------------------------------------------

# --------------------------------------------------
# Create complete temporal windows
# --------------------------------------------------

min_date = df["acq_date"].min()
max_date = df["acq_date"].max()

print(
    f"Date range: "
    f"{min_date.date()} → {max_date.date()}"
)

# --------------------------------------------------
# Create a complete continuous 8-day window table
#
# This is important:
# A window must exist even if there are ZERO
# FIRMS detections anywhere in the study region.
# --------------------------------------------------

total_days = (
    max_date - min_date
).days

num_windows = (
    total_days // WINDOW_DAYS
) + 1

windows = pd.DataFrame({
    "window_id": range(num_windows)
})

windows["window_start"] = (
    min_date
    + pd.to_timedelta(
        windows["window_id"] * WINDOW_DAYS,
        unit="D"
    )
)

windows["window_end"] = (
    windows["window_start"]
    + pd.Timedelta(days=WINDOW_DAYS - 1)
)

print(
    "Complete temporal windows:",
    len(windows)
)

print(
    "First window:",
    windows.iloc[0]["window_start"],
    "→",
    windows.iloc[0]["window_end"]
)

print(
    "Last window:",
    windows.iloc[-1]["window_start"],
    "→",
    windows.iloc[-1]["window_end"]
)

# Number of days since start
days_since_start = (
    df["acq_date"] - min_date
).dt.days

df["window_id"] = (
    days_since_start //
    WINDOW_DAYS
).astype(int)

df = df.merge(
    windows,
    on="window_id",
    how="left"
)

# --------------------------------------------------
# Aggregate detections
# --------------------------------------------------

aggregated = (
    df.groupby(
        [
            "cell_id",
            "window_id",
            "window_start",
            "window_end",
        ]
    )
    .agg(
        fire_count=("cell_id", "size"),
        mean_frp=("frp", "mean"),
        max_frp=("frp", "max"),
        day_detections=(
            "daynight",
            lambda x: (x == "D").sum()
        ),
        night_detections=(
            "daynight",
            lambda x: (x == "N").sum()
        ),
    )
    .reset_index()
)


# --------------------------------------------------
# Fire occurrence
# --------------------------------------------------

aggregated["fire_observed"] = (
    aggregated["fire_count"] > 0
).astype(int)


# --------------------------------------------------
# Save
# --------------------------------------------------

aggregated.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print()
print("=" * 55)
print("8-DAY FIRMS AGGREGATION COMPLETE")
print("=" * 55)

print("Rows:", len(aggregated))

print(
    "Unique cells:",
    aggregated["cell_id"].nunique()
)

print(
    "Unique windows:",
    aggregated["window_id"].nunique()
)

print(
    "Fire-positive observations:",
    aggregated["fire_observed"].sum()
)

print(
    "Fire-positive ratio:",
    aggregated["fire_observed"].mean()
)

print(
    "Output:",
    OUTPUT_FILE
)