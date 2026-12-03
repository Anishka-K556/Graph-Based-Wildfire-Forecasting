from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

INPUT_FILE = Path(
    "data/processed/cell_time_8day_dataset.csv"
)

OUTPUT_DIR = Path("data/processed")

OUTPUT_FILE = (
    OUTPUT_DIR /
    "forecasting_dataset.csv"
)


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

print("Loading cell-time dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=[
        "window_start",
        "window_end"
    ]
)

print("Rows:", len(df))


# --------------------------------------------------
# Sort chronologically for each cell
# --------------------------------------------------

df = df.sort_values(
    [
        "cell_id",
        "window_id"
    ]
).reset_index(drop=True)


# --------------------------------------------------
# Create historical features
# --------------------------------------------------

# Fire activity in the immediately previous window
df["previous_fire_count"] = (
    df.groupby("cell_id")["fire_count"]
      .shift(1)
)

# Whether there was a fire in the previous window
df["previous_fire_observed"] = (
    df.groupby("cell_id")["fire_observed"]
      .shift(1)
)

# Previous window FRP
df["previous_mean_frp"] = (
    df.groupby("cell_id")["mean_frp"]
      .shift(1)
)

df["previous_max_frp"] = (
    df.groupby("cell_id")["max_frp"]
      .shift(1)
)


# --------------------------------------------------
# Target
# --------------------------------------------------

# Current window fire becomes the future target
df["target_fire"] = (
    df["fire_observed"]
)


# --------------------------------------------------
# Remove first window for every cell
# --------------------------------------------------

df = df[
    df["previous_fire_count"].notna()
].copy()


# --------------------------------------------------
# Fill historical feature values
# --------------------------------------------------

historical_features = [
    "previous_fire_count",
    "previous_fire_observed",
    "previous_mean_frp",
    "previous_max_frp",
]

df[historical_features] = (
    df[historical_features]
    .fillna(0)
)


# --------------------------------------------------
# Select ML columns
# --------------------------------------------------

output_columns = [
    "cell_id",
    "window_id",
    "window_start",
    "window_end",

    # Historical features
    "previous_fire_count",
    "previous_fire_observed",
    "previous_mean_frp",
    "previous_max_frp",

    # Target
    "target_fire",
]

forecast_df = df[output_columns]


# --------------------------------------------------
# Save
# --------------------------------------------------

forecast_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print()
print("=" * 55)
print("FORECASTING DATASET CREATED")
print("=" * 55)

print(
    "Rows:",
    len(forecast_df)
)

print(
    "Cells:",
    forecast_df["cell_id"].nunique()
)

print(
    "Windows:",
    forecast_df["window_id"].nunique()
)

print(
    "Positive targets:",
    forecast_df["target_fire"].sum()
)

print(
    "Negative targets:",
    (
        forecast_df["target_fire"] == 0
    ).sum()
)

print(
    "Positive ratio:",
    forecast_df["target_fire"].mean()
)

print(
    "Output:",
    OUTPUT_FILE
)