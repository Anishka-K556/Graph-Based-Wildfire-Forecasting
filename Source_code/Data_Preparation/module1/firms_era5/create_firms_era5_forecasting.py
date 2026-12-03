from pathlib import Path
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "firms_era5_cell_time_8day_dataset.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "firms_era5_forecasting_dataset.csv"
)


# ============================================================
# Configuration
# ============================================================

KEY_COLUMNS = [
    "cell_id",
    "window_id",
]

FIRMS_INPUT_COLUMNS = [
    "fire_count",
    "fire_observed",
    "mean_frp",
    "max_frp",
]

ERA5_INPUT_COLUMNS = [
    "t2m_mean",
    "t2m_max",
    "t2m_min",
    "d2m_mean",
    "u10_mean",
    "v10_mean",
    "tp_sum",
    "swvl1_mean",
]

TARGET_COLUMN = "fire_observed"

ALL_REQUIRED_COLUMNS = (
    KEY_COLUMNS
    + ["window_start", "window_end"]
    + FIRMS_INPUT_COLUMNS
    + ERA5_INPUT_COLUMNS
)


# ============================================================
# Expected dataset dimensions
# ============================================================

EXPECTED_CELLS = 14_300
EXPECTED_COMPLETE_WINDOWS = 503
EXPECTED_FORECAST_WINDOWS = 502

EXPECTED_COMPLETE_ROWS = (
    EXPECTED_CELLS * EXPECTED_COMPLETE_WINDOWS
)

EXPECTED_FORECAST_ROWS = (
    EXPECTED_CELLS * EXPECTED_FORECAST_WINDOWS
)


# ============================================================
# Check input
# ============================================================

print("=" * 70)
print("CHECKING INPUT")
print("=" * 70)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}"
    )

print("Input:")
print(INPUT_FILE)

print(
    f"Input size: "
    f"{INPUT_FILE.stat().st_size / (1024**3):.2f} GB"
)


# ============================================================
# Load combined dataset
# ============================================================

print("\n" + "=" * 70)
print("LOADING FIRMS + ERA5 DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("Shape:", df.shape)


# ============================================================
# Validate complete panel
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING COMPLETE PANEL")
print("=" * 70)

if len(df) != EXPECTED_COMPLETE_ROWS:
    raise ValueError(
        f"Unexpected row count.\n"
        f"Expected: {EXPECTED_COMPLETE_ROWS}\n"
        f"Found:    {len(df)}"
    )

print("Rows:", len(df))

num_windows = df["window_id"].nunique()
num_cells = df["cell_id"].nunique()

print("Windows:", num_windows)
print("Cells:", num_cells)

if num_windows != EXPECTED_COMPLETE_WINDOWS:
    raise ValueError(
        f"Expected {EXPECTED_COMPLETE_WINDOWS} windows, "
        f"found {num_windows}"
    )

if num_cells != EXPECTED_CELLS:
    raise ValueError(
        f"Expected {EXPECTED_CELLS} cells, "
        f"found {num_cells}"
    )


# ============================================================
# Validate columns
# ============================================================

print("\nChecking required columns...")

missing_columns = [
    col
    for col in ALL_REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("All required columns present.")


# ============================================================
# Validate key uniqueness
# ============================================================

print("\nChecking key uniqueness...")

duplicates = df.duplicated(
    subset=KEY_COLUMNS
).sum()

print("Duplicate (cell_id, window_id) rows:", duplicates)

if duplicates != 0:
    raise ValueError(
        "Duplicate cell/window combinations detected."
    )


# ============================================================
# Sort chronologically
# ============================================================

print("\nSorting by window_id and cell_id...")

df = df.sort_values(
    ["window_id", "cell_id"]
).reset_index(drop=True)


# ============================================================
# Verify window sequence
# ============================================================

window_ids = sorted(
    df["window_id"].unique()
)

expected_window_ids = list(
    range(EXPECTED_COMPLETE_WINDOWS)
)

if window_ids != expected_window_ids:
    raise ValueError(
        "Window IDs are not the expected sequence "
        "0 through 502."
    )

print("Window sequence verified: 0 → 502")


# ============================================================
# Create next-window target
# ============================================================

print("\n" + "=" * 70)
print("CREATING TEMPORAL FORECASTING PAIRS")
print("=" * 70)

print(
    "Current window features → next window target"
)

# The target for window t is fire_observed from window t+1.
#
# Therefore:
#
#   window 0 → target from window 1
#   window 1 → target from window 2
#   ...
#   window 501 → target from window 502
#
# Window 502 has no future target and is therefore excluded.

target_lookup = df[
    [
        "cell_id",
        "window_id",
        "fire_observed",
    ]
].copy()

target_lookup["window_id"] = (
    target_lookup["window_id"] - 1
)

target_lookup = target_lookup.rename(
    columns={
        "fire_observed": "target_fire"
    }
)


# ============================================================
# Keep only input windows 0 → 501
# ============================================================

forecast_df = df[
    df["window_id"] < EXPECTED_FORECAST_WINDOWS
].copy()

print(
    "Input windows retained:",
    forecast_df["window_id"].min(),
    "→",
    forecast_df["window_id"].max()
)


# ============================================================
# Merge next-window target
# ============================================================

print("\nAttaching next-window target...")

forecast_df = forecast_df.merge(
    target_lookup,
    on=["cell_id", "window_id"],
    how="left",
    validate="one_to_one",
)


# ============================================================
# Validate forecasting row count
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING FORECASTING DATASET")
print("=" * 70)

print("Rows:", len(forecast_df))
print("Expected:", EXPECTED_FORECAST_ROWS)

if len(forecast_df) != EXPECTED_FORECAST_ROWS:
    raise ValueError(
        f"Unexpected forecasting row count.\n"
        f"Expected: {EXPECTED_FORECAST_ROWS}\n"
        f"Found:    {len(forecast_df)}"
    )


# ============================================================
# Validate target
# ============================================================

target_nan_count = forecast_df["target_fire"].isna().sum()

print("Target NaNs:", target_nan_count)

if target_nan_count != 0:
    raise ValueError(
        "Some forecasting rows do not have a next-window target."
    )


# ============================================================
# Validate target values
# ============================================================

unique_target_values = sorted(
    forecast_df["target_fire"].unique()
)

print("Target unique values:", unique_target_values)

if not set(unique_target_values).issubset({0, 1}):
    raise ValueError(
        "target_fire contains values other than 0 and 1."
    )


# ============================================================
# Rename FIRMS input features
# ============================================================

print("\nRenaming FIRMS input features...")

forecast_df = forecast_df.rename(
    columns={
        "fire_count": "previous_fire_count",
        "fire_observed": "previous_fire_observed",
        "mean_frp": "previous_mean_frp",
        "max_frp": "previous_max_frp",
    }
)


# ============================================================
# Define final columns
# ============================================================

FINAL_COLUMNS = [
    "cell_id",
    "window_id",
    "window_start",
    "window_end",

    # FIRMS input features
    "previous_fire_count",
    "previous_fire_observed",
    "previous_mean_frp",
    "previous_max_frp",

    # ERA5 input features
    "t2m_mean",
    "t2m_max",
    "t2m_min",
    "d2m_mean",
    "u10_mean",
    "v10_mean",
    "tp_sum",
    "swvl1_mean",

    # Next-window target
    "target_fire",
]


# ============================================================
# Check final columns
# ============================================================

missing_final_columns = [
    col
    for col in FINAL_COLUMNS
    if col not in forecast_df.columns
]

if missing_final_columns:
    raise ValueError(
        f"Missing final columns: {missing_final_columns}"
    )

forecast_df = forecast_df[FINAL_COLUMNS]


# ============================================================
# Validate model inputs
# ============================================================

MODEL_FEATURES = [
    "previous_fire_count",
    "previous_fire_observed",
    "previous_mean_frp",
    "previous_max_frp",
    "t2m_mean",
    "t2m_max",
    "t2m_min",
    "d2m_mean",
    "u10_mean",
    "v10_mean",
    "tp_sum",
    "swvl1_mean",
]

print("\n" + "=" * 70)
print("CHECKING MODEL FEATURES")
print("=" * 70)

print("Number of model input features:", len(MODEL_FEATURES))

for i, feature in enumerate(MODEL_FEATURES, start=1):
    print(f"{i:2d}. {feature}")

if len(MODEL_FEATURES) != 12:
    raise ValueError(
        "Expected exactly 12 model input features."
    )


# ============================================================
# Check NaNs in model inputs
# ============================================================

print("\nChecking model-input NaNs...")

input_nan_counts = forecast_df[
    MODEL_FEATURES
].isna().sum()

print(input_nan_counts)

if input_nan_counts.sum() != 0:
    raise ValueError(
        "Model input features contain NaNs."
    )


# ============================================================
# Check duplicate keys after forecasting construction
# ============================================================

forecast_duplicates = forecast_df.duplicated(
    subset=["cell_id", "window_id"]
).sum()

print(
    "\nForecasting duplicate keys:",
    forecast_duplicates
)

if forecast_duplicates != 0:
    raise ValueError(
        "Duplicate cell/window combinations in forecasting dataset."
    )


# ============================================================
# Final dimensions
# ============================================================

print("\n" + "=" * 70)
print("FINAL FORECASTING DATASET")
print("=" * 70)

print("Rows:", len(forecast_df))
print(
    "Windows:",
    forecast_df["window_id"].nunique()
)
print(
    "Cells:",
    forecast_df["cell_id"].nunique()
)
print("Columns:", len(forecast_df.columns))

print(
    "Window range:",
    forecast_df["window_id"].min(),
    "→",
    forecast_df["window_id"].max()
)

print(
    "Target positive:",
    int(forecast_df["target_fire"].sum())
)

print(
    "Target negative:",
    int(
        (forecast_df["target_fire"] == 0).sum()
    )
)

print(
    "Target positive ratio:",
    forecast_df["target_fire"].mean()
)


# ============================================================
# Save
# ============================================================

print("\n" + "=" * 70)
print("SAVING FORECASTING DATASET")
print("=" * 70)

forecast_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Saved to:")
print(OUTPUT_FILE)

print(
    f"File size: "
    f"{OUTPUT_FILE.stat().st_size / (1024**3):.2f} GB"
)


# ============================================================
# Final success message
# ============================================================

print("\n" + "=" * 70)
print("FORECASTING DATASET CREATED SUCCESSFULLY")
print("=" * 70)

print(
    "Current window t → next window t+1 target"
)

print(
    "Rows:",
    len(forecast_df)
)

print(
    "Input features:",
    len(MODEL_FEATURES)
)

print(
    "Target:",
    "target_fire"
)

print(
    "NaNs:",
    forecast_df.isna().sum().sum()
)