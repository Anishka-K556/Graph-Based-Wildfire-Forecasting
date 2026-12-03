from pathlib import Path
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

FIRMS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cell_time_8day_dataset.csv"
)

ERA5_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "era5"
    / "era5_8day_features.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "firms_era5_cell_time_8day_dataset.csv"
)


# ============================================================
# Configuration
# ============================================================

KEYS = ["window_id", "cell_id"]

FIRMS_COLUMNS = [
    "cell_id",
    "window_id",
    "window_start",
    "window_end",
    "fire_count",
    "mean_frp",
    "max_frp",
    "day_detections",
    "night_detections",
    "fire_observed",
]

ERA5_COLUMNS = [
    "window_id",
    "cell_id",
    "t2m_mean",
    "t2m_max",
    "t2m_min",
    "d2m_mean",
    "u10_mean",
    "v10_mean",
    "tp_sum",
    "swvl1_mean",
]


# ============================================================
# Check files
# ============================================================

print("=" * 70)
print("CHECKING INPUT FILES")
print("=" * 70)

if not FIRMS_FILE.exists():
    raise FileNotFoundError(f"FIRMS file not found:\n{FIRMS_FILE}")

if not ERA5_FILE.exists():
    raise FileNotFoundError(f"ERA5 file not found:\n{ERA5_FILE}")

print("FIRMS:", FIRMS_FILE)
print("ERA5  :", ERA5_FILE)


# ============================================================
# Load FIRMS
# ============================================================

print("\n" + "=" * 70)
print("LOADING FIRMS")
print("=" * 70)

firms = pd.read_csv(
    FIRMS_FILE,
    usecols=FIRMS_COLUMNS
)

print("FIRMS shape:", firms.shape)


# ============================================================
# Load ERA5
# ============================================================

print("\n" + "=" * 70)
print("LOADING ERA5")
print("=" * 70)

era5 = pd.read_csv(
    ERA5_FILE,
    usecols=ERA5_COLUMNS
)

print("ERA5 shape:", era5.shape)


# ============================================================
# Basic validation
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING INPUT DATASETS")
print("=" * 70)

EXPECTED_ROWS = 503 * 14300

print("Expected rows:", EXPECTED_ROWS)
print("FIRMS rows   :", len(firms))
print("ERA5 rows    :", len(era5))

if len(firms) != EXPECTED_ROWS:
    raise ValueError(
        f"Unexpected FIRMS row count: {len(firms)}"
    )

if len(era5) != EXPECTED_ROWS:
    raise ValueError(
        f"Unexpected ERA5 row count: {len(era5)}"
    )


# ============================================================
# Validate key uniqueness
# ============================================================

print("\nChecking FIRMS key uniqueness...")

firms_duplicates = firms.duplicated(
    subset=KEYS
).sum()

print("FIRMS duplicate keys:", firms_duplicates)

if firms_duplicates != 0:
    raise ValueError(
        "FIRMS contains duplicate (window_id, cell_id) keys."
    )


print("\nChecking ERA5 key uniqueness...")

era5_duplicates = era5.duplicated(
    subset=KEYS
).sum()

print("ERA5 duplicate keys:", era5_duplicates)

if era5_duplicates != 0:
    raise ValueError(
        "ERA5 contains duplicate (window_id, cell_id) keys."
    )


# ============================================================
# Validate window/cell coverage
# ============================================================

print("\nChecking window coverage...")

firms_windows = sorted(firms["window_id"].unique())
era5_windows = sorted(era5["window_id"].unique())

print("FIRMS windows:", len(firms_windows))
print("ERA5 windows :", len(era5_windows))

if firms_windows != era5_windows:
    raise ValueError(
        "FIRMS and ERA5 do not contain identical window IDs."
    )

print("Window IDs match.")


print("\nChecking cell coverage...")

firms_cells = sorted(firms["cell_id"].unique())
era5_cells = sorted(era5["cell_id"].unique())

print("FIRMS cells:", len(firms_cells))
print("ERA5 cells :", len(era5_cells))

if firms_cells != era5_cells:
    raise ValueError(
        "FIRMS and ERA5 do not contain identical cell IDs."
    )

print("Cell IDs match.")


# ============================================================
# Check ERA5 NaNs
# ============================================================

print("\nChecking ERA5 NaNs...")

era5_feature_columns = [
    "t2m_mean",
    "t2m_max",
    "t2m_min",
    "d2m_mean",
    "u10_mean",
    "v10_mean",
    "tp_sum",
    "swvl1_mean",
]

era5_nan_counts = era5[era5_feature_columns].isna().sum()

print(era5_nan_counts)

if era5_nan_counts.sum() != 0:
    raise ValueError(
        "ERA5 contains NaNs. Do not merge until this is resolved."
    )


# ============================================================
# Merge
# ============================================================

print("\n" + "=" * 70)
print("MERGING FIRMS + ERA5")
print("=" * 70)

# Drop ERA5 window metadata because FIRMS already contains it.
era5_merge = era5[
    KEYS + era5_feature_columns
]

combined = firms.merge(
    era5_merge,
    on=KEYS,
    how="left",
    validate="one_to_one",
)


# ============================================================
# Validate merge
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING MERGED DATASET")
print("=" * 70)

print("Combined shape:", combined.shape)

if len(combined) != EXPECTED_ROWS:
    raise ValueError(
        f"Row count changed after merge: {len(combined)}"
    )

combined_duplicates = combined.duplicated(
    subset=KEYS
).sum()

print("Duplicate keys:", combined_duplicates)

if combined_duplicates != 0:
    raise ValueError(
        "Merged dataset contains duplicate keys."
    )


# Check ERA5 columns after merge
print("\nCombined ERA5 NaNs:")

combined_nan_counts = combined[
    era5_feature_columns
].isna().sum()

print(combined_nan_counts)

if combined_nan_counts.sum() != 0:
    raise ValueError(
        "Merged dataset contains ERA5 NaNs."
    )


# ============================================================
# Final column check
# ============================================================

expected_columns = FIRMS_COLUMNS + era5_feature_columns

print("\nCombined columns:")
print(list(combined.columns))

if list(combined.columns) != expected_columns:
    raise ValueError(
        "Combined column structure is not as expected."
    )


# ============================================================
# Save
# ============================================================

print("\n" + "=" * 70)
print("SAVING COMBINED DATASET")
print("=" * 70)

combined.to_csv(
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
# Final summary
# ============================================================

print("\n" + "=" * 70)
print("FIRMS + ERA5 OVERLAY COMPLETE")
print("=" * 70)

print("Rows   :", len(combined))
print("Windows:", combined["window_id"].nunique())
print("Cells  :", combined["cell_id"].nunique())
print("NaNs   :", combined.isna().sum().sum())

print("\nFinal feature columns:")
for col in expected_columns:
    print("  ", col)