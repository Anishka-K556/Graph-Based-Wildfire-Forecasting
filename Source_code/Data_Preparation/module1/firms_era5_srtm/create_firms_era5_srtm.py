"""
FIRMS + ERA5 + SRTM -> GNN TENSOR GENERATION

Builds the FIRMS + ERA5 + SRTM experiment by taking the already
verified FIRMS + ERA5 tensors and appending static SRTM terrain
features.

SRTM model features:
    mean_elevation
    min_elevation
    max_elevation
    std_elevation
    elevation_range
    srtm_available

Final feature count:
    12 FIRMS + ERA5 + 6 SRTM = 18

Important:
- Existing FIRMS + ERA5 tensors are not modified.
- Existing temporal ordering is preserved.
- Existing train/validation/test split is preserved.
- SRTM is static per cell and repeated across all windows.
- Missing SRTM elevation/statistics are imputed as 0 only in the tensor.
- srtm_available is an explicit validity mask.
- valid_pixel_count and land_fraction are retained for QC only and are
  NOT model features.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

BASE_TENSOR_DIR = (
    PROJECT_ROOT / "data" / "processed" / "gnn_firms_era5"
)

SRTM_QC_FILE = (
    PROJECT_ROOT / "data" / "processed" / "srtm"
    / "srtm_grid_qc.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "gnn_firms_era5_srtm"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CELLS = 14300
EXPECTED_BASE_FEATURES = 12
EXPECTED_SRTM_FEATURES = 6
EXPECTED_FINAL_FEATURES = 18

SRTM_IMPUTATION_VALUE = 0.0

EXPECTED_SPLITS = {
    "train": 319,
    "validation": 91,
    "test": 92,
}


# ============================================================
# FEATURE NAMES
# ============================================================

BASE_FEATURE_NAMES = [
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

SRTM_FEATURE_NAMES = [
    "mean_elevation",
    "min_elevation",
    "max_elevation",
    "std_elevation",
    "elevation_range",
    "srtm_available",
]

FINAL_FEATURE_NAMES = BASE_FEATURE_NAMES + SRTM_FEATURE_NAMES


# ============================================================
# START
# ============================================================

print("=" * 70)
print("FIRMS + ERA5 + SRTM -> GNN TENSOR GENERATION")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nExisting FIRMS + ERA5 tensors:")
print(BASE_TENSOR_DIR)

print("\nSRTM QC:")
print(SRTM_QC_FILE)

print("\nOutput:")
print(OUTPUT_DIR)


# ============================================================
# 1. CHECK INPUT FILES
# ============================================================

print("\n" + "=" * 70)
print("1. CHECKING INPUT FILES")
print("=" * 70)

required_base_files = [
    BASE_TENSOR_DIR / "X_train.pt",
    BASE_TENSOR_DIR / "X_validation.pt",
    BASE_TENSOR_DIR / "X_test.pt",
    BASE_TENSOR_DIR / "y_train.pt",
    BASE_TENSOR_DIR / "y_validation.pt",
    BASE_TENSOR_DIR / "y_test.pt",
]

for path in required_base_files:
    if not path.exists():
        raise FileNotFoundError(
            f"\nRequired FIRMS + ERA5 tensor not found:\n{path}"
        )

if not SRTM_QC_FILE.exists():
    raise FileNotFoundError(
        f"\nSRTM QC file not found:\n{SRTM_QC_FILE}"
    )

print("All required files found.")


# ============================================================
# 2. LOAD AND VERIFY SRTM QC
# ============================================================

print("\n" + "=" * 70)
print("2. LOADING AND VERIFYING SRTM QC")
print("=" * 70)

srtm = pd.read_csv(SRTM_QC_FILE)

print(f"SRTM rows: {len(srtm):,}")

required_srtm_columns = [
    "cell_id",
    "mean_elevation",
    "min_elevation",
    "max_elevation",
    "std_elevation",
    "elevation_range",
    "srtm_available",
    "land_ocean_class",
]

missing_columns = [
    col for col in required_srtm_columns
    if col not in srtm.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required SRTM columns: {missing_columns}"
    )

if len(srtm) != EXPECTED_CELLS:
    raise ValueError(
        f"Expected {EXPECTED_CELLS} SRTM cells, "
        f"found {len(srtm)}."
    )

if srtm["cell_id"].duplicated().any():
    raise ValueError("Duplicate cell IDs found in SRTM QC.")

expected_cell_ids = np.arange(EXPECTED_CELLS)
actual_cell_ids = srtm["cell_id"].to_numpy()

if not np.array_equal(actual_cell_ids, expected_cell_ids):
    raise ValueError(
        "SRTM cell ordering is not exactly 0..14299."
    )

print("SRTM cell ordering: PASS")
print("Cell IDs: 0 ... 14299")


# ============================================================
# 3. VERIFY SRTM AVAILABILITY
# ============================================================

print("\n" + "=" * 70)
print("3. VERIFYING SRTM AVAILABILITY")
print("=" * 70)

srtm["srtm_available"] = srtm["srtm_available"].astype(bool)

available_count = int(srtm["srtm_available"].sum())
unavailable_count = int((~srtm["srtm_available"]).sum())

print(f"SRTM available cells:   {available_count:,}")
print(f"SRTM unavailable cells: {unavailable_count:,}")

if available_count != 13150:
    raise ValueError(
        f"Expected 13,150 available cells, "
        f"found {available_count}."
    )

if unavailable_count != 1150:
    raise ValueError(
        f"Expected 1,150 unavailable cells, "
        f"found {unavailable_count}."
    )

print("SRTM availability counts: PASS")


# ============================================================
# 4. PREPARE SIX SRTM FEATURES
# ============================================================

print("\n" + "=" * 70)
print("4. PREPARING SRTM FEATURES")
print("=" * 70)

numeric_srtm_columns = [
    "mean_elevation",
    "min_elevation",
    "max_elevation",
    "std_elevation",
    "elevation_range",
]

for col in numeric_srtm_columns:
    srtm[col] = pd.to_numeric(srtm[col], errors="coerce")

availability = srtm["srtm_available"].to_numpy()

# Every available cell must have all five terrain statistics.
for col in numeric_srtm_columns:
    if srtm.loc[availability, col].isna().any():
        raise ValueError(
            f"SRTM-available cells contain missing values "
            f"in {col}."
        )

# Unavailable cells should not have terrain statistics in the QC table.
for col in numeric_srtm_columns:
    if srtm.loc[~availability, col].notna().any():
        raise ValueError(
            f"SRTM-unavailable cells contain values in {col}."
        )

print("SRTM terrain-statistic missingness: PASS")


# ------------------------------------------------------------
# Verify elevation_range
# ------------------------------------------------------------

calculated_range = (
    srtm["max_elevation"] - srtm["min_elevation"]
)

available_range_match = np.allclose(
    srtm.loc[availability, "elevation_range"].to_numpy(),
    calculated_range.loc[availability].to_numpy(),
    rtol=1e-6,
    atol=1e-6,
)

if not available_range_match:
    raise ValueError(
        "elevation_range does not match "
        "max_elevation - min_elevation."
    )

print("Elevation range calculation: PASS")


# ------------------------------------------------------------
# Build static SRTM matrix
# ------------------------------------------------------------

srtm_arrays = []

for col in numeric_srtm_columns:
    values = (
        srtm[col]
        .fillna(SRTM_IMPUTATION_VALUE)
        .astype(np.float32)
        .to_numpy()
    )
    srtm_arrays.append(values)

availability_float = availability.astype(np.float32)

srtm_arrays.append(availability_float)

srtm_features = np.column_stack(srtm_arrays).astype(np.float32)

if srtm_features.shape != (
    EXPECTED_CELLS,
    EXPECTED_SRTM_FEATURES,
):
    raise ValueError(
        f"Unexpected SRTM feature shape: "
        f"{srtm_features.shape}"
    )

if not np.isfinite(srtm_features).all():
    raise ValueError(
        "SRTM feature matrix contains NaN or Inf."
    )

print(
    f"Static SRTM feature matrix: "
    f"{srtm_features.shape}"
)

print("\nSRTM feature order:")
for i, name in enumerate(SRTM_FEATURE_NAMES):
    print(f"  {i}: {name}")


# ============================================================
# 5. LOAD EXISTING FIRMS + ERA5 TENSORS
# ============================================================

print("\n" + "=" * 70)
print("5. LOADING EXISTING FIRMS + ERA5 TENSORS")
print("=" * 70)

X_train_base = torch.load(
    BASE_TENSOR_DIR / "X_train.pt",
    weights_only=False,
)

X_val_base = torch.load(
    BASE_TENSOR_DIR / "X_validation.pt",
    weights_only=False,
)

X_test_base = torch.load(
    BASE_TENSOR_DIR / "X_test.pt",
    weights_only=False,
)

Y_train = torch.load(
    BASE_TENSOR_DIR / "y_train.pt",
    weights_only=False,
)

Y_val = torch.load(
    BASE_TENSOR_DIR / "y_validation.pt",
    weights_only=False,
)

Y_test = torch.load(
    BASE_TENSOR_DIR / "y_test.pt",
    weights_only=False,
)

print(f"X_train:      {tuple(X_train_base.shape)}")
print(f"X_validation: {tuple(X_val_base.shape)}")
print(f"X_test:       {tuple(X_test_base.shape)}")
print(f"Y_train:      {tuple(Y_train.shape)}")
print(f"Y_validation: {tuple(Y_val.shape)}")
print(f"Y_test:       {tuple(Y_test.shape)}")


# ============================================================
# 6. VERIFY BASE TENSORS
# ============================================================

print("\n" + "=" * 70)
print("6. VERIFYING EXISTING TENSORS")
print("=" * 70)

expected_base_shapes = {
    "X_train": (
        EXPECTED_SPLITS["train"],
        EXPECTED_CELLS,
        EXPECTED_BASE_FEATURES,
    ),
    "X_validation": (
        EXPECTED_SPLITS["validation"],
        EXPECTED_CELLS,
        EXPECTED_BASE_FEATURES,
    ),
    "X_test": (
        EXPECTED_SPLITS["test"],
        EXPECTED_CELLS,
        EXPECTED_BASE_FEATURES,
    ),
}

actual_base_shapes = {
    "X_train": tuple(X_train_base.shape),
    "X_validation": tuple(X_val_base.shape),
    "X_test": tuple(X_test_base.shape),
}

for name, expected in expected_base_shapes.items():
    actual = actual_base_shapes[name]

    if actual != expected:
        raise ValueError(
            f"{name}: expected {expected}, found {actual}."
        )

    print(f"{name}: {actual} -> PASS")


expected_target_shapes = {
    "Y_train": (
        EXPECTED_SPLITS["train"],
        EXPECTED_CELLS,
    ),
    "Y_validation": (
        EXPECTED_SPLITS["validation"],
        EXPECTED_CELLS,
    ),
    "Y_test": (
        EXPECTED_SPLITS["test"],
        EXPECTED_CELLS,
    ),
}

actual_target_shapes = {
    "Y_train": tuple(Y_train.shape),
    "Y_validation": tuple(Y_val.shape),
    "Y_test": tuple(Y_test.shape),
}

for name, expected in expected_target_shapes.items():
    actual = actual_target_shapes[name]

    if actual != expected:
        raise ValueError(
            f"{name}: expected {expected}, found {actual}."
        )

    print(f"{name}: {actual} -> PASS")


for name, tensor in [
    ("X_train", X_train_base),
    ("X_validation", X_val_base),
    ("X_test", X_test_base),
]:
    if not torch.isfinite(tensor).all():
        raise ValueError(
            f"{name} contains NaN or Inf."
        )

print("Base tensor finite-value checks: PASS")


# ============================================================
# 7. AUGMENT TENSORS
# ============================================================

print("\n" + "=" * 70)
print("7. ADDING SIX SRTM FEATURES")
print("=" * 70)


def augment_tensor(X_base, split_name):
    """
    Input:
        [windows, 14300, 12]

    Output:
        [windows, 14300, 18]
    """

    print("\n" + "-" * 70)
    print(f"AUGMENTING {split_name.upper()}")
    print("-" * 70)

    num_windows, num_cells, num_features = X_base.shape

    if num_cells != EXPECTED_CELLS:
        raise ValueError(
            f"{split_name}: expected {EXPECTED_CELLS} cells, "
            f"found {num_cells}."
        )

    if num_features != EXPECTED_BASE_FEATURES:
        raise ValueError(
            f"{split_name}: expected {EXPECTED_BASE_FEATURES} "
            f"base features, found {num_features}."
        )

    # Convert static SRTM features to a tensor and repeat across time.
    srtm_tensor = torch.tensor(
        srtm_features,
        dtype=torch.float32,
    )

    srtm_tensor = (
        srtm_tensor
        .unsqueeze(0)
        .repeat(num_windows, 1, 1)
    )

    print(
        f"Base tensor: {tuple(X_base.shape)}"
    )
    print(
        f"Repeated SRTM tensor: {tuple(srtm_tensor.shape)}"
    )

    X_new = torch.cat(
        [
            X_base.float(),
            srtm_tensor,
        ],
        dim=2,
    )

    expected_shape = (
        num_windows,
        EXPECTED_CELLS,
        EXPECTED_FINAL_FEATURES,
    )

    if tuple(X_new.shape) != expected_shape:
        raise ValueError(
            f"{split_name}: expected {expected_shape}, "
            f"got {tuple(X_new.shape)}."
        )

    if not torch.isfinite(X_new).all():
        raise ValueError(
            f"{split_name}: augmented tensor contains NaN or Inf."
        )

    # Feature index 17 is srtm_available.
    mask = X_new[:, :, 17]
    mask_values = set(torch.unique(mask).tolist())

    if mask_values != {0.0, 1.0}:
        raise ValueError(
            f"{split_name}: unexpected SRTM mask values "
            f"{mask_values}."
        )

    # Terrain feature indices 12:17.
    missing_mask = mask == 0
    missing_terrain = X_new[:, :, 12:17][missing_mask]

    if missing_terrain.numel() > 0:
        if not torch.all(
            missing_terrain == SRTM_IMPUTATION_VALUE
        ):
            raise ValueError(
                f"{split_name}: unavailable SRTM cells do not "
                "use the expected imputation value."
            )

    # Verify the static SRTM block is identical across all windows.
    first_window = X_new[0, :, 12:18]

    for window_idx in range(1, num_windows):
        if not torch.equal(
            X_new[window_idx, :, 12:18],
            first_window,
        ):
            raise ValueError(
                f"{split_name}: SRTM features are not static "
                f"across windows at window index {window_idx}."
            )

    print(f"Final tensor: {tuple(X_new.shape)}")
    print("SRTM static-feature repetition: PASS")
    print("SRTM mask check: PASS")
    print("Missing-cell imputation: PASS")
    print("Finite-value check: PASS")

    return X_new


X_train = augment_tensor(
    X_train_base,
    "train",
)

X_val = augment_tensor(
    X_val_base,
    "validation",
)

X_test = augment_tensor(
    X_test_base,
    "test",
)


# ============================================================
# 8. VERIFY TARGETS
# ============================================================

print("\n" + "=" * 70)
print("8. VERIFYING TARGETS")
print("=" * 70)

for name, tensor in [
    ("Y_train", Y_train),
    ("Y_validation", Y_val),
    ("Y_test", Y_test),
]:
    if not torch.isfinite(tensor).all():
        raise ValueError(
            f"{name} contains NaN or Inf."
        )

    unique_values = torch.unique(tensor).tolist()

    print(
        f"{name} unique values: {unique_values}"
    )

    if not torch.all(
        (tensor == 0) | (tensor == 1)
    ):
        raise ValueError(
            f"{name} contains values other than 0 and 1."
        )

print("Target checks: PASS")


# ============================================================
# 9. SAVE OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("9. SAVING FIRMS + ERA5 + SRTM TENSORS")
print("=" * 70)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

torch.save(
    X_train,
    OUTPUT_DIR / "X_train.pt",
)

torch.save(
    X_val,
    OUTPUT_DIR / "X_validation.pt",
)

torch.save(
    X_test,
    OUTPUT_DIR / "X_test.pt",
)

torch.save(
    Y_train,
    OUTPUT_DIR / "y_train.pt",
)

torch.save(
    Y_val,
    OUTPUT_DIR / "y_validation.pt",
)

torch.save(
    Y_test,
    OUTPUT_DIR / "y_test.pt",
)

print("Saved X_train.pt")
print("Saved X_validation.pt")
print("Saved X_test.pt")
print("Saved y_train.pt")
print("Saved y_validation.pt")
print("Saved y_test.pt")


# ============================================================
# 10. SAVE METADATA
# ============================================================

print("\n" + "=" * 70)
print("10. SAVING METADATA")
print("=" * 70)

metadata = {
    "experiment": "FIRMS + ERA5 + SRTM",

    "num_nodes": EXPECTED_CELLS,

    "num_features": EXPECTED_FINAL_FEATURES,

    "feature_names": FINAL_FEATURE_NAMES,

    "target_name": "target_fire",

    "target_type": "binary active-fire classification",

    "base_experiment": "FIRMS + ERA5",

    "base_tensor_directory": str(BASE_TENSOR_DIR),

    "srtm_qc_file": str(SRTM_QC_FILE),

    "window_convention": (
        "Existing FIRMS + ERA5 convention preserved: "
        "X window t predicts target_fire for window t+1."
    ),

    "splits": {
        "train": {
            "num_windows": 319,
            "window_ids": [0, 318],
        },
        "validation": {
            "num_windows": 91,
            "window_ids": [319, 409],
        },
        "test": {
            "num_windows": 92,
            "window_ids": [410, 501],
        },
    },

    "srtm": {
        "available_cells": available_count,
        "unavailable_cells": unavailable_count,
        "features": SRTM_FEATURE_NAMES,
        "missing_value_imputation": SRTM_IMPUTATION_VALUE,
        "validity_mask": "srtm_available",
        "qc_only_columns": [
            "valid_pixel_count",
            "land_fraction",
            "land_ocean_class",
        ],
        "note": (
            "SRTM terrain features are static per cell and are "
            "repeated across all temporal windows."
        ),
    },

    "cell_order": (
        "cell_id 0..14299; SRTM ordering matches graph node ordering."
    ),

    "tensor_shapes": {
        "X_train": list(X_train.shape),
        "X_validation": list(X_val.shape),
        "X_test": list(X_test.shape),
        "Y_train": list(Y_train.shape),
        "Y_validation": list(Y_val.shape),
        "Y_test": list(Y_test.shape),
    },
}

with open(
    OUTPUT_DIR / "metadata.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        metadata,
        f,
        indent=2,
    )

print("Saved metadata.json")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("11. FINAL SUMMARY")
print("=" * 70)

print("\nFinal feature order:")

for index, name in enumerate(FINAL_FEATURE_NAMES):
    print(f"  {index:2d}: {name}")

print("\nExpected final tensor shapes:")
print(
    f"X_train:      {tuple(X_train.shape)}"
)
print(
    f"X_validation: {tuple(X_val.shape)}"
)
print(
    f"X_test:       {tuple(X_test.shape)}"
)
print(
    f"Y_train:      {tuple(Y_train.shape)}"
)
print(
    f"Y_validation: {tuple(Y_val.shape)}"
)
print(
    f"Y_test:       {tuple(Y_test.shape)}"
)

print("\nSRTM:")
print(f"  Available cells:   {available_count:,}")
print(f"  Unavailable cells: {unavailable_count:,}")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\n" + "=" * 70)
print("SRTM TENSOR GENERATION COMPLETE")
print("=" * 70)
