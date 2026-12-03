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
    PROJECT_ROOT
    / "data"
    / "processed"
    / "gnn_firms_era5_srtm"
)

WORLDCOVER_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "worldcover"
    / "worldcover_0.1deg_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "gnn_firms_era5_srtm_worldcover"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CELLS = 14300

EXPECTED_BASE_FEATURES = 18
EXPECTED_WORLDCOVER_FEATURES = 12
EXPECTED_FINAL_FEATURES = 30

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
    "mean_elevation",
    "min_elevation",
    "max_elevation",
    "std_elevation",
    "elevation_range",
    "srtm_available",
]


WORLDCOVER_FEATURE_NAMES = [
    "tree_cover",
    "shrubland",
    "grassland",
    "cropland",
    "built_up",
    "bare_sparse",
    "snow_ice",
    "water",
    "wetland",
    "mangrove",
    "moss_lichen",
    "worldcover_valid_fraction",
]


FINAL_FEATURE_NAMES = (
    BASE_FEATURE_NAMES
    + WORLDCOVER_FEATURE_NAMES
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("FIRMS + ERA5 + SRTM + WORLDCOVER")
print("GNN TENSOR GENERATION")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nExisting FIRMS + ERA5 + SRTM tensors:")
print(BASE_TENSOR_DIR)

print("\nWorldCover features:")
print(WORLDCOVER_FILE)

print("\nOutput:")
print(OUTPUT_DIR)


# ============================================================
# 1. CHECK INPUT FILES
# ============================================================

print("\n" + "=" * 70)
print("1. CHECKING INPUT FILES")
print("=" * 70)


required_base_files = [
    BASE_TENSOR_DIR / "train" / "x.pt",
    BASE_TENSOR_DIR / "validation" / "x.pt",
    BASE_TENSOR_DIR / "test" / "x.pt",
    BASE_TENSOR_DIR / "train" / "y.pt",
    BASE_TENSOR_DIR / "validation" / "y.pt",
    BASE_TENSOR_DIR / "test" / "y.pt",
]


for path in required_base_files:

    if not path.exists():

        raise FileNotFoundError(
            f"\nRequired tensor not found:\n{path}"
        )


if not WORLDCOVER_FILE.exists():

    raise FileNotFoundError(
        f"\nWorldCover file not found:\n{WORLDCOVER_FILE}"
    )


print("All required files found.")


# ============================================================
# 2. LOAD WORLDCOVER
# ============================================================

print("\n" + "=" * 70)
print("2. LOADING WORLDCOVER")
print("=" * 70)


worldcover = pd.read_csv(
    WORLDCOVER_FILE
)


print(
    f"WorldCover rows: "
    f"{len(worldcover):,}"
)

print(
    f"WorldCover columns: "
    f"{len(worldcover.columns)}"
)


# ------------------------------------------------------------
# Required columns
# ------------------------------------------------------------

required_worldcover_columns = [
    "cell_id"
] + WORLDCOVER_FEATURE_NAMES


missing_columns = [
    column
    for column in required_worldcover_columns
    if column not in worldcover.columns
]


if missing_columns:

    raise ValueError(
        "Missing WorldCover columns:\n"
        f"{missing_columns}"
    )


print("WorldCover columns: PASS")


# ============================================================
# 3. VERIFY WORLDCOVER GRID
# ============================================================

print("\n" + "=" * 70)
print("3. VERIFYING WORLDCOVER GRID")
print("=" * 70)


if len(worldcover) != EXPECTED_CELLS:

    raise ValueError(
        f"Expected {EXPECTED_CELLS} WorldCover cells, "
        f"found {len(worldcover)}."
    )


if worldcover["cell_id"].duplicated().any():

    raise ValueError(
        "Duplicate WorldCover cell IDs found."
    )


expected_cell_ids = np.arange(
    EXPECTED_CELLS
)

actual_cell_ids = (
    worldcover["cell_id"].to_numpy()
)


if not np.array_equal(
    actual_cell_ids,
    expected_cell_ids,
):

    raise ValueError(
        "WorldCover cell ordering is not exactly "
        "0..14299."
    )


print("WorldCover row count: PASS")
print("WorldCover cell IDs: 0 ... 14299")
print("WorldCover ordering: PASS")


# ============================================================
# 4. VERIFY WORLDCOVER VALUES
# ============================================================

print("\n" + "=" * 70)
print("4. VERIFYING WORLDCOVER VALUES")
print("=" * 70)


if (
    worldcover[WORLDCOVER_FEATURE_NAMES]
    .isna()
    .any()
    .any()
):

    raise ValueError(
        "WorldCover contains missing feature values."
    )


class_columns = [
    column
    for column in WORLDCOVER_FEATURE_NAMES
    if column != "worldcover_valid_fraction"
]


class_values = worldcover[class_columns]


negative_count = (
    class_values < 0
).sum().sum()


above_one_count = (
    class_values > 1
).sum().sum()


print(
    f"Negative class values: "
    f"{negative_count}"
)

print(
    f"Class values > 1: "
    f"{above_one_count}"
)


if negative_count > 0:

    raise ValueError(
        "Negative WorldCover proportions detected."
    )


if above_one_count > 0:

    raise ValueError(
        "WorldCover proportions greater than 1 detected."
    )


valid_fraction = (
    worldcover[
        "worldcover_valid_fraction"
    ]
)


if (
    (valid_fraction < 0).any()
    or
    (valid_fraction > 1).any()
):

    raise ValueError(
        "worldcover_valid_fraction contains "
        "values outside [0, 1]."
    )


print("WorldCover value ranges: PASS")


# ============================================================
# 5. BUILD STATIC WORLDCOVER MATRIX
# ============================================================

print("\n" + "=" * 70)
print("5. BUILDING STATIC WORLDCOVER MATRIX")
print("=" * 70)


worldcover_features = (
    worldcover[
        WORLDCOVER_FEATURE_NAMES
    ]
    .astype(np.float32)
    .to_numpy()
)


expected_wc_shape = (
    EXPECTED_CELLS,
    EXPECTED_WORLDCOVER_FEATURES,
)


if worldcover_features.shape != expected_wc_shape:

    raise ValueError(
        f"Unexpected WorldCover feature shape: "
        f"{worldcover_features.shape}; "
        f"expected {expected_wc_shape}"
    )


if not np.isfinite(
    worldcover_features
).all():

    raise ValueError(
        "WorldCover feature matrix contains "
        "NaN or Inf."
    )


print(
    f"Static WorldCover matrix: "
    f"{worldcover_features.shape}"
)


print("\nWorldCover feature order:")

for index, name in enumerate(
    WORLDCOVER_FEATURE_NAMES
):

    print(
        f"  {index + 18:2d}: {name}"
    )


# ============================================================
# 6. LOAD EXISTING SRTM TENSORS
# ============================================================

print("\n" + "=" * 70)
print("6. LOADING EXISTING SRTM TENSORS")
print("=" * 70)


X_train_base = torch.load(
    BASE_TENSOR_DIR / "train" / "x.pt",
    weights_only=False,
)

X_val_base = torch.load(
    BASE_TENSOR_DIR / "validation" / "x.pt",
    weights_only=False,
)

X_test_base = torch.load(
    BASE_TENSOR_DIR / "test" / "x.pt",
    weights_only=False,
)


Y_train = torch.load(
    BASE_TENSOR_DIR / "train" / "y.pt",
    weights_only=False,
)

Y_val = torch.load(
    BASE_TENSOR_DIR / "validation" / "y.pt",
    weights_only=False,
)

Y_test = torch.load(
    BASE_TENSOR_DIR / "test" / "y.pt",
    weights_only=False,
)


print(
    f"X_train:       {tuple(X_train_base.shape)}"
)

print(
    f"X_validation:  {tuple(X_val_base.shape)}"
)

print(
    f"X_test:        {tuple(X_test_base.shape)}"
)

print(
    f"Y_train:       {tuple(Y_train.shape)}"
)

print(
    f"Y_validation:  {tuple(Y_val.shape)}"
)

print(
    f"Y_test:        {tuple(Y_test.shape)}"
)


# ============================================================
# 7. VERIFY EXISTING TENSORS
# ============================================================

print("\n" + "=" * 70)
print("7. VERIFYING EXISTING SRTM TENSORS")
print("=" * 70)


expected_X_shapes = {

    "train": (
        EXPECTED_SPLITS["train"],
        EXPECTED_CELLS,
        EXPECTED_BASE_FEATURES,
    ),

    "validation": (
        EXPECTED_SPLITS["validation"],
        EXPECTED_CELLS,
        EXPECTED_BASE_FEATURES,
    ),

    "test": (
        EXPECTED_SPLITS["test"],
        EXPECTED_CELLS,
        EXPECTED_BASE_FEATURES,
    ),
}


X_tensors = {

    "train": X_train_base,
    "validation": X_val_base,
    "test": X_test_base,
}


for split_name, tensor in X_tensors.items():

    expected = expected_X_shapes[
        split_name
    ]

    actual = tuple(
        tensor.shape
    )

    print(
        f"{split_name}: "
        f"{actual}"
    )

    if actual != expected:

        raise ValueError(
            f"{split_name}: expected "
            f"{expected}, found {actual}."
        )

    if not torch.isfinite(
        tensor
    ).all():

        raise ValueError(
            f"{split_name}: X contains "
            "NaN or Inf."
        )


print("Existing X tensors: PASS")


# ------------------------------------------------------------
# Verify targets
# ------------------------------------------------------------

expected_Y_shapes = {

    "train": (
        EXPECTED_SPLITS["train"],
        EXPECTED_CELLS,
    ),

    "validation": (
        EXPECTED_SPLITS["validation"],
        EXPECTED_CELLS,
    ),

    "test": (
        EXPECTED_SPLITS["test"],
        EXPECTED_CELLS,
    ),
}


Y_tensors = {

    "train": Y_train,
    "validation": Y_val,
    "test": Y_test,
}


for split_name, tensor in Y_tensors.items():

    expected = expected_Y_shapes[
        split_name
    ]

    actual = tuple(
        tensor.shape
    )

    if actual != expected:

        raise ValueError(
            f"{split_name}: Y expected "
            f"{expected}, found {actual}."
        )

    if not torch.isfinite(
        tensor
    ).all():

        raise ValueError(
            f"{split_name}: Y contains "
            "NaN or Inf."
        )

    if not torch.all(
        (tensor == 0)
        |
        (tensor == 1)
    ):

        raise ValueError(
            f"{split_name}: Y contains "
            "values other than 0 and 1."
        )


print("Existing Y tensors: PASS")


# ============================================================
# 8. AUGMENT WITH WORLDCOVER
# ============================================================

print("\n" + "=" * 70)
print("8. ADDING 12 WORLDCOVER FEATURES")
print("=" * 70)


worldcover_tensor = torch.tensor(
    worldcover_features,
    dtype=torch.float32,
)


def augment_tensor(
    X_base,
    split_name,
):

    print("\n" + "-" * 70)
    print(
        f"AUGMENTING {split_name.upper()}"
    )
    print("-" * 70)

    num_windows, num_cells, num_features = (
        X_base.shape
    )

    if num_cells != EXPECTED_CELLS:

        raise ValueError(
            f"{split_name}: expected "
            f"{EXPECTED_CELLS} cells, "
            f"found {num_cells}."
        )

    if num_features != EXPECTED_BASE_FEATURES:

        raise ValueError(
            f"{split_name}: expected "
            f"{EXPECTED_BASE_FEATURES} "
            f"existing features, "
            f"found {num_features}."
        )

    # --------------------------------------------------------
    # Repeat static WorldCover across time
    # --------------------------------------------------------

    wc_tensor = (
        worldcover_tensor
        .unsqueeze(0)
        .repeat(
            num_windows,
            1,
            1,
        )
    )


    print(
        f"Existing tensor: "
        f"{tuple(X_base.shape)}"
    )

    print(
        f"Repeated WorldCover tensor: "
        f"{tuple(wc_tensor.shape)}"
    )


    # --------------------------------------------------------
    # Concatenate
    # --------------------------------------------------------

    X_new = torch.cat(
        [
            X_base.float(),
            wc_tensor,
        ],
        dim=2,
    )


    expected_shape = (
        num_windows,
        EXPECTED_CELLS,
        EXPECTED_FINAL_FEATURES,
    )


    if tuple(
        X_new.shape
    ) != expected_shape:

        raise ValueError(
            f"{split_name}: expected "
            f"{expected_shape}, "
            f"got {tuple(X_new.shape)}."
        )


    # --------------------------------------------------------
    # Finite check
    # --------------------------------------------------------

    if not torch.isfinite(
        X_new
    ).all():

        raise ValueError(
            f"{split_name}: augmented "
            "tensor contains NaN or Inf."
        )


    # --------------------------------------------------------
    # Verify WorldCover block
    # --------------------------------------------------------

    expected_wc_block = (
        worldcover_tensor
    )


    first_window_wc = (
        X_new[
            0,
            :,
            EXPECTED_BASE_FEATURES:
        ]
    )


    if not torch.allclose(
        first_window_wc,
        expected_wc_block,
    ):

        raise ValueError(
            f"{split_name}: first-window "
            "WorldCover block does not match "
            "the source CSV."
        )


    # --------------------------------------------------------
    # Verify static WorldCover across time
    # --------------------------------------------------------

    for window_idx in range(
        1,
        num_windows,
    ):

        current_wc = (
            X_new[
                window_idx,
                :,
                EXPECTED_BASE_FEATURES:
            ]
        )

        if not torch.equal(
            current_wc,
            first_window_wc,
        ):

            raise ValueError(
                f"{split_name}: WorldCover "
                f"features are not static across "
                f"windows at index {window_idx}."
            )


    # --------------------------------------------------------
    # Verify no modification to existing 18 features
    # --------------------------------------------------------

    original_block = X_new[
        :,
        :,
        :EXPECTED_BASE_FEATURES
    ]


    if not torch.equal(
        original_block,
        X_base.float(),
    ):

        raise ValueError(
            f"{split_name}: existing 18 "
            "features changed during augmentation."
        )


    print(
        f"Final tensor: "
        f"{tuple(X_new.shape)}"
    )

    print(
        "WorldCover static repetition: PASS"
    )

    print(
        "WorldCover source-value check: PASS"
    )

    print(
        "Existing 18-feature preservation: PASS"
    )

    print(
        "Finite-value check: PASS"
    )

    return X_new


# ============================================================
# GENERATE THREE SPLITS
# ============================================================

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
# 9. SAVE OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("9. SAVING EXPERIMENT 4 TENSORS")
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


# Targets are copied unchanged.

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

    "experiment":
        "FIRMS + ERA5 + SRTM + WorldCover",

    "num_nodes":
        EXPECTED_CELLS,

    "num_features":
        EXPECTED_FINAL_FEATURES,

    "feature_names":
        FINAL_FEATURE_NAMES,

    "target_name":
        "target_fire",

    "target_type":
        "binary active-fire classification",

    "base_experiment":
        "FIRMS + ERA5 + SRTM",

    "base_tensor_directory":
        str(BASE_TENSOR_DIR),

    "worldcover_file":
        str(WORLDCOVER_FILE),

    "worldcover_features":
        WORLDCOVER_FEATURE_NAMES,

    "worldcover_feature_count":
        EXPECTED_WORLDCOVER_FEATURES,

    "window_convention":
        (
            "Existing FIRMS + ERA5 + SRTM convention "
            "preserved: X window t predicts "
            "target_fire for window t+1."
        ),

    "worldcover_temporal_behavior":
        (
            "WorldCover is static per cell and "
            "repeated across all temporal windows."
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

    "cell_order":
        (
            "cell_id 0..14299; WorldCover ordering "
            "matches graph node ordering."
        ),

    "tensor_shapes": {

        "X_train":
            list(X_train.shape),

        "X_validation":
            list(X_val.shape),

        "X_test":
            list(X_test.shape),

        "Y_train":
            list(Y_train.shape),

        "Y_validation":
            list(Y_val.shape),

        "Y_test":
            list(Y_test.shape),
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


print(
    "Saved metadata.json"
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("11. FINAL SUMMARY")
print("=" * 70)


print("\nFinal feature order:")

for index, name in enumerate(
    FINAL_FEATURE_NAMES
):

    print(
        f"  {index:2d}: {name}"
    )


print("\nFinal tensor shapes:")

print(
    f"X_train:       "
    f"{tuple(X_train.shape)}"
)

print(
    f"X_validation:  "
    f"{tuple(X_val.shape)}"
)

print(
    f"X_test:        "
    f"{tuple(X_test.shape)}"
)

print(
    f"Y_train:       "
    f"{tuple(Y_train.shape)}"
)

print(
    f"Y_validation:  "
    f"{tuple(Y_val.shape)}"
)

print(
    f"Y_test:        "
    f"{tuple(Y_test.shape)}"
)


print("\nOutput directory:")
print(OUTPUT_DIR)


print("\n" + "=" * 70)
print("WORLD COVER TENSOR GENERATION COMPLETE")
print("=" * 70)