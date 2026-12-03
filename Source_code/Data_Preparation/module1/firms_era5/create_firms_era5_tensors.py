"""
Create GNN-ready PyTorch tensors from the verified FIRMS + ERA5 splits.

Input:
    data/processed/splits_era5/train.csv
    data/processed/splits_era5/validation.csv
    data/processed/splits_era5/test.csv

Output:
    data/processed/gnn_firms_era5/
        X_train.pt
        Y_train.pt
        X_val.pt
        Y_val.pt
        X_test.pt
        Y_test.pt

X shape:
    [num_windows, num_cells, 12]

Y shape:
    [num_windows, num_cells]

Feature order:

    0  previous_fire_count
    1  previous_fire_observed
    2  previous_mean_frp
    3  previous_max_frp
    4  t2m_mean
    5  t2m_max
    6  t2m_min
    7  d2m_mean
    8  u10_mean
    9  v10_mean
    10 tp_sum
    11 swvl1_mean

Target:
    target_fire

Important:
    window_id is the INPUT/CURRENT window.

    Example:
        X[0] = input window 0
        Y[0] = target window 1

    Therefore there is no X for target window 0.
"""

from pathlib import Path

import pandas as pd
import torch


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits_era5"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "gnn_firms_era5"
)


# ============================================================
# DATASET CONSTANTS
# ============================================================

NUM_CELLS = 14300
NUM_FEATURES = 12

EXPECTED_TRAIN_WINDOWS = 319
EXPECTED_VAL_WINDOWS = 91
EXPECTED_TEST_WINDOWS = 92


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

FEATURE_COLUMNS = [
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

TARGET_COLUMN = "target_fire"

KEY_COLUMNS = [
    "window_id",
    "cell_id",
]


# ============================================================
# EXPECTED WINDOWS
# ============================================================

EXPECTED_WINDOWS = {
    "train": list(range(0, 319)),
    "validation": list(range(319, 410)),
    "test": list(range(410, 502)),
}


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = (
    KEY_COLUMNS
    + FEATURE_COLUMNS
    + [TARGET_COLUMN]
)


# ============================================================
# LOAD AND VALIDATE ONE CSV
# ============================================================

def load_split(name):
    """
    Load one split and validate its structural integrity.
    """

    input_file = SPLIT_DIR / f"{name}.csv"

    print("\n" + "=" * 70)
    print(f"LOADING {name.upper()} SPLIT")
    print("=" * 70)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Split file not found:\n{input_file}"
        )

    df = pd.read_csv(input_file)

    print("File:", input_file)
    print("Shape:", df.shape)

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns:\n"
            + "\n".join(missing_columns)
        )

    print("Required columns: PASS")

    # --------------------------------------------------------
    # Expected windows
    # --------------------------------------------------------

    actual_windows = sorted(
        df["window_id"].unique()
    )

    expected_windows = EXPECTED_WINDOWS[name]

    print(
        "Window range:",
        actual_windows[0],
        "→",
        actual_windows[-1],
    )

    print("Number of windows:", len(actual_windows))

    if actual_windows != expected_windows:
        raise ValueError(
            f"{name} window IDs do not match expected IDs.\n"
            f"Expected: {expected_windows[0]} "
            f"→ {expected_windows[-1]}\n"
            f"Found:    {actual_windows[0]} "
            f"→ {actual_windows[-1]}"
        )

    print("Window IDs: PASS")

    # --------------------------------------------------------
    # Cell IDs
    # --------------------------------------------------------

    actual_cells = sorted(
        df["cell_id"].unique()
    )

    expected_cells = list(range(NUM_CELLS))

    print("Number of cells:", len(actual_cells))
    print(
        "Cell range:",
        actual_cells[0],
        "→",
        actual_cells[-1],
    )

    if actual_cells != expected_cells:
        missing_cells = sorted(
            set(expected_cells) - set(actual_cells)
        )

        extra_cells = sorted(
            set(actual_cells) - set(expected_cells)
        )

        raise ValueError(
            f"{name} cell IDs are incorrect.\n"
            f"Missing: {missing_cells[:20]}\n"
            f"Extra:   {extra_cells[:20]}"
        )

    print("Cell IDs: PASS")

    # --------------------------------------------------------
    # Expected row count
    # --------------------------------------------------------

    expected_rows = (
        len(expected_windows) * NUM_CELLS
    )

    if len(df) != expected_rows:
        raise ValueError(
            f"{name} row count mismatch.\n"
            f"Expected: {expected_rows}\n"
            f"Found:    {len(df)}"
        )

    print("Row count:", len(df))
    print("Row count: PASS")

    # --------------------------------------------------------
    # Duplicate key check
    # --------------------------------------------------------

    duplicate_count = df.duplicated(
        subset=KEY_COLUMNS
    ).sum()

    print(
        "Duplicate (window_id, cell_id) pairs:",
        duplicate_count,
    )

    if duplicate_count != 0:
        raise ValueError(
            f"{name} contains duplicate "
            f"(window_id, cell_id) pairs."
        )

    print("Duplicate check: PASS")

    # --------------------------------------------------------
    # Every window must contain every cell
    # --------------------------------------------------------

    cells_per_window = (
        df.groupby("window_id")["cell_id"]
        .nunique()
    )

    bad_windows = cells_per_window[
        cells_per_window != NUM_CELLS
    ]

    if len(bad_windows) != 0:
        raise ValueError(
            f"{name} contains windows without all "
            f"{NUM_CELLS} cells:\n"
            f"{bad_windows}"
        )

    print(
        "Every window contains all "
        f"{NUM_CELLS} cells: PASS"
    )

    # --------------------------------------------------------
    # NaN check
    # --------------------------------------------------------

    feature_nan_counts = (
        df[FEATURE_COLUMNS]
        .isna()
        .sum()
    )

    target_nan_count = (
        df[TARGET_COLUMN]
        .isna()
        .sum()
    )

    print(
        "Feature NaNs:",
        int(feature_nan_counts.sum()),
    )

    print(
        "Target NaNs:",
        int(target_nan_count),
    )

    if feature_nan_counts.sum() != 0:
        print(
            feature_nan_counts[
                feature_nan_counts > 0
            ]
        )

        raise ValueError(
            f"{name} contains NaNs in input features."
        )

    if target_nan_count != 0:
        raise ValueError(
            f"{name} contains NaNs in target."
        )

    print("NaN check: PASS")

    # --------------------------------------------------------
    # Target validation
    # --------------------------------------------------------

    target_values = sorted(
        df[TARGET_COLUMN].unique().tolist()
    )

    print("Target values:", target_values)

    if not set(target_values).issubset({0, 1}):
        raise ValueError(
            f"{name} target contains values other "
            f"than 0 and 1."
        )

    print("Binary target check: PASS")

    # --------------------------------------------------------
    # Numeric feature validation
    # --------------------------------------------------------

    non_numeric_features = []

    for column in FEATURE_COLUMNS:

        if not pd.api.types.is_numeric_dtype(
            df[column]
        ):
            non_numeric_features.append(column)

    if non_numeric_features:
        raise ValueError(
            f"Non-numeric feature columns:\n"
            f"{non_numeric_features}"
        )

    print("Numeric feature check: PASS")

    return df


# ============================================================
# SORT DATA INTO [WINDOW, CELL] ORDER
# ============================================================

def sort_split(df, name):
    """
    Sort explicitly by window_id and cell_id.

    This guarantees:

        row block 0   = all cells of first window
        row block 1   = all cells of second window
        ...

    and within each window:

        cell 0, cell 1, ..., cell 14299
    """

    print("\n" + "-" * 70)
    print(f"SORTING {name.upper()} SPLIT")
    print("-" * 70)

    df = df.sort_values(
        ["window_id", "cell_id"],
        kind="stable",
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Verify exact ordering
    # --------------------------------------------------------

    expected_rows = []

    for window_id in EXPECTED_WINDOWS[name]:

        for cell_id in range(NUM_CELLS):

            expected_rows.append(
                (window_id, cell_id)
            )

    actual_keys = list(
        zip(
            df["window_id"],
            df["cell_id"],
        )
    )

    if actual_keys != expected_rows:
        # Find first mismatch
        for i, (actual, expected) in enumerate(
            zip(actual_keys, expected_rows)
        ):
            if actual != expected:
                raise ValueError(
                    f"{name} ordering mismatch at row {i}.\n"
                    f"Expected: {expected}\n"
                    f"Found:    {actual}"
                )

        raise ValueError(
            f"{name} key ordering does not match expected."
        )

    print("Exact [window_id, cell_id] ordering: PASS")

    return df


# ============================================================
# CONVERT DATAFRAME TO TENSORS
# ============================================================

def create_tensors(df, name):
    """
    Convert a validated dataframe into:

        X [windows, cells, features]
        Y [windows, cells]
    """

    print("\n" + "-" * 70)
    print(f"CREATING {name.upper()} TENSORS")
    print("-" * 70)

    num_windows = len(
        EXPECTED_WINDOWS[name]
    )

    # --------------------------------------------------------
    # Extract feature matrix
    # --------------------------------------------------------

    feature_values = df[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    target_values = df[
        TARGET_COLUMN
    ].to_numpy(dtype="float32")

    # --------------------------------------------------------
    # Check flat dimensions
    # --------------------------------------------------------

    expected_feature_rows = (
        num_windows * NUM_CELLS
    )

    if feature_values.shape != (
        expected_feature_rows,
        NUM_FEATURES,
    ):
        raise ValueError(
            f"{name} feature matrix has unexpected shape.\n"
            f"Expected: "
            f"({expected_feature_rows}, {NUM_FEATURES})\n"
            f"Found:    {feature_values.shape}"
        )

    if target_values.shape != (
        expected_feature_rows,
    ):
        raise ValueError(
            f"{name} target vector has unexpected shape.\n"
            f"Expected: ({expected_feature_rows},)\n"
            f"Found:    {target_values.shape}"
        )

    # --------------------------------------------------------
    # Convert to tensors
    # --------------------------------------------------------

    X = torch.from_numpy(
        feature_values
    ).reshape(
        num_windows,
        NUM_CELLS,
        NUM_FEATURES,
    )

    Y = torch.from_numpy(
        target_values
    ).reshape(
        num_windows,
        NUM_CELLS,
    )

    # --------------------------------------------------------
    # Tensor dtype
    # --------------------------------------------------------

    if X.dtype != torch.float32:
        raise ValueError(
            f"{name} X tensor is not float32."
        )

    if Y.dtype != torch.float32:
        raise ValueError(
            f"{name} Y tensor is not float32."
        )

    # --------------------------------------------------------
    # Tensor shape
    # --------------------------------------------------------

    expected_x_shape = (
        num_windows,
        NUM_CELLS,
        NUM_FEATURES,
    )

    expected_y_shape = (
        num_windows,
        NUM_CELLS,
    )

    if tuple(X.shape) != expected_x_shape:
        raise ValueError(
            f"{name} X shape mismatch.\n"
            f"Expected: {expected_x_shape}\n"
            f"Found:    {tuple(X.shape)}"
        )

    if tuple(Y.shape) != expected_y_shape:
        raise ValueError(
            f"{name} Y shape mismatch.\n"
            f"Expected: {expected_y_shape}\n"
            f"Found:    {tuple(Y.shape)}"
        )

    # --------------------------------------------------------
    # Tensor NaN / Inf checks
    # --------------------------------------------------------

    if not torch.isfinite(X).all():
        raise ValueError(
            f"{name} X contains NaN or Inf."
        )

    if not torch.isfinite(Y).all():
        raise ValueError(
            f"{name} Y contains NaN or Inf."
        )

    # --------------------------------------------------------
    # Target binary check
    # --------------------------------------------------------

    unique_targets = torch.unique(Y).tolist()

    if not set(unique_targets).issubset({0.0, 1.0}):
        raise ValueError(
            f"{name} Y contains values other "
            f"than 0 and 1: {unique_targets}"
        )

    # --------------------------------------------------------
    # Print tensor information
    # --------------------------------------------------------

    print("X shape:", tuple(X.shape))
    print("Y shape:", tuple(Y.shape))
    print("X dtype:", X.dtype)
    print("Y dtype:", Y.dtype)

    print(
        "X minimum:",
        X.min().item(),
    )

    print(
        "X maximum:",
        X.max().item(),
    )

    print(
        "Target positives:",
        int(Y.sum().item()),
    )

    print(
        "Target negatives:",
        int(Y.numel() - Y.sum().item()),
    )

    print(
        "Target positive ratio:",
        float(Y.mean().item()),
    )

    print("Tensor validation: PASS")

    return X, Y


# ============================================================
# VERIFY FEATURE ALIGNMENT
# ============================================================

def verify_alignment(df, X, Y, name):
    """
    Verify that tensor entries correspond exactly to the
    original dataframe.

    Several strategically selected positions are checked.
    """

    print("\n" + "-" * 70)
    print(f"CHECKING {name.upper()} FEATURE/TARGET ALIGNMENT")
    print("-" * 70)

    windows = EXPECTED_WINDOWS[name]

    # --------------------------------------------------------
    # Positions to check
    # --------------------------------------------------------

    positions = [
        (0, 0),
        (0, NUM_CELLS - 1),
        (len(windows) // 2, NUM_CELLS // 2),
        (len(windows) - 1, 0),
        (len(windows) - 1, NUM_CELLS - 1),
    ]

    for window_index, cell_id in positions:

        window_id = windows[window_index]

        row_index = (
            window_index * NUM_CELLS
            + cell_id
        )

        source_features = df.iloc[
            row_index
        ][FEATURE_COLUMNS].to_numpy(
            dtype="float32"
        )

        tensor_features = X[
            window_index,
            cell_id,
        ].numpy()

        source_target = float(
            df.iloc[row_index][TARGET_COLUMN]
        )

        tensor_target = float(
            Y[
                window_index,
                cell_id,
            ].item()
        )

        if not (
            torch.tensor(source_features)
            .equal(
                X[
                    window_index,
                    cell_id,
                ]
            )
        ):
            raise ValueError(
                f"{name} feature alignment failed.\n"
                f"Window index: {window_index}\n"
                f"Window ID: {window_id}\n"
                f"Cell ID: {cell_id}"
            )

        if source_target != tensor_target:
            raise ValueError(
                f"{name} target alignment failed.\n"
                f"Window index: {window_index}\n"
                f"Window ID: {window_id}\n"
                f"Cell ID: {cell_id}\n"
                f"Source target: {source_target}\n"
                f"Tensor target: {tensor_target}"
            )

        print(
            f"Window {window_id}, cell {cell_id}: PASS"
        )

    print(
        f"{name.upper()} feature/target alignment: PASS"
    )


# ============================================================
# SAVE
# ============================================================

def save_tensors(X, Y, name):
    """
    Save tensors to disk.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    x_file = OUTPUT_DIR / f"X_{name}.pt"
    y_file = OUTPUT_DIR / f"Y_{name}.pt"

    torch.save(X, x_file)
    torch.save(Y, y_file)

    print("\nSaved:")
    print(x_file)
    print(y_file)

    return x_file, y_file


# ============================================================
# RELOAD AND VERIFY
# ============================================================

def reload_and_verify(
    X,
    Y,
    x_file,
    y_file,
    name,
):
    """
    Reload saved tensors and verify that serialization did
    not alter them.
    """

    print("\n" + "-" * 70)
    print(f"RELOADING {name.upper()} TENSORS")
    print("-" * 70)

    X_loaded = torch.load(
        x_file,
        map_location="cpu",
        weights_only=True,
    )

    Y_loaded = torch.load(
        y_file,
        map_location="cpu",
        weights_only=True,
    )

    print(
        "Reloaded X shape:",
        tuple(X_loaded.shape),
    )

    print(
        "Reloaded Y shape:",
        tuple(Y_loaded.shape),
    )

    if not torch.equal(X, X_loaded):
        raise ValueError(
            f"{name} X changed after saving/reloading."
        )

    if not torch.equal(Y, Y_loaded):
        raise ValueError(
            f"{name} Y changed after saving/reloading."
        )

    print("X save/reload equality: PASS")
    print("Y save/reload equality: PASS")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FIRMS + ERA5 → GNN TENSOR GENERATION")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nInput directory:")
    print(SPLIT_DIR)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nFeature count:", NUM_FEATURES)
    print("Cell count:", NUM_CELLS)

    print("\nFeature order:")

    for i, feature in enumerate(FEATURE_COLUMNS):
        print(f"  {i}: {feature}")

    # ========================================================
    # PROCESS ALL SPLITS
    # ========================================================

    results = {}

    for name in [
        "train",
        "validation",
        "test",
    ]:

        # ----------------------------------------------------
        # Load and validate
        # ----------------------------------------------------

        df = load_split(name)

        # ----------------------------------------------------
        # Sort
        # ----------------------------------------------------

        df = sort_split(
            df,
            name,
        )

        # ----------------------------------------------------
        # Create tensors
        # ----------------------------------------------------

        X, Y = create_tensors(
            df,
            name,
        )

        # ----------------------------------------------------
        # Alignment verification
        # ----------------------------------------------------

        verify_alignment(
            df,
            X,
            Y,
            name,
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        x_file, y_file = save_tensors(
            X,
            Y,
            name,
        )

        # ----------------------------------------------------
        # Reload
        # ----------------------------------------------------

        reload_and_verify(
            X,
            Y,
            x_file,
            y_file,
            name,
        )

        results[name] = {
            "X": X,
            "Y": Y,
        }

    # ========================================================
    # CROSS-SPLIT VALIDATION
    # ========================================================

    print("\n" + "=" * 70)
    print("CROSS-SPLIT VALIDATION")
    print("=" * 70)

    X_train = results["train"]["X"]
    Y_train = results["train"]["Y"]

    X_val = results["validation"]["X"]
    Y_val = results["validation"]["Y"]

    X_test = results["test"]["X"]
    Y_test = results["test"]["Y"]

    # --------------------------------------------------------
    # Feature dimensions
    # --------------------------------------------------------

    assert X_train.shape[1:] == (
        NUM_CELLS,
        NUM_FEATURES,
    )

    assert X_val.shape[1:] == (
        NUM_CELLS,
        NUM_FEATURES,
    )

    assert X_test.shape[1:] == (
        NUM_CELLS,
        NUM_FEATURES,
    )

    print("All X feature dimensions: PASS")

    # --------------------------------------------------------
    # Target dimensions
    # --------------------------------------------------------

    assert Y_train.shape[1] == NUM_CELLS
    assert Y_val.shape[1] == NUM_CELLS
    assert Y_test.shape[1] == NUM_CELLS

    print("All Y node dimensions: PASS")

    # --------------------------------------------------------
    # Window counts
    # --------------------------------------------------------

    assert X_train.shape[0] == EXPECTED_TRAIN_WINDOWS
    assert X_val.shape[0] == EXPECTED_VAL_WINDOWS
    assert X_test.shape[0] == EXPECTED_TEST_WINDOWS

    print("All window counts: PASS")

    # --------------------------------------------------------
    # No accidental overlap in split windows
    # --------------------------------------------------------

    train_windows = set(
        EXPECTED_WINDOWS["train"]
    )

    val_windows = set(
        EXPECTED_WINDOWS["validation"]
    )

    test_windows = set(
        EXPECTED_WINDOWS["test"]
    )

    assert not train_windows & val_windows
    assert not train_windows & test_windows
    assert not val_windows & test_windows

    all_windows = sorted(
        train_windows
        | val_windows
        | test_windows
    )

    assert all_windows == list(range(502))

    print(
        "Train/validation/test window coverage "
        "0 → 501: PASS"
    )

    # --------------------------------------------------------
    # Overall tensor sizes
    # --------------------------------------------------------

    total_instances = (
        X_train.shape[0]
        + X_val.shape[0]
        + X_test.shape[0]
    )

    print(
        "\nTotal input windows:",
        total_instances,
    )

    assert total_instances == 502

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL TENSOR SUMMARY")
    print("=" * 70)

    print(
        "\nTrain:"
        f"\n  X_train = {tuple(X_train.shape)}"
        f"\n  Y_train = {tuple(Y_train.shape)}"
    )

    print(
        "\nValidation:"
        f"\n  X_val   = {tuple(X_val.shape)}"
        f"\n  Y_val   = {tuple(Y_val.shape)}"
    )

    print(
        "\nTest:"
        f"\n  X_test  = {tuple(X_test.shape)}"
        f"\n  Y_test  = {tuple(Y_test.shape)}"
    )

    print("\nFeature count: 12")
    print("Node count: 14300")
    print("Total input windows: 502")

    print("\nFeature order:")
    for i, feature in enumerate(FEATURE_COLUMNS):
        print(f"  {i}: {feature}")

    print("\n" + "=" * 70)
    print("ALL TENSOR VALIDATION CHECKS PASSED")
    print("=" * 70)

    print(
        "\nFIRMS + ERA5 tensors are ready for GNN training."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()