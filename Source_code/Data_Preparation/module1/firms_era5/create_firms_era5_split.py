"""
Create train / validation / test splits for the FIRMS + ERA5
forecasting dataset.

IMPORTANT INDEXING CONVENTION
-----------------------------

The original FIRMS forecasting splits use TARGET window IDs:

    Train      1 -> 319
    Validation 320 -> 410
    Test       411 -> 502

The FIRMS + ERA5 forecasting dataset uses INPUT/CURRENT window IDs:

    0 -> 501

Therefore, to preserve the exact same forecasting instances, the
original target-window IDs are translated by:

    new_input_window_id = old_target_window_id - 1

Result:

    Train      0 -> 318
    Validation 319 -> 409
    Test       410 -> 501

This means:

    input window 0 -> predicts target window 1
    input window 1 -> predicts target window 2
    ...
    input window 501 -> predicts target window 502
"""

from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "firms_era5_forecasting_dataset.csv"
)

OLD_SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits_era5"
)


# ============================================================
# EXPECTED DATASET STRUCTURE
# ============================================================

EXPECTED_CELLS = 14300

# Forecasting dataset has:
#   input windows 0 -> 501
#   target windows 1 -> 502
EXPECTED_INPUT_WINDOWS = 502

# Each split should contain:
EXPECTED_TRAIN_WINDOWS = 319
EXPECTED_VAL_WINDOWS = 91
EXPECTED_TEST_WINDOWS = 92

EXPECTED_TRAIN_ROWS = EXPECTED_TRAIN_WINDOWS * EXPECTED_CELLS
EXPECTED_VAL_ROWS = EXPECTED_VAL_WINDOWS * EXPECTED_CELLS
EXPECTED_TEST_ROWS = EXPECTED_TEST_WINDOWS * EXPECTED_CELLS

EXPECTED_TOTAL_ROWS = (
    EXPECTED_TRAIN_ROWS
    + EXPECTED_VAL_ROWS
    + EXPECTED_TEST_ROWS
)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "cell_id",
    "window_id",
    "window_start",
    "window_end",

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

    "target_fire",
]


# ============================================================
# HELPER
# ============================================================

def validate_split(
    df,
    name,
    expected_windows,
    expected_rows,
):
    """
    Validate one split thoroughly.
    """

    print("\n" + "-" * 70)
    print(f"VALIDATING {name.upper()} SPLIT")
    print("-" * 70)

    # --------------------------------------------------------
    # Row count
    # --------------------------------------------------------

    print(f"{name} rows:", len(df))
    print("Expected:", expected_rows)

    if len(df) != expected_rows:
        raise ValueError(
            f"{name} row count mismatch.\n"
            f"Expected: {expected_rows}\n"
            f"Found:    {len(df)}"
        )

    # --------------------------------------------------------
    # Cell count
    # --------------------------------------------------------

    unique_cells = sorted(df["cell_id"].unique())

    print(f"{name} unique cells:", len(unique_cells))
    print("Expected:", EXPECTED_CELLS)

    if len(unique_cells) != EXPECTED_CELLS:
        raise ValueError(
            f"{name} does not contain exactly "
            f"{EXPECTED_CELLS} cells."
        )

    # --------------------------------------------------------
    # Cell IDs
    # --------------------------------------------------------

    expected_cells = list(range(EXPECTED_CELLS))

    if unique_cells != expected_cells:
        missing_cells = sorted(
            set(expected_cells) - set(unique_cells)
        )

        extra_cells = sorted(
            set(unique_cells) - set(expected_cells)
        )

        raise ValueError(
            f"{name} cell IDs are incorrect.\n"
            f"Missing cells: {missing_cells[:20]}\n"
            f"Extra cells:   {extra_cells[:20]}"
        )

    print(f"{name} cell IDs: MATCH")

    # --------------------------------------------------------
    # Window count
    # --------------------------------------------------------

    unique_windows = sorted(df["window_id"].unique())

    print(f"{name} windows:", len(unique_windows))
    print("Expected:", expected_windows)

    if len(unique_windows) != expected_windows:
        raise ValueError(
            f"{name} window count mismatch.\n"
            f"Expected: {expected_windows}\n"
            f"Found:    {len(unique_windows)}"
        )

    # --------------------------------------------------------
    # Every window must contain every cell
    # --------------------------------------------------------

    counts_per_window = (
        df.groupby("window_id")["cell_id"]
        .nunique()
    )

    bad_windows = counts_per_window[
        counts_per_window != EXPECTED_CELLS
    ]

    if len(bad_windows) > 0:
        raise ValueError(
            f"{name} has windows that do not contain all "
            f"{EXPECTED_CELLS} cells:\n"
            f"{bad_windows.head(20)}"
        )

    print(
        f"{name}: every window contains "
        f"all {EXPECTED_CELLS} cells."
    )

    # --------------------------------------------------------
    # Duplicate cell/window pairs
    # --------------------------------------------------------

    duplicate_keys = df.duplicated(
        subset=["window_id", "cell_id"]
    ).sum()

    print(f"{name} duplicate (window, cell) pairs:", duplicate_keys)

    if duplicate_keys != 0:
        raise ValueError(
            f"{name} contains duplicate "
            f"(window_id, cell_id) pairs."
        )

    # --------------------------------------------------------
    # NaN check
    # --------------------------------------------------------

    nan_count = df.isna().sum().sum()

    print(f"{name} total NaN values:", nan_count)

    if nan_count != 0:
        nan_columns = df.isna().sum()
        nan_columns = nan_columns[nan_columns > 0]

        raise ValueError(
            f"{name} contains NaNs:\n"
            f"{nan_columns}"
        )

    # --------------------------------------------------------
    # Binary target check
    # --------------------------------------------------------

    target_values = sorted(
        df["target_fire"].unique().tolist()
    )

    print(f"{name} target values:", target_values)

    if not set(target_values).issubset({0, 1}):
        raise ValueError(
            f"{name} target_fire contains values other "
            f"than 0 and 1."
        )

    # --------------------------------------------------------
    # Return
    # --------------------------------------------------------

    print(f"{name.upper()} VALIDATION: PASS")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATE FIRMS + ERA5 TRAIN / VALIDATION / TEST SPLITS")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nInput:")
    print(INPUT_FILE)

    print("\nOld split directory:")
    print(OLD_SPLIT_DIR)

    print("\nNew output directory:")
    print(OUTPUT_DIR)

    # ========================================================
    # CHECK INPUT FILES
    # ========================================================

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"FIRMS + ERA5 forecasting dataset not found:\n"
            f"{INPUT_FILE}"
        )

    old_train_file = OLD_SPLIT_DIR / "train.csv"
    old_val_file = OLD_SPLIT_DIR / "validation.csv"
    old_test_file = OLD_SPLIT_DIR / "test.csv"

    for file in [
        old_train_file,
        old_val_file,
        old_test_file,
    ]:
        if not file.exists():
            raise FileNotFoundError(
                f"Required existing FIRMS split not found:\n"
                f"{file}"
            )

    # ========================================================
    # LOAD FIRMS + ERA5 FORECASTING DATASET
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING FIRMS + ERA5 FORECASTING DATASET")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    print("Shape:", df.shape)

    # ========================================================
    # COLUMN VALIDATION
    # ========================================================

    print("\nChecking required columns...")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing_columns)
        )

    print("Required columns: PASS")

    # ========================================================
    # DATASET STRUCTURE
    # ========================================================

    print("\n" + "=" * 70)
    print("CHECKING DATASET STRUCTURE")
    print("=" * 70)

    unique_cells = sorted(df["cell_id"].unique())
    unique_windows = sorted(df["window_id"].unique())

    print("Rows:", len(df))
    print("Unique cells:", len(unique_cells))
    print("Cell range:", unique_cells[0], "→", unique_cells[-1])
    print("Unique input windows:", len(unique_windows))
    print(
        "Input window range:",
        unique_windows[0],
        "→",
        unique_windows[-1],
    )

    if len(df) != 7_178_600:
        raise ValueError(
            "Unexpected FIRMS + ERA5 forecasting row count.\n"
            f"Expected: 7,178,600\n"
            f"Found:    {len(df)}"
        )

    if len(unique_cells) != EXPECTED_CELLS:
        raise ValueError(
            f"Expected {EXPECTED_CELLS} cells, "
            f"found {len(unique_cells)}."
        )

    if unique_cells != list(range(EXPECTED_CELLS)):
        raise ValueError(
            "Cell IDs are not exactly 0 → 14299."
        )

    if unique_windows != list(range(EXPECTED_INPUT_WINDOWS)):
        raise ValueError(
            "Input window IDs are not exactly "
            "0 → 501."
        )

    print("Dataset structure: PASS")

    # ========================================================
    # DUPLICATE CHECK
    # ========================================================

    print("\nChecking duplicate (window_id, cell_id) pairs...")

    duplicate_count = df.duplicated(
        subset=["window_id", "cell_id"]
    ).sum()

    print("Duplicates:", duplicate_count)

    if duplicate_count != 0:
        raise ValueError(
            "Duplicate (window_id, cell_id) pairs detected."
        )

    print("Duplicate check: PASS")

    # ========================================================
    # LOAD EXISTING FIRMS SPLITS
    # ========================================================

    print("\n" + "=" * 70)
    print("LOADING EXISTING FIRMS SPLITS")
    print("=" * 70)

    old_train = pd.read_csv(old_train_file)
    old_val = pd.read_csv(old_val_file)
    old_test = pd.read_csv(old_test_file)

    print("Old train rows:", len(old_train))
    print("Old validation rows:", len(old_val))
    print("Old test rows:", len(old_test))

    # ========================================================
    # EXTRACT OLD TARGET WINDOW IDS
    # ========================================================

    print("\n" + "=" * 70)
    print("READING EXISTING FIRMS SPLIT BOUNDARIES")
    print("=" * 70)

    train_windows_old = sorted(
        old_train["window_id"].unique()
    )

    val_windows_old = sorted(
        old_val["window_id"].unique()
    )

    test_windows_old = sorted(
        old_test["window_id"].unique()
    )

    print(
        "Existing FIRMS train target windows:",
        len(train_windows_old),
        f"({train_windows_old[0]} → {train_windows_old[-1]})",
    )

    print(
        "Existing FIRMS validation target windows:",
        len(val_windows_old),
        f"({val_windows_old[0]} → {val_windows_old[-1]})",
    )

    print(
        "Existing FIRMS test target windows:",
        len(test_windows_old),
        f"({test_windows_old[0]} → {test_windows_old[-1]})",
    )

    # ========================================================
    # VALIDATE OLD SPLITS
    # ========================================================

    if len(train_windows_old) != EXPECTED_TRAIN_WINDOWS:
        raise ValueError(
            "Unexpected number of old FIRMS train windows.\n"
            f"Expected: {EXPECTED_TRAIN_WINDOWS}\n"
            f"Found:    {len(train_windows_old)}"
        )

    if len(val_windows_old) != EXPECTED_VAL_WINDOWS:
        raise ValueError(
            "Unexpected number of old FIRMS validation windows.\n"
            f"Expected: {EXPECTED_VAL_WINDOWS}\n"
            f"Found:    {len(val_windows_old)}"
        )

    if len(test_windows_old) != EXPECTED_TEST_WINDOWS:
        raise ValueError(
            "Unexpected number of old FIRMS test windows.\n"
            f"Expected: {EXPECTED_TEST_WINDOWS}\n"
            f"Found:    {len(test_windows_old)}"
        )

    # ========================================================
    # CHECK OLD SPLIT OVERLAP
    # ========================================================

    train_old_set = set(train_windows_old)
    val_old_set = set(val_windows_old)
    test_old_set = set(test_windows_old)

    if train_old_set & val_old_set:
        raise ValueError(
            "Old FIRMS train and validation windows overlap."
        )

    if train_old_set & test_old_set:
        raise ValueError(
            "Old FIRMS train and test windows overlap."
        )

    if val_old_set & test_old_set:
        raise ValueError(
            "Old FIRMS validation and test windows overlap."
        )

    print("Old split overlap check: PASS")

    # ========================================================
    # TRANSLATE TARGET WINDOWS -> INPUT WINDOWS
    # ========================================================

    print("\n" + "=" * 70)
    print("TRANSLATING OLD SPLIT BOUNDARIES")
    print("=" * 70)

    print("Existing FIRMS split IDs:")
    print(
        f"Train:      "
        f"{train_windows_old[0]} → {train_windows_old[-1]}"
    )
    print(
        f"Validation: "
        f"{val_windows_old[0]} → {val_windows_old[-1]}"
    )
    print(
        f"Test:       "
        f"{test_windows_old[0]} → {test_windows_old[-1]}"
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Old split ID = TARGET window
    # New dataset ID = INPUT window
    #
    # Therefore:
    #
    # new ID = old ID - 1
    # --------------------------------------------------------

    train_windows_new = [
        window_id - 1
        for window_id in train_windows_old
    ]

    val_windows_new = [
        window_id - 1
        for window_id in val_windows_old
    ]

    test_windows_new = [
        window_id - 1
        for window_id in test_windows_old
    ]

    print("\nTranslated FIRMS + ERA5 input-window IDs:")
    print(
        f"Train:      "
        f"{train_windows_new[0]} → {train_windows_new[-1]}"
    )
    print(
        f"Validation: "
        f"{val_windows_new[0]} → {val_windows_new[-1]}"
    )
    print(
        f"Test:       "
        f"{test_windows_new[0]} → {test_windows_new[-1]}"
    )

    # ========================================================
    # VALIDATE TRANSLATED COVERAGE
    # ========================================================

    train_set = set(train_windows_new)
    val_set = set(val_windows_new)
    test_set = set(test_windows_new)

    # Check overlap after translation
    if train_set & val_set:
        raise ValueError(
            "Translated train and validation windows overlap."
        )

    if train_set & test_set:
        raise ValueError(
            "Translated train and test windows overlap."
        )

    if val_set & test_set:
        raise ValueError(
            "Translated validation and test windows overlap."
        )

    all_translated_windows = sorted(
        train_set | val_set | test_set
    )

    expected_windows = list(
        range(EXPECTED_INPUT_WINDOWS)
    )

    print("\nTranslated total unique windows:")
    print(len(all_translated_windows))

    print(
        "Expected:",
        EXPECTED_INPUT_WINDOWS,
    )

    if all_translated_windows != expected_windows:

        missing = sorted(
            set(expected_windows)
            - set(all_translated_windows)
        )

        extra = sorted(
            set(all_translated_windows)
            - set(expected_windows)
        )

        raise ValueError(
            "Translated FIRMS splits do not cover exactly "
            "input window IDs 0 through 501.\n"
            f"Missing: {missing}\n"
            f"Extra: {extra}"
        )

    print(
        "Translated splits cover exactly "
        "input windows 0 → 501."
    )

    # ========================================================
    # CREATE NEW SPLITS
    # ========================================================

    print("\n" + "=" * 70)
    print("CREATING FIRMS + ERA5 SPLITS")
    print("=" * 70)

    train_df = df[
        df["window_id"].isin(train_set)
    ].copy()

    val_df = df[
        df["window_id"].isin(val_set)
    ].copy()

    test_df = df[
        df["window_id"].isin(test_set)
    ].copy()

    print("\nCreated:")
    print("Train:", train_df.shape)
    print("Validation:", val_df.shape)
    print("Test:", test_df.shape)

    # ========================================================
    # VALIDATE EACH SPLIT
    # ========================================================

    validate_split(
        train_df,
        "train",
        EXPECTED_TRAIN_WINDOWS,
        EXPECTED_TRAIN_ROWS,
    )

    validate_split(
        val_df,
        "validation",
        EXPECTED_VAL_WINDOWS,
        EXPECTED_VAL_ROWS,
    )

    validate_split(
        test_df,
        "test",
        EXPECTED_TEST_WINDOWS,
        EXPECTED_TEST_ROWS,
    )

    # ========================================================
    # EXACT WINDOW-ID MATCH
    # ========================================================

    print("\n" + "=" * 70)
    print("CHECKING EXACT WINDOW BOUNDARIES")
    print("=" * 70)

    actual_train_windows = sorted(
        train_df["window_id"].unique()
    )

    actual_val_windows = sorted(
        val_df["window_id"].unique()
    )

    actual_test_windows = sorted(
        test_df["window_id"].unique()
    )

    if actual_train_windows != train_windows_new:
        raise ValueError(
            "Train window IDs do not match translated "
            "FIRMS boundaries."
        )

    if actual_val_windows != val_windows_new:
        raise ValueError(
            "Validation window IDs do not match translated "
            "FIRMS boundaries."
        )

    if actual_test_windows != test_windows_new:
        raise ValueError(
            "Test window IDs do not match translated "
            "FIRMS boundaries."
        )

    print("Train window IDs: MATCH")
    print("Validation window IDs: MATCH")
    print("Test window IDs: MATCH")

    print("\nExact boundaries:")
    print(
        f"Train:      "
        f"{actual_train_windows[0]} → "
        f"{actual_train_windows[-1]}"
    )
    print(
        f"Validation: "
        f"{actual_val_windows[0]} → "
        f"{actual_val_windows[-1]}"
    )
    print(
        f"Test:       "
        f"{actual_test_windows[0]} → "
        f"{actual_test_windows[-1]}"
    )

    # ========================================================
    # FINAL ROW COUNT CHECK
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL ROW COUNT CHECK")
    print("=" * 70)

    total_rows = (
        len(train_df)
        + len(val_df)
        + len(test_df)
    )

    print("Train rows:", len(train_df))
    print("Validation rows:", len(val_df))
    print("Test rows:", len(test_df))
    print("Total:", total_rows)
    print("Expected:", EXPECTED_TOTAL_ROWS)

    if len(train_df) != EXPECTED_TRAIN_ROWS:
        raise ValueError("Train row count is incorrect.")

    if len(val_df) != EXPECTED_VAL_ROWS:
        raise ValueError(
            "Validation row count is incorrect."
        )

    if len(test_df) != EXPECTED_TEST_ROWS:
        raise ValueError("Test row count is incorrect.")

    if total_rows != EXPECTED_TOTAL_ROWS:
        raise ValueError(
            "Combined split row count is incorrect."
        )

    print("Row count check: PASS")

    # ========================================================
    # CHECK SPLITS RECONSTRUCT ORIGINAL DATASET
    # ========================================================

    print("\n" + "=" * 70)
    print("CHECKING SPLIT RECONSTRUCTION")
    print("=" * 70)

    if total_rows != len(df):
        raise ValueError(
            "Train + validation + test rows do not equal "
            "the complete forecasting dataset."
        )

    print(
        "Train + validation + test rows = "
        "complete dataset rows."
    )

    # ========================================================
    # TARGET DISTRIBUTION
    # ========================================================

    print("\n" + "=" * 70)
    print("TARGET DISTRIBUTION")
    print("=" * 70)

    for name, split in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df),
    ]:

        positives = int(
            split["target_fire"].sum()
        )

        negatives = len(split) - positives

        ratio = positives / len(split)

        print(f"\n{name}:")
        print("  Positive:", positives)
        print("  Negative:", negatives)
        print("  Positive ratio:", ratio)

    # ========================================================
    # CREATE OUTPUT DIRECTORY
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # SAVE
    # ========================================================

    print("\n" + "=" * 70)
    print("SAVING SPLITS")
    print("=" * 70)

    train_output = OUTPUT_DIR / "train.csv"
    val_output = OUTPUT_DIR / "validation.csv"
    test_output = OUTPUT_DIR / "test.csv"

    train_df.to_csv(
        train_output,
        index=False,
    )

    val_df.to_csv(
        val_output,
        index=False,
    )

    test_df.to_csv(
        test_output,
        index=False,
    )

    print("\nSaved:")
    print(train_output)
    print(val_output)
    print(test_output)

    # ========================================================
    # RELOAD AND FINAL VALIDATION
    # ========================================================

    print("\n" + "=" * 70)
    print("RELOADING SAVED FILES")
    print("=" * 70)

    saved_train = pd.read_csv(train_output)
    saved_val = pd.read_csv(val_output)
    saved_test = pd.read_csv(test_output)

    print("Saved train:", saved_train.shape)
    print("Saved validation:", saved_val.shape)
    print("Saved test:", saved_test.shape)

    # --------------------------------------------------------
    # Saved row counts
    # --------------------------------------------------------

    assert len(saved_train) == EXPECTED_TRAIN_ROWS
    assert len(saved_val) == EXPECTED_VAL_ROWS
    assert len(saved_test) == EXPECTED_TEST_ROWS

    # --------------------------------------------------------
    # Saved window IDs
    # --------------------------------------------------------

    assert (
        sorted(saved_train["window_id"].unique())
        == train_windows_new
    )

    assert (
        sorted(saved_val["window_id"].unique())
        == val_windows_new
    )

    assert (
        sorted(saved_test["window_id"].unique())
        == test_windows_new
    )

    # --------------------------------------------------------
    # Saved cell IDs
    # --------------------------------------------------------

    assert (
        sorted(saved_train["cell_id"].unique())
        == list(range(EXPECTED_CELLS))
    )

    assert (
        sorted(saved_val["cell_id"].unique())
        == list(range(EXPECTED_CELLS))
    )

    assert (
        sorted(saved_test["cell_id"].unique())
        == list(range(EXPECTED_CELLS))
    )

    # --------------------------------------------------------
    # Saved NaNs
    # --------------------------------------------------------

    assert saved_train.isna().sum().sum() == 0
    assert saved_val.isna().sum().sum() == 0
    assert saved_test.isna().sum().sum() == 0

    # ========================================================
    # FINAL SUCCESS
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    print("Train rows:     ", len(saved_train))
    print("Validation rows:", len(saved_val))
    print("Test rows:      ", len(saved_test))

    print("\nTrain window IDs:")
    print(
        saved_train["window_id"].min(),
        "→",
        saved_train["window_id"].max(),
    )

    print("Validation window IDs:")
    print(
        saved_val["window_id"].min(),
        "→",
        saved_val["window_id"].max(),
    )

    print("Test window IDs:")
    print(
        saved_test["window_id"].min(),
        "→",
        saved_test["window_id"].max(),
    )

    print("\nTrain cell IDs:")
    print(
        saved_train["cell_id"].min(),
        "→",
        saved_train["cell_id"].max(),
    )

    print("Validation cell IDs:")
    print(
        saved_val["cell_id"].min(),
        "→",
        saved_val["cell_id"].max(),
    )

    print("Test cell IDs:")
    print(
        saved_test["cell_id"].min(),
        "→",
        saved_test["cell_id"].max(),
    )

    print("\n" + "=" * 70)
    print("ALL VALIDATION CHECKS PASSED")
    print("=" * 70)

    print(
        "\nFIRMS + ERA5 splits are ready for tensor generation."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()