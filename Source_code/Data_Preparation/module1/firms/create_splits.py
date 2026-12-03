from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

INPUT_FILE = Path(
    "data/processed/forecasting_dataset.csv"
)

OUTPUT_DIR = Path(
    "data/processed/splits"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# Load
# --------------------------------------------------

print("Loading forecasting dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=[
        "window_start",
        "window_end"
    ]
)

print("Total rows:", len(df))


# --------------------------------------------------
# Temporal split
# --------------------------------------------------

train = df[
    df["window_start"].dt.year <= 2021
].copy()

validation = df[
    (
        df["window_start"].dt.year >= 2022
    )
    &
    (
        df["window_start"].dt.year <= 2023
    )
].copy()

test = df[
    df["window_start"].dt.year >= 2024
].copy()


# --------------------------------------------------
# Save
# --------------------------------------------------

train_file = (
    OUTPUT_DIR / "train.csv"
)

validation_file = (
    OUTPUT_DIR / "validation.csv"
)

test_file = (
    OUTPUT_DIR / "test.csv"
)

train.to_csv(
    train_file,
    index=False
)

validation.to_csv(
    validation_file,
    index=False
)

test.to_csv(
    test_file,
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print()
print("=" * 55)
print("TEMPORAL SPLIT COMPLETE")
print("=" * 55)

print()
print("TRAIN")
print("Rows:", len(train))
print(
    "Date:",
    train["window_start"].min(),
    "→",
    train["window_start"].max()
)
print(
    "Positive ratio:",
    train["target_fire"].mean()
)

print()
print("VALIDATION")
print("Rows:", len(validation))
print(
    "Date:",
    validation["window_start"].min(),
    "→",
    validation["window_start"].max()
)
print(
    "Positive ratio:",
    validation["target_fire"].mean()
)

print()
print("TEST")
print("Rows:", len(test))
print(
    "Date:",
    test["window_start"].min(),
    "→",
    test["window_start"].max()
)
print(
    "Positive ratio:",
    test["target_fire"].mean()
)

print()
print("Files saved to:", OUTPUT_DIR)