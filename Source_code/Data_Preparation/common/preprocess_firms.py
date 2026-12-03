from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Study region
# --------------------------------------------------

WEST = 74.0
EAST = 87.0
SOUTH = 15.5
NORTH = 26.5


# --------------------------------------------------
# Paths
# --------------------------------------------------

INPUT_DIR = Path(
    "data/raw/firms/viirs_snpp"
)

OUTPUT_DIR = Path(
    "data/interim"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR / "firms_snpp_clean.csv"
)


# --------------------------------------------------
# Expected FIRMS columns
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "frp",
    "daynight",
    "type",
]


# --------------------------------------------------
# Find raw FIRMS files
# --------------------------------------------------

files = sorted(
    INPUT_DIR.rglob("*.csv")
)

print(
    f"Found {len(files)} raw FIRMS files."
)

if not files:
    raise FileNotFoundError(
        "No FIRMS CSV files found."
    )


# --------------------------------------------------
# Read and combine
# --------------------------------------------------

dataframes = []

for file in files:

    print(f"Reading: {file}")

    df = pd.read_csv(file)

    missing = [
        col
        for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{file} is missing columns: {missing}"
        )

    dataframes.append(
        df[REQUIRED_COLUMNS]
    )


df = pd.concat(
    dataframes,
    ignore_index=True
)


# --------------------------------------------------
# Standardize data types
# --------------------------------------------------

df["acq_date"] = pd.to_datetime(
    df["acq_date"]
)

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

df["frp"] = pd.to_numeric(
    df["frp"],
    errors="coerce"
)

df["acq_time"] = pd.to_numeric(
    df["acq_time"],
    errors="coerce"
)


# --------------------------------------------------
# Remove rows with invalid coordinates
# --------------------------------------------------

missing_coordinates = (
    df["latitude"].isna()
    | df["longitude"].isna()
)

print(
    "Rows with missing coordinates:",
    missing_coordinates.sum()
)

df = df[
    ~missing_coordinates
].copy()


# --------------------------------------------------
# Remove exact duplicates
# --------------------------------------------------

before = len(df)

df = df.drop_duplicates()

after = len(df)

print(
    f"Removed {before - after} "
    "exact duplicate rows."
)


# --------------------------------------------------
# Validate coordinates
# --------------------------------------------------

valid_coordinates = (
    (df["latitude"] >= SOUTH)
    & (df["latitude"] <= NORTH)
    & (df["longitude"] >= WEST)
    & (df["longitude"] <= EAST)
)

invalid_count = (
    ~valid_coordinates
).sum()

print(
    f"Removing {invalid_count} "
    "rows outside study region."
)

df = df[
    valid_coordinates
].copy()


# --------------------------------------------------
# Boundary observations
# --------------------------------------------------

north_boundary = (
    df["latitude"] == NORTH
).sum()

east_boundary = (
    df["longitude"] == EAST
).sum()

south_boundary = (
    df["latitude"] == SOUTH
).sum()

west_boundary = (
    df["longitude"] == WEST
).sum()

print()
print("Boundary observations:")
print("  North (26.5):", north_boundary)
print("  South (15.5):", south_boundary)
print("  East  (87.0):", east_boundary)
print("  West  (74.0):", west_boundary)


# --------------------------------------------------
# Sort chronologically
# --------------------------------------------------

df = df.sort_values(
    ["acq_date", "acq_time"]
).reset_index(
    drop=True
)


# --------------------------------------------------
# Save
# --------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print()
print("=" * 60)
print("FIRMS PREPROCESSING COMPLETE")
print("=" * 60)

print(
    f"Rows: {len(df)}"
)

print(
    f"Date range: "
    f"{df['acq_date'].min().date()} → "
    f"{df['acq_date'].max().date()}"
)

print(
    "Latitude range:",
    df["latitude"].min(),
    "→",
    df["latitude"].max()
)

print(
    "Longitude range:",
    df["longitude"].min(),
    "→",
    df["longitude"].max()
)

print(
    f"Output: {OUTPUT_FILE}"
)