from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Study region
# --------------------------------------------------

WEST = 74.0
EAST = 87.0
SOUTH = 15.5
NORTH = 26.5

GRID_SIZE = 0.1


# --------------------------------------------------
# Calculate exact number of cells
# --------------------------------------------------

NUM_LAT_CELLS = int(
    round((NORTH - SOUTH) / GRID_SIZE)
)

NUM_LON_CELLS = int(
    round((EAST - WEST) / GRID_SIZE)
)

EXPECTED_CELLS = (
    NUM_LAT_CELLS * NUM_LON_CELLS
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

OUTPUT_DIR = Path(
    "data/processed"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

GRID_FILE = (
    OUTPUT_DIR / "spatial_grid.csv"
)

FIRMS_FILE = Path(
    "data/interim/firms_snpp_clean.csv"
)

FIRMS_OUTPUT = (
    OUTPUT_DIR / "firms_snpp_with_grid.csv"
)


# --------------------------------------------------
# Create grid
# --------------------------------------------------

lat_values = [
    round(
        SOUTH + i * GRID_SIZE,
        6
    )
    for i in range(NUM_LAT_CELLS)
]

lon_values = [
    round(
        WEST + i * GRID_SIZE,
        6
    )
    for i in range(NUM_LON_CELLS)
]


grid_rows = []

cell_id = 0

for lat_min in lat_values:

    for lon_min in lon_values:

        lat_max = round(
            lat_min + GRID_SIZE,
            6
        )

        lon_max = round(
            lon_min + GRID_SIZE,
            6
        )

        grid_rows.append(
            {
                "cell_id": cell_id,
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
            }
        )

        cell_id += 1


grid = pd.DataFrame(
    grid_rows
)


# --------------------------------------------------
# Validate grid
# --------------------------------------------------

assert len(grid) == EXPECTED_CELLS

assert grid["cell_id"].tolist() == list(
    range(EXPECTED_CELLS)
)

assert grid["lat_min"].min() == SOUTH
assert grid["lat_max"].max() == NORTH

assert grid["lon_min"].min() == WEST
assert grid["lon_max"].max() == EAST

assert grid["lat_max"].max() <= NORTH
assert grid["lon_max"].max() <= EAST


# --------------------------------------------------
# Save grid
# --------------------------------------------------

grid.to_csv(
    GRID_FILE,
    index=False
)


print()
print("=" * 60)
print("EXACT SPATIAL GRID CREATED")
print("=" * 60)

print("Latitude cells:", NUM_LAT_CELLS)
print("Longitude cells:", NUM_LON_CELLS)
print("Expected cells:", EXPECTED_CELLS)
print("Actual cells:", len(grid))

print(
    "Latitude:",
    grid["lat_min"].min(),
    "→",
    grid["lat_max"].max()
)

print(
    "Longitude:",
    grid["lon_min"].min(),
    "→",
    grid["lon_max"].max()
)

print(
    "Saved:",
    GRID_FILE
)


# --------------------------------------------------
# Load FIRMS
# --------------------------------------------------

print()
print("Loading FIRMS dataset...")

df = pd.read_csv(
    FIRMS_FILE,
    parse_dates=["acq_date"]
)


# --------------------------------------------------
# Calculate grid indices
# --------------------------------------------------

df["lat_index"] = (
    (df["latitude"] - SOUTH)
    / GRID_SIZE
).apply(
    lambda x: int(x // 1)
)

df["lon_index"] = (
    (df["longitude"] - WEST)
    / GRID_SIZE
).apply(
    lambda x: int(x // 1)
)


# --------------------------------------------------
# Handle exact upper boundaries
# --------------------------------------------------

df.loc[
    df["latitude"] == NORTH,
    "lat_index"
] = NUM_LAT_CELLS - 1

df.loc[
    df["longitude"] == EAST,
    "lon_index"
] = NUM_LON_CELLS - 1


# --------------------------------------------------
# Validate indices
# --------------------------------------------------

invalid_index = (
    (df["lat_index"] < 0)
    | (df["lat_index"] >= NUM_LAT_CELLS)
    | (df["lon_index"] < 0)
    | (df["lon_index"] >= NUM_LON_CELLS)
)

print(
    "Invalid grid indices:",
    invalid_index.sum()
)

if invalid_index.any():

    print(
        df.loc[
            invalid_index,
            [
                "latitude",
                "longitude",
                "lat_index",
                "lon_index"
            ]
        ].head()
    )

    raise ValueError(
        "Some FIRMS observations "
        "cannot be assigned to the grid."
    )


# --------------------------------------------------
# Calculate cell ID
# --------------------------------------------------

df["cell_id"] = (
    df["lat_index"] * NUM_LON_CELLS
    + df["lon_index"]
)


# --------------------------------------------------
# Validate cell IDs
# --------------------------------------------------

invalid_cells = (
    (df["cell_id"] < 0)
    | (df["cell_id"] >= EXPECTED_CELLS)
)

print(
    "Invalid cell assignments:",
    invalid_cells.sum()
)

if invalid_cells.any():

    raise ValueError(
        "Invalid cell IDs detected."
    )


# --------------------------------------------------
# Remove temporary columns
# --------------------------------------------------

df = df.drop(
    columns=[
        "lat_index",
        "lon_index"
    ]
)


# --------------------------------------------------
# Save
# --------------------------------------------------

df.to_csv(
    FIRMS_OUTPUT,
    index=False
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print()
print("=" * 60)
print("GRID ASSIGNMENT COMPLETE")
print("=" * 60)

print("FIRMS rows:", len(df))

print(
    "Unique cells containing fires:",
    df["cell_id"].nunique()
)

print(
    "Total possible cells:",
    EXPECTED_CELLS
)

print(
    "Cell ID range:",
    df["cell_id"].min(),
    "→",
    df["cell_id"].max()
)

print(
    "Output:",
    FIRMS_OUTPUT
)