from pathlib import Path
import re

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds


# ============================================================
# STUDY GRID
# ============================================================

WEST = 74.0
EAST = 87.0
SOUTH = 15.5
NORTH = 26.5
GRID_SIZE = 0.1

NUM_LAT_CELLS = 110
NUM_LON_CELLS = 130
EXPECTED_CELLS = 14300

SRTM_DIR = Path("data/raw/srtm")
OUTPUT_DIR = Path("data/processed/srtm")
OUTPUT_FILE = OUTPUT_DIR / "srtm_0.1deg_features.csv"


# ============================================================
# HELPERS
# ============================================================

def tile_filename(lat_index, lon_index):
    """
    Return the expected SRTM filename for a 1° tile.

    Example:
        n22_e084_1arc_v3.tif
    """
    return f"n{lat_index:02d}_e{lon_index:03d}_1arc_v3.tif"


def get_tile_path(tile_lat, tile_lon):
    """
    Find an SRTM tile in the SRTM directory.

    Primary expected name:
        n22_e084_1arc_v3.tif

    Also checks case-insensitively so filename case does not
    cause problems on different systems.
    """
    expected = SRTM_DIR / tile_filename(tile_lat, tile_lon)

    if expected.exists():
        return expected

    expected_lower = expected.name.lower()

    for path in SRTM_DIR.glob("*.tif"):
        if path.name.lower() == expected_lower:
            return path

    return None


# ============================================================
# FIND AVAILABLE SRTM TILES
# ============================================================

print("=" * 70)
print("SRTM → 0.1° GRID AGGREGATION")
print("=" * 70)

print(f"\nSRTM directory:")
print(SRTM_DIR.resolve())

available_tiles = {}

for tile_lat in range(15, 27):
    for tile_lon in range(74, 87):

        path = get_tile_path(tile_lat, tile_lon)

        if path is not None:
            available_tiles[(tile_lat, tile_lon)] = path

print(f"\nAvailable SRTM tiles: {len(available_tiles)}")
print(f"Missing SRTM tiles:   {156 - len(available_tiles)}")


# ============================================================
# BUILD ALL 14,300 GRID CELLS
# ============================================================

cells = []

for lat_index in range(NUM_LAT_CELLS):

    lat_min = SOUTH + lat_index * GRID_SIZE
    lat_max = lat_min + GRID_SIZE

    for lon_index in range(NUM_LON_CELLS):

        lon_min = WEST + lon_index * GRID_SIZE
        lon_max = lon_min + GRID_SIZE

        cell_id = lat_index * NUM_LON_CELLS + lon_index

        cells.append({
            "cell_id": cell_id,
            "lat_index": lat_index,
            "lon_index": lon_index,
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lon_min": lon_min,
            "lon_max": lon_max,
        })

df = pd.DataFrame(cells)

assert len(df) == EXPECTED_CELLS

print(f"\nGrid cells: {len(df)}")


# ============================================================
# INITIALIZE SRTM FEATURES
# ============================================================

df["mean_elevation"] = np.nan
df["min_elevation"] = np.nan
df["max_elevation"] = np.nan
df["std_elevation"] = np.nan
df["valid_pixel_count"] = 0


# ============================================================
# PROCESS EACH GRID CELL
# ============================================================

print("\nProcessing grid cells...")
print("-" * 70)

processed = 0
missing = 0

for idx, row in df.iterrows():

    cell_lat_min = row["lat_min"]
    cell_lat_max = row["lat_max"]

    cell_lon_min = row["lon_min"]
    cell_lon_max = row["lon_max"]

    # --------------------------------------------------------
    # Determine which 1° SRTM tile contains this cell.
    # --------------------------------------------------------

    tile_lat = int(np.floor(cell_lat_min))
    tile_lon = int(np.floor(cell_lon_min))

    tile_path = get_tile_path(tile_lat, tile_lon)

    if tile_path is None:
        missing += 1
        continue

    # --------------------------------------------------------
    # Read only the raster window corresponding to this cell.
    # --------------------------------------------------------

    with rasterio.open(tile_path) as src:

        window = from_bounds(
            cell_lon_min,
            cell_lat_min,
            cell_lon_max,
            cell_lat_max,
            transform=src.transform,
        )

        # Round outward so the entire cell is covered.
        window = window.round_offsets().round_lengths()

        data = src.read(
            1,
            window=window,
            masked=True,
        )

        # ----------------------------------------------------
        # Extract valid elevation pixels.
        # ----------------------------------------------------

        values = data.compressed()

        if len(values) == 0:
            missing += 1
            continue

        values = values.astype(np.float64)

        df.at[idx, "mean_elevation"] = np.mean(values)
        df.at[idx, "min_elevation"] = np.min(values)
        df.at[idx, "max_elevation"] = np.max(values)
        df.at[idx, "std_elevation"] = np.std(values)
        df.at[idx, "valid_pixel_count"] = len(values)

        processed += 1

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (processed + missing) % 500 == 0:
        print(
            f"Processed: {processed + missing:5d} / {EXPECTED_CELLS} "
            f"| Valid: {processed:5d} "
            f"| Missing: {missing:5d}"
        )


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION")
print("=" * 70)

print(f"\nTotal cells:       {len(df)}")
print(f"Cells with SRTM:   {processed}")
print(f"Cells without SRTM: {missing}")

print("\nElevation summary:")

print(
    df[
        [
            "mean_elevation",
            "min_elevation",
            "max_elevation",
            "std_elevation",
        ]
    ].describe()
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 70)
print("SAVED")
print("=" * 70)

print(f"\nOutput:")
print(OUTPUT_FILE)

print(f"\nRows: {len(df)}")
print(f"Columns: {len(df.columns)}")

print("\nFirst 10 rows:")
print(df.head(10).to_string(index=False))