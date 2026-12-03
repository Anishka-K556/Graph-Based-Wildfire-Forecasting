from pathlib import Path
import pandas as pd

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

# ============================================================
# MISSING SRTM 1° TILES
# ============================================================

missing_tiles = [
    (15, 82),
    (15, 83),
    (15, 84),
    (15, 85),
    (15, 86),

    (16, 83),
    (16, 84),
    (16, 85),
    (16, 86),

    (17, 84),
    (17, 85),
    (17, 86),

    (18, 85),
    (18, 86),

]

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

print("=" * 70)
print("SRTM MISSING-TILE → AFFECTED GRID CELL CHECK")
print("=" * 70)

print(f"\nTotal grid cells: {len(df)}")
print(f"Expected cells:   {EXPECTED_CELLS}")

# ============================================================
# FIND CELLS AFFECTED BY MISSING TILES
# ============================================================

affected = []

for tile_lat, tile_lon in missing_tiles:

    # SRTM tile covers:
    # tile_lat       <= latitude < tile_lat + 1
    # tile_lon       <= longitude < tile_lon + 1

    tile_lat_min = tile_lat
    tile_lat_max = tile_lat + 1

    tile_lon_min = tile_lon
    tile_lon_max = tile_lon + 1

    mask = (
        (df["lat_min"] >= tile_lat_min) &
        (df["lat_max"] <= tile_lat_max) &
        (df["lon_min"] >= tile_lon_min) &
        (df["lon_max"] <= tile_lon_max)
    )

    matching = df.loc[mask].copy()

    matching["missing_srtm_tile"] = (
        f"N{tile_lat:02d}_E{tile_lon:03d}_1arc_v3.tif"
    )

    affected.append(matching)

affected_df = pd.concat(affected, ignore_index=True)

# ============================================================
# RESULTS
# ============================================================

print(f"\nMissing SRTM tiles: {len(missing_tiles)}")
print(f"Affected 0.1° cells: {len(affected_df)}")

print("\nCells affected by each missing tile:")
print("-" * 70)

counts = (
    affected_df
    .groupby("missing_srtm_tile")
    .size()
    .reset_index(name="affected_cells")
)

print(counts.to_string(index=False))

# ============================================================
# SAVE RESULTS
# ============================================================

output_dir = Path("data/processed/srtm")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "srtm_missing_affected_cells.csv"

affected_df.to_csv(output_file, index=False)

print("\n" + "=" * 70)
print(f"Saved affected cells to:")
print(output_file)
print("=" * 70)

print("\nFirst 20 affected cells:")
print(
    affected_df[
        [
            "cell_id",
            "lat_index",
            "lon_index",
            "lat_min",
            "lat_max",
            "lon_min",
            "lon_max",
            "missing_srtm_tile",
        ]
    ]
    .head(20)
    .to_string(index=False)
)