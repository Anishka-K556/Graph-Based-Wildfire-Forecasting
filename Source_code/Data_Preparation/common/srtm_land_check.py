from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


# ============================================================
# PATHS
# ============================================================

SRTM_AFFECTED_FILE = Path(
    "data/processed/srtm/srtm_missing_affected_cells.csv"
)

NATURAL_EARTH_FILE = Path(
    "data/raw/natural_earth/ne_10m_land.shp"
)

OUTPUT_FILE = Path(
    "data/processed/srtm/srtm_affected_cells_land_fraction.csv"
)


# ============================================================
# LOAD AFFECTED SRTM CELLS
# ============================================================

print("=" * 70)
print("SRTM-AFFECTED CELLS → NATURAL EARTH LAND FRACTION")
print("=" * 70)

print("\nLoading affected SRTM cells...")

cells = pd.read_csv(SRTM_AFFECTED_FILE)

# Only one row per cell
cells = cells.drop_duplicates(subset="cell_id").copy()

print(f"Unique affected cells: {len(cells):,}")


# ============================================================
# CREATE GRID CELL POLYGONS
# ============================================================

print("\nCreating 0.1° grid polygons...")

cells["geometry"] = cells.apply(
    lambda row: box(
        row["lon_min"],
        row["lat_min"],
        row["lon_max"],
        row["lat_max"]
    ),
    axis=1
)

grid = gpd.GeoDataFrame(
    cells,
    geometry="geometry",
    crs="EPSG:4326"
)

print(f"Grid CRS: {grid.crs}")


# ============================================================
# LOAD NATURAL EARTH LAND
# ============================================================

print("\nLoading Natural Earth land polygons...")

land = gpd.read_file(NATURAL_EARTH_FILE)

print(f"Natural Earth CRS: {land.crs}")
print(f"Natural Earth polygons: {len(land):,}")


# Make sure both datasets use WGS84.
if land.crs != grid.crs:
    land = land.to_crs(grid.crs)


# ============================================================
# CLIP LAND TO STUDY GRID
# ============================================================

print("\nCalculating land area inside each affected cell...")

# Only use land polygons that intersect our affected cells.
land = gpd.clip(land, grid)

print(f"Intersecting land polygons: {len(land):,}")


# ============================================================
# USE EQUAL-AREA PROJECTION FOR AREA CALCULATION
# ============================================================

print("\nProjecting to equal-area CRS...")

# World Mollweide equal-area projection.
AREA_CRS = "ESRI:54009"

grid_area = grid.to_crs(AREA_CRS)
land_area = land.to_crs(AREA_CRS)


# ============================================================
# CELL AREA
# ============================================================

grid_area["cell_area_m2"] = grid_area.geometry.area


# ============================================================
# LAND AREA PER CELL
# ============================================================

# Spatial join: assign each land polygon to the cells it intersects.
joined = gpd.sjoin(
    land_area,
    grid_area[["cell_id", "geometry"]],
    how="inner",
    predicate="intersects"
)

# Calculate the intersection geometry for each pair.
joined["intersection_area_m2"] = 0.0

for idx, row in joined.iterrows():

    cell_geom = grid_area.loc[
        grid_area["cell_id"] == row["cell_id"],
        "geometry"
    ]

    if len(cell_geom) == 0:
        continue

    cell_geom = cell_geom.iloc[0]

    joined.loc[idx, "intersection_area_m2"] = (
        row["geometry"].intersection(cell_geom).area
    )


land_area_by_cell = (
    joined
    .groupby("cell_id")["intersection_area_m2"]
    .sum()
    .reset_index(name="land_area_m2")
)


# ============================================================
# MERGE BACK TO ALL AFFECTED CELLS
# ============================================================

result = grid_area[
    [
        "cell_id",
        "lat_index",
        "lon_index",
        "lat_min",
        "lat_max",
        "lon_min",
        "lon_max",
        "cell_area_m2"
    ]
].copy()

result = result.merge(
    land_area_by_cell,
    on="cell_id",
    how="left"
)

result["land_area_m2"] = (
    result["land_area_m2"]
    .fillna(0)
)


# ============================================================
# LAND / OCEAN FRACTION
# ============================================================

result["land_fraction"] = (
    result["land_area_m2"] /
    result["cell_area_m2"]
)

result["ocean_fraction"] = (
    1.0 - result["land_fraction"]
)


# ============================================================
# CLASSIFICATION
# ============================================================

def classify(frac):

    if frac < 0.01:
        return "OCEAN"

    elif frac < 0.99:
        return "COASTAL"

    else:
        return "LAND"


result["classification"] = (
    result["land_fraction"]
    .apply(classify)
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("RESULT")
print("=" * 70)

print(f"\nTotal affected cells: {len(result):,}")

print("\nClassification:")
print(
    result["classification"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nPercentages:")

classification_pct = (
    result["classification"]
    .value_counts(normalize=True)
    .mul(100)
    .sort_index()
)

for name, pct in classification_pct.items():
    print(f"{name:10s}: {pct:6.2f}%")


# ============================================================
# FIRE-ACTIVE CELLS
# ============================================================

firms_summary_file = Path(
    "data/processed/srtm/"
    "srtm_affected_cells_firms_summary.csv"
)

if firms_summary_file.exists():

    print("\nLoading FIRMS activity information...")

    firms = pd.read_csv(firms_summary_file)

    result = result.merge(
        firms[
            [
                "cell_id",
                "has_firms_data",
                "total_fire_count",
                "has_fire_activity"
            ]
        ],
        on="cell_id",
        how="left"
    )

    print("\nClassification + FIRMS activity:")

    cross = pd.crosstab(
        result["classification"],
        result["has_fire_activity"]
    )

    print(cross.to_string())


# ============================================================
# EXAMPLES
# ============================================================

print("\n" + "=" * 70)
print("EXAMPLE CELLS")
print("=" * 70)

print(
    result[
        [
            "cell_id",
            "lat_min",
            "lat_max",
            "lon_min",
            "lon_max",
            "land_fraction",
            "ocean_fraction",
            "classification"
        ]
    ]
    .sort_values("cell_id")
    .head(30)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("SAVED")
print("=" * 70)

print(f"\n{OUTPUT_FILE}")
print("\nDone.")