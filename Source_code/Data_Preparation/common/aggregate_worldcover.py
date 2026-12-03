from pathlib import Path
import re

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


# ============================================================
# PROJECT / GRID CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "worldcover"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "worldcover"

OUTPUT_FILE = OUTPUT_DIR / "worldcover_0.1deg_features.csv"


# Existing FIRMS grid
WEST = 74.0
EAST = 87.0
SOUTH = 15.5
NORTH = 26.5

GRID_SIZE = 0.1

NUM_LAT_CELLS = 110
NUM_LON_CELLS = 130
EXPECTED_CELLS = 14300


# ============================================================
# WORLDCOVER CLASSES
# ============================================================

WORLD_COVER_CLASSES = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built_up",
    60: "bare_sparse",
    70: "snow_ice",
    80: "water",
    90: "wetland",
    95: "mangrove",
    100: "moss_lichen",
}

CLASS_VALUES = np.array(
    list(WORLD_COVER_CLASSES.keys()),
    dtype=np.uint8,
)

CLASS_NAMES = list(WORLD_COVER_CLASSES.values())


# WorldCover 2021 v200 uses 10 m pixels.
# In EPSG:4326 this corresponds to approximately 1/12000 degree.
PIXELS_PER_GRID_CELL = 1200


# ============================================================
# TILE NAME PARSER
# ============================================================

TILE_PATTERN = re.compile(
    r"ESA_WorldCover_10m_2021_v200_N(\d+)E(\d+)_Map\.tif"
)


def parse_tile_name(filename):
    """
    Extract lower-left tile latitude and longitude.

    Example:
        N15E072 -> tile_lat=15, tile_lon=72
    """

    match = TILE_PATTERN.fullmatch(filename)

    if match is None:
        raise ValueError(
            f"Unexpected WorldCover filename: {filename}"
        )

    tile_lat = int(match.group(1))
    tile_lon = int(match.group(2))

    return tile_lat, tile_lon


# ============================================================
# GRID SETUP
# ============================================================

def create_output_dataframe():

    rows = []

    for lat_index in range(NUM_LAT_CELLS):

        lat_min = SOUTH + lat_index * GRID_SIZE
        lat_max = lat_min + GRID_SIZE

        for lon_index in range(NUM_LON_CELLS):

            lon_min = WEST + lon_index * GRID_SIZE
            lon_max = lon_min + GRID_SIZE

            cell_id = (
                lat_index * NUM_LON_CELLS
                + lon_index
            )

            row = {
                "cell_id": cell_id,
                "lat_index": lat_index,
                "lon_index": lon_index,
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
            }

            for class_name in CLASS_NAMES:
                row[class_name] = 0.0

            row["worldcover_valid_fraction"] = 0.0

            rows.append(row)

    df = pd.DataFrame(rows)

    return df


# ============================================================
# MAIN AGGREGATION
# ============================================================

def main():

    print("=" * 70)
    print("ESA WORLDCOVER -> 0.1 DEGREGATION")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nInput directory:")
    print(INPUT_DIR)

    print("\nOutput file:")
    print(OUTPUT_FILE)

    # --------------------------------------------------------
    # Find tiles
    # --------------------------------------------------------

    tile_files = sorted(INPUT_DIR.glob("*_Map.tif"))

    print(f"\nWorldCover tiles found: {len(tile_files)}")

    if len(tile_files) != 22:
        raise RuntimeError(
            f"Expected 22 WorldCover tiles, found {len(tile_files)}"
        )

    # --------------------------------------------------------
    # Create exact existing FIRMS grid
    # --------------------------------------------------------

    df = create_output_dataframe()

    if len(df) != EXPECTED_CELLS:
        raise RuntimeError(
            f"Expected {EXPECTED_CELLS} cells, "
            f"created {len(df)}"
        )

    print(f"Output grid cells: {len(df)}")

    # Convert to arrays for faster updates
    proportion_arrays = {
        class_name: np.zeros(
            EXPECTED_CELLS,
            dtype=np.float64,
        )
        for class_name in CLASS_NAMES
    }

    valid_fraction = np.zeros(
        EXPECTED_CELLS,
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Process each WorldCover tile
    # --------------------------------------------------------

    for tile_number, tile_path in enumerate(tile_files, start=1):

        tile_lat, tile_lon = parse_tile_name(
            tile_path.name
        )

        print("\n" + "-" * 70)
        print(
            f"Tile {tile_number}/{len(tile_files)}: "
            f"{tile_path.name}"
        )
        print(
            f"Tile lower-left: "
            f"{tile_lat}N, {tile_lon}E"
        )

        with rasterio.open(tile_path) as src:

            # ----------------------------------------------
            # Basic metadata verification
            # ----------------------------------------------

            if src.crs is None or src.crs.to_epsg() != 4326:
                raise RuntimeError(
                    f"Unexpected CRS in {tile_path.name}: "
                    f"{src.crs}"
                )

            if src.count != 1:
                raise RuntimeError(
                    f"Expected one band in {tile_path.name}"
                )

            transform = src.transform

            pixel_width = abs(transform.a)
            pixel_height = abs(transform.e)

            print(
                f"Resolution: "
                f"{pixel_width:.12f} x "
                f"{pixel_height:.12f} degrees"
            )

            # ----------------------------------------------
            # Find overlap between this tile and study area
            # ----------------------------------------------

            tile_west = tile_lon
            tile_east = tile_lon + 3.0

            tile_south = tile_lat
            tile_north = tile_lat + 3.0

            overlap_west = max(WEST, tile_west)
            overlap_east = min(EAST, tile_east)
            overlap_south = max(SOUTH, tile_south)
            overlap_north = min(NORTH, tile_north)

            if (
                overlap_west >= overlap_east
                or overlap_south >= overlap_north
            ):
                print("No overlap with study region. Skipping.")
                continue

            print(
                "Overlap:",
                f"{overlap_south:.1f}N - "
                f"{overlap_north:.1f}N, "
                f"{overlap_west:.1f}E - "
                f"{overlap_east:.1f}E"
            )

            # ----------------------------------------------
            # Determine grid-cell indices covered by tile
            # ----------------------------------------------

            lat_start = int(
                round(
                    (overlap_south - SOUTH)
                    / GRID_SIZE
                )
            )

            lat_end = int(
                round(
                    (overlap_north - SOUTH)
                    / GRID_SIZE
                )
            )

            lon_start = int(
                round(
                    (overlap_west - WEST)
                    / GRID_SIZE
                )
            )

            lon_end = int(
                round(
                    (overlap_east - WEST)
                    / GRID_SIZE
                )
            )

            lat_start = max(0, lat_start)
            lat_end = min(NUM_LAT_CELLS, lat_end)

            lon_start = max(0, lon_start)
            lon_end = min(NUM_LON_CELLS, lon_end)

            num_lat = lat_end - lat_start
            num_lon = lon_end - lon_start

            print(
                f"Grid cells covered: "
                f"{num_lat} latitude x "
                f"{num_lon} longitude"
            )

            if num_lat <= 0 or num_lon <= 0:
                print("No grid cells. Skipping.")
                continue

            # ----------------------------------------------
            # Determine raster pixel window
            #
            # WorldCover tiles are north-up.
            # ----------------------------------------------

            window_left = int(
                round(
                    (overlap_west - tile_west)
                    / pixel_width
                )
            )

            window_right = int(
                round(
                    (overlap_east - tile_west)
                    / pixel_width
                )
            )

            window_top = int(
                round(
                    (tile_north - overlap_north)
                    / pixel_height
                )
            )

            window_bottom = int(
                round(
                    (tile_north - overlap_south)
                    / pixel_height
                )
            )

            window_width = window_right - window_left
            window_height = window_bottom - window_top

            print(
                f"Raster window: "
                f"{window_width} x {window_height} pixels"
            )

            expected_width = num_lon * PIXELS_PER_GRID_CELL
            expected_height = num_lat * PIXELS_PER_GRID_CELL

            print(
                f"Expected: "
                f"{expected_width} x "
                f"{expected_height} pixels"
            )

            # Allow a very small tolerance for floating-point
            # coordinate calculations.
            if abs(window_width - expected_width) > 2:
                raise RuntimeError(
                    f"Unexpected pixel width for {tile_path.name}: "
                    f"{window_width} vs {expected_width}"
                )

            if abs(window_height - expected_height) > 2:
                raise RuntimeError(
                    f"Unexpected pixel height for {tile_path.name}: "
                    f"{window_height} vs {expected_height}"
                )

            # ----------------------------------------------
            # Read only the required section
            # ----------------------------------------------

            window = Window(
                window_left,
                window_top,
                window_width,
                window_height,
            )

            data = src.read(1, window=window)

            # Trim if there is a tiny floating-point mismatch.
            data = data[
                :expected_height,
                :expected_width,
            ]

            actual_height, actual_width = data.shape

            if (
                actual_height != expected_height
                or actual_width != expected_width
            ):
                raise RuntimeError(
                    f"Unexpected data shape for "
                    f"{tile_path.name}: "
                    f"{data.shape}, expected "
                    f"({expected_height}, "
                    f"{expected_width})"
                )

            # ----------------------------------------------
            # Reshape into 0.1 degree cells
            #
            # Shape:
            #
            #   lat_cells
            #   1200 pixels
            #   lon_cells
            #   1200 pixels
            # ----------------------------------------------

            blocks = data.reshape(
                num_lat,
                PIXELS_PER_GRID_CELL,
                num_lon,
                PIXELS_PER_GRID_CELL,
            )

            # ----------------------------------------------
            # Calculate valid pixel count
            #
            # WorldCover value 0 is treated as no-data.
            # ----------------------------------------------

            valid_mask = blocks != 0

            valid_counts = valid_mask.sum(
                axis=(1, 3)
            )

            total_pixels = (
                PIXELS_PER_GRID_CELL
                * PIXELS_PER_GRID_CELL
            )

            # ----------------------------------------------
            # Calculate class proportions
            # ----------------------------------------------

            for class_value, class_name in WORLD_COVER_CLASSES.items():

                class_counts = (
                    blocks == class_value
                ).sum(axis=(1, 3))

                # Proportion among valid WorldCover pixels
                with np.errstate(
                    divide="ignore",
                    invalid="ignore",
                ):
                    proportions = np.where(
                        valid_counts > 0,
                        class_counts / valid_counts,
                        0.0,
                    )

                # Map local tile grid positions into
                # global FIRMS cell IDs.
                for local_lat in range(num_lat):

                    global_lat = (
                        lat_start + local_lat
                    )

                    cell_start = (
                        global_lat
                        * NUM_LON_CELLS
                        + lon_start
                    )

                    cell_end = (
                        cell_start + num_lon
                    )

                    proportion_arrays[class_name][
                        cell_start:cell_end
                    ] = proportions[
                        local_lat, :
                    ]

            # ----------------------------------------------
            # Valid fraction
            # ----------------------------------------------

            valid_fraction_values = (
                valid_counts / total_pixels
            )

            for local_lat in range(num_lat):

                global_lat = (
                    lat_start + local_lat
                )

                cell_start = (
                    global_lat
                    * NUM_LON_CELLS
                    + lon_start
                )

                cell_end = (
                    cell_start + num_lon
                )

                valid_fraction[
                    cell_start:cell_end
                ] = valid_fraction_values[
                    local_lat, :
                ]

            print("Tile processed successfully.")

    # ========================================================
    # BUILD FINAL DATAFRAME
    # ========================================================

    print("\n" + "=" * 70)
    print("BUILDING FINAL DATASET")
    print("=" * 70)

    for class_name in CLASS_NAMES:
        df[class_name] = proportion_arrays[class_name]

    df["worldcover_valid_fraction"] = valid_fraction

    # --------------------------------------------------------
    # Check proportion sums
    # --------------------------------------------------------

    proportion_sum = df[
        CLASS_NAMES
    ].sum(axis=1)

    df["worldcover_proportion_sum"] = proportion_sum

    # --------------------------------------------------------
    # Identify land / valid / no-data cells
    # --------------------------------------------------------

    valid_cells = (
        df["worldcover_valid_fraction"] > 0
    )

    invalid_cells = ~valid_cells

    print(
        f"\nCells with WorldCover data: "
        f"{valid_cells.sum()}"
    )

    print(
        f"Cells with no valid WorldCover data: "
        f"{invalid_cells.sum()}"
    )

    if valid_cells.any():

        valid_sums = proportion_sum[
            valid_cells
        ]

        max_error = np.max(
            np.abs(valid_sums - 1.0)
        )

        print(
            f"\nMaximum proportion-sum error "
            f"among valid cells: "
            f"{max_error:.12f}"
        )

        if max_error > 1e-6:
            raise RuntimeError(
                "WorldCover proportions do not sum "
                "to 1.0 within tolerance."
            )

    # --------------------------------------------------------
    # Remove temporary coordinate columns from final model
    # dataset, but keep cell_id.
    # --------------------------------------------------------

    output_columns = [
        "cell_id",
        *CLASS_NAMES,
        "worldcover_valid_fraction",
        "worldcover_proportion_sum",
    ]

    final_df = df[output_columns].copy()

    # --------------------------------------------------------
    # Final structural checks
    # --------------------------------------------------------

    if len(final_df) != EXPECTED_CELLS:
        raise RuntimeError(
            f"Expected {EXPECTED_CELLS} rows, "
            f"got {len(final_df)}"
        )

    if final_df["cell_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate cell_id values detected."
        )

    expected_cell_ids = np.arange(
        EXPECTED_CELLS
    )

    if not np.array_equal(
        final_df["cell_id"].values,
        expected_cell_ids,
    ):
        raise RuntimeError(
            "cell_id sequence does not match "
            "the existing FIRMS grid."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
        float_format="%.8f",
    )

    print("\nOutput saved:")
    print(OUTPUT_FILE)

    print(
        f"\nRows: {len(final_df)}"
    )

    print(
        f"Columns: {len(final_df.columns)}"
    )

    print("\nColumns:")
    for column in final_df.columns:
        print(f"  {column}")

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("CLASS PROPORTION SUMMARY")
    print("-" * 70)

    for class_name in CLASS_NAMES:

        values = final_df[class_name]

        print(
            f"{class_name:18s} "
            f"mean={values.mean():.4f} "
            f"max={values.max():.4f} "
            f"nonzero={(values > 0).sum()}"
        )

    print("\n" + "=" * 70)
    print("WORLD COVER AGGREGATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()