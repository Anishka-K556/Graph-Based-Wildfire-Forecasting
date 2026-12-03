from pathlib import Path
import rasterio

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WORLDCOVER_DIR = PROJECT_ROOT / "data" / "raw" / "worldcover"

EXPECTED_CLASSES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}


def main():
    print("=" * 70)
    print("ESA WORLDCOVER RAW DATA QC")
    print("=" * 70)

    print(f"\nProject root:")
    print(PROJECT_ROOT)

    print(f"\nWorldCover directory:")
    print(WORLDCOVER_DIR)

    files = sorted(WORLDCOVER_DIR.glob("*.tif"))

    print(f"\nNumber of TIFF files: {len(files)}")

    if len(files) != 22:
        raise RuntimeError(
            f"Expected 22 WorldCover tiles, found {len(files)}"
        )

    print("\n" + "-" * 70)
    print("TILE METADATA")
    print("-" * 70)

    all_ok = True

    for path in files:
        with rasterio.open(path) as src:

            print(f"\n{path.name}")
            print(f"  CRS:       {src.crs}")
            print(f"  Width:     {src.width}")
            print(f"  Height:    {src.height}")
            print(f"  Resolution:{src.res}")
            print(f"  Bounds:    {src.bounds}")
            print(f"  Dtype:     {src.dtypes[0]}")
            print(f"  NoData:    {src.nodata}")
            print(f"  Bands:     {src.count}")

            # CRS check
            if src.crs is None or src.crs.to_epsg() != 4326:
                print("  WARNING: CRS is not EPSG:4326")
                all_ok = False

            # Resolution check
            if not (
                abs(src.res[0] - 0.0000833333333333) < 1e-8
                and abs(src.res[1] - 0.0000833333333333) < 1e-8
            ):
                print("  WARNING: Unexpected raster resolution")
                all_ok = False

            # Single-band check
            if src.count != 1:
                print("  WARNING: Expected exactly 1 band")
                all_ok = False

            # Data type check
            if src.dtypes[0] not in ("uint8", "uint16"):
                print("  WARNING: Unexpected data type")
                all_ok = False

    print("\n" + "-" * 70)
    print("SAMPLE VALUE CHECK")
    print("-" * 70)

    # Inspect the first tile only for valid class values.
    sample_file = files[0]

    with rasterio.open(sample_file) as src:
        data = src.read(1, masked=True)

        unique_values = set(data.compressed().tolist())

    print(f"\nSample tile:")
    print(sample_file.name)

    print("\nUnique classes found:")
    for value in sorted(unique_values):
        label = EXPECTED_CLASSES.get(value, "UNKNOWN")
        print(f"  {value}: {label}")

    invalid = sorted(
        value for value in unique_values
        if value not in EXPECTED_CLASSES
    )

    if invalid:
        print("\nWARNING: Unknown class values:")
        print(invalid)
        all_ok = False
    else:
        print("\nAll sampled values are valid WorldCover classes.")

    print("\n" + "=" * 70)

    if all_ok:
        print("QC RESULT: PASSED")
    else:
        print("QC RESULT: WARNINGS FOUND")

    print("=" * 70)


if __name__ == "__main__":
    main()