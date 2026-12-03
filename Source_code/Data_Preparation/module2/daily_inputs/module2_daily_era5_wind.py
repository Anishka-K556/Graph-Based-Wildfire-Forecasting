import os
import glob
import numpy as np
import pandas as pd
import xarray as xr


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)

ERA5_ROOT = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "era5",
    "hourly"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "module2"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "daily_era5_wind.csv"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================================
# FIRMS GRID
# =============================================================================

LAT_MIN = 15.5
LAT_MAX = 26.4

LON_MIN = 74.0
LON_MAX = 86.9

GRID_SIZE = 0.1
N_LON = 130


# =============================================================================
# GRID CELL COORDINATES
# =============================================================================

lat_values = np.round(
    np.arange(
        LAT_MIN,
        LAT_MAX + GRID_SIZE / 2,
        GRID_SIZE
    ),
    1
)

lon_values = np.round(
    np.arange(
        LON_MIN,
        LON_MAX + GRID_SIZE / 2,
        GRID_SIZE
    ),
    1
)

print("=" * 80)
print("MODULE 2 - DAILY ERA5 WIND FEATURES")
print("=" * 80)

print("\nERA5 root:")
print(ERA5_ROOT)

print("\nOutput:")
print(OUTPUT_FILE)

print("\nFIRMS grid:")
print(
    f"Latitude: {LAT_MIN} to {LAT_MAX}"
)

print(
    f"Longitude: {LON_MIN} to {LON_MAX}"
)

print(
    f"Grid cells: {len(lat_values)} x {len(lon_values)} = "
    f"{len(lat_values) * len(lon_values)}"
)


# =============================================================================
# CHECK GRID
# =============================================================================

assert len(lat_values) == 110
assert len(lon_values) == 130

expected_cells = 110 * 130

print(
    "\nExpected cells:",
    expected_cells
)


# =============================================================================
# FIND MONTHLY FILES
# =============================================================================

files = []

for year in range(2015, 2026):

    year_dir = os.path.join(
        ERA5_ROOT,
        str(year)
    )

    year_files = sorted(
        glob.glob(
            os.path.join(
                year_dir,
                "era5_land_*.nc"
            )
        )
    )

    print(
        f"{year}: {len(year_files)} monthly files"
    )

    files.extend(year_files)


print(
    "\nTotal monthly ERA5 files:",
    len(files)
)

assert len(files) == 132


# =============================================================================
# PROCESS FILES
# =============================================================================

all_daily = []

for file_number, file_path in enumerate(
    files,
    start=1
):

    print("\n" + "-" * 80)
    print(
        f"Processing file {file_number}/{len(files)}:"
    )
    print(
        os.path.basename(file_path)
    )

    ds = xr.open_dataset(
        file_path
    )

    # -------------------------------------------------------------------------
    # Select exactly the FIRMS grid coordinates.
    #
    # ERA5 contains an additional north/east boundary:
    # latitude 26.5 and longitude 87.0.
    #
    # FIRMS cells use:
    # latitude 15.5 ... 26.4
    # longitude 74.0 ... 86.9
    # -------------------------------------------------------------------------

    ds = ds.sel(
        latitude=lat_values,
        longitude=lon_values,
        method="nearest",
        tolerance=0.001
    )

    # -------------------------------------------------------------------------
    # Keep only wind variables.
    # -------------------------------------------------------------------------

    wind = ds[
        [
            "u10",
            "v10"
        ]
    ]

    # -------------------------------------------------------------------------
    # Daily mean of hourly wind components.
    # -------------------------------------------------------------------------

    daily = (
        wind
        .resample(valid_time="1D")
        .mean()
    )

    # -------------------------------------------------------------------------
    # Convert to DataFrame.
    # -------------------------------------------------------------------------

    df = daily.to_dataframe().reset_index()

    df = df[
        [
            "valid_time",
            "latitude",
            "longitude",
            "u10",
            "v10"
        ]
    ]

    df = df.rename(
        columns={
            "valid_time": "date",
            "u10": "u10_mean",
            "v10": "v10_mean"
        }
    )

    # -------------------------------------------------------------------------
    # Round coordinates to avoid floating-point matching problems.
    # -------------------------------------------------------------------------

    df["latitude"] = df["latitude"].round(1)
    df["longitude"] = df["longitude"].round(1)

    # -------------------------------------------------------------------------
    # FIRMS cell ID:
    #
    # lat_index = (latitude - 15.5) / 0.1
    # lon_index = (longitude - 74.0) / 0.1
    #
    # cell_id = lat_index * 130 + lon_index
    # -------------------------------------------------------------------------

    lat_index = np.rint(
        (df["latitude"] - LAT_MIN) / GRID_SIZE
    ).astype(int)

    lon_index = np.rint(
        (df["longitude"] - LON_MIN) / GRID_SIZE
    ).astype(int)

    df["cell_id"] = (
        lat_index * N_LON
        + lon_index
    )

    # -------------------------------------------------------------------------
    # Keep only the required output columns.
    # -------------------------------------------------------------------------

    df = df[
        [
            "date",
            "cell_id",
            "u10_mean",
            "v10_mean"
        ]
    ]

    all_daily.append(df)

    ds.close()

# =============================================================================
# COMBINE
# =============================================================================

print("\n" + "=" * 80)
print("COMBINING DAILY ERA5 DATA")
print("=" * 80)

result = pd.concat(
    all_daily,
    ignore_index=True
)

# =============================================================================
# CLEAN DATE
# =============================================================================

result["date"] = pd.to_datetime(
    result["date"]
).dt.normalize()


# =============================================================================
# SORT
# =============================================================================

result = result.sort_values(
    [
        "date",
        "cell_id"
    ]
).reset_index(drop=True)


# =============================================================================
# QUALITY CHECKS
# =============================================================================

print("\nRows:", f"{len(result):,}")

print(
    "Date range:",
    result["date"].min().date(),
    "to",
    result["date"].max().date()
)

print(
    "Unique dates:",
    result["date"].nunique()
)

print(
    "Unique cells:",
    result["cell_id"].nunique()
)

print(
    "Minimum cell ID:",
    result["cell_id"].min()
)

print(
    "Maximum cell ID:",
    result["cell_id"].max()
)

print(
    "Missing u10:",
    result["u10_mean"].isna().sum()
)

print(
    "Missing v10:",
    result["v10_mean"].isna().sum()
)

print(
    "Duplicate date-cell rows:",
    result.duplicated(
        ["date", "cell_id"]
    ).sum()
)

print(
    "Expected rows:",
    4018 * 14300
)

print(
    "Actual rows:",
    len(result)
)

# =============================================================================
# SAVE
# =============================================================================

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nFirst 10 rows:")
print(
    result.head(10).to_string(
        index=False
    )
)

print("\nLast 10 rows:")
print(
    result.tail(10).to_string(
        index=False
    )
)

print("\n" + "=" * 80)
print("DAILY ERA5 WIND CREATION COMPLETE")
print("=" * 80)