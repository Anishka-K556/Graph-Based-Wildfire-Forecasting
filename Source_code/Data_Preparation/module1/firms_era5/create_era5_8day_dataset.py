from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# CONFIG
# ============================================================

ERA5_ROOT = Path("data/raw/era5/hourly")
GRID_FILE = Path("data/processed/spatial_grid.csv")
OUTPUT_FILE = Path("data/processed/era5/era5_8day_features.csv")

START_DATE = pd.Timestamp("2015-01-01")
END_DATE = pd.Timestamp("2025-12-31")

WINDOW_DAYS = 8

VARIABLES = [
    "t2m",
    "d2m",
    "u10",
    "v10",
    "tp",
    "swvl1",
]


# ============================================================
# HELPERS
# ============================================================

def get_window_id(dates):
    """
    Map each timestamp to the same 8-day window convention
    used by the FIRMS dataset.
    """
    delta_days = (dates - START_DATE).days
    return delta_days // WINDOW_DAYS


def main():

    print("=" * 70)
    print("ERA5 8-DAY FEATURE CREATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load existing wildfire spatial grid
    # --------------------------------------------------------

    grid = pd.read_csv(GRID_FILE)

    print("\nSpatial grid:")
    print(grid.head())
    print(f"Grid rows: {len(grid):,}")

    required_grid_columns = {
        "cell_id",
        "lat_min",
        "lat_max",
        "lon_min",
        "lon_max",
    }

    if not required_grid_columns.issubset(grid.columns):
        raise ValueError(
            f"spatial_grid.csv must contain {required_grid_columns}"
        )

    if len(grid) != 14300:
        raise ValueError(
            f"Expected 14,300 grid cells, found {len(grid):,}"
        )

    # --------------------------------------------------------
    # Prepare output directory
    # --------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Discover monthly ERA5 files
    # --------------------------------------------------------

    files = sorted(ERA5_ROOT.rglob("era5_land_*.nc"))

    print(f"\nERA5 files found: {len(files)}")

    if len(files) != 132:
        print(
            "WARNING: Expected 132 monthly files for 2015-2025. "
            "Check the file list if this is unexpected."
        )

    # --------------------------------------------------------
    # Process month by month
    # --------------------------------------------------------

    all_records = []

    for file_idx, path in enumerate(files, start=1):

        print(
            f"\n[{file_idx}/{len(files)}] "
            f"Processing {path}"
        )

        ds = xr.open_dataset(path)

        # ----------------------------------------------------
        # Verify variables
        # ----------------------------------------------------

        missing = [
            v for v in VARIABLES
            if v not in ds.data_vars
        ]

        if missing:
            raise ValueError(
                f"{path} is missing variables: {missing}"
            )

        # ----------------------------------------------------
        # Read time coordinate
        # ----------------------------------------------------

        if "valid_time" not in ds.coords:
            raise ValueError(
                f"{path} does not contain valid_time"
            )

        times = pd.to_datetime(ds["valid_time"].values)

        # ----------------------------------------------------
        # Restrict to study period
        # ----------------------------------------------------

        valid_mask = (
            (times >= START_DATE) &
            (times <= END_DATE + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
        )

        if not valid_mask.any():
            ds.close()
            continue

        times = times[valid_mask]

        ds = ds.isel(valid_time=np.where(valid_mask)[0])

        # ----------------------------------------------------
        # Get ERA5 coordinates
        # ----------------------------------------------------

        era5_lats = ds["latitude"].values
        era5_lons = ds["longitude"].values

        # ----------------------------------------------------
        # Map each wildfire grid cell to its ERA5 point
        #
        # Wildfire cells:
        #   lat = lower boundary
        #   lon = lower boundary
        #
        # ERA5 contains:
        #   lat 15.5 ... 26.5
        #   lon 74.0 ... 87.0
        #
        # Therefore the 14,300 wildfire cells map exactly
        # to the lower 110 x 130 ERA5 points.
        # ----------------------------------------------------

        lat_indices = []
        lon_indices = []

        for _, row in grid.iterrows():

            cell_lat = float(row["lat_min"])
            cell_lon = float(row["lon_min"])

            lat_matches = np.where(
                np.isclose(era5_lats, cell_lat, atol=1e-6)
            )[0]

            lon_matches = np.where(
                np.isclose(era5_lons, cell_lon, atol=1e-6)
            )[0]

            if len(lat_matches) != 1:
                raise ValueError(
                    f"Could not uniquely map latitude {cell_lat}"
                )

            if len(lon_matches) != 1:
                raise ValueError(
                    f"Could not uniquely map longitude {cell_lon}"
                )

            lat_indices.append(lat_matches[0])
            lon_indices.append(lon_matches[0])

        # ----------------------------------------------------
        # Extract ERA5 values at the 14,300 wildfire cells
        # ----------------------------------------------------

        records = {
            "valid_time": times,
            "window_id": get_window_id(times),
        }

        for variable in VARIABLES:

            values = ds[variable].values

            # values shape:
            # time x latitude x longitude

            cell_values = values[
                :,
                lat_indices,
                lon_indices
            ]

            # ------------------------------------------------
            # Flatten time x cell
            # ------------------------------------------------

            records_variable = []

            for t_idx, timestamp in enumerate(times):

                for cell_idx in range(len(grid)):

                    records_variable.append(
                        (
                            timestamp,
                            int(records["window_id"][t_idx]),
                            int(grid.iloc[cell_idx]["cell_id"]),
                            float(cell_values[t_idx, cell_idx])
                        )
                    )

            variable_df = pd.DataFrame(
                records_variable,
                columns=[
                    "valid_time",
                    "window_id",
                    "cell_id",
                    variable
                ]
            )

            if variable == VARIABLES[0]:
                month_df = variable_df
            else:
                month_df = month_df.merge(
                    variable_df,
                    on=[
                        "valid_time",
                        "window_id",
                        "cell_id"
                    ],
                    how="inner"
                )

        ds.close()

        print(
            f"  timestamps: {len(times):,}"
        )
        print(
            f"  rows extracted: {len(month_df):,}"
        )

        all_records.append(month_df)

    # --------------------------------------------------------
    # Combine all months
    # --------------------------------------------------------

    print("\nCombining monthly ERA5 data...")

    hourly = pd.concat(
        all_records,
        ignore_index=True
    )

    print(
        f"Hourly cell records: {len(hourly):,}"
    )

    # --------------------------------------------------------
    # Unit conversions
    # --------------------------------------------------------

    # Temperature: Kelvin -> Celsius
    hourly["t2m"] = hourly["t2m"] - 273.15
    hourly["d2m"] = hourly["d2m"] - 273.15

    # --------------------------------------------------------
    # Aggregate into 8-day windows
    # --------------------------------------------------------

    print("\nAggregating ERA5 into 8-day windows...")

    era5_8day = (
        hourly
        .groupby(["window_id", "cell_id"], as_index=False)
        .agg(
            t2m_mean=("t2m", "mean"),
            t2m_max=("t2m", "max"),
            t2m_min=("t2m", "min"),
            d2m_mean=("d2m", "mean"),
            u10_mean=("u10", "mean"),
            v10_mean=("v10", "mean"),
            tp_sum=("tp", "sum"),
            swvl1_mean=("swvl1", "mean"),
        )
    )

    # --------------------------------------------------------
    # Add window dates
    # --------------------------------------------------------

    era5_8day["window_start"] = (
        START_DATE
        + pd.to_timedelta(
            era5_8day["window_id"] * WINDOW_DAYS,
            unit="D"
        )
    )

    era5_8day["window_end"] = (
        era5_8day["window_start"]
        + pd.Timedelta(days=7)
    )

    # Clip final window to study period
    era5_8day.loc[
        era5_8day["window_end"] > END_DATE,
        "window_end"
    ] = END_DATE

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    era5_8day = era5_8day.sort_values(
        ["window_id", "cell_id"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Coverage checks
    # --------------------------------------------------------

    expected_windows = 503
    expected_cells = 14300
    expected_rows = expected_windows * expected_cells

    print("\nCoverage:")
    print(
        f"Unique windows: "
        f"{era5_8day['window_id'].nunique():,}"
    )
    print(
        f"Unique cells: "
        f"{era5_8day['cell_id'].nunique():,}"
    )
    print(
        f"Rows: "
        f"{len(era5_8day):,}"
    )
    print(
        f"Expected rows: "
        f"{expected_rows:,}"
    )

    if len(era5_8day) != expected_rows:
        raise ValueError(
            "ERA5 does not contain complete "
            "14,300 x 503 coverage."
        )

    # --------------------------------------------------------
    # NaN check
    # --------------------------------------------------------

    feature_columns = [
        "t2m_mean",
        "t2m_max",
        "t2m_min",
        "d2m_mean",
        "u10_mean",
        "v10_mean",
        "tp_sum",
        "swvl1_mean",
    ]

    nan_counts = era5_8day[feature_columns].isna().sum()

    print("\nNaN counts:")
    print(nan_counts)

    if nan_counts.sum() != 0:
        raise ValueError(
            "NaNs detected in ERA5 features."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    era5_8day.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSaved:")
    print(OUTPUT_FILE)

    print("\nFinal columns:")
    print(list(era5_8day.columns))

    print("\nFirst rows:")
    print(era5_8day.head())

    print("\nLast rows:")
    print(era5_8day.tail())

    print("\nSUCCESS")


if __name__ == "__main__":
    main()