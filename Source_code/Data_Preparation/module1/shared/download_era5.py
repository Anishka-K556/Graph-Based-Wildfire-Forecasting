from pathlib import Path
import time
import cdsapi


# ============================================================
# CONFIGURATION
# ============================================================

START_YEAR = 2015
END_YEAR = 2025

# Set this to True for the first test.
# It will download only January 2015.
TEST_MODE = False

TEST_YEAR = 2015
TEST_MONTH = 1

OUTPUT_ROOT = Path("data/raw/era5/hourly")


# ============================================================
# ERA5-LAND VARIABLES
# ============================================================

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
    "volumetric_soil_water_layer_1",
]


# ============================================================
# AREA
# ============================================================

# CDS area format:
# North, West, South, East

AREA = [
    26.5,   # North
    74.0,   # West
    15.5,   # South
    87.0,   # East
]


# ============================================================
# ALL HOURS
# ============================================================

TIMES = [
    f"{hour:02d}:00"
    for hour in range(24)
]


# ============================================================
# CLIENT
# ============================================================

client = cdsapi.Client()


# ============================================================
# HELPER
# ============================================================

def get_days(year, month):
    """Return all days in a given month."""

    import calendar

    num_days = calendar.monthrange(year, month)[1]

    return [
        f"{day:02d}"
        for day in range(1, num_days + 1)
    ]


# ============================================================
# DOWNLOAD ONE MONTH
# ============================================================

def download_month(year, month):

    output_dir = OUTPUT_ROOT / str(year)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        f"era5_land_{year}_{month:02d}.nc"
    )

    # --------------------------------------------------------
    # Skip existing files
    # --------------------------------------------------------

    if output_file.exists():

        print()
        print("=" * 70)
        print("SKIPPING EXISTING FILE")
        print("=" * 70)
        print("File:", output_file)

        return True

    days = get_days(year, month)

    print()
    print("=" * 70)
    print("DOWNLOADING ERA5-LAND")
    print("=" * 70)
    print("Year:", year)
    print("Month:", f"{month:02d}")
    print("Days:", len(days))
    print("Variables:", len(VARIABLES))
    print("Output:", output_file)
    print("=" * 70)

    request = {
        "variable": VARIABLES,

        "year": [
            str(year)
        ],

        "month": [
            f"{month:02d}"
        ],

        "day": days,

        "time": TIMES,

        "area": AREA,

        "data_format": "netcdf",

        "download_format": "unarchived",
    }

    # --------------------------------------------------------
    # Retry logic
    # --------------------------------------------------------

    max_retries = 3

    for attempt in range(1, max_retries + 1):

        try:

            print(
                f"\nAttempt {attempt}/{max_retries}..."
            )

            client.retrieve(
                "reanalysis-era5-land",
                request,
                str(output_file)
            )

            print()
            print("Download completed successfully.")
            print("Output:", output_file)

            return True

        except Exception as e:

            print()
            print("DOWNLOAD FAILED")
            print("Error:", e)

            if attempt < max_retries:

                wait_time = 30 * attempt

                print(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:

                print(
                    "Maximum retries reached."
                )

                return False


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("ERA5-LAND DOWNLOADER")
    print("=" * 70)

    print(
        f"Period: {START_YEAR}-01 → {END_YEAR}-12"
    )

    print(
        "Spatial extent:",
        "74.0°E → 87.0°E,",
        "15.5°N → 26.5°N"
    )

    print(
        "Variables:",
        ", ".join(VARIABLES)
    )

    print(
        "Temporal resolution: hourly"
    )

    print(
        "Test mode:",
        TEST_MODE
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Determine download range
    # --------------------------------------------------------

    if TEST_MODE:

        years = [TEST_YEAR]
        months = [TEST_MONTH]

    else:

        years = range(
            START_YEAR,
            END_YEAR + 1
        )

        months = range(
            1,
            13
        )


    total = len(years) * len(months)

    completed = 0
    failed = 0


    # --------------------------------------------------------
    # Download
    # --------------------------------------------------------

    for year in years:

        for month in months:

            success = download_month(
                year,
                month
            )

            if success:

                completed += 1

            else:

                failed += 1


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("ERA5-LAND DOWNLOAD SUMMARY")
    print("=" * 70)

    print("Total requested:", total)
    print("Completed:", completed)
    print("Failed:", failed)

    print(
        "Output directory:",
        OUTPUT_ROOT
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()