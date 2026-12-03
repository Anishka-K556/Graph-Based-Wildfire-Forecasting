import os
import time
from pathlib import Path
from datetime import date, timedelta

import requests
from dotenv import load_dotenv


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

MAP_KEY = os.getenv("FIRMS_MAP_KEY")

if not MAP_KEY:
    raise ValueError("FIRMS_MAP_KEY not found in .env")


# Study region
WEST = 74.0
SOUTH = 15.5
EAST = 87.0
NORTH = 26.5


# Historical period
START_YEAR = 2015
END_YEAR = 2025


# FIRMS product
PRODUCT = "VIIRS_SNPP_SP"


# Output directory
BASE_OUTPUT_DIR = Path(
    "data/raw/firms/viirs_snpp"
)


BASE_URL = (
    "https://firms.modaps.eosdis.nasa.gov/api/area/"
    f"csv/{MAP_KEY}/{PRODUCT}/"
    f"{WEST},{SOUTH},{EAST},{NORTH}"
)


# --------------------------------------------------
# Download one chunk
# --------------------------------------------------

def download_chunk(start_date: date, end_date: date):

    days = (end_date - start_date).days + 1

    year_dir = BASE_OUTPUT_DIR / str(start_date.year)
    year_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        f"viirs_snpp_{start_date.isoformat()}_"
        f"{end_date.isoformat()}.csv"
    )

    output_file = year_dir / filename

    # Resume support
    if output_file.exists():
        print(f"SKIP: {filename}")
        return

    url = f"{BASE_URL}/{days}/{start_date.isoformat()}"

    print()
    print(f"Downloading {start_date} → {end_date}")

    safe_url = url.replace(MAP_KEY, "***HIDDEN***")
    print(safe_url)

    for attempt in range(3):

        try:

            response = requests.get(
                url,
                timeout=120
            )

            if response.status_code == 200:

                output_file.write_text(
                    response.text
                )

                print(
                    f"Saved: {output_file}"
                )

                # Small pause between requests
                time.sleep(1)

                return

            else:

                print(
                    f"HTTP {response.status_code}"
                )

        except requests.RequestException as e:

            print(
                f"Request error: {e}"
            )

        if attempt < 2:

            print(
                "Retrying in 5 seconds..."
            )

            time.sleep(5)

    raise RuntimeError(
        f"Failed to download "
        f"{start_date} → {end_date}"
    )


# --------------------------------------------------
# Download one year
# --------------------------------------------------

def download_year(year: int):

    print()
    print("=" * 60)
    print(f"STARTING YEAR: {year}")
    print("=" * 60)

    current = date(year, 1, 1)

    end_of_year = date(
        year,
        12,
        31
    )

    while current <= end_of_year:

        chunk_end = min(
            current + timedelta(days=4),
            end_of_year
        )

        download_chunk(
            current,
            chunk_end
        )

        current = (
            chunk_end +
            timedelta(days=1)
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print(
        f"Downloading {PRODUCT}"
    )

    print(
        f"Period: "
        f"{START_YEAR} → {END_YEAR}"
    )

    print(
        f"Region: "
        f"{WEST}, {SOUTH}, "
        f"{EAST}, {NORTH}"
    )

    for year in range(
        START_YEAR,
        END_YEAR + 1
    ):

        download_year(year)

    print()
    print("=" * 60)
    print("ALL FIRMS DOWNLOADS COMPLETE")
    print("=" * 60)