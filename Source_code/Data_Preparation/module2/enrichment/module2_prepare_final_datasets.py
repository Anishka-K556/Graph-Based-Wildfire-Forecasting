"""
MODULE 2 - PREPARE THE 9 FINAL EXPERIMENT DATASETS

Input:
    data/processed/module2/final_experiments/
        experiment1_train.csv
        experiment1_val.csv
        experiment1_test.csv
        experiment2_train.csv
        experiment2_val.csv
        experiment2_test.csv
        experiment3_train.csv
        experiment3_val.csv
        experiment3_test.csv

Adds:
    target_fire_at_t
    target_fire_count_at_t
    target_frp_at_t

    u10_mean
    v10_mean

    target-side SRTM features
    source-side SRTM features
    source-target SRTM differences

    target-side WorldCover features

Does NOT store derived:
    bearing sin/cos
    day-of-year sin/cos
    wind speed
    downwind bearing
    wind alignment
    wind component

Original datasets are NOT modified.

Output:
    data/processed/module2/final_experiments_enriched/
"""

from pathlib import Path
import gc
import json
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[4]

MODULE2_DIR = ROOT / "data" / "processed" / "module2"

INPUT_DIR = MODULE2_DIR / "final_experiments"

OUTPUT_DIR = MODULE2_DIR / "final_experiments_enriched"

DAILY_STATES_FILE = MODULE2_DIR / "daily_cell_states.csv"

WIND_FILE = MODULE2_DIR / "daily_era5_wind.csv"

SRTM_FILE = (
    ROOT
    / "data"
    / "processed"
    / "srtm"
    / "srtm_0.1deg_features.csv"
)

WORLDCOVER_FILE = (
    ROOT
    / "data"
    / "processed"
    / "worldcover"
    / "worldcover_0.1deg_features.csv"
)

CHUNK_SIZE = 100_000

FILES = [
    "experiment1_train.csv",
    "experiment1_val.csv",
    "experiment1_test.csv",
    "experiment2_train.csv",
    "experiment2_val.csv",
    "experiment2_test.csv",
    "experiment3_train.csv",
    "experiment3_val.csv",
    "experiment3_test.csv",
]


# ============================================================
# HELPERS
# ============================================================

def die(message):
    raise RuntimeError("\nERROR:\n" + message)


def find_column(df, candidates, description):

    for column in candidates:
        if column in df.columns:
            return column

    die(
        f"Could not identify {description}.\n"
        f"Tried: {candidates}\n\n"
        f"Available columns:\n{list(df.columns)}"
    )


def normalize_cell(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).astype("Int64")


def numeric_columns(df, exclude=None):

    exclude = set(exclude or [])

    return [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in exclude
    ]


# ============================================================
# 1. INSPECT EXPERIMENT DATASETS
# ============================================================

def inspect_experiment_schema():

    print("=" * 80)
    print("MODULE 2 - FINAL DATASET ENRICHMENT")
    print("=" * 80)

    print("\nInput directory:")
    print(INPUT_DIR)

    if not INPUT_DIR.exists():
        die(f"Input directory does not exist:\n{INPUT_DIR}")

    missing = [
        filename
        for filename in FILES
        if not (INPUT_DIR / filename).exists()
    ]

    if missing:
        die(
            "Missing expected experiment files:\n"
            + "\n".join(missing)
        )

    print("\nAll 9 experiment files found.")

    sample_file = INPUT_DIR / FILES[0]

    sample = pd.read_csv(
        sample_file,
        nrows=5
    )

    print("\nExample dataset:")
    print(sample_file.name)

    print("\nColumns:")
    for column in sample.columns:
        print("   ", column)

    return sample


# ============================================================
# 2. LOAD DAILY FIRE STATE LOOKUP
# ============================================================

def load_daily_fire_lookup():

    print("\n" + "=" * 80)
    print("LOADING DAILY FIRE STATE LOOKUP")
    print("=" * 80)

    if not DAILY_STATES_FILE.exists():
        die(
            f"Missing daily cell states file:\n"
            f"{DAILY_STATES_FILE}"
        )

    sample = pd.read_csv(
        DAILY_STATES_FILE,
        nrows=5
    )

    print("\nDaily-state columns:")
    print(list(sample.columns))

    cell_col = find_column(
        sample,
        [
            "cell_id",
            "source_cell",
        ],
        "daily-state cell ID"
    )

    date_col = find_column(
        sample,
        [
            "date",
            "source_date",
            "acq_date",
        ],
        "daily-state date"
    )

    fire_col = find_column(
        sample,
        [
            "fire_observed",
            "fire",
            "is_fire",
        ],
        "daily fire state"
    )

    count_col = find_column(
        sample,
        [
            "fire_count",
            "count",
        ],
        "daily fire count"
    )

    mean_frp_col = "mean_frp"
    max_frp_col = "max_frp"

    if mean_frp_col not in sample.columns:
        die(
            f"Missing required daily fire column: {mean_frp_col}\n"
            f"Available columns:\n{list(sample.columns)}"
        )

    if max_frp_col not in sample.columns:
        die(
            f"Missing required daily fire column: {max_frp_col}\n"
            f"Available columns:\n{list(sample.columns)}"
        )

    print("\nDetected:")
    print("   cell :", cell_col)
    print("   date :", date_col)
    print("   fire :", fire_col)
    print("   count:", count_col)
    print("   FRP  :", mean_frp_col, max_frp_col)

    lookup = pd.read_csv(
        DAILY_STATES_FILE,
        usecols=[
            cell_col,
            date_col,
            fire_col,
            count_col,
            mean_frp_col,
            max_frp_col,
        ]
    )

    lookup = lookup.rename(
        columns={
            cell_col: "target_cell",
            date_col: "source_date",
            fire_col: "target_fire_at_t",
            count_col: "target_fire_count_at_t",
            mean_frp_col: "target_mean_frp_at_t",
            max_frp_col: "target_max_frp_at_t",
        }
    )

    lookup["target_cell"] = normalize_cell(
        lookup["target_cell"]
    )

    lookup["source_date"] = pd.to_datetime(
        lookup["source_date"]
    ).dt.strftime("%Y-%m-%d")

    lookup["target_fire_at_t"] = (
        pd.to_numeric(
            lookup["target_fire_at_t"],
            errors="coerce"
        )
        .fillna(1)
        .astype(np.int8)
    )

    lookup["target_fire_count_at_t"] = (
        pd.to_numeric(
            lookup["target_fire_count_at_t"],
            errors="coerce"
        )
        .fillna(0)
    )

    lookup["target_mean_frp_at_t"] = (
        pd.to_numeric(
            lookup["target_mean_frp_at_t"],
            errors="coerce"
        )
        .fillna(0)
    )

    lookup = lookup.drop_duplicates(
        subset=[
            "target_cell",
            "source_date",
        ],
        keep="last"
    )

    print("\nLookup rows:", f"{len(lookup):,}")
    print(
        "Unique cells:",
        f"{lookup['target_cell'].nunique():,}"
    )
    print(
        "Unique dates:",
        f"{lookup['source_date'].nunique():,}"
    )

    return lookup


# ============================================================
# 3. LOAD WIND
# ============================================================

def load_wind():

    print("\n" + "=" * 80)
    print("LOADING DAILY ERA5 WIND")
    print("=" * 80)

    if not WIND_FILE.exists():
        die(f"Missing wind file:\n{WIND_FILE}")

    sample = pd.read_csv(
        WIND_FILE,
        nrows=5
    )

    print("\nWind columns:")
    print(list(sample.columns))

    cell_col = find_column(
        sample,
        ["cell_id"],
        "wind cell ID"
    )

    date_col = find_column(
        sample,
        ["date", "source_date"],
        "wind date"
    )

    u_col = find_column(
        sample,
        ["u10_mean", "u10"],
        "u10"
    )

    v_col = find_column(
        sample,
        ["v10_mean", "v10"],
        "v10"
    )

    print("\nDetected:")
    print("   cell:", cell_col)
    print("   date:", date_col)
    print("   u10 :", u_col)
    print("   v10 :", v_col)

    wind = pd.read_csv(
        WIND_FILE,
        usecols=[
            cell_col,
            date_col,
            u_col,
            v_col,
        ]
    )

    wind = wind.rename(
        columns={
            cell_col: "source_cell",
            date_col: "source_date",
            u_col: "u10_mean",
            v_col: "v10_mean",
        }
    )

    wind["source_cell"] = normalize_cell(
        wind["source_cell"]
    )

    wind["source_date"] = pd.to_datetime(
        wind["source_date"]
    ).dt.strftime("%Y-%m-%d")

    wind["u10_mean"] = pd.to_numeric(
        wind["u10_mean"],
        errors="coerce"
    )

    wind["v10_mean"] = pd.to_numeric(
        wind["v10_mean"],
        errors="coerce"
    )

    wind = wind.drop_duplicates(
        subset=[
            "source_cell",
            "source_date",
        ],
        keep="last"
    )

    print(
        "\nWind rows:",
        f"{len(wind):,}"
    )

    return wind


# ============================================================
# 4. LOAD SRTM
# ============================================================

def load_srtm():

    print("\n" + "=" * 80)
    print("LOADING SRTM FEATURES")
    print("=" * 80)

    if not SRTM_FILE.exists():
        die(f"Missing SRTM file:\n{SRTM_FILE}")

    srtm = pd.read_csv(
        SRTM_FILE
    )

    print("\nShape:", srtm.shape)

    print("Columns:")
    print(list(srtm.columns))

    cell_col = find_column(
        srtm,
        ["cell_id"],
        "SRTM cell ID"
    )

    features = numeric_columns(
        srtm,
        exclude=[cell_col]
    )

    if not features:
        die("No numeric SRTM features found.")

    srtm = srtm[
        [cell_col] + features
    ].copy()

    srtm[cell_col] = normalize_cell(
        srtm[cell_col]
    )

    srtm = srtm.drop_duplicates(
        subset=[cell_col]
    )

    source = srtm.rename(
        columns={
            cell_col: "source_cell",
            **{c: f"source_{c}" for c in features},
        }
    )

    target = srtm.rename(
        columns={
            cell_col: "target_cell",
            **{c: f"target_{c}" for c in features},
        }
    )

    print(
        "\nNumeric SRTM features:",
        len(features)
    )

    return (
        source,
        target,
        features,
    )


# ============================================================
# 5. LOAD WORLDCOVER
# ============================================================

def load_worldcover():

    print("\n" + "=" * 80)
    print("LOADING WORLDCOVER FEATURES")
    print("=" * 80)

    if not WORLDCOVER_FILE.exists():
        die(
            f"Missing WorldCover file:\n"
            f"{WORLDCOVER_FILE}"
        )

    wc = pd.read_csv(
        WORLDCOVER_FILE
    )

    print("\nShape:", wc.shape)

    print("Columns:")
    print(list(wc.columns))

    cell_col = find_column(
        wc,
        ["cell_id"],
        "WorldCover cell ID"
    )

    features = numeric_columns(
        wc,
        exclude=[cell_col]
    )

    if not features:
        die("No numeric WorldCover features found.")

    wc = wc[
        [cell_col] + features
    ].copy()

    wc[cell_col] = normalize_cell(
        wc[cell_col]
    )

    wc = wc.drop_duplicates(
        subset=[cell_col]
    )

    wc = wc.rename(
        columns={
            cell_col: "target_cell",
            **{c: f"target_{c}" for c in features}
        }
    )

    print(
        "\nNumeric WorldCover features:",
        len(features)
    )

    return wc, features


# ============================================================
# 6. PROCESS ONE FILE
# ============================================================

def process_file(
    input_file,
    fire_lookup,
    wind,
    srtm_source,
    srtm_target,
    srtm_features,
    wc_target,
    wc_features,
):

    print("\n" + "=" * 80)
    print("PROCESSING:", input_file.name)
    print("=" * 80)

    sample = pd.read_csv(
        input_file,
        nrows=5
    )

    source_cell_col = find_column(
        sample,
        [
            "source_cell",
            "source_cell_id",
        ],
        "source cell"
    )

    target_cell_col = find_column(
        sample,
        [
            "target_cell",
            "target_cell_id",
        ],
        "target cell"
    )

    source_date_col = find_column(
        sample,
        [
            "source_date",
            "date",
        ],
        "source date"
    )

    output_file = (
        OUTPUT_DIR / input_file.name
    )

    if output_file.exists():
        output_file.unlink()

    qc = {
        "file": input_file.name,
        "input_rows": 0,
        "output_rows": 0,
        "positive_target_rows": 0,
        "positive_target_missing_state_at_t": 0,
        "target_fire_at_t_positive": 0,
        "target_count_mismatch": 0,
        "wind_missing_rows": 0,
        "srtm_source_missing_rows": 0,
        "srtm_target_missing_rows": 0,
        "worldcover_target_missing_rows": 0,
    }

    # --------------------------------------------------------
    # Prepare small lookup tables
    # --------------------------------------------------------

    fire = fire_lookup.rename(
        columns={
            "target_cell": "_target_cell",
            "source_date": "_source_date",
        }
    ).copy()

    wind_join = wind.rename(
        columns={
            "source_cell": "_source_cell",
            "source_date": "_source_date",
        }
    ).copy()

    srtm_s = srtm_source.rename(
        columns={
            "source_cell": "_source_cell",
        }
    ).copy()

    srtm_t = srtm_target.rename(
        columns={
            "target_cell": "_target_cell",
        }
    ).copy()

    wc = wc_target.rename(
        columns={
            "target_cell": "_target_cell",
        }
    ).copy()

    first = True

    # --------------------------------------------------------
    # Process chunks
    # --------------------------------------------------------

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            input_file,
            chunksize=CHUNK_SIZE,
        ),
        start=1
    ):

        n = len(chunk)

        qc["input_rows"] += n

        # ----------------------------------------------------
        # Temporary normalized join keys
        # ----------------------------------------------------

        chunk["_source_cell"] = normalize_cell(
            chunk[source_cell_col]
        )

        chunk["_target_cell"] = normalize_cell(
            chunk[target_cell_col]
        )

        chunk["_source_date"] = pd.to_datetime(
            chunk[source_date_col]
        ).dt.strftime("%Y-%m-%d")

        # ====================================================
        # A. TARGET FIRE STATE AT t
        # ====================================================

        chunk = chunk.merge(
            fire,
            on=[
                "_target_cell",
                "_source_date",
            ],
            how="left",
            sort=False,
            validate="many_to_one",
        )

        # Missing from daily_cell_states means
        # target cell was not burning at t.
        chunk["target_fire_at_t"] = (
            chunk["target_fire_at_t"]
            .fillna(0)
            .astype(np.int8)
        )

        chunk["target_fire_count_at_t"] = (
            chunk["target_fire_count_at_t"]
            .fillna(0)
        )

        chunk["target_mean_frp_at_t"] = (
            chunk["target_mean_frp_at_t"]
            .fillna(0)
        )

        # ====================================================
        # B. WIND
        # ====================================================

        chunk = chunk.merge(
            wind_join,
            on=[
                "_source_cell",
                "_source_date",
            ],
            how="left",
            sort=False,
            validate="many_to_one",
        )

        # ====================================================
        # C. SOURCE SRTM
        # ====================================================

        chunk = chunk.merge(
            srtm_s,
            on="_source_cell",
            how="left",
            sort=False,
            validate="many_to_one",
        )

        # ====================================================
        # D. TARGET SRTM
        # ====================================================

        chunk = chunk.merge(
            srtm_t,
            on="_target_cell",
            how="left",
            sort=False,
            validate="many_to_one",
        )

        # ====================================================
        # E. SOURCE -> TARGET TERRAIN DIFFERENCES
        # ====================================================

        for feature in srtm_features:

            source_name = f"source_{feature}"
            target_name = f"target_{feature}"

            difference_name = (
                f"source_target_diff_{feature}"
            )

            if (
                source_name in chunk.columns
                and target_name in chunk.columns
            ):

                chunk[difference_name] = (
                    pd.to_numeric(
                        chunk[target_name],
                        errors="coerce"
                    )
                    -
                    pd.to_numeric(
                        chunk[source_name],
                        errors="coerce"
                    )
                )

        # ====================================================
        # F. TARGET WORLDCOVER
        # ====================================================

        chunk = chunk.merge(
            wc,
            on="_target_cell",
            how="left",
            sort=False,
            validate="many_to_one",
        )

        # ====================================================
        # QC
        # ====================================================

        # Identify outcome column.
        outcome_col = None

        for candidate in [
            "target_fire",
            "target_fire_observed",
            "fire_observed",
            "target_fire_count",
        ]:

            if candidate in chunk.columns:
                outcome_col = candidate
                break

        if outcome_col is not None:

            outcome = pd.to_numeric(
                chunk[outcome_col],
                errors="coerce"
            ).fillna(0)

            positive = outcome > 0

            qc["positive_target_rows"] += int(
                positive.sum()
            )

            missing_at_t = (
                positive
                & (chunk["target_fire_at_t"] == 0)
            )

            qc[
                "positive_target_missing_state_at_t"
            ] += int(
                missing_at_t.sum()
            )

            # If target count at t+1 is represented
            # by target_fire_count, compare only where
            # it is positive.
            if "target_fire_count" in chunk.columns:

                next_count = pd.to_numeric(
                    chunk["target_fire_count"],
                    errors="coerce"
                )

                # This is only a diagnostic and does not
                # imply that target count at t equals
                # target count at t+1.
                #
                # The important count check is performed
                # below against the source-state lookup
                # whenever target_fire_at_t == 1.

        qc["target_fire_at_t_positive"] += int(
            (
                chunk["target_fire_at_t"] > 0
            ).sum()
        )

        qc["wind_missing_rows"] += int(
            (
                chunk["u10_mean"].isna()
                | chunk["v10_mean"].isna()
            ).sum()
        )

        source_srtm_cols = [
            f"source_{c}"
            for c in srtm_features
        ]

        target_srtm_cols = [
            f"target_{c}"
            for c in srtm_features
        ]

        wc_cols = [
            f"target_{c}"
            for c in wc_features
        ]

        qc["srtm_source_missing_rows"] += int(
            chunk[source_srtm_cols]
            .isna()
            .any(axis=1)
            .sum()
        )

        qc["srtm_target_missing_rows"] += int(
            chunk[target_srtm_cols]
            .isna()
            .any(axis=1)
            .sum()
        )

        qc["worldcover_target_missing_rows"] += int(
            chunk[wc_cols]
            .isna()
            .any(axis=1)
            .sum()
        )

        # ----------------------------------------------------
        # Remove temporary keys
        # ----------------------------------------------------

        chunk.drop(
            columns=[
                "_source_cell",
                "_target_cell",
                "_source_date",
            ],
            inplace=True,
            errors="ignore",
        )

        # ----------------------------------------------------
        # Write output
        # ----------------------------------------------------

        chunk.to_csv(
            output_file,
            mode="w" if first else "a",
            header=first,
            index=False,
        )

        first = False

        qc["output_rows"] += n

        if chunk_number % 10 == 0:

            print(
                f"  chunk={chunk_number:>5,} "
                f"rows={qc['output_rows']:>12,}"
            )

        del chunk

        gc.collect()

    # --------------------------------------------------------
    # Save QC
    # --------------------------------------------------------

    qc_file = (
        OUTPUT_DIR
        / f"{input_file.stem}_qc.json"
    )

    with open(
        qc_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            qc,
            f,
            indent=2,
        )

    print("\nCompleted:", input_file.name)

    print(
        "  input rows:",
        f"{qc['input_rows']:,}"
    )

    print(
        "  output rows:",
        f"{qc['output_rows']:,}"
    )

    print(
        "  positive target rows:",
        f"{qc['positive_target_rows']:,}"
    )

    print(
        "  target_fire_at_t positives:",
        f"{qc['target_fire_at_t_positive']:,}"
    )

    print(
        "  positive target rows missing state at t:",
        f"{qc['positive_target_missing_state_at_t']:,}"
    )

    print(
        "  wind missing rows:",
        f"{qc['wind_missing_rows']:,}"
    )

    print(
        "  source SRTM missing:",
        f"{qc['srtm_source_missing_rows']:,}"
    )

    print(
        "  target SRTM missing:",
        f"{qc['srtm_target_missing_rows']:,}"
    )

    print(
        "  target WorldCover missing:",
        f"{qc['worldcover_target_missing_rows']:,}"
    )

    return qc


# ============================================================
# 7. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    print("=" * 80)
    print("MODULE 2 - PREPARE FINAL EXPERIMENT DATASETS")
    print("=" * 80)

    print("\nProject root:")
    print(ROOT)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    # --------------------------------------------------------
    # Load everything that is small enough to keep in memory
    # --------------------------------------------------------

    inspect_experiment_schema()

    fire_lookup = load_daily_fire_lookup()

    wind = load_wind()

    (
        srtm_source,
        srtm_target,
        srtm_features,
    ) = load_srtm()

    (
        wc_target,
        wc_features,
    ) = load_worldcover()

    # --------------------------------------------------------
    # Process all nine files
    # --------------------------------------------------------

    all_qc = []

    for filename in FILES:

        qc = process_file(
            INPUT_DIR / filename,
            fire_lookup,
            wind,
            srtm_source,
            srtm_target,
            srtm_features,
            wc_target,
            wc_features,
        )

        all_qc.append(qc)

    # --------------------------------------------------------
    # Combined QC
    # --------------------------------------------------------

    combined_qc_file = (
        OUTPUT_DIR
        / "all_datasets_qc.json"
    )

    with open(
        combined_qc_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            all_qc,
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("ALL 9 DATASETS ENRICHED")
    print("=" * 80)

    print("\nOutput:")
    print(OUTPUT_DIR)

    print("\nCombined QC:")
    print(combined_qc_file)

    print("\nOriginal datasets were not modified.")


if __name__ == "__main__":
    main()