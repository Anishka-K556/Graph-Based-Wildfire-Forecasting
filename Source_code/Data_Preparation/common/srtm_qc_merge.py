"""
SRTM QC MERGE

Purpose:
1. Load the 0.1-degree SRTM features.
2. Load the SRTM affected-cell land/ocean classification.
3. Verify the 14,300-cell grid.
4. Verify cell_id ordering.
5. Mark SRTM availability.
6. Produce one QC table for the complete 14,300-cell grid.

Important:
- Land cells with SRTM available keep their actual elevation.
- Missing SRTM values are NOT imputed here.
- Missing elevation remains NaN.
- Imputation + ocean/validity mask will be handled later during tensor creation.
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SRTM_FEATURES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "srtm"
    / "srtm_0.1deg_features.csv"
)

LAND_CHECK = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "srtm"
    / "srtm_affected_cells_land_fraction.csv"
)

GRAPH_EDGES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "graph"
    / "graph_edges.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "srtm"

OUTPUT_FILE = OUTPUT_DIR / "srtm_grid_qc.csv"


EXPECTED_CELLS = 14300
EXPECTED_CELL_IDS = np.arange(EXPECTED_CELLS)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("SRTM GRID QC MERGE")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nSRTM features:")
print(SRTM_FEATURES)

print("\nLand/ocean check:")
print(LAND_CHECK)

print("\nGraph edges:")
print(GRAPH_EDGES)


# ============================================================
# CHECK INPUT FILES
# ============================================================

for path in [SRTM_FEATURES, LAND_CHECK, GRAPH_EDGES]:
    if not path.exists():
        raise FileNotFoundError(f"\nRequired file not found:\n{path}")


# ============================================================
# LOAD SRTM FEATURES
# ============================================================

print("\n" + "=" * 70)
print("1. LOADING SRTM FEATURES")
print("=" * 70)

srtm = pd.read_csv(SRTM_FEATURES)

print(f"Rows: {len(srtm):,}")
print(f"Columns: {len(srtm.columns)}")

required_srtm_columns = [
    "cell_id",
    "lat_index",
    "lon_index",
    "lat_min",
    "lat_max",
    "lon_min",
    "lon_max",
    "mean_elevation",
    "min_elevation",
    "max_elevation",
    "std_elevation",
    "valid_pixel_count",
]

missing_columns = [
    c for c in required_srtm_columns
    if c not in srtm.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in SRTM file: {missing_columns}"
    )

print("\nSRTM columns verified.")


# ============================================================
# CHECK SRTM CELL IDS
# ============================================================

print("\n" + "=" * 70)
print("2. CHECKING SRTM CELL IDS")
print("=" * 70)

if len(srtm) != EXPECTED_CELLS:
    raise ValueError(
        f"SRTM row count is {len(srtm)}, "
        f"expected {EXPECTED_CELLS}."
    )

if srtm["cell_id"].duplicated().any():
    duplicates = srtm.loc[
        srtm["cell_id"].duplicated(),
        "cell_id"
    ].tolist()

    raise ValueError(
        f"Duplicate SRTM cell_ids found: {duplicates[:20]}"
    )

actual_ids = srtm["cell_id"].to_numpy()

if not np.array_equal(actual_ids, EXPECTED_CELL_IDS):
    print("\nWARNING: SRTM cell_id ordering is not exactly 0..14299.")

    missing_ids = sorted(
        set(EXPECTED_CELL_IDS) - set(actual_ids)
    )

    extra_ids = sorted(
        set(actual_ids) - set(EXPECTED_CELL_IDS)
    )

    print("Missing IDs:", missing_ids[:20])
    print("Extra IDs:", extra_ids[:20])

    raise ValueError(
        "SRTM cell_id ordering/grid does not match expected 14,300-cell grid."
    )

print("SRTM cell_id check: PASS")
print("Cell IDs: 0 ... 14299")
print("Ordering: exact")


# ============================================================
# LOAD LAND/OCEAN CHECK
# ============================================================

print("\n" + "=" * 70)
print("3. LOADING LAND/OCEAN INFORMATION")
print("=" * 70)

land = pd.read_csv(LAND_CHECK)

print(f"Rows in affected-cell file: {len(land):,}")
print("Columns:")
print(list(land.columns))


# ============================================================
# FIND REQUIRED LAND/OCEAN COLUMNS
# ============================================================

if "cell_id" not in land.columns:
    raise ValueError(
        "The land/ocean file does not contain cell_id."
    )

if "land_fraction" not in land.columns:
    raise ValueError(
        "The land/ocean file does not contain land_fraction."
    )

if "firms_has_activity" not in land.columns:
    print(
        "\nNote: firms_has_activity column not found. "
        "Continuing without it."
    )


# ============================================================
# CHECK LAND/OCEAN CELL IDS
# ============================================================

if land["cell_id"].duplicated().any():
    duplicates = land.loc[
        land["cell_id"].duplicated(),
        "cell_id"
    ].tolist()

    raise ValueError(
        f"Duplicate cell_ids found in land/ocean file: {duplicates[:20]}"
    )


# ============================================================
# CREATE LAND/OCEAN CLASSIFICATION
# ============================================================

print("\nCreating classification...")

land["land_fraction"] = pd.to_numeric(
    land["land_fraction"],
    errors="coerce"
)

def classify_land_fraction(value):
    if pd.isna(value):
        return "UNKNOWN"

    if value > 0:
        return "LAND"

    return "OCEAN"


land["land_ocean_class"] = land["land_fraction"].apply(
    classify_land_fraction
)


# ============================================================
# KEEP ONLY NECESSARY LAND/OCEAN INFORMATION
# ============================================================

land_columns = [
    "cell_id",
    "land_fraction",
    "land_ocean_class",
]

if "firms_has_activity" in land.columns:
    land_columns.append("firms_has_activity")

land_qc = land[land_columns].copy()


# ============================================================
# MERGE WITH COMPLETE 14,300-CELL SRTM GRID
# ============================================================

print("\n" + "=" * 70)
print("4. MERGING SRTM + LAND/OCEAN INFORMATION")
print("=" * 70)

qc = srtm.merge(
    land_qc,
    on="cell_id",
    how="left",
    validate="one_to_one",
)


# ============================================================
# CLASSIFY CELLS NOT PRESENT IN AFFECTED-CELL FILE
# ============================================================

# The land/ocean file only contains cells affected by missing
# SRTM tiles. Therefore cells not present in that file are
# labelled NOT_AFFECTED rather than incorrectly calling them land.

qc["land_ocean_class"] = qc["land_ocean_class"].fillna(
    "NOT_AFFECTED"
)


# ============================================================
# SRTM AVAILABILITY
# ============================================================

qc["srtm_available"] = (
    qc["valid_pixel_count"] > 0
)

# ============================================================
# ELEVATION RANGE
# ============================================================

qc["elevation_range"] = (
    qc["max_elevation"] - qc["min_elevation"]
)

# ============================================================
# CONSISTENCY CHECKS
# ============================================================

print("\n" + "=" * 70)
print("5. CONSISTENCY CHECKS")
print("=" * 70)

# SRTM availability should agree with valid pixel count
availability_check = (
    (qc["valid_pixel_count"] > 0)
    == qc["srtm_available"]
)

if not availability_check.all():
    raise ValueError(
        "srtm_available is inconsistent with valid_pixel_count."
    )

print("SRTM availability check: PASS")


# Missing elevation should correspond to unavailable SRTM
missing_mean = qc["mean_elevation"].isna()

if not np.array_equal(
    missing_mean.to_numpy(),
    (~qc["srtm_available"]).to_numpy()
):
    raise ValueError(
        "mean_elevation missingness does not match SRTM availability."
    )

print("Elevation missingness check: PASS")


# Available SRTM cells should have valid elevation statistics
available = qc["srtm_available"]

if qc.loc[available, "mean_elevation"].isna().any():
    raise ValueError(
        "Some SRTM-available cells have missing mean_elevation."
    )

print("Available-cell elevation check: PASS")


# ============================================================
# CHECK N22 E084 RECOVERED LAND BLOCK
# ============================================================

print("\n" + "=" * 70)
print("6. CHECKING RECOVERED N22 E084 LAND CELLS")
print("=" * 70)

recovered = qc[
    (qc["lat_min"] >= 22.0)
    & (qc["lat_min"] < 23.0)
    & (qc["lon_min"] >= 84.0)
    & (qc["lon_min"] < 85.0)
].copy()

print(f"Cells in N22 E084 block: {len(recovered)}")

if len(recovered) != 100:
    raise ValueError(
        f"Expected 100 cells in N22 E084 block, "
        f"found {len(recovered)}."
    )

recovered_available = recovered["srtm_available"].sum()

print(
    f"SRTM-available cells in N22 E084: "
    f"{recovered_available}/100"
)

if recovered_available != 100:
    raise ValueError(
        "Not all recovered N22 E084 land cells have SRTM data."
    )

print("N22 E084 recovery check: PASS")


# ============================================================
# GRAPH NODE CHECK
# ============================================================

print("\n" + "=" * 70)
print("7. CHECKING GRAPH NODE ORDER")
print("=" * 70)

graph = pd.read_csv(GRAPH_EDGES)

print(f"Graph edge rows: {len(graph):,}")
print("Graph columns:", list(graph.columns))


# Try to identify source/target node columns
source_candidates = [
    "source",
    "src",
    "source_node",
    "node1",
]

target_candidates = [
    "target",
    "dst",
    "target_node",
    "node2",
]

source_col = next(
    (c for c in source_candidates if c in graph.columns),
    None,
)

target_col = next(
    (c for c in target_candidates if c in graph.columns),
    None,
)

if source_col is None or target_col is None:
    print(
        "\nWARNING: Could not automatically identify "
        "graph source/target columns."
    )
    print(
        "Graph node-order check skipped."
    )
else:
    graph_nodes = pd.unique(
        pd.concat(
            [
                graph[source_col],
                graph[target_col],
            ],
            ignore_index=True,
        )
    )

    graph_nodes = np.sort(graph_nodes.astype(int))

    print(
        f"Unique graph nodes: {len(graph_nodes):,}"
    )

    if not np.array_equal(
        graph_nodes,
        EXPECTED_CELL_IDS,
    ):
        missing_graph_nodes = sorted(
            set(EXPECTED_CELL_IDS) - set(graph_nodes)
        )

        extra_graph_nodes = sorted(
            set(graph_nodes) - set(EXPECTED_CELL_IDS)
        )

        print(
            "Missing graph nodes:",
            missing_graph_nodes[:20],
        )

        print(
            "Extra graph nodes:",
            extra_graph_nodes[:20],
        )

        raise ValueError(
            "Graph node IDs do not match the 14,300-cell grid."
        )

    print("Graph node coverage: PASS")
    print("Graph contains nodes 0 ... 14299")


# ============================================================
# FINAL COUNTS
# ============================================================

print("\n" + "=" * 70)
print("8. FINAL SRTM QC SUMMARY")
print("=" * 70)

total_cells = len(qc)

available_cells = int(
    qc["srtm_available"].sum()
)

missing_cells = int(
    (~qc["srtm_available"]).sum()
)

print(f"Total grid cells:       {total_cells:,}")
print(f"SRTM available:         {available_cells:,}")
print(f"SRTM unavailable:       {missing_cells:,}")

print("\nLand/ocean/reference classification:")

print(
    qc["land_ocean_class"]
    .value_counts(dropna=False)
    .to_string()
)


# ============================================================
# CHECK FOR THE EXPECTED 1,150 CURRENTLY MISSING CELLS
# ============================================================

if missing_cells != 1150:
    print(
        f"\nWARNING: Expected 1,150 unavailable cells, "
        f"found {missing_cells:,}."
    )
else:
    print(
        "\nRemaining unavailable cells: 1,150 "
        "(matches previous aggregation)."
    )


# ============================================================
# ELEVATION SUMMARY
# ============================================================

print("\nElevation summary for available SRTM cells:")

print(
    qc.loc[
        qc["srtm_available"],
        [
            "mean_elevation",
            "min_elevation",
            "max_elevation",
            "std_elevation",
            "elevation_range",
        ],
    ].describe().to_string()
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

qc.to_csv(
    OUTPUT_FILE,
    index=False,
)

print("\n" + "=" * 70)
print("9. OUTPUT")
print("=" * 70)

print(f"Saved to:")
print(OUTPUT_FILE)

print(f"\nRows: {len(qc):,}")
print(f"Columns: {len(qc.columns)}")

print("\nColumns:")
print(list(qc.columns))

print("\nFirst 10 rows:")
print(
    qc[
        [
            "cell_id",
            "lat_min",
            "lon_min",
            "mean_elevation",
            "min_elevation",
            "max_elevation",
            "std_elevation",
            "elevation_range",
            "valid_pixel_count",
            "srtm_available",
            "land_ocean_class",
        ]
    ].head(10).to_string(index=False)
)

print("\n" + "=" * 70)
print("SRTM QC COMPLETE")
print("=" * 70)