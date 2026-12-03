from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

GRID_FILE = Path(
    "data/processed/spatial_grid.csv"
)

OUTPUT_DIR = Path(
    "data/processed/graph"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EDGE_FILE = OUTPUT_DIR / "graph_edges.csv"


# --------------------------------------------------
# Load grid
# --------------------------------------------------

print("Loading spatial grid...")

grid = pd.read_csv(GRID_FILE)

print(
    "Number of nodes:",
    len(grid)
)


# --------------------------------------------------
# Create lookup
# --------------------------------------------------

cell_lookup = {}

for _, row in grid.iterrows():

    key = (
        round(row["lat_min"], 6),
        round(row["lon_min"], 6)
    )

    cell_lookup[key] = int(
        row["cell_id"]
    )


# --------------------------------------------------
# Build 8-neighbor graph
# --------------------------------------------------

edges = []

GRID_SIZE = 0.1

for _, row in grid.iterrows():

    cell_id = int(row["cell_id"])

    lat = round(
        row["lat_min"],
        6
    )

    lon = round(
        row["lon_min"],
        6
    )

    neighbors = [
        # North
        (
            round(lat + GRID_SIZE, 6),
            lon
        ),

        # South
        (
            round(lat - GRID_SIZE, 6),
            lon
        ),

        # East
        (
            lat,
            round(lon + GRID_SIZE, 6)
        ),

        # West
        (
            lat,
            round(lon - GRID_SIZE, 6)
        ),

        # North-East
        (
            round(lat + GRID_SIZE, 6),
            round(lon + GRID_SIZE, 6)
        ),

        # North-West
        (
            round(lat + GRID_SIZE, 6),
            round(lon - GRID_SIZE, 6)
        ),

        # South-East
        (
            round(lat - GRID_SIZE, 6),
            round(lon + GRID_SIZE, 6)
        ),

        # South-West
        (
            round(lat - GRID_SIZE, 6),
            round(lon - GRID_SIZE, 6)
        ),
    ]

    for neighbor_key in neighbors:

        if neighbor_key in cell_lookup:

            neighbor_id = cell_lookup[
                neighbor_key
            ]

            edges.append(
                {
                    "source": cell_id,
                    "target": neighbor_id,
                }
            )
# --------------------------------------------------
# Create dataframe
# --------------------------------------------------

edges_df = pd.DataFrame(edges)


# --------------------------------------------------
# Save
# --------------------------------------------------

edges_df.to_csv(
    EDGE_FILE,
    index=False
)


# --------------------------------------------------
# Statistics
# --------------------------------------------------

degree = (
    edges_df
    .groupby("source")
    .size()
)

print()
print("=" * 55)
print("SPATIAL GRAPH CREATED")
print("=" * 55)

print(
    "Nodes:",
    len(grid)
)

print(
    "Directed edges:",
    len(edges_df)
)

print(
    "Nodes with at least one edge:",
    degree.size
)

print(
    "Average degree:",
    degree.mean()
)

print(
    "Minimum degree:",
    degree.min()
)

print(
    "Maximum degree:",
    degree.max()
)

print(
    "Edge file:",
    EDGE_FILE
)