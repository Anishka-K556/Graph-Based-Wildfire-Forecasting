from pathlib import Path
import pandas as pd


# ============================================================
# MODULE 2 - BASE SPATIAL ADJACENCY GRAPH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "module2"
OUTPUT_FILE = OUTPUT_DIR / "adjacency_edges.csv"

N_LAT = 110
N_LON = 130
NUM_CELLS = N_LAT * N_LON


print("=" * 80)
print("MODULE 2 - BASE SPATIAL ADJACENCY GRAPH")
print("=" * 80)

print(f"\nProject root:")
print(PROJECT_ROOT)

print(f"\nGrid:")
print(f"Latitude cells : {N_LAT}")
print(f"Longitude cells: {N_LON}")
print(f"Total cells    : {NUM_CELLS}")

print("\nAdjacency:")
print("8-neighbour Moore neighbourhood")


# ------------------------------------------------------------
# 1. Generate edges
# ------------------------------------------------------------

edges = []

for lat_idx in range(N_LAT):

    for lon_idx in range(N_LON):

        source = lat_idx * N_LON + lon_idx

        # All 8 neighbouring directions
        for d_lat in [-1, 0, 1]:
            for d_lon in [-1, 0, 1]:

                # Skip the node itself
                if d_lat == 0 and d_lon == 0:
                    continue

                neighbour_lat = lat_idx + d_lat
                neighbour_lon = lon_idx + d_lon

                # Ignore neighbours outside the grid
                if not (
                    0 <= neighbour_lat < N_LAT
                    and 0 <= neighbour_lon < N_LON
                ):
                    continue

                target = (
                    neighbour_lat * N_LON
                    + neighbour_lon
                )

                edges.append((source, target))


edges_df = pd.DataFrame(
    edges,
    columns=["source", "target"]
)


# ------------------------------------------------------------
# 2. Remove duplicates
# ------------------------------------------------------------

edges_df = edges_df.drop_duplicates().reset_index(drop=True)


# ------------------------------------------------------------
# 3. Basic checks
# ------------------------------------------------------------

print("\n" + "-" * 80)
print("GRAPH CHECKS")
print("-" * 80)

print(f"Nodes: {NUM_CELLS:,}")
print(f"Directed edges: {len(edges_df):,}")

print(
    f"Unique source nodes: "
    f"{edges_df['source'].nunique():,}"
)

print(
    f"Unique target nodes: "
    f"{edges_df['target'].nunique():,}"
)


# Every edge must connect valid nodes
if not (
    edges_df["source"].between(0, NUM_CELLS - 1).all()
    and edges_df["target"].between(0, NUM_CELLS - 1).all()
):
    raise ValueError("Invalid cell ID found.")

print("PASS: All cell IDs are valid.")


# No self loops
if (edges_df["source"] == edges_df["target"]).any():
    raise ValueError("Self-loop found.")

print("PASS: No self-loops.")


# ------------------------------------------------------------
# 4. Check symmetry
# ------------------------------------------------------------

edge_set = set(
    zip(
        edges_df["source"],
        edges_df["target"]
    )
)

reverse_missing = []

for source, target in edge_set:

    if (target, source) not in edge_set:
        reverse_missing.append((source, target))

if reverse_missing:
    raise ValueError(
        f"Graph is not symmetric. "
        f"Missing reverse edges: {len(reverse_missing)}"
    )

print("PASS: Graph is symmetric.")


# ------------------------------------------------------------
# 5. Degree statistics
# ------------------------------------------------------------

degree = (
    edges_df
    .groupby("source")
    .size()
)

# Include nodes with zero degree, although none should exist
degree = degree.reindex(
    range(NUM_CELLS),
    fill_value=0
)

print("\nDegree statistics:")
print(f"Minimum degree: {degree.min()}")
print(f"Maximum degree: {degree.max()}")
print(f"Mean degree:    {degree.mean():.3f}")

print("\nExpected:")
print("Corner nodes    : 3 neighbours")
print("Boundary nodes  : 5 neighbours")
print("Interior nodes  : 8 neighbours")


# ------------------------------------------------------------
# 6. Check expected degree counts
# ------------------------------------------------------------

num_degree_3 = (degree == 3).sum()
num_degree_5 = (degree == 5).sum()
num_degree_8 = (degree == 8).sum()

print("\nDegree counts:")
print(f"Degree 3: {num_degree_3}")
print(f"Degree 5: {num_degree_5}")
print(f"Degree 8: {num_degree_8}")

expected_corners = 4
expected_boundary = (
    2 * (N_LAT - 2)
    + 2 * (N_LON - 2)
)
expected_interior = (
    (N_LAT - 2) * (N_LON - 2)
)

if num_degree_3 != expected_corners:
    raise ValueError("Unexpected number of corner nodes.")

if num_degree_5 != expected_boundary:
    raise ValueError("Unexpected number of boundary nodes.")

if num_degree_8 != expected_interior:
    raise ValueError("Unexpected number of interior nodes.")

print("PASS: Degree distribution is correct.")


# ------------------------------------------------------------
# 7. Save graph
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

edges_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "-" * 80)
print("SAVED GRAPH")
print("-" * 80)

print(OUTPUT_FILE)
print(f"Rows: {len(edges_df):,}")


# ------------------------------------------------------------
# 8. Example node
# ------------------------------------------------------------

example_cell = 130 * 55 + 65

example_edges = edges_df[
    edges_df["source"] == example_cell
]["target"].tolist()

print("\nExample interior cell:")
print(f"Cell ID: {example_cell}")
print(f"Neighbours: {example_edges}")
print(f"Number of neighbours: {len(example_edges)}")


print("\n" + "=" * 80)
print("BASE GRAPH CREATION COMPLETE")
print("=" * 80)