from pathlib import Path
import json

import pandas as pd
import torch
import numpy as np


# ============================================================
# PATHS
# ============================================================

FORECASTING_FILE = Path(
    "data/processed/forecasting_dataset.csv"
)

GRAPH_FILE = Path(
    "data/processed/graph/graph_edges.csv"
)

SPLIT_DIR = Path(
    "data/processed/splits"
)

OUTPUT_DIR = Path(
    "data/processed/gnn_firms"
)


# ============================================================
# CONFIGURATION
# ============================================================

NODE_FEATURES = [
    "previous_fire_count",
    "previous_fire_observed",
    "previous_mean_frp",
    "previous_max_frp",
]

TARGET_COLUMN = "target_fire"

EXPECTED_NODES = 14300


# ============================================================
# HELPERS
# ============================================================

def load_split(name):
    """
    Load one of train/validation/test CSV files.

    We only need window_id and cell_id to identify
    which temporal samples belong to the split.
    """

    path = SPLIT_DIR / f"{name}.csv"

    print(f"Loading {name} split:")
    print(f"  {path}")

    df = pd.read_csv(path)

    required = {
        "cell_id",
        "window_id",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} split is missing columns: {missing}"
        )

    print(f"  Rows: {len(df):,}")
    print(
        f"  Windows: {df['window_id'].nunique():,}"
    )
    print(
        f"  Cells: {df['cell_id'].nunique():,}"
    )

    return df


def build_tensor(df, feature_columns, target_column):
    """
    Convert long-form cell/window data into:

        X: [num_windows, num_nodes, num_features]
        Y: [num_windows, num_nodes]

    """

    # --------------------------------------------------------
    # Check cells
    # --------------------------------------------------------

    cells = sorted(df["cell_id"].unique())

    if len(cells) != EXPECTED_NODES:
        raise ValueError(
            f"Expected {EXPECTED_NODES} nodes, "
            f"found {len(cells)}"
        )

    expected_cells = list(
        range(EXPECTED_NODES)
    )

    if cells != expected_cells:
        raise ValueError(
            "Cell IDs are not exactly "
            "0 ... 14299"
        )

    # --------------------------------------------------------
    # Check duplicate cell/window combinations
    # --------------------------------------------------------

    duplicates = df.duplicated(
        subset=["window_id", "cell_id"]
    ).sum()

    if duplicates > 0:
        raise ValueError(
            f"Found {duplicates:,} duplicate "
            "window/cell combinations"
        )

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    df = df.sort_values(
        ["window_id", "cell_id"]
    ).reset_index(drop=True)

    windows = sorted(
        df["window_id"].unique()
    )

    num_windows = len(windows)

    # --------------------------------------------------------
    # Expected row count
    # --------------------------------------------------------

    expected_rows = (
        num_windows * EXPECTED_NODES
    )

    if len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows:,} rows "
            f"({num_windows} windows × "
            f"{EXPECTED_NODES} nodes), "
            f"found {len(df):,}"
        )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    feature_array = df[
        feature_columns
    ].to_numpy(dtype="float32")

    target_array = df[
        target_column
    ].to_numpy(dtype="float32")

    # --------------------------------------------------------
    # Reshape
    # --------------------------------------------------------

    X = feature_array.reshape(
        num_windows,
        EXPECTED_NODES,
        len(feature_columns),
    ).copy()

    Y = target_array.reshape(
        num_windows,
        EXPECTED_NODES,
    ).copy()

    X = torch.from_numpy(X)
    Y = torch.from_numpy(Y)

    return X, Y, windows


def prepare_graph():

    print()
    print("=" * 70)
    print("PREPARING FIRMS GNN DATASET")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # 1. LOAD FORECASTING DATASET
    # ========================================================

    print()
    print("Loading forecasting dataset...")

    df = pd.read_csv(
        FORECASTING_FILE
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Cells: {df['cell_id'].nunique():,}"
    )

    print(
        f"Windows: {df['window_id'].nunique():,}"
    )

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = (
        ["cell_id", "window_id"]
        + NODE_FEATURES
        + [TARGET_COLUMN]
    )

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # --------------------------------------------------------
    # Global checks
    # --------------------------------------------------------

    if df["cell_id"].min() != 0:
        raise ValueError(
            "Minimum cell_id is not 0"
        )

    if df["cell_id"].max() != (
        EXPECTED_NODES - 1
    ):
        raise ValueError(
            "Maximum cell_id is not 14299"
        )

    if df["cell_id"].nunique() != (
        EXPECTED_NODES
    ):
        raise ValueError(
            f"Expected {EXPECTED_NODES} cells"
        )

    # ========================================================
    # 2. LOAD SPLITS
    # ========================================================

    train_split = load_split("train")
    val_split = load_split("validation")
    test_split = load_split("test")

    # ========================================================
    # 3. GET WINDOW IDS
    # ========================================================

    train_windows = sorted(
        train_split["window_id"].unique()
    )

    val_windows = sorted(
        val_split["window_id"].unique()
    )

    test_windows = sorted(
        test_split["window_id"].unique()
    )

    print()
    print("=" * 70)
    print("WINDOW SPLITS")
    print("=" * 70)

    print(
        "TRAIN:",
        len(train_windows),
        f"({min(train_windows)} → {max(train_windows)})"
    )

    print(
        "VALIDATION:",
        len(val_windows),
        f"({min(val_windows)} → {max(val_windows)})"
    )

    print(
        "TEST:",
        len(test_windows),
        f"({min(test_windows)} → {max(test_windows)})"
    )

    # --------------------------------------------------------
    # Check overlap
    # --------------------------------------------------------

    train_set = set(train_windows)
    val_set = set(val_windows)
    test_set = set(test_windows)

    if train_set & val_set:
        raise ValueError(
            "Train/validation window overlap detected"
        )

    if train_set & test_set:
        raise ValueError(
            "Train/test window overlap detected"
        )

    if val_set & test_set:
        raise ValueError(
            "Validation/test window overlap detected"
        )

    # ========================================================
    # 4. CREATE SPLIT DATAFRAMES
    # ========================================================

    train_df = df[
        df["window_id"].isin(train_set)
    ].copy()

    val_df = df[
        df["window_id"].isin(val_set)
    ].copy()

    test_df = df[
        df["window_id"].isin(test_set)
    ].copy()

    # ========================================================
    # 5. BUILD TENSORS
    # ========================================================

    print()
    print("=" * 70)
    print("BUILDING TRAIN TENSORS")
    print("=" * 70)

    X_train, Y_train, train_windows = build_tensor(
        train_df,
        NODE_FEATURES,
        TARGET_COLUMN,
    )

    print(
        "X_train:",
        tuple(X_train.shape)
    )

    print(
        "Y_train:",
        tuple(Y_train.shape)
    )

    print()
    print("=" * 70)
    print("BUILDING VALIDATION TENSORS")
    print("=" * 70)

    X_val, Y_val, val_windows = build_tensor(
        val_df,
        NODE_FEATURES,
        TARGET_COLUMN,
    )

    print(
        "X_val:",
        tuple(X_val.shape)
    )

    print(
        "Y_val:",
        tuple(Y_val.shape)
    )

    print()
    print("=" * 70)
    print("BUILDING TEST TENSORS")
    print("=" * 70)

    X_test, Y_test, test_windows = build_tensor(
        test_df,
        NODE_FEATURES,
        TARGET_COLUMN,
    )

    print(
        "X_test:",
        tuple(X_test.shape)
    )

    print(
        "Y_test:",
        tuple(Y_test.shape)
    )

    # ========================================================
    # 6. CHECK NaNs
    # ========================================================

    print()
    print("=" * 70)
    print("CHECKING DATA")
    print("=" * 70)

    for name, tensor in [
        ("X_train", X_train),
        ("X_val", X_val),
        ("X_test", X_test),
        ("Y_train", Y_train),
        ("Y_val", Y_val),
        ("Y_test", Y_test),
    ]:

        nan_count = torch.isnan(
            tensor
        ).sum().item()

        print(
            f"{name}: NaNs = {nan_count:,}"
        )

        if nan_count > 0:
            raise ValueError(
                f"{name} contains NaNs"
            )

    # ========================================================
    # 7. TARGET DISTRIBUTION
    # ========================================================

    print()
    print("=" * 70)
    print("TARGET DISTRIBUTION")
    print("=" * 70)

    for name, tensor in [
        ("TRAIN", Y_train),
        ("VALIDATION", Y_val),
        ("TEST", Y_test),
    ]:

        positives = (
            tensor == 1
        ).sum().item()

        total = tensor.numel()

        ratio = positives / total

        print(
            f"{name}: "
            f"positive={positives:,} / "
            f"{total:,} "
            f"({ratio:.6f})"
        )

    # ========================================================
    # 8. LOAD GRAPH
    # ========================================================

    print()
    print("=" * 70)
    print("LOADING GRAPH")
    print("=" * 70)

    edges = pd.read_csv(
        GRAPH_FILE
    )

    required_edges = {
        "source",
        "target",
    }

    if not required_edges.issubset(
        edges.columns
    ):
        raise ValueError(
            "Graph file must contain "
            "'source' and 'target'"
        )

    sources = edges[
        "source"
    ].to_numpy(dtype="int64")

    targets = edges[
        "target"
    ].to_numpy(dtype="int64")

    # --------------------------------------------------------
    # Check node IDs
    # --------------------------------------------------------

    if sources.min() < 0:
        raise ValueError(
            "Negative source node ID"
        )

    if targets.min() < 0:
        raise ValueError(
            "Negative target node ID"
        )

    if sources.max() >= EXPECTED_NODES:
        raise ValueError(
            "Source node exceeds node count"
        )

    if targets.max() >= EXPECTED_NODES:
        raise ValueError(
            "Target node exceeds node count"
        )

    edge_index = torch.from_numpy(
        np.stack([sources, targets])
    ).long()

    print(
        "Nodes:",
        EXPECTED_NODES
    )

    print(
        "Edges:",
        edge_index.shape[1]
    )

    print(
        "edge_index shape:",
        tuple(edge_index.shape)
    )

    # ========================================================
    # 9. SAVE DATA
    # ========================================================

    print()
    print("=" * 70)
    print("SAVING GNN DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # Graph
    # --------------------------------------------------------

    graph_dir = OUTPUT_DIR / "graph"
    graph_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        edge_index,
        graph_dir / "edge_index.pt"
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    train_dir = OUTPUT_DIR / "train"
    train_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        X_train,
        train_dir / "x.pt"
    )

    torch.save(
        Y_train,
        train_dir / "y.pt"
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    val_dir = OUTPUT_DIR / "validation"
    val_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        X_val,
        val_dir / "x.pt"
    )

    torch.save(
        Y_val,
        val_dir / "y.pt"
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    test_dir = OUTPUT_DIR / "test"
    test_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        X_test,
        test_dir / "x.pt"
    )

    torch.save(
        Y_test,
        test_dir / "y.pt"
    )

    # ========================================================
    # 10. METADATA
    # ========================================================

    metadata = {
        "dataset": "FIRMS-only wildfire prediction",

        "num_nodes": EXPECTED_NODES,

        "num_edges": int(
            edge_index.shape[1]
        ),

        "node_features": NODE_FEATURES,

        "num_node_features": len(
            NODE_FEATURES
        ),

        "target": TARGET_COLUMN,

        "train_windows": [
            int(x) for x in train_windows
        ],

        "validation_windows": [
            int(x) for x in val_windows
        ],

        "test_windows": [
            int(x) for x in test_windows
        ],

        "tensor_shapes": {
            "X_train": [
                int(x) for x in X_train.shape
            ],
            "Y_train": [
                int(x) for x in Y_train.shape
            ],
            "X_validation": [
                int(x) for x in X_val.shape
            ],
            "Y_validation": [
                int(x) for x in Y_val.shape
            ],
            "X_test": [
                int(x) for x in X_test.shape
            ],
            "Y_test": [
                int(x) for x in Y_test.shape
            ],
            "edge_index": [
                int(x) for x in edge_index.shape
            ],
        },

        "description": (
            "FIRMS-only baseline dataset. "
            "Node features represent FIRMS "
            "observations from the previous "
            "8-day window. Target represents "
            "fire occurrence in the next "
            "8-day window."
        ),
    }
    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("FIRMS GNN DATASET CREATED")
    print("=" * 70)

    print(
        "Output:",
        OUTPUT_DIR
    )

    print()
    print("Graph:")
    print(
        "  edge_index:",
        tuple(edge_index.shape)
    )

    print()
    print("Train:")
    print(
        "  X:",
        tuple(X_train.shape)
    )
    print(
        "  Y:",
        tuple(Y_train.shape)
    )

    print()
    print("Validation:")
    print(
        "  X:",
        tuple(X_val.shape)
    )
    print(
        "  Y:",
        tuple(Y_val.shape)
    )

    print()
    print("Test:")
    print(
        "  X:",
        tuple(X_test.shape)
    )
    print(
        "  Y:",
        tuple(Y_test.shape)
    )

    print()
    print("Node features:")
    for feature in NODE_FEATURES:
        print(
            f"  - {feature}"
        )

    print()
    print("Ready for Colab GNN training.")
    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    prepare_graph()