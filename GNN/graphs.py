"""One validated source per experiment. Ablations are projections, never extra files."""

from pathlib import Path
import numpy as np
import pandas as pd

NODES = "x y z layer_height_index q_smooth_i boundary_distance segment_type_code time_since_last_heat previous_layer_start_temperature".split()
EDGES = "dx dy dt_s distance_mm is_causal_path is_local_geometry".split()
TARGET = "avg_meltpool_temp_smooth"
ROOT = Path(__file__).resolve().parents[2]


def manifest(source):
    folder = ROOT / "data/edge" / source
    df = pd.read_csv(folder / "per_layer_manifest.csv", dtype={"case_name": str})
    if df.duplicated(["case_name", "layer_id"]).any():
        raise ValueError("Duplicate case and layer")
    df["sample"] = [
        f"case_{c}_layer_{int(layer):03d}"
        for c, layer in zip(df.case_name, df.layer_id)
    ]
    expected = "per_layer_graphs/" + df["sample"] + "_graph.npz"
    if not expected.equals(df.dataset_path):
        raise ValueError("Manifest file names disagree with case/layer")
    return df.sort_values(["case_name", "layer_id"]).reset_index(drop=True)


def read_graph(source, row, features, edges="all"):
    file = ROOT / "data/edge" / source / row.dataset_path
    with np.load(file, allow_pickle=False) as f:
        x, y, ei, ea, t = (
            f[k] for k in ("x", "y", "edge_index", "edge_attr", "query_time_s")
        )
        if (
            f["node_feature_names"].tolist() != NODES
            or f["edge_feature_names"].tolist() != EDGES
        ):
            raise ValueError(f"Feature order changed in {file}")
        if int(f["layer_id"].item()) != row.layer_id:
            raise ValueError(file)
    n, m = row.n_nodes, row.n_edges
    if (
        x.shape != (n, len(NODES))
        or y.shape != (n,)
        or ei.shape != (2, m)
        or ea.shape != (m, len(EDGES))
        or t.shape != (n,)
    ):
        raise ValueError(f"Shape mismatch: {file}")
    if ei.dtype.kind not in "iu" or (m and (ei.min() < 0 or ei.max() >= n)):
        raise ValueError(f"Bad edge index: {file}")
    if not all(np.isfinite(v).all() for v in [t, x, ea]):
        raise ValueError(f"Nonfinite input: {file}")
    if edges != "all":
        keep = ea[:, EDGES.index(edges)] > 0.5
        ei, ea = ei[:, keep], ea[keep]
    return dict(
        x=x[:, [NODES.index(k) for k in features]],
        y=y,
        edge_index=ei,
        edge_attr=ea,
        xyz=x[:, :3],
        time=t,
        case=row.case_name,
        layer=row.layer_id,
    )


def select(source, case=None, layer=None):
    df = manifest(source)
    if case is not None:
        df = df[df.case_name == str(case)]
    if layer is not None:
        df = df[df.layer_id == layer]
    if df.empty:
        raise ValueError(f"No graph for {source}/{case}/{layer}")
    return df
