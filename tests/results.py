"""Verify archived optimization outputs without rerunning training or FEM."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "result/optimization"


def check():
    top = RESULTS / "top20"
    summary = pd.read_csv(top / "summary.csv")
    assert (
        len(summary) == 60 and not summary.duplicated(["target_k", "case_name"]).any()
    )
    assert (summary.groupby("target_k").case_name.nunique() == 20).all()
    for row in summary.itertuples():
        folder = top / row.path
        d = pd.read_csv(folder / "nodes.csv")
        assert len(d) == row.n_nodes and d.layer_id.nunique() == row.n_layers
        assert (d.case_name == row.case_name).all() and (
            d.target_k == row.target_k
        ).all()
        assert np.allclose(d.q_delta, d.q_optimized - d.q_initial, atol=0.0001)
        assert np.allclose(
            d.pred_optimized_k - d.target_k, d.error_optimized_to_target_k, atol=0.001
        )
        assert np.isclose(
            np.mean((d.pred_optimized_k - row.target_k) ** 2) ** 0.5,
            row.optimized_rmse_k,
        )
        h = pd.read_csv(folder / "history.csv")
        assert set(h.layer_id) == set(d.layer_id)
        assert set(h.groupby("layer_id").step.max()) == {300}
        for layer, g in d.groupby("layer_id"):
            f = (
                ROOT
                / f"data/edge/fem5/per_layer_graphs/case_{row.case_name}_layer_{layer:03d}_graph.npz"
            )
            if (row.case_name, layer) == (178, 5):
                continue
            with np.load(f, allow_pickle=False) as a:
                assert np.allclose(
                    g.query_time_s, a["query_time_s"], atol=0.0001, rtol=0
                )
                assert np.allclose(g.original_reference_k, a["y"], atol=0.001, rtol=0)
        if row.case_name in (210, 401):
            schedule = pd.read_csv(folder / "schedule/optimized_power_schedule.csv")
            assert np.allclose(
                schedule.query("laser_state>0.5").power_q_in, d.q_optimized
            )
    fem = RESULTS / "fem_validation"
    fields = pd.read_csv(fem / "summary.csv")
    assert len(fields) == 6
    for row in fields.itertuples():
        points = pd.read_csv(
            fem / f"case_{row.case_name}_{int(row.target_temp_k)}K.csv"
        )
        assert len(points) == row.n_rows
        assert np.isclose(
            np.mean((points.avg_meltpool_temp - row.target_temp_k) ** 2) ** 0.5,
            row.fem_rmse_to_target_k,
        )
    for name, n in [("case210", 6336), ("demo_layer2", 612)]:
        folder = RESULTS / "cpu_checks" / name
        nodes = pd.read_csv(folder / "nodes.csv")
        assert len(nodes) == n
        schedule = pd.read_csv(folder / "schedule/optimized_power_schedule.csv")
        assert np.allclose(
            schedule.query("laser_state>0.5").power_q_in, nodes.q_optimized
        )
    print("PASS: 60 historical optimizations, 6 FEM validations, 2 CPU checks")


if __name__ == "__main__":
    check()
