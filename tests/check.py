"""Verify the portable inputs, graph projections, and FEM baseline round trip on CPU."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from tempfile import TemporaryDirectory

# ruff: noqa: E402
# The two project directories are script roots.
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / d) for d in ["code/FEM", "code/GNN"]]
from graphs import NODES, read_graph, manifest
from schedule import baseline, schedule, project
from restart import (
    load_mapping_context,
    load_schedule_inputs,
    choose_restart_snapshot,
    list_snapshot_refs,
    load_snapshot_temperature,
)
from solve import _prepare_power_series
from snapshot_io import SnapshotWriter, TemperatureSnapshotLoader


def check():
    with TemporaryDirectory() as tmp:
        writer = SnapshotWriter(tmp, [1, 0], 2)
        for i in range(5):
            writer.append(i / 10, [i, i + 1])
        info = json.loads(writer.finish().read_text())
        assert len(info["batch_files"]) == 3
        loader = TemperatureSnapshotLoader(writer.directory, 2)
        assert np.allclose(loader.global_snapshot_times, np.arange(5) / 10)
        arrays = [pd.read_csv(f).values[:, 1:] for f in writer.files]
        assert np.array_equal(np.hstack(arrays), [np.arange(1, 6), np.arange(5)])
    for source, count in [("fem5", 262), ("fem6", 552)]:
        rows = manifest(source)
        assert len(rows) == count
        for row in rows.itertuples():
            g = read_graph(source, row, NODES)
            assert np.all(np.diff(g["time"]) > 0), row.sample
        print(
            source, len(rows), rows.n_nodes.sum(), "nodes", rows.n_edges.sum(), "edges"
        )
    for case in sorted((ROOT / "data/fem").iterdir()):
        if not case.is_dir():
            continue
        ctx = load_mapping_context(case)
        n = len(ctx["mapping_df"])
        assert np.array_equal(np.sort(ctx["batch_to_solver_index0"]), np.arange(n))
        print(case.name, n, "mapped FEM nodes")
        if case.name == "401_hatch":
            continue
        m = baseline(case)
        table = manifest("fem5")
        graphs = []
        refs = list_snapshot_refs(case)
        for r in table[table.case_name == case.name].itertuples():
            g = read_graph("fem5", r, NODES)
            x, y, z = g["xyz"].T
            graphs.append(
                pd.DataFrame(
                    dict(
                        source="fem5",
                        case_name=case.name,
                        layer_id=r.layer_id,
                        query_time_s=g["time"],
                        x=x,
                        y=y,
                        z=z,
                        q_optimized=g["x"][:, 4],
                    )
                )
            )
            start = m[m.top_layer_id == r.layer_id].time.min()
            ref = choose_restart_snapshot(refs, None, start)
            assert 0 <= start - ref.time_value < 0.11
            assert len(load_snapshot_temperature(ref)) == n
        nodes = pd.concat(graphs, ignore_index=True)
        expected = m.loc[m.laser_state > 0.5, "power_q_in"].values
        assert len(nodes) == len(expected)
        assert np.allclose(
            nodes.query_time_s,
            pd.read_csv(case / "meltpool_average_temperature.csv")
            .query("laser_state > 0.5")
            .query_time,
            atol=1e-4,
            rtol=0,
        )
        nodes["q_optimized"] = expected
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            df = schedule(case, nodes, out / "full")
            assert np.allclose(df.power_q_in, m.power_q_in)
            q, f = _prepare_power_series(
                df,
                curve_time_column="time_s",
                curve_power_column="power_q_in",
                runtime_mid_times=df.time_s.values,
                q_in_base_w=200,
            )
            assert np.allclose(q, m.power_q_in) and np.allclose(f, m.power_factor)
            one = nodes[nodes.layer_id == 2].copy()
            one["q_optimized"] = 201.0
            partial = project(m, one, case)
            mask = (m.top_layer_id == 2) & (m.laser_state > 0.5)
            assert (partial[mask] == 201).all() and np.allclose(
                partial[~mask], m.power_q_in[~mask]
            )
            schedule(case, one, out / "layer", 2)
            load_schedule_inputs(case, out / "layer/optimized_power_schedule.csv", None)
            for invalid in [
                nodes.iloc[1:],
                nodes.assign(source="fem6"),
                nodes.assign(x=nodes.x + 1),
            ]:
                try:
                    project(m, invalid, case)
                except ValueError:
                    continue
                raise AssertionError("Invalid graph passed trajectory check")
    print("PASS")


if __name__ == "__main__":
    check()
