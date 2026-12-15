"""Align optimized graph rows with laser-on FEM samples. Unselected layers keep their baseline."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from restart import attach_top_layer_tracking, find_single_file


def laser(case):
    lines = find_single_file(case, "*.k").read_text().splitlines()
    watts, _, eta = map(float, lines[lines.index("*GAUSS_LASER") + 1].split())
    if not (0 < eta <= 1 and watts > 0):
        raise ValueError("Invalid laser parameters")
    return watts * eta, eta


def baseline(case):
    _, eta = laser(case)
    m = pd.read_csv(find_single_file(case, "meltpool_metrics*.csv"))
    keys = [
        "time",
        "laser_x",
        "laser_y",
        "laser_z",
        "laser_state",
        "power_q_in",
        "laser_power_w",
    ]
    if not np.isfinite(m[keys]).all().all() or (m.time.diff() <= 0).any():
        raise ValueError("Expected finite metrics in strictly increasing time order")
    if not np.allclose(m.laser_power_w * eta, m.power_q_in):
        raise ValueError("Check power units or absorptivity")
    return attach_top_layer_tracking(m, 0.5)


def project(m, nodes, case):
    if (
        nodes.empty
        or set(nodes.source) != {"fem5"}
        or set(nodes.case_name.astype(str)) != {case.name}
    ):
        raise ValueError("Only the matching FEM5 case is supported")
    q = m.power_q_in.to_numpy(copy=True, dtype=float)
    active = (m.laser_state > 0.5).to_numpy()
    q[~active] = 0.0
    if (
        not np.isfinite(
            nodes[["layer_id", "query_time_s", "x", "y", "z", "q_optimized"]]
        )
        .all()
        .all()
        or (nodes.q_optimized < 0).any()
    ):
        raise ValueError("Nonfinite values or negative heat input")
    for layer, g in nodes.groupby("layer_id"):
        selected = (m.top_layer_id == layer).to_numpy() & active
        actual = m.loc[selected, ["time", "laser_x", "laser_y", "laser_z"]].to_numpy()
        g = g.sort_values("query_time_s")
        expected = g[["query_time_s", "x", "y", "z"]].to_numpy()
        if len(g) != len(actual) or not np.allclose(
            actual, expected, atol=[1e-4, 1e-5, 1e-5, 1e-5], rtol=0
        ):
            raise ValueError(f"Graph and FEM trajectory disagree for layer {layer}")
        q[selected] = g.q_optimized
    return q


def schedule(case, nodes, out, restart_layer=None):
    base, eta = laser(case)
    m = baseline(case)
    q = project(m, nodes, case)
    df = pd.DataFrame(
        dict(
            time_s=m.time,
            layer_id=m.top_layer_id,
            laser_state=m.laser_state,
            baseline_power_q_in_w=m.power_q_in,
            power_q_in=q,
            laser_power_w=q / eta,
            power_factor=q / base,
        )
    )
    if restart_layer is not None:
        if restart_layer not in set(nodes.layer_id):
            raise ValueError("No optimized data for this layer")
        df = df[df.layer_id == restart_layer].reset_index(drop=True)
        df["step_id"] = np.arange(len(df))
        df["in_optimized_layer_window"] = (df.laser_state > 0.5).astype(int)
        df["final_power_q_in_w"] = df.power_q_in
        summary = dict(
            case_name=case.name,
            layer_id=restart_layer,
            dt_s=float(df.time_s.diff().median()),
            q_in_base_w=base,
            end_time_s=float(df.time_s.max()),
            schedule_stats=dict(
                layer_start_s=float(df.time_s.min()), layer_end_s=float(df.time_s.max())
            ),
        )
    out.mkdir(parents=True, exist_ok=False)
    if restart_layer is not None:
        (out / "optimized_power_schedule_summary.json").write_text(
            json.dumps(summary, indent=2)
        )
    df.to_csv(out / "optimized_power_schedule.csv", index=False)
    return df


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case-dir", type=Path, required=True)
    cli.add_argument("--nodes", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--restart-layer", type=int)
    a = cli.parse_args()
    df = schedule(a.case_dir, pd.read_csv(a.nodes), a.out, a.restart_layer)
    print(len(df), "rows", a.out)


if __name__ == "__main__":
    main()
