#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from snapshot_io import SnapshotWriter


from restart import (  # noqa: E402
    build_xyz_permutation,
    find_single_file,
    invert_permutation,
    load_mapping_context,
    current_time_to_step,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run full-case gamma2 simulation using an external power curve sampled over time, "
            "and export runtime metrics + temperature snapshots for GNN6 step2 post-processing."
        )
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="Case directory containing .k/.crs/node_xyz",
    )
    parser.add_argument(
        "--power-curve-csv",
        type=Path,
        required=True,
        help="CSV with at least time_s and absorbed power_q_in (W)",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory"
    )
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU id")
    parser.add_argument(
        "--dt-s", type=float, required=True, help="Runtime dt (seconds)"
    )
    parser.add_argument(
        "--curve-time-column",
        type=str,
        default="time_s",
        help="Time column in power curve CSV",
    )
    parser.add_argument(
        "--incident",
        action="store_true",
        help="Read incident power_w and apply absorptivity from the case .k file",
    )
    parser.add_argument(
        "--curve-power-column",
        type=str,
        default="power_q_in",
        help="Power column in power curve CSV (W)",
    )
    parser.add_argument(
        "--max-time-s",
        type=float,
        default=None,
        help="Optional stop time. Default: min(last_toolpath_time, max(power_curve_time)).",
    )
    parser.add_argument(
        "--snapshot-every-n-steps",
        type=int,
        default=1,
        help="Save one full-temperature snapshot every N runtime steps (default: every step).",
    )
    parser.add_argument(
        "--snapshot-batch-size",
        type=int,
        default=200,
        help="Max snapshot columns per batch CSV under rerun_temp_batches/",
    )
    return parser


def _prepare_power_series(
    power_curve_df: pd.DataFrame,
    *,
    curve_time_column: str,
    curve_power_column: str,
    runtime_mid_times: np.ndarray,
    q_in_base_w: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if curve_time_column not in power_curve_df.columns:
        raise ValueError(f"Power curve missing time column: {curve_time_column}")
    if curve_power_column not in power_curve_df.columns:
        raise ValueError(f"Power curve missing power column: {curve_power_column}")

    curve_time = pd.to_numeric(
        power_curve_df[curve_time_column], errors="coerce"
    ).to_numpy(dtype=np.float64)
    curve_power = pd.to_numeric(
        power_curve_df[curve_power_column], errors="coerce"
    ).to_numpy(dtype=np.float64)
    valid = np.isfinite(curve_time) & np.isfinite(curve_power)
    if not valid.all() or np.any(curve_power < 0) or q_in_base_w <= 0:
        raise ValueError("Invalid time or heat input")
    curve_time = curve_time[valid]
    curve_power = curve_power[valid]
    if curve_time.size == 0:
        raise ValueError("Power curve has no valid (time, power) rows")

    order = np.argsort(curve_time, kind="stable")
    curve_time = curve_time[order]
    curve_power = curve_power[order]

    # Keep unique time rows by last occurrence.
    unique_time, unique_idx = np.unique(curve_time[::-1], return_index=True)
    keep_idx = (curve_time.size - 1) - unique_idx
    keep_idx = np.sort(keep_idx)
    curve_time = curve_time[keep_idx]
    curve_power = curve_power[keep_idx]

    runtime_power_q_in = np.interp(
        runtime_mid_times.astype(np.float64),
        curve_time.astype(np.float64),
        curve_power.astype(np.float64),
        left=float(curve_power[0]),
        right=float(curve_power[-1]),
    )
    runtime_power_factor = runtime_power_q_in / float(q_in_base_w)
    return runtime_power_q_in.astype(np.float64), runtime_power_factor.astype(
        np.float64
    )


def main() -> None:
    args = build_parser().parse_args()
    case_dir = args.case_dir.resolve()
    power_curve_csv = args.power_curve_csv.resolve()
    output_dir = args.output_dir.resolve()
    if args.dt_s <= 0 or not np.isfinite(args.dt_s):
        raise ValueError("dt-s must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    mapping_ctx = load_mapping_context(case_dir=case_dir)

    power_curve_df = pd.read_csv(power_curve_csv)
    if "in_optimized_layer_window" in power_curve_df:
        raise ValueError("A single-layer schedule requires restart.py")
    if args.incident:
        from schedule import laser

        if args.curve_power_column != "power_q_in" or "power_q_in" in power_curve_df:
            raise ValueError(
                "Choose either incident power_w or an absorbed power column"
            )
        power_curve_df["power_q_in"] = power_curve_df["power_w"] * laser(case_dir)[1]
    elif args.curve_power_column in ("power_w", "laser_power_w"):
        raise ValueError("Use --incident for incident power_w")
    if power_curve_df.empty:
        raise ValueError(f"Power curve CSV is empty: {power_curve_csv}")

    try:
        import cupy as cp
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("This script requires CuPy/GPU environment.") from exc

    try:
        from gamma2 import domain_mgr, get_toolpath, heat_solve_mgr, load_toolpath
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Failed to import gamma2 in current environment."
        ) from exc

    cp.cuda.Device(int(args.gpu_id)).use()

    kfile = find_single_file(case_dir, "*.k")
    cwd0 = Path.cwd()
    os.chdir(case_dir)
    try:
        domain = domain_mgr(filename=str(kfile.name))
        expected_solver_node_xyz = np.asarray(
            mapping_ctx["solver_node_xyz"], dtype=np.float64
        )
        runtime_solver_node_xyz = domain.nodes.get()
        if runtime_solver_node_xyz.shape != expected_solver_node_xyz.shape:
            raise ValueError(
                "Solver node xyz shape mismatch: "
                f"{runtime_solver_node_xyz.shape} vs {expected_solver_node_xyz.shape}"
            )
        max_solver_xyz_err = float(
            np.max(np.abs(runtime_solver_node_xyz - expected_solver_node_xyz))
        )
        if max_solver_xyz_err > 1e-8:
            prepared_to_runtime_solver = build_xyz_permutation(
                source_xyz=expected_solver_node_xyz,
                target_xyz=runtime_solver_node_xyz,
            )
            raw_to_solver_index0 = np.asarray(
                mapping_ctx["raw_to_solver_index0"], dtype=np.int64
            )
            batch_to_solver_index0 = np.asarray(
                mapping_ctx["batch_to_solver_index0"], dtype=np.int64
            )
            raw_to_solver_runtime = prepared_to_runtime_solver[raw_to_solver_index0]
            batch_to_solver_runtime = prepared_to_runtime_solver[batch_to_solver_index0]

            mapping_ctx = dict(mapping_ctx)
            mapping_ctx["raw_to_solver_index0"] = raw_to_solver_runtime
            mapping_ctx["solver_to_raw_index0"] = invert_permutation(
                raw_to_solver_runtime
            )
            mapping_ctx["batch_to_solver_index0"] = batch_to_solver_runtime
            mapping_ctx["solver_to_batch_index0"] = invert_permutation(
                batch_to_solver_runtime
            )
            mapping_ctx["solver_node_xyz"] = runtime_solver_node_xyz

        # Force fixed runtime dt and rebuild toolpath.
        if args.dt_s > float(domain.dt) * (1 + 1e-8):
            raise ValueError(
                f"Requested step exceeds Gamma2 initial step {domain.dt}. Reduce --dt-s."
            )
        domain.dt = float(args.dt_s)
        toolpath_raw = load_toolpath(filename=domain.toolpath_file)
        domain.toolpath = cp.asarray(
            get_toolpath(toolpath_raw, domain.dt, domain.end_time)
        )

        n_toolpath_steps = int(getattr(domain.toolpath, "shape")[0])
        runtime_step_ids = np.arange(n_toolpath_steps, dtype=np.int64)
        runtime_mid_times = (runtime_step_ids.astype(np.float64) + 0.5) * float(
            domain.dt
        )
        q_in_base_w = float(domain.q_in)

        runtime_power_q_in, runtime_power_factor = _prepare_power_series(
            power_curve_df=power_curve_df,
            curve_time_column=str(args.curve_time_column),
            curve_power_column=str(args.curve_power_column),
            runtime_mid_times=runtime_mid_times,
            q_in_base_w=q_in_base_w,
        )

        curve_t = pd.to_numeric(
            power_curve_df[str(args.curve_time_column)], errors="coerce"
        ).to_numpy(dtype=np.float64)
        curve_t = curve_t[np.isfinite(curve_t)]
        max_curve_t = (
            float(np.max(curve_t)) if curve_t.size else float(runtime_mid_times[-1])
        )
        max_time_s = (
            float(args.max_time_s)
            if args.max_time_s is not None
            else min(float(runtime_mid_times[-1]), max_curve_t)
        )
        stop_step_exclusive = min(
            n_toolpath_steps, current_time_to_step(max_time_s, float(domain.dt)) + 1
        )
        stop_step_exclusive = max(stop_step_exclusive, 1)

        heat_solver = heat_solve_mgr(domain, power_factors=runtime_power_factor)
        heat_solver.current_step = 0
        domain.current_time = 0.0
        domain.update_birth()

        snapshot_every = max(int(args.snapshot_every_n_steps), 1)
        metric_rows: List[Dict[str, float | int]] = []
        writer = SnapshotWriter(
            output_dir, mapping_ctx["batch_to_solver_index0"], args.snapshot_batch_size
        )

        def get_step_meta(step_idx: int) -> Tuple[float, float, float, float]:
            idx = max(0, min(int(step_idx), n_toolpath_steps - 1))
            row = domain.toolpath[idx]
            try:
                row = row.get()
            except Exception:
                row = np.asarray(row)
            return float(row[0]), float(row[1]), float(row[2]), float(row[3])

        while int(heat_solver.current_step) < int(stop_step_exclusive):
            heat_solver.time_integration()
            current_step = int(heat_solver.current_step)
            applied_step_idx = max(current_step - 1, 0)
            current_time = float(domain.current_time)

            laser_x, laser_y, laser_z, laser_state = get_step_meta(applied_step_idx)
            row = {
                "actual_time_s": float(current_time),
                "query_step": int(current_step),
                "applied_power_step_id": int(applied_step_idx),
                "step_laser_x": float(laser_x),
                "step_laser_y": float(laser_y),
                "step_laser_z": float(laser_z),
                "step_laser_state": float(laser_state),
                "rerun_power_factor": float(runtime_power_factor[applied_step_idx]),
                "rerun_power_q_in_w": float(runtime_power_q_in[applied_step_idx]),
            }
            metric_rows.append(row)

            if (
                current_step % snapshot_every
            ) == 0 or current_step == stop_step_exclusive:
                writer.append(current_time, heat_solver.temperature.get())

        metrics_csv = output_dir / "rerun_meltpool_metrics_case.csv"
        pd.DataFrame(metric_rows).to_csv(metrics_csv, index=False)

        runtime_schedule_df = pd.DataFrame(
            {
                "step_id": runtime_step_ids,
                "time_s": runtime_mid_times,
                "selected_power_q_in_w": runtime_power_q_in,
                "selected_power_factor": runtime_power_factor,
            }
        )
        runtime_schedule_csv = output_dir / "runtime_power_schedule_full.csv"
        runtime_schedule_df.to_csv(runtime_schedule_csv, index=False)

        np.save(
            output_dir / "runtime_power_q_in_w.npy",
            runtime_power_q_in.astype(np.float64),
        )
        np.save(
            output_dir / "runtime_power_factors.npy",
            runtime_power_factor.astype(np.float64),
        )

        temp_manifest_json = writer.finish()

        summary = {
            "case_dir": str(case_dir),
            "kfile": str(kfile),
            "power_curve_csv": str(power_curve_csv),
            "output_dir": str(output_dir),
            "gpu_id": int(args.gpu_id),
            "runtime_dt_s": float(domain.dt),
            "q_in_base_w": float(q_in_base_w),
            "n_toolpath_steps": int(n_toolpath_steps),
            "stop_step_exclusive": int(stop_step_exclusive),
            "stop_time_s": float(max_time_s),
            "logged_metric_rows": int(len(metric_rows)),
            "logged_snapshot_count": int(len(writer.times)),
            "power_min_w": float(np.min(runtime_power_q_in)),
            "power_max_w": float(np.max(runtime_power_q_in)),
            "metrics_csv": str(metrics_csv),
            "runtime_power_schedule_csv": str(runtime_schedule_csv),
            "temp_batches_manifest_json": str(temp_manifest_json),
            "temp_batch_files": writer.files,
        }
        summary_json = output_dir / "rerun_summary_fullcase.json"
        summary_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print(f"[fullcase-rerun] metrics: {metrics_csv}", flush=True)
        print(f"[fullcase-rerun] runtime schedule: {runtime_schedule_csv}", flush=True)
        print(f"[fullcase-rerun] temp manifest: {temp_manifest_json}", flush=True)
        print(f"[fullcase-rerun] summary: {summary_json}", flush=True)
    finally:
        os.chdir(cwd0)


if __name__ == "__main__":
    main()
