#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from snapshot_io import SnapshotWriter
from case_node_index_utils import (
    rounded_key,
    find_single_file,
    parse_k_case,
    compute_node_birth,
    build_k_node_id_to_index,
    remap_elements_to_k_index,
    load_element_birth_from_k_define_curve,
)


DEFAULT_LAYER_THICKNESS_MM = 0.5
DEFAULT_MELT_THRESHOLD_K = 1533.0
DEFAULT_RESTART_TOL_S = 1e-6
COORD_ROUND_DECIMALS = 6
NODE_MATCH_TOL = 1e-6


@dataclass
class SnapshotRef:
    batch_file: Path
    time_value: float
    time_label: str


def invert_permutation(index_by_source: np.ndarray) -> np.ndarray:
    out = np.empty(len(index_by_source), dtype=np.int64)
    out[np.asarray(index_by_source, dtype=np.int64)] = np.arange(
        len(index_by_source), dtype=np.int64
    )
    return out


def reorder_temperature_vector(
    temperature: np.ndarray,
    index_by_target: np.ndarray,
) -> np.ndarray:
    return np.asarray(temperature, dtype=np.float64)[
        np.asarray(index_by_target, dtype=np.int64)
    ]


def build_xyz_permutation(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    decimals: int = COORD_ROUND_DECIMALS,
    tol: float = NODE_MATCH_TOL,
) -> np.ndarray:
    source_xyz = np.asarray(source_xyz, dtype=np.float64)
    target_xyz = np.asarray(target_xyz, dtype=np.float64)
    if source_xyz.shape != target_xyz.shape:
        raise ValueError(
            f"xyz shape mismatch: {source_xyz.shape} vs {target_xyz.shape}"
        )

    coord_to_target: Dict[Tuple[float, float, float], List[int]] = {}
    for idx, xyz in enumerate(target_xyz):
        coord_to_target.setdefault(rounded_key(xyz, decimals=decimals), []).append(idx)

    source_to_target = np.full(int(source_xyz.shape[0]), -1, dtype=np.int64)
    used_target_indices: set[int] = set()

    for source_idx, xyz in enumerate(source_xyz):
        key = rounded_key(xyz, decimals=decimals)
        candidates = [
            idx
            for idx in coord_to_target.get(key, [])
            if idx not in used_target_indices
        ]

        if len(candidates) == 1:
            chosen = int(candidates[0])
        elif len(candidates) > 1:
            cand_xyz = target_xyz[candidates]
            local_idx = int(np.argmin(np.linalg.norm(cand_xyz - xyz, axis=1)))
            chosen = int(candidates[local_idx])
        else:
            available_mask = np.ones(len(target_xyz), dtype=bool)
            if used_target_indices:
                available_mask[list(used_target_indices)] = False
            available_idx = np.where(available_mask)[0]
            if len(available_idx) == 0:
                raise ValueError(
                    "No runtime solver nodes left while building xyz permutation"
                )
            dists = np.linalg.norm(target_xyz[available_idx] - xyz, axis=1)
            best_pos = int(np.argmin(dists))
            if float(dists[best_pos]) > float(tol):
                raise ValueError(
                    "Failed to align prepared/runtime solver node orders by xyz. "
                    f"source_idx={source_idx} nearest_dist={float(dists[best_pos])}"
                )
            chosen = int(available_idx[best_pos])

        source_to_target[source_idx] = chosen
        used_target_indices.add(chosen)

    if np.any(source_to_target < 0):
        missing = int(np.sum(source_to_target < 0))
        raise ValueError(f"Incomplete xyz permutation: missing={missing}")
    return source_to_target


def build_k_to_csv_mapping_from_node_xyz(
    node_xyz_df: pd.DataFrame,
    k_node_ids: np.ndarray,
    k_node_xyz: np.ndarray,
    decimals: int = COORD_ROUND_DECIMALS,
    tol: float = NODE_MATCH_TOL,
) -> Tuple[np.ndarray, Dict[int, int]]:
    csv_xyz = node_xyz_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    coord_to_csv: Dict[Tuple[float, float, float], List[int]] = {}
    for idx, xyz in enumerate(csv_xyz):
        coord_to_csv.setdefault(rounded_key(xyz, decimals=decimals), []).append(idx)

    k_to_csv: Dict[int, int] = {}
    used_csv_indices: set[int] = set()

    for k_node_id, xyz in zip(k_node_ids.tolist(), k_node_xyz):
        key = rounded_key(xyz, decimals=decimals)
        candidates = coord_to_csv.get(key, [])
        candidates = [idx for idx in candidates if idx not in used_csv_indices]

        if len(candidates) == 1:
            chosen = int(candidates[0])
        elif len(candidates) > 1:
            cand_xyz = csv_xyz[candidates]
            local_idx = int(np.argmin(np.linalg.norm(cand_xyz - xyz, axis=1)))
            chosen = int(candidates[local_idx])
        else:
            available_mask = np.ones(len(csv_xyz), dtype=bool)
            if used_csv_indices:
                available_mask[list(used_csv_indices)] = False
            available_idx = np.where(available_mask)[0]
            if len(available_idx) == 0:
                raise ValueError(
                    "No available csv node indices left while building k->csv mapping"
                )
            dists = np.linalg.norm(csv_xyz[available_idx] - xyz, axis=1)
            best_pos = int(np.argmin(dists))
            if float(dists[best_pos]) > float(tol):
                raise ValueError(
                    f"Failed to match k node {k_node_id} at xyz={xyz.tolist()} within tol={tol}. "
                    f"Nearest distance={float(dists[best_pos])}"
                )
            chosen = int(available_idx[best_pos])

        k_to_csv[int(k_node_id)] = chosen
        used_csv_indices.add(chosen)

    if len(k_to_csv) != len(k_node_ids):
        raise ValueError(
            f"Incomplete k->csv mapping: matched {len(k_to_csv)} / {len(k_node_ids)} nodes"
        )

    k_node_ids_by_csv = np.full(len(node_xyz_df), -1, dtype=np.int64)
    for k_node_id, csv_idx in k_to_csv.items():
        k_node_ids_by_csv[int(csv_idx)] = int(k_node_id)

    if np.any(k_node_ids_by_csv < 0):
        missing = int(np.sum(k_node_ids_by_csv < 0))
        raise ValueError(
            f"Some csv nodes were not matched back to k node ids: missing={missing}"
        )

    return k_node_ids_by_csv, k_to_csv


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and optionally run gamma2 warm-restart rerun for one optimized layer."
    )
    parser.add_argument(
        "--case-dir", type=Path, required=True, help="Case directory, e.g. data/fem/210"
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=None,
        help=(
            "Optional prepared restart directory produced by --prepare-only. "
            "When provided, skip loading node_temp_batches/meltpool_metrics and rerun directly from prepared files."
        ),
    )
    parser.add_argument(
        "--schedule-csv",
        type=Path,
        default=None,
        help="optimized_power_schedule.csv. Default: auto-detect under optimized_gamma2_layer_*",
    )
    parser.add_argument(
        "--schedule-summary-json",
        type=Path,
        default=None,
        help="optimized_power_schedule_summary.json. Default: sibling of --schedule-csv",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="optimized",
        choices=["optimized", "baseline"],
        help="optimized -> final_power_q_in_w, baseline -> constant q_in_base_w",
    )
    parser.add_argument(
        "--layer-id",
        type=int,
        default=None,
        help="Override layer id. Default: read from summary json",
    )
    parser.add_argument(
        "--layer-thickness-mm",
        type=float,
        default=DEFAULT_LAYER_THICKNESS_MM,
        help="Used to recover per-layer query times from meltpool_metrics",
    )
    parser.add_argument(
        "--restart-time-label",
        type=float,
        default=None,
        help="Optional snapshot label time from temp batch header, e.g. 153.069. Default: auto choose last snapshot <= layer_start_s",
    )
    parser.add_argument(
        "--stop-time-s",
        type=float,
        default=None,
        help="Optional absolute stop time. Default: last baseline meltpool_metrics query time of target layer",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <case-dir>/warm_restart_layer_<layer>_<mode>",
    )
    parser.add_argument(
        "--melt-threshold-k",
        type=float,
        default=DEFAULT_MELT_THRESHOLD_K,
        help="Threshold for meltpool volume/bbox metrics",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU id used only when actual rerun starts",
    )
    parser.add_argument(
        "--dt-mode",
        type=str,
        default="runtime_critical",
        choices=["match_schedule", "runtime_critical"],
        help="match_schedule -> force original schedule dt_s; runtime_critical -> use current gamma2 critical dt",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only export restart inputs / mappings / prepared power arrays, do not run gamma2",
    )
    return parser


def autodetect_schedule_csv(case_dir: Path) -> Path:
    candidates = sorted(
        case_dir.glob("optimized_gamma2_layer_*/optimized_power_schedule.csv")
    )
    if not candidates:
        raise FileNotFoundError(
            f"Cannot auto-detect optimized_power_schedule.csv under {case_dir}. "
            "Please pass --schedule-csv explicitly."
        )
    return candidates[0]


def load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_schedule_inputs(
    case_dir: Path,
    schedule_csv: Path | None,
    schedule_summary_json: Path | None,
) -> Tuple[Path, Path, Dict[str, object], pd.DataFrame]:
    schedule_csv = (
        schedule_csv.resolve()
        if schedule_csv is not None
        else autodetect_schedule_csv(case_dir.resolve())
    )
    if schedule_summary_json is None:
        schedule_summary_json = schedule_csv.with_name(
            "optimized_power_schedule_summary.json"
        )
    schedule_summary_json = schedule_summary_json.resolve()

    if not schedule_csv.exists():
        raise FileNotFoundError(schedule_csv)
    if not schedule_summary_json.exists():
        raise FileNotFoundError(schedule_summary_json)

    summary = load_json(schedule_summary_json)
    schedule_df = pd.read_csv(schedule_csv)
    required_cols = {
        "step_id",
        "time_s",
        "baseline_power_q_in_w",
        "final_power_q_in_w",
        "power_factor",
        "in_optimized_layer_window",
    }
    missing = sorted(required_cols - set(schedule_df.columns))
    if missing:
        raise ValueError(f"{schedule_csv} missing required columns: {missing}")
    return schedule_csv, schedule_summary_json, summary, schedule_df


def resolve_prepared_file(
    prepared_dir: Path,
    prepared_summary: Dict[str, object],
    summary_key: str,
    default_name: str,
) -> Path:
    local_candidate = (prepared_dir / default_name).resolve()
    if local_candidate.exists():
        return local_candidate

    raw_value = prepared_summary.get(summary_key)
    if isinstance(raw_value, str) and raw_value:
        summary_path = Path(raw_value).expanduser()
        if summary_path.exists():
            return summary_path.resolve()

    raise FileNotFoundError(
        f"Cannot resolve prepared file {default_name} (summary key: {summary_key}) under {prepared_dir}"
    )


def attach_top_layer_tracking(
    meltpool_df: pd.DataFrame, layer_thickness: float
) -> pd.DataFrame:
    out = meltpool_df.copy()
    laser_z = pd.to_numeric(out["laser_z"], errors="coerce").to_numpy(dtype=np.float64)
    top_laser_z = np.maximum.accumulate(laser_z)
    top_layer_id = np.rint(top_laser_z / float(layer_thickness)).astype(np.int64)
    out["top_laser_z"] = top_laser_z
    out["top_layer_id"] = top_layer_id
    out["top_layer_z_mm"] = top_layer_id.astype(np.float64) * float(layer_thickness)
    return out


def load_layer_query_rows(
    case_dir: Path, layer_id: int, layer_thickness_mm: float
) -> pd.DataFrame:
    meltpool_csv = find_single_file(case_dir, "meltpool_metrics*.csv")
    df = pd.read_csv(meltpool_csv)
    required_cols = {
        "time",
        "laser_x",
        "laser_y",
        "laser_z",
        "laser_state",
        "power_q_in",
    }
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"{meltpool_csv} missing required columns: {missing}")
    df = attach_top_layer_tracking(df, layer_thickness_mm)
    out = df[pd.to_numeric(df["top_layer_id"], errors="coerce") == int(layer_id)].copy()
    out = out.sort_values("time").reset_index(drop=True)
    if out.empty:
        raise ValueError(
            f"No meltpool_metrics rows found for layer {layer_id} in {meltpool_csv}"
        )
    return out


def list_snapshot_refs(case_dir: Path) -> List[SnapshotRef]:
    manifest_path = find_single_file(case_dir, "node_temp_batches*.json")
    manifest = load_json(manifest_path)
    batch_files = manifest.get("batch_files")
    if not isinstance(batch_files, list) or not batch_files:
        raise ValueError(f"{manifest_path} does not contain valid batch_files")

    refs: List[SnapshotRef] = []
    for rel_path in batch_files:
        batch_file = (case_dir / str(rel_path)).resolve()
        header = pd.read_csv(batch_file, nrows=0)
        for col_name in header.columns:
            if str(col_name) == "Node_ID":
                continue
            refs.append(
                SnapshotRef(
                    batch_file=batch_file,
                    time_value=float(col_name),
                    time_label=str(col_name),
                )
            )
    refs.sort(key=lambda item: item.time_value)
    if not refs:
        raise ValueError(
            f"No snapshot columns found under {case_dir / 'temp_temp_batches'}"
        )
    return refs


def choose_restart_snapshot(
    refs: List[SnapshotRef],
    restart_time_label: float | None,
    before_time_s: float,
) -> SnapshotRef:
    if restart_time_label is not None:
        candidates = [
            ref
            for ref in refs
            if abs(ref.time_value - float(restart_time_label)) <= DEFAULT_RESTART_TOL_S
        ]
        if not candidates:
            raise ValueError(
                f"Cannot find exact restart-time-label={restart_time_label} in temp batch headers"
            )
        return candidates[0]

    eligible = [
        ref
        for ref in refs
        if ref.time_value <= float(before_time_s) + DEFAULT_RESTART_TOL_S
    ]
    if not eligible:
        raise ValueError(f"No snapshot time <= layer_start_s={before_time_s}")
    return eligible[-1]


def load_snapshot_temperature(snapshot_ref: SnapshotRef) -> np.ndarray:
    df = pd.read_csv(
        snapshot_ref.batch_file, usecols=["Node_ID", snapshot_ref.time_label]
    )
    node_ids = df["Node_ID"].to_numpy(dtype=np.int64)
    temps = df[snapshot_ref.time_label].to_numpy(dtype=np.float64)
    order = np.argsort(node_ids)
    node_ids = node_ids[order]
    temps = temps[order]
    expected = np.arange(len(node_ids), dtype=np.int64)
    if not np.array_equal(node_ids, expected):
        raise ValueError(
            f"{snapshot_ref.batch_file.name}:{snapshot_ref.time_label} Node_ID is not full 0..{len(node_ids) - 1}"
        )
    return temps


def build_mode_power_schedule(
    schedule_df: pd.DataFrame,
    mode: str,
    q_in_base_w: float,
) -> pd.DataFrame:
    out = schedule_df.copy()
    if mode == "optimized":
        q_col = "final_power_q_in_w"
        power_q_in = pd.to_numeric(out[q_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
    elif mode == "baseline":
        q_col = "constant_q_in_base_w"
        power_q_in = np.full(len(out), float(q_in_base_w), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if np.any(~np.isfinite(power_q_in)):
        bad = np.where(~np.isfinite(power_q_in))[0][:10].tolist()
        raise ValueError(f"{q_col} contains non-finite values at rows {bad}")

    out["selected_power_q_in_w"] = power_q_in
    out["selected_power_factor"] = power_q_in / float(q_in_base_w)
    return out


def current_time_to_step(time_s: float, dt_s: float) -> int:
    return int(round(float(time_s) / float(dt_s)))


def step_to_time(step: int, dt_s: float) -> float:
    return float(step) * float(dt_s)


def step_mid_time_to_index(time_s: float, dt_s: float) -> int:
    return int(round(float(time_s) / float(dt_s) - 0.5))


def build_runtime_power_schedule(
    prepared_schedule_df: pd.DataFrame,
    runtime_dt_s: float,
    runtime_n_steps: int,
    q_in_base_w: float,
) -> pd.DataFrame:
    if prepared_schedule_df.empty:
        raise ValueError("prepared_schedule_df is empty")

    old_mid_times = prepared_schedule_df["time_s"].to_numpy(dtype=np.float64)
    old_power_q_in = prepared_schedule_df["selected_power_q_in_w"].to_numpy(
        dtype=np.float64
    )
    runtime_step_ids = np.arange(int(runtime_n_steps), dtype=np.int64)
    runtime_mid_times = (runtime_step_ids.astype(np.float64) + 0.5) * float(
        runtime_dt_s
    )

    insert_pos = np.searchsorted(old_mid_times, runtime_mid_times, side="left")
    left_idx = np.clip(insert_pos - 1, 0, len(old_mid_times) - 1)
    right_idx = np.clip(insert_pos, 0, len(old_mid_times) - 1)

    left_dist = np.abs(runtime_mid_times - old_mid_times[left_idx])
    right_dist = np.abs(old_mid_times[right_idx] - runtime_mid_times)
    pick_right = right_dist < left_dist
    source_idx = np.where(pick_right, right_idx, left_idx).astype(np.int64)

    runtime_power_q_in = old_power_q_in[source_idx]
    runtime_df = pd.DataFrame(
        {
            "step_id": runtime_step_ids,
            "time_s": runtime_mid_times,
            "source_schedule_index": source_idx,
            "selected_power_q_in_w": runtime_power_q_in,
            "selected_power_factor": runtime_power_q_in / float(q_in_base_w),
        }
    )

    if "in_optimized_layer_window" in prepared_schedule_df.columns:
        runtime_df["in_optimized_layer_window"] = prepared_schedule_df.iloc[source_idx][
            "in_optimized_layer_window"
        ].to_numpy()
    return runtime_df


def select_query_rows_in_time_window(
    layer_rows: pd.DataFrame,
    restart_time_s: float,
    stop_time_s: float,
) -> pd.DataFrame:
    rows = layer_rows.copy()
    rows["time"] = pd.to_numeric(rows["time"], errors="coerce").astype(np.float64)
    rows = rows[
        (rows["time"] >= float(restart_time_s) - DEFAULT_RESTART_TOL_S)
        & (rows["time"] <= float(stop_time_s) + DEFAULT_RESTART_TOL_S)
    ].copy()
    rows = rows.sort_values("time").reset_index(drop=True)
    if rows.empty:
        raise ValueError(
            "No layer query times remain after applying restart/stop window. "
            "Please check restart_time_label and stop_time_s."
        )
    return rows


def build_runtime_query_schedule(
    query_rows: pd.DataFrame,
    runtime_dt_s: float,
    restart_step: int,
    stop_step_exclusive: int,
) -> Tuple[pd.DataFrame, OrderedDict[int, List[dict]], List[int]]:
    rows = query_rows.copy()
    rows["query_step"] = (
        rows["time"]
        .map(lambda t: current_time_to_step(float(t), runtime_dt_s))
        .astype(np.int64)
    )
    rows["actual_time_s"] = (
        rows["query_step"]
        .map(lambda s: step_to_time(int(s), runtime_dt_s))
        .astype(np.float64)
    )
    rows = rows[
        (rows["query_step"] >= int(restart_step))
        & (rows["query_step"] < int(stop_step_exclusive))
    ].copy()
    rows = rows.sort_values(["query_step", "time"]).reset_index(drop=True)
    if rows.empty:
        raise ValueError(
            "No layer query times remain after applying restart/stop window. "
            "Please check restart_time_label and stop_time_s."
        )

    grouped: OrderedDict[int, List[dict]] = OrderedDict()
    for rec in rows.to_dict(orient="records"):
        grouped.setdefault(int(rec["query_step"]), []).append(rec)
    unique_steps = list(grouped.keys())
    return rows, grouped, unique_steps


def load_mapping_context(case_dir: Path) -> Dict[str, object]:
    node_xyz_path = find_single_file(case_dir, "node_xyz_*.csv")
    node_df = pd.read_csv(node_xyz_path).sort_values("Node_ID").reset_index(drop=True)
    for col in ["Node_ID", "x", "y", "z"]:
        if col not in node_df.columns:
            raise ValueError(f"{node_xyz_path} missing column {col}")

    kfile = find_single_file(case_dir, "*.k")
    info = parse_k_case(kfile)
    k_node_ids, k_node_xyz = info["node_ids"], info["node_xyz"]
    raw_k_node_id_to_index = build_k_node_id_to_index(k_node_ids)
    raw_elements = remap_elements_to_k_index(info["element_node_ids"], k_node_ids)
    if (raw_elements < 0).any() or len(raw_k_node_id_to_index) != len(k_node_ids):
        raise ValueError("Missing or duplicate K node identifiers")
    raw_element_birth = load_element_birth_from_k_define_curve(
        kfile, info["element_ids"]
    )
    raw_node_birth = compute_node_birth(
        raw_elements, raw_element_birth, len(k_node_ids)
    )
    solver_to_raw_index0 = np.argsort(raw_node_birth).astype(np.int64)
    raw_to_solver_index0 = invert_permutation(solver_to_raw_index0)

    k_node_ids_by_csv, k_to_csv_mapping = build_k_to_csv_mapping_from_node_xyz(
        node_xyz_df=node_df,
        k_node_ids=k_node_ids,
        k_node_xyz=k_node_xyz,
    )
    batch_to_raw_index0 = np.asarray(
        [
            raw_k_node_id_to_index[int(k_node_id)]
            for k_node_id in k_node_ids_by_csv.tolist()
        ],
        dtype=np.int64,
    )
    raw_to_batch_index0 = invert_permutation(batch_to_raw_index0)
    batch_to_solver_index0 = raw_to_solver_index0[batch_to_raw_index0]
    solver_to_batch_index0 = raw_to_batch_index0[solver_to_raw_index0]

    if len(node_df) != len(k_node_ids_by_csv):
        raise ValueError("node_xyz and mapped k_node_ids_by_csv length mismatch")

    mapping_df = node_df.copy()
    mapping_df = mapping_df.rename(columns={"Node_ID": "batch_node_id"})
    mapping_df["k_node_id"] = k_node_ids_by_csv
    mapping_df["raw_k_index0"] = batch_to_raw_index0
    mapping_df["solver_node_id"] = batch_to_solver_index0
    mapping_df["node_birth_s"] = raw_node_birth[batch_to_raw_index0]
    mapping_df = mapping_df[
        [
            "batch_node_id",
            "k_node_id",
            "raw_k_index0",
            "solver_node_id",
            "node_birth_s",
            "x",
            "y",
            "z",
        ]
    ].copy()
    mapping_df = mapping_df.sort_values("batch_node_id").reset_index(drop=True)

    return {
        "mapping_df": mapping_df,
        "k_node_ids_by_csv": k_node_ids_by_csv,
        "k_to_csv_mapping": k_to_csv_mapping,
        "k_node_ids_raw_order": k_node_ids,
        "k_node_xyz_raw_order": k_node_xyz,
        "raw_node_birth": raw_node_birth,
        "batch_to_raw_index0": batch_to_raw_index0,
        "raw_to_batch_index0": raw_to_batch_index0,
        "batch_to_solver_index0": batch_to_solver_index0,
        "solver_to_batch_index0": solver_to_batch_index0,
        "raw_to_solver_index0": raw_to_solver_index0,
        "solver_to_raw_index0": solver_to_raw_index0,
        "solver_node_xyz": k_node_xyz[solver_to_raw_index0],
        "batch_matches_solver_order": bool(
            np.array_equal(
                batch_to_solver_index0,
                np.arange(len(batch_to_solver_index0), dtype=np.int64),
            )
        ),
        "node_xyz_path": node_xyz_path,
        "kfile": kfile,
        "preprocessed_dir": "",
    }


def load_mapping_context_from_csv(mapping_csv: Path) -> Dict[str, object]:
    mapping_df = pd.read_csv(mapping_csv)
    required_cols = {
        "batch_node_id",
        "k_node_id",
        "raw_k_index0",
        "solver_node_id",
        "node_birth_s",
        "x",
        "y",
        "z",
    }
    missing = sorted(required_cols - set(mapping_df.columns))
    if missing:
        raise ValueError(f"{mapping_csv} missing required columns: {missing}")

    mapping_df = mapping_df.sort_values("batch_node_id").reset_index(drop=True)
    n_nodes = len(mapping_df)
    expected_batch = np.arange(n_nodes, dtype=np.int64)
    batch_ids = pd.to_numeric(mapping_df["batch_node_id"], errors="coerce").to_numpy(
        dtype=np.int64
    )
    if not np.array_equal(batch_ids, expected_batch):
        raise ValueError(f"{mapping_csv} batch_node_id is not 0..{n_nodes - 1}")

    batch_to_raw_index0 = pd.to_numeric(
        mapping_df["raw_k_index0"], errors="coerce"
    ).to_numpy(dtype=np.int64)
    batch_to_solver_index0 = pd.to_numeric(
        mapping_df["solver_node_id"], errors="coerce"
    ).to_numpy(dtype=np.int64)
    raw_to_batch_index0 = invert_permutation(batch_to_raw_index0)
    solver_to_batch_index0 = invert_permutation(batch_to_solver_index0)

    raw_to_solver_index0 = np.empty(n_nodes, dtype=np.int64)
    raw_to_solver_index0[batch_to_raw_index0] = batch_to_solver_index0
    solver_to_raw_index0 = invert_permutation(raw_to_solver_index0)

    solver_node_xyz = mapping_df.sort_values("solver_node_id")[
        ["x", "y", "z"]
    ].to_numpy(dtype=np.float64)

    return {
        "mapping_df": mapping_df,
        "batch_to_raw_index0": batch_to_raw_index0,
        "raw_to_batch_index0": raw_to_batch_index0,
        "batch_to_solver_index0": batch_to_solver_index0,
        "solver_to_batch_index0": solver_to_batch_index0,
        "raw_to_solver_index0": raw_to_solver_index0,
        "solver_to_raw_index0": solver_to_raw_index0,
        "solver_node_xyz": solver_node_xyz,
        "batch_matches_solver_order": bool(
            np.array_equal(batch_to_solver_index0, expected_batch)
        ),
        "node_xyz_path": "",
        "kfile": "",
        "preprocessed_dir": "",
    }


def write_temperature_vector_csvs(
    output_dir: Path,
    prefix: str,
    temperature_batch_order: np.ndarray,
    mapping_ctx: Dict[str, object],
) -> Dict[str, str]:
    mapping_df = mapping_ctx["mapping_df"]
    batch_to_raw_index0 = np.asarray(mapping_ctx["batch_to_raw_index0"], dtype=np.int64)
    batch_to_solver_index0 = np.asarray(
        mapping_ctx["batch_to_solver_index0"], dtype=np.int64
    )

    out_batch = output_dir / f"{prefix}_temperature_batch_order.csv"
    out_k = output_dir / f"{prefix}_temperature_k_order.csv"
    out_solver = output_dir / f"{prefix}_temperature_solver_order.csv"

    df_batch = mapping_df.copy()
    df_batch["temperature_k"] = np.asarray(temperature_batch_order, dtype=np.float64)
    df_batch.to_csv(out_batch, index=False)

    df_k = df_batch.iloc[np.argsort(batch_to_raw_index0)].reset_index(drop=True)
    df_k.to_csv(out_k, index=False)

    df_solver = df_batch.iloc[np.argsort(batch_to_solver_index0)].reset_index(drop=True)
    df_solver.to_csv(out_solver, index=False)

    return {
        f"{prefix}_temperature_batch_order_csv": str(out_batch),
        f"{prefix}_temperature_k_order_csv": str(out_k),
        f"{prefix}_temperature_solver_order_csv": str(out_solver),
    }


def save_prepared_inputs(
    output_dir: Path,
    prepared_schedule_df: pd.DataFrame,
    query_rows: pd.DataFrame,
    restart_temperature_batch_order: np.ndarray,
    mapping_ctx: Dict[str, object],
    summary_payload: Dict[str, object],
) -> Dict[str, str]:
    mapping_df = mapping_ctx["mapping_df"]
    restart_temperature_batch_order = np.asarray(
        restart_temperature_batch_order, dtype=np.float64
    )
    restart_temperature_raw_k_order = reorder_temperature_vector(
        restart_temperature_batch_order,
        np.asarray(mapping_ctx["raw_to_batch_index0"], dtype=np.int64),
    )
    restart_temperature_solver_order = reorder_temperature_vector(
        restart_temperature_batch_order,
        np.asarray(mapping_ctx["solver_to_batch_index0"], dtype=np.int64),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_schedule_csv = output_dir / "prepared_power_schedule_selected_mode.csv"
    prepared_schedule_df.to_csv(selected_schedule_csv, index=False)
    prepared_query_rows_csv = output_dir / "prepared_query_rows.csv"
    query_rows.to_csv(prepared_query_rows_csv, index=False)

    np.save(
        output_dir / "prepared_power_q_in_w.npy",
        prepared_schedule_df["selected_power_q_in_w"].to_numpy(dtype=np.float64),
    )
    np.save(
        output_dir / "prepared_power_factors.npy",
        prepared_schedule_df["selected_power_factor"].to_numpy(dtype=np.float64),
    )
    np.save(
        output_dir / "prepared_restart_temperature_batch_order.npy",
        restart_temperature_batch_order,
    )
    np.save(
        output_dir / "prepared_restart_temperature_k_order.npy",
        restart_temperature_raw_k_order,
    )
    np.save(
        output_dir / "prepared_restart_temperature_solver_order.npy",
        restart_temperature_solver_order,
    )

    mapping_csv = output_dir / "node_mapping_batch_to_k.csv"
    mapping_df.to_csv(mapping_csv, index=False)

    temp_exports = write_temperature_vector_csvs(
        output_dir=output_dir,
        prefix="restart_initial",
        temperature_batch_order=restart_temperature_batch_order,
        mapping_ctx=mapping_ctx,
    )

    summary_path = output_dir / "prepared_restart_summary.json"
    payload = dict(summary_payload)
    payload.update(
        {
            "prepared_power_schedule_selected_mode_csv": str(selected_schedule_csv),
            "prepared_query_rows_csv": str(prepared_query_rows_csv),
            "prepared_power_q_in_w_npy": str(output_dir / "prepared_power_q_in_w.npy"),
            "prepared_power_factors_npy": str(
                output_dir / "prepared_power_factors.npy"
            ),
            "prepared_restart_temperature_batch_order_npy": str(
                output_dir / "prepared_restart_temperature_batch_order.npy"
            ),
            "prepared_restart_temperature_k_order_npy": str(
                output_dir / "prepared_restart_temperature_k_order.npy"
            ),
            "prepared_restart_temperature_solver_order_npy": str(
                output_dir / "prepared_restart_temperature_solver_order.npy"
            ),
            "node_mapping_batch_to_k_csv": str(mapping_csv),
        }
    )
    payload.update(temp_exports)
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    outputs = {
        "prepared_restart_summary_json": str(summary_path),
        "prepared_power_schedule_selected_mode_csv": str(selected_schedule_csv),
        "prepared_query_rows_csv": str(prepared_query_rows_csv),
        "node_mapping_batch_to_k_csv": str(mapping_csv),
    }
    outputs.update(temp_exports)
    return outputs


def prepare_run_context(args: argparse.Namespace) -> Dict[str, object]:
    case_dir = args.case_dir.resolve()
    schedule_csv, schedule_summary_json, schedule_summary, schedule_df = (
        load_schedule_inputs(
            case_dir=case_dir,
            schedule_csv=args.schedule_csv,
            schedule_summary_json=args.schedule_summary_json,
        )
    )

    schedule_stats = schedule_summary.get("schedule_stats")
    if not isinstance(schedule_stats, dict):
        raise ValueError(f"{schedule_summary_json} missing schedule_stats")

    layer_id = int(
        args.layer_id if args.layer_id is not None else schedule_summary.get("layer_id")
    )
    q_in_base_w = float(schedule_summary.get("q_in_base_w"))
    dt_s = float(schedule_summary.get("dt_s"))
    end_time_s = float(schedule_summary.get("end_time_s"))
    layer_start_s = float(schedule_stats["layer_start_s"])
    layer_end_s = float(schedule_stats["layer_end_s"])

    prepared_schedule_df = build_mode_power_schedule(
        schedule_df=schedule_df,
        mode=str(args.mode),
        q_in_base_w=q_in_base_w,
    )

    layer_rows = load_layer_query_rows(
        case_dir=case_dir,
        layer_id=layer_id,
        layer_thickness_mm=float(args.layer_thickness_mm),
    )
    stop_time_s = (
        float(args.stop_time_s)
        if args.stop_time_s is not None
        else float(layer_rows["time"].max())
    )

    snapshot_refs = list_snapshot_refs(case_dir)
    restart_snapshot_ref = choose_restart_snapshot(
        refs=snapshot_refs,
        restart_time_label=args.restart_time_label,
        before_time_s=layer_start_s,
    )
    mapping_ctx = load_mapping_context(case_dir)
    restart_temperature_batch_order = load_snapshot_temperature(restart_snapshot_ref)
    restart_temperature_solver_order = reorder_temperature_vector(
        restart_temperature_batch_order,
        np.asarray(mapping_ctx["solver_to_batch_index0"], dtype=np.int64),
    )
    restart_step = current_time_to_step(restart_snapshot_ref.time_value, dt_s)
    restart_time_exact_s = step_to_time(restart_step, dt_s)

    query_rows = select_query_rows_in_time_window(
        layer_rows=layer_rows,
        restart_time_s=restart_time_exact_s,
        stop_time_s=stop_time_s,
    )
    query_step_preview = (
        query_rows["time"]
        .map(lambda t: current_time_to_step(float(t), dt_s))
        .astype(np.int64)
    )
    stop_step_exclusive = current_time_to_step(stop_time_s, dt_s) + 1

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (case_dir / f"warm_restart_layer_{layer_id:03d}_{args.mode}").resolve()
    )

    prepared_summary = {
        "case_dir": str(case_dir),
        "case_name": case_dir.name,
        "kfile": str(find_single_file(case_dir, "*.k")),
        "schedule_csv": str(schedule_csv),
        "schedule_summary_json": str(schedule_summary_json),
        "mode": str(args.mode),
        "layer_id": int(layer_id),
        "layer_thickness_mm": float(args.layer_thickness_mm),
        "q_in_base_w": float(q_in_base_w),
        "dt_s": float(dt_s),
        "end_time_s": float(end_time_s),
        "layer_start_s": float(layer_start_s),
        "layer_end_s": float(layer_end_s),
        "restart_time_label_s": float(restart_snapshot_ref.time_value),
        "restart_time_exact_s": float(restart_time_exact_s),
        "restart_step": int(restart_step),
        "restart_snapshot_batch_file": str(restart_snapshot_ref.batch_file),
        "restart_snapshot_column_label": str(restart_snapshot_ref.time_label),
        "stop_time_s": float(stop_time_s),
        "stop_step_exclusive": int(stop_step_exclusive),
        "n_total_steps": int(len(prepared_schedule_df)),
        "n_query_rows_in_window": int(len(query_rows)),
        "n_unique_query_steps": int(query_step_preview.nunique()),
        "node_xyz_path": str(mapping_ctx["node_xyz_path"]),
        "batch_matches_solver_order": bool(mapping_ctx["batch_matches_solver_order"]),
        "preprocessed_dir": str(mapping_ctx["preprocessed_dir"]),
        "output_dir": str(output_dir),
    }

    context = {
        "case_dir": case_dir,
        "schedule_csv": schedule_csv,
        "schedule_summary_json": schedule_summary_json,
        "schedule_summary": schedule_summary,
        "prepared_schedule_df": prepared_schedule_df,
        "layer_rows": layer_rows,
        "query_rows": query_rows,
        "restart_snapshot_ref": restart_snapshot_ref,
        "restart_temperature_batch_order": restart_temperature_batch_order,
        "restart_temperature_solver_order": restart_temperature_solver_order,
        "restart_step": restart_step,
        "restart_time_exact_s": restart_time_exact_s,
        "stop_time_s": stop_time_s,
        "stop_step_exclusive": stop_step_exclusive,
        "mapping_ctx": mapping_ctx,
        "prepared_summary": prepared_summary,
        "output_dir": output_dir,
        "melt_threshold_k": float(args.melt_threshold_k),
        "gpu_id": int(args.gpu_id),
        "dt_mode": str(args.dt_mode),
    }
    return context


def load_prepared_run_context(args: argparse.Namespace) -> Dict[str, object]:
    case_dir = args.case_dir.resolve()
    prepared_dir = args.prepared_dir.resolve()
    summary_path = prepared_dir / "prepared_restart_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} not found. Please copy the full prepared directory produced by --prepare-only."
        )

    prepared_summary = load_json(summary_path)
    prepared_schedule_csv = resolve_prepared_file(
        prepared_dir=prepared_dir,
        prepared_summary=prepared_summary,
        summary_key="prepared_power_schedule_selected_mode_csv",
        default_name="prepared_power_schedule_selected_mode.csv",
    )
    prepared_query_rows_csv = resolve_prepared_file(
        prepared_dir=prepared_dir,
        prepared_summary=prepared_summary,
        summary_key="prepared_query_rows_csv",
        default_name="prepared_query_rows.csv",
    )
    prepared_restart_temperature_solver_order_npy = resolve_prepared_file(
        prepared_dir=prepared_dir,
        prepared_summary=prepared_summary,
        summary_key="prepared_restart_temperature_solver_order_npy",
        default_name="prepared_restart_temperature_solver_order.npy",
    )
    node_mapping_csv = resolve_prepared_file(
        prepared_dir=prepared_dir,
        prepared_summary=prepared_summary,
        summary_key="node_mapping_batch_to_k_csv",
        default_name="node_mapping_batch_to_k.csv",
    )

    prepared_schedule_df = pd.read_csv(prepared_schedule_csv)
    query_rows = pd.read_csv(prepared_query_rows_csv)
    restart_temperature_solver_order = np.load(
        prepared_restart_temperature_solver_order_npy
    )
    mapping_ctx = load_mapping_context_from_csv(node_mapping_csv)

    output_dir = (
        args.output_dir.resolve() if args.output_dir is not None else prepared_dir
    )
    prepared_summary = dict(prepared_summary)
    prepared_summary["case_dir"] = str(case_dir)
    prepared_summary["output_dir"] = str(output_dir)
    prepared_summary["kfile"] = str(find_single_file(case_dir, "*.k"))

    context = {
        "case_dir": case_dir,
        "schedule_csv": prepared_schedule_csv,
        "schedule_summary_json": summary_path,
        "schedule_summary": prepared_summary,
        "prepared_schedule_df": prepared_schedule_df,
        "layer_rows": pd.DataFrame(),
        "query_rows": query_rows,
        "restart_snapshot_ref": None,
        "restart_temperature_batch_order": np.array([], dtype=np.float64),
        "restart_temperature_solver_order": restart_temperature_solver_order,
        "restart_step": int(prepared_summary["restart_step"]),
        "restart_time_exact_s": float(prepared_summary["restart_time_exact_s"]),
        "stop_time_s": float(prepared_summary["stop_time_s"]),
        "stop_step_exclusive": int(prepared_summary["stop_step_exclusive"]),
        "mapping_ctx": mapping_ctx,
        "prepared_summary": prepared_summary,
        "output_dir": output_dir,
        "melt_threshold_k": float(args.melt_threshold_k),
        "gpu_id": int(args.gpu_id),
        "dt_mode": str(args.dt_mode),
        "prepared_dir": prepared_dir,
    }
    return context


def collect_prepared_outputs_from_dir(prepared_dir: Path) -> Dict[str, str]:
    summary_path = prepared_dir / "prepared_restart_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    outputs = {
        "prepared_restart_summary_json": str(summary_path.resolve()),
    }
    for name in [
        "prepared_power_schedule_selected_mode.csv",
        "prepared_query_rows.csv",
        "prepared_power_q_in_w.npy",
        "prepared_power_factors.npy",
        "prepared_restart_temperature_batch_order.npy",
        "prepared_restart_temperature_k_order.npy",
        "prepared_restart_temperature_solver_order.npy",
        "node_mapping_batch_to_k.csv",
        "restart_initial_temperature_batch_order.csv",
        "restart_initial_temperature_k_order.csv",
        "restart_initial_temperature_solver_order.csv",
    ]:
        path = prepared_dir / name
        if path.exists():
            key = name.replace(".", "_").replace("-", "_")
            outputs[key] = str(path.resolve())
    return outputs


def compute_rerun_outputs(context: Dict[str, object]) -> Dict[str, object]:
    try:
        import cupy as cp
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Actual rerun requires CuPy/GPU environment. "
            "Please run this script on the server where gamma2 can import cupy."
        ) from exc

    try:
        from gamma2 import domain_mgr, heat_solve_mgr, load_toolpath, get_toolpath
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Failed to import gamma2 dependencies. "
            "Please run from the repo checkout and ensure the FEM GPU environment is available."
        ) from exc

    gpu_id = int(context["gpu_id"])
    cp.cuda.Device(gpu_id).use()

    case_dir = Path(context["case_dir"])
    kfile = find_single_file(case_dir, "*.k")
    prepared_schedule_df = context["prepared_schedule_df"]
    restart_temperature_solver_order = np.asarray(
        context["restart_temperature_solver_order"], dtype=np.float64
    )
    restart_time_exact_s = float(context["restart_time_exact_s"])
    stop_time_s = float(context["stop_time_s"])
    query_rows = context["query_rows"]
    melt_threshold_k = float(context["melt_threshold_k"])
    q_in_base_w = float(context["prepared_summary"]["q_in_base_w"])
    schedule_dt_s = float(context["prepared_summary"]["dt_s"])
    dt_mode = str(context["dt_mode"])
    mapping_ctx = context["mapping_ctx"]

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
                f"{runtime_solver_node_xyz.shape} vs expected {expected_solver_node_xyz.shape}"
            )
        max_solver_xyz_err = float(
            np.max(np.abs(runtime_solver_node_xyz - expected_solver_node_xyz))
        )
        if max_solver_xyz_err > 1e-8:
            prepared_to_runtime_solver = build_xyz_permutation(
                source_xyz=expected_solver_node_xyz,
                target_xyz=runtime_solver_node_xyz,
            )
            runtime_to_prepared_solver = invert_permutation(prepared_to_runtime_solver)
            aligned_expected_solver_node_xyz = reorder_temperature_vector(
                expected_solver_node_xyz,
                runtime_to_prepared_solver,
            )
            aligned_max_solver_xyz_err = float(
                np.max(
                    np.abs(runtime_solver_node_xyz - aligned_expected_solver_node_xyz)
                )
            )
            if aligned_max_solver_xyz_err > 1e-8:
                raise ValueError(
                    "Prepared solver node order does not match gamma2 runtime node order, "
                    "and xyz auto-alignment also failed. "
                    f"max_xyz_error={max_solver_xyz_err} aligned_max_xyz_error={aligned_max_solver_xyz_err}"
                )

            restart_temperature_solver_order = reorder_temperature_vector(
                restart_temperature_solver_order,
                runtime_to_prepared_solver,
            )

            batch_to_solver_index0 = np.asarray(
                mapping_ctx["batch_to_solver_index0"], dtype=np.int64
            )
            raw_to_solver_index0 = np.asarray(
                mapping_ctx["raw_to_solver_index0"], dtype=np.int64
            )
            batch_to_solver_runtime = prepared_to_runtime_solver[batch_to_solver_index0]
            raw_to_solver_runtime = prepared_to_runtime_solver[raw_to_solver_index0]

            mapping_ctx = dict(mapping_ctx)
            mapping_ctx["mapping_df"] = mapping_ctx["mapping_df"].copy()
            mapping_ctx["mapping_df"]["solver_node_id"] = batch_to_solver_runtime
            mapping_ctx["batch_to_solver_index0"] = batch_to_solver_runtime
            mapping_ctx["solver_to_batch_index0"] = invert_permutation(
                batch_to_solver_runtime
            )
            mapping_ctx["raw_to_solver_index0"] = raw_to_solver_runtime
            mapping_ctx["solver_to_raw_index0"] = invert_permutation(
                raw_to_solver_runtime
            )
            mapping_ctx["solver_node_xyz"] = runtime_solver_node_xyz
            mapping_ctx["batch_matches_solver_order"] = bool(
                np.array_equal(
                    batch_to_solver_runtime,
                    np.arange(len(batch_to_solver_runtime), dtype=np.int64),
                )
            )
            context["mapping_ctx"] = mapping_ctx

            print(
                "[rerun] prepared/runtime solver node orders differ; "
                "auto-aligned by xyz matching. "
                f"max_xyz_error_before={max_solver_xyz_err} "
                f"max_xyz_error_after={aligned_max_solver_xyz_err}",
                flush=True,
            )
        runtime_critical_dt_s = float(domain.dt)
        if dt_mode == "match_schedule":
            forced_dt_s = float(schedule_dt_s)
            if abs(forced_dt_s - runtime_critical_dt_s) > 1e-15:
                print(
                    "[rerun] forcing dt from schedule: "
                    f"schedule_dt_s={forced_dt_s} current_gamma2_dt_critical={runtime_critical_dt_s}",
                    flush=True,
                )
                if forced_dt_s > runtime_critical_dt_s + 1e-15:
                    raise ValueError(
                        "Schedule dt exceeds solver dt. Use --dt-mode runtime_critical"
                    )
            domain.dt = float(forced_dt_s)
            toolpath_raw = load_toolpath(filename=domain.toolpath_file)
            domain.toolpath = cp.asarray(
                get_toolpath(toolpath_raw, domain.dt, domain.end_time)
            )
        elif dt_mode != "runtime_critical":
            raise ValueError(f"Unsupported dt_mode: {dt_mode}")

        runtime_dt_s = float(domain.dt)
        n_toolpath_steps = int(getattr(domain.toolpath, "shape")[0])
        runtime_schedule_df = build_runtime_power_schedule(
            prepared_schedule_df=prepared_schedule_df,
            runtime_dt_s=runtime_dt_s,
            runtime_n_steps=n_toolpath_steps,
            q_in_base_w=q_in_base_w,
        )
        power_factors = runtime_schedule_df["selected_power_factor"].to_numpy(
            dtype=np.float64
        )
        if len(power_factors) != n_toolpath_steps:
            raise ValueError(
                "Prepared power_factors length mismatch: "
                f"{len(power_factors)} vs domain toolpath steps {n_toolpath_steps}"
            )
        heat_solver = heat_solve_mgr(domain, power_factors=power_factors)

        if int(domain.nodes.shape[0]) != len(restart_temperature_solver_order):
            raise ValueError(
                "Restart temperature length mismatch: "
                f"{len(restart_temperature_solver_order)} vs domain nodes {int(domain.nodes.shape[0])}"
            )

        restart_step = current_time_to_step(restart_time_exact_s, runtime_dt_s)
        stop_step_exclusive = current_time_to_step(stop_time_s, runtime_dt_s) + 1
        runtime_query_rows, query_groups, query_steps = build_runtime_query_schedule(
            query_rows=query_rows,
            runtime_dt_s=runtime_dt_s,
            restart_step=restart_step,
            stop_step_exclusive=stop_step_exclusive,
        )

        print(
            "[rerun] dt_mode="
            + dt_mode
            + " schedule_dt_s="
            + str(schedule_dt_s)
            + " runtime_critical_dt_s="
            + str(runtime_critical_dt_s)
            + " runtime_dt_s="
            + str(runtime_dt_s)
            + " runtime_restart_step="
            + str(restart_step)
            + " runtime_stop_step_exclusive="
            + str(stop_step_exclusive)
            + " n_toolpath_steps="
            + str(n_toolpath_steps),
            flush=True,
        )

        heat_solver.temperature = cp.asarray(
            restart_temperature_solver_order, dtype=cp.float64
        )
        heat_solver.current_step = int(restart_step)
        domain.current_time = float(restart_time_exact_s)
        domain.update_birth()

        if stop_step_exclusive <= restart_step:
            raise ValueError(
                f"stop_step_exclusive={stop_step_exclusive} must be > restart_step={restart_step}"
            )

        if not hasattr(domain, "_elements_cp"):
            domain._elements_cp = cp.asarray(
                np.asarray(domain.elements, dtype=np.int64)
            )
        if not hasattr(domain, "_ele_vol_cp"):
            domain._ele_vol_cp = domain.ele_detJac.sum(axis=1)

        def get_step_meta(step_idx: int) -> Tuple[float, float, float, float]:
            n_tp = int(domain.toolpath.shape[0])
            step_idx = max(0, min(int(step_idx), n_tp - 1))
            row = domain.toolpath[step_idx]
            try:
                row = row.get()
            except Exception:
                row = np.asarray(row)
            return float(row[0]), float(row[1]), float(row[2]), float(row[3])

        def get_power_meta(applied_step_idx: int) -> Tuple[float, float]:
            applied_step_idx = max(
                0, min(int(applied_step_idx), len(power_factors) - 1)
            )
            power_factor = float(power_factors[applied_step_idx])
            power_q_in = float(
                runtime_schedule_df.iloc[applied_step_idx]["selected_power_q_in_w"]
            )
            return power_factor, power_q_in

        def compute_meltpool_volume() -> float:
            domain.update_birth()
            temp = heat_solver.temperature
            ele_nodes_temp_max = temp[domain._elements_cp].max(axis=1)
            active_ele_cp = cp.asarray(domain.active_elements)
            hot_ele_mask = (ele_nodes_temp_max > melt_threshold_k) & active_ele_cp
            vol = domain._ele_vol_cp[hot_ele_mask].sum()
            return float(vol.item())

        def compute_bbox_and_tmax() -> Tuple[
            float, float, float, float, float, float, float, float, float, float
        ]:
            domain.update_birth()
            temp = heat_solver.temperature
            active_nodes_cp = cp.asarray(domain.active_nodes)
            try:
                tmax = float(temp[active_nodes_cp].max().item())
            except Exception:
                tmax = float(temp.max().item())

            hot_nodes = active_nodes_cp & (temp > melt_threshold_k)
            if bool(hot_nodes.any()):
                pos = domain.nodes[hot_nodes]
                xmin, ymin, zmin = [float(v.item()) for v in pos.min(axis=0)]
                xmax, ymax, zmax = [float(v.item()) for v in pos.max(axis=0)]
                dx, dy, dz = (xmax - xmin), (ymax - ymin), (zmax - zmin)
            else:
                xmin = xmax = ymin = ymax = zmin = zmax = 0.0
                dx = dy = dz = 0.0
            return dx, dy, dz, xmin, xmax, ymin, ymax, zmin, zmax, tmax

        metric_rows: List[dict] = []
        writer = SnapshotWriter(
            context["output_dir"], context["mapping_ctx"]["batch_to_solver_index0"]
        )
        pending_steps = set(query_steps)

        def record_step_state(current_step: int, current_time: float) -> None:
            applied_step_idx = current_step - 1
            laser_x, laser_y, laser_z, laser_state = get_step_meta(applied_step_idx)
            power_factor, power_q_in = get_power_meta(applied_step_idx)
            meltpool_volume = compute_meltpool_volume()
            dx, dy, dz, xmin, xmax, ymin, ymax, zmin, zmax, tmax = (
                compute_bbox_and_tmax()
            )

            writer.append(current_time, heat_solver.temperature.get())

            for rec in query_groups[current_step]:
                metric_rows.append(
                    {
                        "query_time_s": float(rec["time"]),
                        "actual_time_s": float(current_time),
                        "query_step": int(current_step),
                        "applied_power_step_id": int(applied_step_idx),
                        "baseline_laser_x": float(rec["laser_x"]),
                        "baseline_laser_y": float(rec["laser_y"]),
                        "baseline_laser_z": float(rec["laser_z"]),
                        "baseline_laser_state": float(rec["laser_state"]),
                        "baseline_power_q_in_w": float(rec["power_q_in"]),
                        "step_laser_x": float(laser_x),
                        "step_laser_y": float(laser_y),
                        "step_laser_z": float(laser_z),
                        "step_laser_state": float(laser_state),
                        "rerun_power_factor": float(power_factor),
                        "rerun_power_q_in_w": float(power_q_in),
                        "meltpool_volume": float(meltpool_volume),
                        "mp_dx": float(dx),
                        "mp_dy": float(dy),
                        "mp_dz": float(dz),
                        "mp_xmin": float(xmin),
                        "mp_xmax": float(xmax),
                        "mp_ymin": float(ymin),
                        "mp_ymax": float(ymax),
                        "mp_zmin": float(zmin),
                        "mp_zmax": float(zmax),
                        "Tmax": float(tmax),
                    }
                )

        if restart_step in pending_steps:
            record_step_state(
                current_step=restart_step, current_time=float(domain.current_time)
            )
            pending_steps.remove(restart_step)

        while heat_solver.current_step < stop_step_exclusive:
            heat_solver.time_integration()
            current_step = int(heat_solver.current_step)
            if current_step not in pending_steps:
                continue

            current_time = float(domain.current_time)
            record_step_state(current_step=current_step, current_time=current_time)
            pending_steps.remove(current_step)

        if pending_steps:
            missing_preview = sorted(pending_steps)[:10]
            raise RuntimeError(
                f"Rerun finished before logging all query steps. Missing steps: {missing_preview}"
            )

        return {
            "metric_rows": metric_rows,
            "writer": writer,
            "final_temperature_solver_order": heat_solver.temperature.get(),
            "final_time_s": float(domain.current_time),
            "final_step": int(heat_solver.current_step),
            "dt_mode": dt_mode,
            "schedule_dt_s": float(schedule_dt_s),
            "runtime_critical_dt_s": float(runtime_critical_dt_s),
            "runtime_dt_s": float(runtime_dt_s),
            "runtime_restart_step": int(restart_step),
            "runtime_stop_step_exclusive": int(stop_step_exclusive),
            "runtime_n_toolpath_steps": int(n_toolpath_steps),
            "runtime_power_schedule_df": runtime_schedule_df,
            "runtime_query_rows": runtime_query_rows,
        }
    finally:
        os.chdir(cwd0)


def save_rerun_outputs(
    context: Dict[str, object],
    rerun_outputs: Dict[str, object],
    prepared_outputs: Dict[str, str],
) -> Dict[str, str]:
    output_dir = Path(context["output_dir"])
    runtime_power_schedule_df = rerun_outputs["runtime_power_schedule_df"]
    runtime_query_rows = rerun_outputs["runtime_query_rows"]

    metrics_csv = output_dir / "rerun_meltpool_metrics_layer.csv"
    pd.DataFrame(rerun_outputs["metric_rows"]).to_csv(metrics_csv, index=False)

    runtime_power_schedule_csv = output_dir / "runtime_power_schedule_full.csv"
    runtime_power_schedule_df.to_csv(runtime_power_schedule_csv, index=False)
    np.save(
        output_dir / "runtime_power_q_in_w.npy",
        runtime_power_schedule_df["selected_power_q_in_w"].to_numpy(dtype=np.float64),
    )
    np.save(
        output_dir / "runtime_power_factors.npy",
        runtime_power_schedule_df["selected_power_factor"].to_numpy(dtype=np.float64),
    )

    runtime_query_rows_csv = output_dir / "runtime_query_rows.csv"
    runtime_query_rows.to_csv(runtime_query_rows_csv, index=False)

    writer = rerun_outputs["writer"]
    prepared = context["prepared_summary"]
    temp_manifest_json = writer.finish(
        case=prepared["case_name"], mode=prepared["mode"], layer_id=prepared["layer_id"]
    )

    final_temp_exports = write_temperature_vector_csvs(
        output_dir=output_dir,
        prefix="final",
        temperature_batch_order=reorder_temperature_vector(
            np.asarray(
                rerun_outputs["final_temperature_solver_order"], dtype=np.float64
            ),
            np.asarray(
                context["mapping_ctx"]["batch_to_solver_index0"], dtype=np.int64
            ),
        ),
        mapping_ctx=context["mapping_ctx"],
    )

    rerun_summary_json = output_dir / "rerun_summary.json"
    payload = dict(context["prepared_summary"])
    payload.update(prepared_outputs)
    payload.update(final_temp_exports)
    payload.update(
        {
            "rerun_meltpool_metrics_csv": str(metrics_csv),
            "runtime_power_schedule_full_csv": str(runtime_power_schedule_csv),
            "runtime_power_q_in_w_npy": str(output_dir / "runtime_power_q_in_w.npy"),
            "runtime_power_factors_npy": str(output_dir / "runtime_power_factors.npy"),
            "runtime_query_rows_csv": str(runtime_query_rows_csv),
            "rerun_temp_batches_manifest_json": str(temp_manifest_json),
            "rerun_temp_batch_files": writer.files,
            "logged_snapshot_count": int(len(writer.times)),
            "final_time_s": float(rerun_outputs["final_time_s"]),
            "final_step": int(rerun_outputs["final_step"]),
            "dt_mode": str(rerun_outputs["dt_mode"]),
            "schedule_dt_s": float(rerun_outputs["schedule_dt_s"]),
            "runtime_critical_dt_s": float(rerun_outputs["runtime_critical_dt_s"]),
            "runtime_dt_s": float(rerun_outputs["runtime_dt_s"]),
            "runtime_restart_step": int(rerun_outputs["runtime_restart_step"]),
            "runtime_stop_step_exclusive": int(
                rerun_outputs["runtime_stop_step_exclusive"]
            ),
            "runtime_n_toolpath_steps": int(rerun_outputs["runtime_n_toolpath_steps"]),
        }
    )
    rerun_summary_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    outputs = {
        "rerun_meltpool_metrics_csv": str(metrics_csv),
        "runtime_power_schedule_full_csv": str(runtime_power_schedule_csv),
        "runtime_query_rows_csv": str(runtime_query_rows_csv),
        "rerun_temp_batches_manifest_json": str(temp_manifest_json),
        "rerun_temp_batch_files": writer.files,
        "rerun_summary_json": str(rerun_summary_json),
    }
    outputs.update(final_temp_exports)
    return outputs


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.prepared_dir is not None:
        context = load_prepared_run_context(args)
        prepared_outputs = collect_prepared_outputs_from_dir(
            Path(context["prepared_dir"])
        )
        print(
            "[prepare] loaded prepared inputs from", context["prepared_dir"], flush=True
        )
        print(
            "[prepare] mode=" + str(context["prepared_summary"]["mode"]),
            "layer=" + str(context["prepared_summary"]["layer_id"]),
            "restart_step=" + str(context["prepared_summary"]["restart_step"]),
            "stop_step_exclusive="
            + str(context["prepared_summary"]["stop_step_exclusive"]),
            flush=True,
        )
        if args.prepare_only:
            print(
                "[prepare] prepared-dir mode with --prepare-only: validation complete, skip gamma2 rerun.",
                flush=True,
            )
            return
    else:
        context = prepare_run_context(args)
        prepared_outputs = save_prepared_inputs(
            output_dir=Path(context["output_dir"]),
            prepared_schedule_df=context["prepared_schedule_df"],
            query_rows=context["query_rows"],
            restart_temperature_batch_order=np.asarray(
                context["restart_temperature_batch_order"], dtype=np.float64
            ),
            mapping_ctx=context["mapping_ctx"],
            summary_payload=context["prepared_summary"],
        )

        print("[prepare] wrote prepared inputs to", context["output_dir"], flush=True)
        print(
            "[prepare] restart snapshot:",
            context["prepared_summary"]["restart_snapshot_batch_file"],
            "column="
            + str(context["prepared_summary"]["restart_snapshot_column_label"]),
            "restart_step=" + str(context["prepared_summary"]["restart_step"]),
            flush=True,
        )
        print(
            "[prepare] mode=" + str(context["prepared_summary"]["mode"]),
            "layer=" + str(context["prepared_summary"]["layer_id"]),
            "stop_step_exclusive="
            + str(context["prepared_summary"]["stop_step_exclusive"]),
            flush=True,
        )

        if args.prepare_only:
            print("[prepare] prepare-only enabled, skip gamma2 rerun.", flush=True)
            return

    rerun_outputs = compute_rerun_outputs(context)
    save_rerun_outputs(context, rerun_outputs, prepared_outputs)
    print(
        "[rerun] completed. summary=",
        Path(context["output_dir"]) / "rerun_summary.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
