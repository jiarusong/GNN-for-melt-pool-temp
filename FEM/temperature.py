"""
按 meltpool_metrics 里的激光位置/时间，计算并可视化逐层平均熔池温度。

当前支持四类定义
- rbf_local_top_layer 采用径向基函数在顶层局部插值。
- threshold_gaussian_hotspot: 默认。取当前时刻最近快照中满足 T > 阈值、且到激光点
  3D 距离不超过给定半径的节点，按距离做高斯加权平均
- weighted_local_top_layer: 取当前最高打印层、当前快照里已出生的局部节点，
  用局部加权插值估计激光点附近圆域温度，再对该圆域求平均
- global_hot_nodes_legacy: 旧方法。对全场温度快照里超过阈值的节点求平均

输出：
- meltpool_average_temperature.csv
- per_layer_visualizations/layer_XXX_z_*.png
- visualization_manifest.csv
- summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
from scipy.interpolate import Rbf
from scipy.spatial import cKDTree

from case_node_index_utils import load_case_graph_in_csv_index
from restart import attach_top_layer_tracking
from snapshot_io import COORD_DECIMALS, TEMP_MIN, TemperatureSnapshotLoader, Z_TOL


CIRCLE_OFFSETS_CACHE: Dict[Tuple[float, float], np.ndarray] = {}
SNAPSHOT_TIME_MATCH_TOL = 1e-6


def _rounded_xy_pair_key(
    p0_xy: np.ndarray, p1_xy: np.ndarray
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    a = (
        round(float(p0_xy[0]), COORD_DECIMALS),
        round(float(p0_xy[1]), COORD_DECIMALS),
    )
    b = (
        round(float(p1_xy[0]), COORD_DECIMALS),
        round(float(p1_xy[1]), COORD_DECIMALS),
    )
    return (a, b) if a <= b else (b, a)


def precompute_hot_stats_from_batches(
    batch_dir: Path, threshold: float
) -> pd.DataFrame:
    batch_files = sorted(batch_dir.glob("batch_*.csv"))
    if not batch_files:
        raise FileNotFoundError(f"未找到 batch_*.csv: {batch_dir}")

    rows: List[Dict[str, Any]] = []
    for batch_idx, batch_file in enumerate(batch_files):
        print(
            f"[hot-stats] reading batch {batch_idx + 1}/{len(batch_files)}: {batch_file.name}",
            flush=True,
        )
        df = pd.read_csv(batch_file)
        if "Node_ID" not in df.columns:
            raise ValueError(f"{batch_file.name} 缺少 Node_ID 列")

        time_col_names = [str(col) for col in df.columns if str(col) != "Node_ID"]
        if not time_col_names:
            continue

        temps = df[time_col_names].to_numpy(dtype=np.float32, copy=False)
        hot_mask = temps > float(threshold)
        n_hot_nodes = hot_mask.sum(axis=0).astype(np.int64)
        hot_sum = np.where(hot_mask, temps, 0.0).sum(axis=0, dtype=np.float64)
        avg_temp = np.divide(
            hot_sum,
            np.maximum(n_hot_nodes, 1),
            out=np.full_like(hot_sum, np.nan, dtype=np.float64),
            where=n_hot_nodes > 0,
        )
        hot_min = np.where(hot_mask, temps, np.inf).min(axis=0).astype(np.float64)
        hot_max = np.where(hot_mask, temps, -np.inf).max(axis=0).astype(np.float64)
        hot_min[n_hot_nodes == 0] = np.nan
        hot_max[n_hot_nodes == 0] = np.nan

        time_values = np.asarray(
            [float(col) for col in time_col_names], dtype=np.float64
        )
        for i, time_value in enumerate(time_values.tolist()):
            rows.append(
                {
                    "snapshot_time": float(time_value),
                    "n_hot_nodes": int(n_hot_nodes[i]),
                    "avg_meltpool_temp": float(avg_temp[i]),
                    "min_hot_temp": float(hot_min[i]),
                    "max_hot_temp": float(hot_max[i]),
                }
            )

    stats_df = pd.DataFrame(rows).sort_values("snapshot_time").reset_index(drop=True)
    if stats_df.empty:
        raise ValueError(f"未能从 {batch_dir} 预计算任何热统计列。")
    return stats_df


def build_layer_node_lookup(
    case_dir: Path, min_node_z: float = 0.0
) -> Tuple[pd.DataFrame, Dict[float, Dict[str, np.ndarray]]]:
    graph_ctx = load_case_graph_in_csv_index(
        case_dir=case_dir, min_node_z=min_node_z, z_tol=Z_TOL
    )
    nodes_df = graph_ctx["nodes_df"].sort_values("batch_node_id").reset_index(drop=True)

    z_values = np.round(nodes_df["z"].to_numpy(dtype=np.float64), COORD_DECIMALS)
    layer_lookup: Dict[float, Dict[str, np.ndarray]] = {}
    for z_value in np.unique(z_values):
        layer_mask = np.isclose(z_values, z_value, atol=10 ** (-COORD_DECIMALS))
        layer_df = (
            nodes_df.loc[layer_mask, ["batch_node_id", "x", "y", "z", "birth_time"]]
            .copy()
            .reset_index(drop=True)
        )
        layer_xy = layer_df[["x", "y"]].to_numpy(dtype=np.float64)
        layer_lookup[float(z_value)] = {
            "batch_node_id": layer_df["batch_node_id"].to_numpy(dtype=np.int64),
            "x": layer_df["x"].to_numpy(dtype=np.float64),
            "y": layer_df["y"].to_numpy(dtype=np.float64),
            "z": layer_df["z"].to_numpy(dtype=np.float64),
            "birth_time": layer_df["birth_time"].to_numpy(dtype=np.float64),
            "xy": layer_xy,
            "tree": cKDTree(layer_xy) if len(layer_xy) else None,
        }

    return nodes_df, layer_lookup


def load_meltpool_dataframe(
    case_dir: Path, laser_state_threshold: float
) -> pd.DataFrame:
    meltpool_files = sorted(case_dir.glob("meltpool_metrics*.csv"))
    if not meltpool_files:
        raise FileNotFoundError(f"未找到 meltpool_metrics*.csv: {case_dir}")

    df = pd.read_csv(meltpool_files[0])
    required_cols = ["time", "laser_x", "laser_y", "laser_z"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{meltpool_files[0].name} 缺少列: {missing}")

    out = df.copy()
    if "laser_state" in out.columns:
        out = out[
            pd.to_numeric(out["laser_state"], errors="coerce").fillna(0.0)
            > float(laser_state_threshold)
        ].copy()

    out = out.sort_values("time").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"{meltpool_files[0].name} 过滤激光关闭点后为空。")
    return out


def load_full_meltpool_dataframe(case_dir: Path) -> pd.DataFrame:
    meltpool_files = sorted(case_dir.glob("meltpool_metrics*.csv"))
    if not meltpool_files:
        raise FileNotFoundError(f"未找到 meltpool_metrics*.csv: {case_dir}")

    df = pd.read_csv(meltpool_files[0])
    required_cols = ["time", "laser_x", "laser_y", "laser_z"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{meltpool_files[0].name} 缺少列: {missing}")

    out = df.copy().sort_values("time").reset_index(drop=True)
    out["laser_x"] = pd.to_numeric(out["laser_x"], errors="coerce")
    out["laser_y"] = pd.to_numeric(out["laser_y"], errors="coerce")
    out["laser_z"] = pd.to_numeric(out["laser_z"], errors="coerce")
    if "laser_state" in out.columns:
        out["laser_state"] = pd.to_numeric(out["laser_state"], errors="coerce").fillna(
            0.0
        )
    elif "power_q_in" in out.columns:
        out["laser_state"] = (
            pd.to_numeric(out["power_q_in"], errors="coerce").fillna(0.0) > 0.0
        ).astype(np.float64)
    else:
        out["laser_state"] = 1.0
    out = out[
        np.isfinite(out["laser_x"])
        & np.isfinite(out["laser_y"])
        & np.isfinite(out["laser_z"])
    ].copy()
    if out.empty:
        raise ValueError(f"{meltpool_files[0].name} 过滤非有限坐标后为空。")
    return out


def load_layer_toolpath_dataframe(
    case_dir: Path,
    layer_id: int,
    layer_thickness: float,
) -> pd.DataFrame:
    meltpool_df = load_full_meltpool_dataframe(case_dir=case_dir)
    meltpool_df = attach_top_layer_tracking(
        meltpool_df=meltpool_df, layer_thickness=float(layer_thickness)
    )
    out = meltpool_df[
        pd.to_numeric(meltpool_df["top_layer_id"], errors="coerce") == int(layer_id)
    ].copy()
    out = out.sort_values("time").reset_index(drop=True)
    return out


def build_toolpath_segment_groups(
    toolpath_df: pd.DataFrame,
    laser_state_threshold: float = 0.5,
) -> Dict[str, Any]:
    if toolpath_df is None or len(toolpath_df) == 0:
        empty_segments = np.zeros((0, 2, 2), dtype=np.float64)
        empty_points = np.zeros((0, 2), dtype=np.float64)
        return {
            "segments_on": empty_segments,
            "segments_off": empty_segments,
            "start_xy": empty_points,
            "end_xy": empty_points,
            "n_segments_on": 0,
            "n_segments_off": 0,
        }

    xy = toolpath_df[["laser_x", "laser_y"]].to_numpy(dtype=np.float64)
    if "laser_state" in toolpath_df.columns:
        laser_state = (
            pd.to_numeric(toolpath_df["laser_state"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
    elif "power_q_in" in toolpath_df.columns:
        laser_state = (
            pd.to_numeric(toolpath_df["power_q_in"], errors="coerce").fillna(0.0) > 0.0
        ).to_numpy(dtype=np.float64)
    else:
        laser_state = np.ones(len(toolpath_df), dtype=np.float64)
    on_point_mask = laser_state > float(laser_state_threshold)

    if len(xy) < 2:
        empty_segments = np.zeros((0, 2, 2), dtype=np.float64)
        if np.any(on_point_mask):
            start_xy = xy[
                np.where(on_point_mask)[0][0] : np.where(on_point_mask)[0][0] + 1
            ].astype(np.float64)
            end_xy = xy[
                np.where(on_point_mask)[0][-1] : np.where(on_point_mask)[0][-1] + 1
            ].astype(np.float64)
        else:
            start_xy = xy[:1].astype(np.float64)
            end_xy = xy[-1:].astype(np.float64)
        return {
            "segments_on": empty_segments,
            "segments_off": empty_segments,
            "start_xy": start_xy,
            "end_xy": end_xy,
            "n_segments_on": 0,
            "n_segments_off": 0,
        }

    segments = np.stack([xy[:-1], xy[1:]], axis=1).astype(np.float64)
    finite_mask = np.isfinite(segments).all(axis=(1, 2))
    # 只有相邻两个时刻都处于 laser on，才把该段视为真实激光扫描段。
    seg_on_mask = (
        finite_mask
        & (laser_state[:-1] > float(laser_state_threshold))
        & (laser_state[1:] > float(laser_state_threshold))
    )
    seg_off_mask = finite_mask & ~seg_on_mask
    if np.any(on_point_mask):
        on_indices = np.where(on_point_mask)[0]
        start_xy = xy[on_indices[0] : on_indices[0] + 1].astype(np.float64)
        end_xy = xy[on_indices[-1] : on_indices[-1] + 1].astype(np.float64)
    else:
        start_xy = xy[:1].astype(np.float64)
        end_xy = xy[-1:].astype(np.float64)
    return {
        "segments_on": segments[seg_on_mask],
        "segments_off": segments[seg_off_mask],
        "start_xy": start_xy,
        "end_xy": end_xy,
        "n_segments_on": int(np.count_nonzero(seg_on_mask)),
        "n_segments_off": int(np.count_nonzero(seg_off_mask)),
    }


def draw_toolpath_segments(
    ax: plt.Axes,
    toolpath_df: pd.DataFrame | None,
    laser_state_threshold: float = 0.5,
    solid_color: str = "#9ca3af",
    dashed_color: str = "#9ca3af",
    solid_linewidth: float = 0.8,
    dashed_linewidth: float = 0.8,
    solid_alpha: float = 0.7,
    dashed_alpha: float = 0.55,
    zorder: float = 3.2,
    show_markers: bool = True,
) -> Dict[str, Any]:
    groups = build_toolpath_segment_groups(
        toolpath_df=toolpath_df, laser_state_threshold=laser_state_threshold
    )

    if len(groups["segments_off"]) > 0:
        ax.add_collection(
            LineCollection(
                groups["segments_off"],
                colors=dashed_color,
                linewidths=dashed_linewidth,
                linestyles="--",
                alpha=dashed_alpha,
                zorder=zorder,
            )
        )
    if len(groups["segments_on"]) > 0:
        ax.add_collection(
            LineCollection(
                groups["segments_on"],
                colors=solid_color,
                linewidths=solid_linewidth,
                linestyles="solid",
                alpha=solid_alpha,
                zorder=zorder + 0.02,
            )
        )

    if show_markers and len(groups["start_xy"]) > 0:
        ax.scatter(
            [float(groups["start_xy"][0, 0])],
            [float(groups["start_xy"][0, 1])],
            c="#1a7f37",
            s=60,
            marker="o",
            edgecolors="black",
            linewidths=0.5,
            zorder=zorder + 0.9,
            label="start",
        )
        ax.scatter(
            [float(groups["end_xy"][0, 0])],
            [float(groups["end_xy"][0, 1])],
            c="#b42318",
            s=70,
            marker="X",
            edgecolors="black",
            linewidths=0.5,
            zorder=zorder + 1.0,
            label="end",
        )

    return groups


def build_layer_boundary_segments(
    case_dir: Path, min_node_z: float = 0.0
) -> Dict[float, np.ndarray]:
    graph_ctx = load_case_graph_in_csv_index(
        case_dir=case_dir, min_node_z=min_node_z, z_tol=Z_TOL
    )
    nodes_df = graph_ctx["nodes_df"].sort_values("batch_node_id").reset_index(drop=True)
    elements_batch = np.asarray(graph_ctx["elements_batch"], dtype=np.int64)
    node_xyz = nodes_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    hex_faces = (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (3, 2, 6, 7),
        (0, 3, 7, 4),
        (1, 2, 6, 5),
    )
    face_edges = ((0, 1), (1, 2), (2, 3), (3, 0))

    # 直接统计“当前层二维截面单元边”。
    # 对每个体单元，找其最高 z 对应的水平四边形顶面；这些顶面在 xy 平面上拼出该层真实截面。
    # 这里不用 node id，而是用边两端的 xy 坐标来识别“同一条二维边”。
    # 这样即使相邻单元在分区处用了重复节点（坐标相同、node id 不同），内部共边也能被正确抵消。
    # 某条二维边若只被 1 个截面单元使用，则它是真实边界；若被 2 个截面单元共享，则它是内部边。
    edge_counter_by_layer: Dict[
        float, Dict[Tuple[Tuple[float, float], Tuple[float, float]], int]
    ] = {}
    edge_xy_by_layer: Dict[
        float, Dict[Tuple[Tuple[float, float], Tuple[float, float]], np.ndarray]
    ] = {}

    for elem in elements_batch:
        if np.any(elem < 0):
            continue

        elem = np.asarray(elem, dtype=np.int64)
        elem_xyz = node_xyz[elem]
        elem_z = elem_xyz[:, 2]
        top_z = float(np.max(elem_z))

        top_face_xy: np.ndarray | None = None
        for face in hex_faces:
            face_node_ids = elem[np.asarray(face, dtype=np.int64)]
            face_xyz = node_xyz[face_node_ids]
            face_z = face_xyz[:, 2]
            if np.all(np.isclose(face_z, top_z, atol=Z_TOL)):
                top_face_xy = face_xyz[:, :2].astype(np.float64)
                break

        if top_face_xy is None:
            continue

        layer_key = float(round(top_z, 6))
        if layer_key < float(min_node_z) - Z_TOL:
            continue
        layer_edge_counter = edge_counter_by_layer.setdefault(layer_key, {})
        layer_edge_xy = edge_xy_by_layer.setdefault(layer_key, {})

        for a, b in face_edges:
            edge_xy = top_face_xy[[a, b], :].astype(np.float64)
            pair = _rounded_xy_pair_key(edge_xy[0], edge_xy[1])
            layer_edge_counter[pair] = layer_edge_counter.get(pair, 0) + 1
            if pair not in layer_edge_xy:
                layer_edge_xy[pair] = edge_xy

    boundary_segments_by_layer: Dict[float, np.ndarray] = {}
    for layer_key, edge_counter in edge_counter_by_layer.items():
        segments = [
            edge_xy_by_layer[layer_key][pair]
            for pair, count in edge_counter.items()
            if count == 1
        ]
        if segments:
            boundary_segments_by_layer[layer_key] = np.asarray(
                segments, dtype=np.float64
            )

    return boundary_segments_by_layer


def _deduplicate_xy_temperature(
    points_xy: np.ndarray, temps: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    if points_xy.shape[0] == 0:
        return points_xy.astype(np.float64), temps.astype(np.float64)
    rounded = np.round(points_xy.astype(np.float64), COORD_DECIMALS)
    temps = np.asarray(temps, dtype=np.float64)
    order = np.lexsort((rounded[:, 1], rounded[:, 0]))
    rounded_sorted = rounded[order]
    temps_sorted = temps[order]
    group_start_mask = np.ones(len(rounded_sorted), dtype=bool)
    group_start_mask[1:] = np.any(rounded_sorted[1:] != rounded_sorted[:-1], axis=1)
    group_starts = np.flatnonzero(group_start_mask)
    counts = np.diff(np.append(group_starts, len(rounded_sorted))).astype(np.float64)
    temp_sum = np.add.reduceat(temps_sorted, group_starts)
    out_xy = rounded_sorted[group_starts]
    out_temp = temp_sum / np.maximum(counts, 1.0)
    return out_xy, out_temp


def _get_circle_offsets(
    scan_radius_mm: float, interp_grid_step_mm: float
) -> np.ndarray:
    key = (round(float(scan_radius_mm), 6), round(float(interp_grid_step_mm), 6))
    cached = CIRCLE_OFFSETS_CACHE.get(key)
    if cached is not None:
        return cached

    x_grid = np.arange(
        -float(scan_radius_mm),
        float(scan_radius_mm) + 0.5 * float(interp_grid_step_mm),
        float(interp_grid_step_mm),
    )
    y_grid = np.arange(
        -float(scan_radius_mm),
        float(scan_radius_mm) + 0.5 * float(interp_grid_step_mm),
        float(interp_grid_step_mm),
    )
    grid_xx, grid_yy = np.meshgrid(x_grid, y_grid, indexing="xy")
    circle_mask = (grid_xx**2 + grid_yy**2) <= float(scan_radius_mm) ** 2 + 1e-12
    offsets = np.column_stack([grid_xx[circle_mask], grid_yy[circle_mask]]).astype(
        np.float64
    )
    CIRCLE_OFFSETS_CACHE[key] = offsets
    return offsets


def _compute_weighted_circle_average(
    laser_x: float,
    laser_y: float,
    sample_xy: np.ndarray,
    sample_temp: np.ndarray,
    circle_offsets: np.ndarray,
    idw_power: float,
) -> Tuple[float, float, float, int]:
    if sample_xy.shape[0] == 0 or circle_offsets.shape[0] == 0:
        return float("nan"), float("nan"), float("nan"), 0

    query_xy = circle_offsets + np.asarray(
        [[float(laser_x), float(laser_y)]], dtype=np.float64
    )
    diff = query_xy[:, None, :] - sample_xy[None, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    exact_mask = dist_sq <= 1e-12

    circle_temps = np.empty(len(query_xy), dtype=np.float64)
    if np.any(exact_mask):
        exact_rows = np.any(exact_mask, axis=1)
        if np.any(exact_rows):
            exact_weights = exact_mask[exact_rows].astype(np.float64)
            exact_sum = exact_weights @ sample_temp
            exact_count = exact_weights.sum(axis=1)
            circle_temps[exact_rows] = exact_sum / np.maximum(exact_count, 1.0)
        non_exact_rows = ~exact_rows
    else:
        non_exact_rows = np.ones(len(query_xy), dtype=bool)

    if np.any(non_exact_rows):
        safe_dist_sq = np.maximum(dist_sq[non_exact_rows], 1e-12)
        weights = 1.0 / np.power(safe_dist_sq, max(float(idw_power), 1e-6) * 0.5)
        weight_sum = weights.sum(axis=1)
        circle_temps[non_exact_rows] = (weights @ sample_temp) / np.maximum(
            weight_sum, 1e-12
        )

    return (
        float(np.mean(circle_temps)),
        float(np.min(circle_temps)),
        float(np.max(circle_temps)),
        int(circle_offsets.shape[0]),
    )


def _compute_rbf_circle_average(
    laser_x: float,
    laser_y: float,
    sample_xy: np.ndarray,
    sample_temp: np.ndarray,
    window_half_size_mm: float,
    interp_grid_step_mm: float,
    scan_radius_mm: float,
    rbf_function: str,
) -> Tuple[float, float, float, int]:
    if sample_xy.shape[0] == 0:
        return float("nan"), float("nan"), float("nan"), 0

    x_grid = np.arange(
        float(laser_x) - float(window_half_size_mm),
        float(laser_x) + float(window_half_size_mm) + 0.5 * float(interp_grid_step_mm),
        float(interp_grid_step_mm),
    )
    y_grid = np.arange(
        float(laser_y) - float(window_half_size_mm),
        float(laser_y) + float(window_half_size_mm) + 0.5 * float(interp_grid_step_mm),
        float(interp_grid_step_mm),
    )
    grid_xx, grid_yy = np.meshgrid(x_grid, y_grid, indexing="xy")

    dist_sq = (grid_xx - float(laser_x)) ** 2 + (grid_yy - float(laser_y)) ** 2
    circle_mask = dist_sq <= float(scan_radius_mm) ** 2 + 1e-12
    if not np.any(circle_mask):
        return float("nan"), float("nan"), float("nan"), 0

    if sample_xy.shape[0] < 3:
        sample_dist_sq = np.sum(
            (sample_xy - np.asarray([[laser_x, laser_y]], dtype=np.float64)) ** 2,
            axis=1,
        )
        radial_mask = sample_dist_sq <= float(scan_radius_mm) ** 2 + 1e-12
        if np.any(radial_mask):
            circle_temps = sample_temp[radial_mask]
        else:
            circle_temps = sample_temp
    else:
        try:
            rbf = Rbf(
                sample_xy[:, 0],
                sample_xy[:, 1],
                sample_temp,
                function=rbf_function,
                smooth=0.0,
            )
        except Exception:
            rbf = Rbf(
                sample_xy[:, 0],
                sample_xy[:, 1],
                sample_temp,
                function="linear",
                smooth=0.0,
            )
        interp_temp = rbf(grid_xx, grid_yy)
        circle_temps = np.asarray(interp_temp[circle_mask], dtype=np.float64)

    if circle_temps.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    circle_temps = np.maximum(circle_temps, float(TEMP_MIN))
    return (
        float(np.mean(circle_temps)),
        float(np.min(circle_temps)),
        float(np.max(circle_temps)),
        int(circle_temps.size),
    )


def _build_threshold_gaussian_result_row(
    idx: int,
    row: pd.Series,
    query_time: float,
    actual_time: float,
    laser_x: float,
    laser_y: float,
    laser_z: float,
    top_layer_id: int,
    top_layer_z_mm: float,
    n_snapshot_hot_nodes: int,
    n_hot_nodes: int,
    avg_temp: float,
    min_temp: float,
    max_temp: float,
    hot_radius_mm: float,
    gaussian_sigma_mm: float,
) -> Dict[str, Any]:
    return {
        "meltpoint_index": int(idx),
        "query_time": query_time,
        "snapshot_time": float(actual_time),
        "laser_x": laser_x,
        "laser_y": laser_y,
        "laser_z": laser_z,
        "layer_id": top_layer_id,
        "layer_z_mm": float(top_layer_z_mm),
        "top_layer_id": top_layer_id,
        "top_layer_z_mm": float(top_layer_z_mm),
        "laser_state": float(row["laser_state"]) if "laser_state" in row.index else 1.0,
        "power_q_in": float(row["power_q_in"])
        if "power_q_in" in row.index
        else float("nan"),
        "n_snapshot_hot_nodes": int(n_snapshot_hot_nodes),
        "n_hot_nodes": int(n_hot_nodes),
        "n_interp_circle_points": int(n_hot_nodes),
        "avg_meltpool_temp": avg_temp,
        "min_hot_temp": min_temp,
        "max_hot_temp": max_temp,
        "hot_radius_mm": float(hot_radius_mm),
        "gaussian_sigma_mm": float(gaussian_sigma_mm),
        "method": "threshold_gaussian_hotspot",
    }


def _align_snapshot_queries(
    temp_loader: TemperatureSnapshotLoader,
    query_times: np.ndarray,
    label: str,
) -> Dict[str, Any]:
    alignment = temp_loader.align_query_times(
        query_times=np.asarray(query_times, dtype=np.float64),
        exact_tol=SNAPSHOT_TIME_MATCH_TOL,
    )
    print(
        f"[{label}] aligned {len(query_times)} meltpool points to "
        f"{len(alignment['grouped_indices'])} snapshots "
        f"(abs(dt)<= {SNAPSHOT_TIME_MATCH_TOL:.1e}: {alignment['exact_match_count']}, "
        f"fallback_nearest: {alignment['nearest_fallback_count']}, "
        f"max|dt|={alignment['max_abs_time_delta']:.6e}s)",
        flush=True,
    )
    return alignment


def compute_average_meltpool_temperature_threshold_gaussian_hotspot(
    meltpool_df: pd.DataFrame,
    temp_loader: TemperatureSnapshotLoader,
    nodes_df: pd.DataFrame,
    layer_thickness: float,
    temperature_threshold: float,
    hot_radius_mm: float,
    gaussian_sigma_mm: float,
) -> pd.DataFrame:
    n_rows = int(len(meltpool_df))
    if n_rows == 0:
        return pd.DataFrame()

    nodes_df = nodes_df.sort_values("batch_node_id").reset_index(drop=True)
    batch_node_id = nodes_df["batch_node_id"].to_numpy(dtype=np.int64)
    expected_node_id = np.arange(len(nodes_df), dtype=np.int64)
    if not np.array_equal(batch_node_id, expected_node_id):
        raise ValueError(
            "nodes_df 的 batch_node_id 必须与温度快照中的 Node_ID 完整对齐。"
        )

    layer_thickness = float(layer_thickness)
    temperature_threshold = float(temperature_threshold)
    hot_radius_mm = max(float(hot_radius_mm), 1e-6)
    gaussian_sigma_mm = float(gaussian_sigma_mm)
    if gaussian_sigma_mm <= 0.0:
        gaussian_sigma_mm = max(0.5 * hot_radius_mm, 1e-6)

    query_times = meltpool_df["time"].to_numpy(dtype=np.float64)
    laser_x_arr = meltpool_df["laser_x"].to_numpy(dtype=np.float64)
    laser_y_arr = meltpool_df["laser_y"].to_numpy(dtype=np.float64)
    laser_z_arr = meltpool_df["laser_z"].to_numpy(dtype=np.float64)
    laser_xyz_arr = np.column_stack([laser_x_arr, laser_y_arr, laser_z_arr]).astype(
        np.float64
    )
    top_layer_z_arr = (
        meltpool_df["top_layer_z_mm"].to_numpy(dtype=np.float64)
        if "top_layer_z_mm" in meltpool_df.columns
        else np.rint(laser_z_arr / layer_thickness) * layer_thickness
    )
    top_layer_id_arr = (
        meltpool_df["top_layer_id"].to_numpy(dtype=np.int64)
        if "top_layer_id" in meltpool_df.columns
        else np.rint(top_layer_z_arr / layer_thickness).astype(np.int64)
    )
    snapshot_alignment = _align_snapshot_queries(
        temp_loader=temp_loader,
        query_times=query_times,
        label="meltpool-gaussian-time-align",
    )
    grouped_indices: Dict[Tuple[int, int], List[int]] = snapshot_alignment[
        "grouped_indices"
    ]

    node_xyz = nodes_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    node_birth = nodes_df["birth_time"].to_numpy(dtype=np.float64)
    result_rows: List[Dict[str, Any] | None] = [None] * n_rows

    for group_idx, (snapshot_ref, indices) in enumerate(
        grouped_indices.items(), start=1
    ):
        idx_arr = np.asarray(indices, dtype=np.int64)
        temp_snapshot, actual_time = temp_loader.get_snapshot_by_ref(
            batch_idx=int(snapshot_ref[0]),
            time_idx=int(snapshot_ref[1]),
        )
        hot_mask = (temp_snapshot > temperature_threshold) & (
            node_birth <= float(actual_time) + 1e-9
        )
        n_snapshot_hot_nodes = int(np.count_nonzero(hot_mask))

        if (group_idx % 10) == 0 or group_idx == len(grouped_indices):
            print(
                f"[meltpool-gaussian] groups {group_idx}/{len(grouped_indices)} "
                f"(snapshot={actual_time:.6f}, n_points={len(idx_arr)}, n_hot={n_snapshot_hot_nodes})",
                flush=True,
            )

        if n_snapshot_hot_nodes == 0:
            for idx in idx_arr.tolist():
                row = meltpool_df.iloc[int(idx)]
                result_rows[int(idx)] = _build_threshold_gaussian_result_row(
                    idx=int(idx),
                    row=row,
                    query_time=float(query_times[idx]),
                    actual_time=float(actual_time),
                    laser_x=float(laser_x_arr[idx]),
                    laser_y=float(laser_y_arr[idx]),
                    laser_z=float(laser_z_arr[idx]),
                    top_layer_id=int(top_layer_id_arr[idx]),
                    top_layer_z_mm=float(top_layer_z_arr[idx]),
                    n_snapshot_hot_nodes=0,
                    n_hot_nodes=0,
                    avg_temp=float("nan"),
                    min_temp=float("nan"),
                    max_temp=float("nan"),
                    hot_radius_mm=hot_radius_mm,
                    gaussian_sigma_mm=gaussian_sigma_mm,
                )
            continue

        hot_xyz = node_xyz[hot_mask]
        hot_temp = temp_snapshot[hot_mask].astype(np.float64)
        hot_tree = cKDTree(hot_xyz)
        candidate_lists = hot_tree.query_ball_point(
            laser_xyz_arr[idx_arr], r=hot_radius_mm
        )

        for local_pos, idx in enumerate(idx_arr.tolist()):
            row = meltpool_df.iloc[int(idx)]
            candidate_idx = np.asarray(candidate_lists[local_pos], dtype=np.int64)
            if candidate_idx.size == 0:
                result_rows[int(idx)] = _build_threshold_gaussian_result_row(
                    idx=int(idx),
                    row=row,
                    query_time=float(query_times[idx]),
                    actual_time=float(actual_time),
                    laser_x=float(laser_x_arr[idx]),
                    laser_y=float(laser_y_arr[idx]),
                    laser_z=float(laser_z_arr[idx]),
                    top_layer_id=int(top_layer_id_arr[idx]),
                    top_layer_z_mm=float(top_layer_z_arr[idx]),
                    n_snapshot_hot_nodes=n_snapshot_hot_nodes,
                    n_hot_nodes=0,
                    avg_temp=float("nan"),
                    min_temp=float("nan"),
                    max_temp=float("nan"),
                    hot_radius_mm=hot_radius_mm,
                    gaussian_sigma_mm=gaussian_sigma_mm,
                )
                continue

            query_xyz = laser_xyz_arr[int(idx)]
            selected_xyz = hot_xyz[candidate_idx]
            selected_temp = hot_temp[candidate_idx]
            dist = np.linalg.norm(selected_xyz - query_xyz[None, :], axis=1)
            valid_mask = dist <= hot_radius_mm + 1e-9
            if not np.any(valid_mask):
                result_rows[int(idx)] = _build_threshold_gaussian_result_row(
                    idx=int(idx),
                    row=row,
                    query_time=float(query_times[idx]),
                    actual_time=float(actual_time),
                    laser_x=float(laser_x_arr[idx]),
                    laser_y=float(laser_y_arr[idx]),
                    laser_z=float(laser_z_arr[idx]),
                    top_layer_id=int(top_layer_id_arr[idx]),
                    top_layer_z_mm=float(top_layer_z_arr[idx]),
                    n_snapshot_hot_nodes=n_snapshot_hot_nodes,
                    n_hot_nodes=0,
                    avg_temp=float("nan"),
                    min_temp=float("nan"),
                    max_temp=float("nan"),
                    hot_radius_mm=hot_radius_mm,
                    gaussian_sigma_mm=gaussian_sigma_mm,
                )
                continue

            dist = dist[valid_mask]
            selected_temp = selected_temp[valid_mask]
            weights = np.exp(-0.5 * np.square(dist / gaussian_sigma_mm))
            weight_sum = float(np.sum(weights))
            avg_temp = (
                float(np.dot(weights, selected_temp) / weight_sum)
                if weight_sum > 1e-12
                else float("nan")
            )
            min_temp = (
                float(np.min(selected_temp)) if selected_temp.size else float("nan")
            )
            max_temp = (
                float(np.max(selected_temp)) if selected_temp.size else float("nan")
            )

            result_rows[int(idx)] = _build_threshold_gaussian_result_row(
                idx=int(idx),
                row=row,
                query_time=float(query_times[idx]),
                actual_time=float(actual_time),
                laser_x=float(laser_x_arr[idx]),
                laser_y=float(laser_y_arr[idx]),
                laser_z=float(laser_z_arr[idx]),
                top_layer_id=int(top_layer_id_arr[idx]),
                top_layer_z_mm=float(top_layer_z_arr[idx]),
                n_snapshot_hot_nodes=n_snapshot_hot_nodes,
                n_hot_nodes=int(selected_temp.size),
                avg_temp=avg_temp,
                min_temp=min_temp,
                max_temp=max_temp,
                hot_radius_mm=hot_radius_mm,
                gaussian_sigma_mm=gaussian_sigma_mm,
            )

    return pd.DataFrame([row for row in result_rows if row is not None])


def compute_average_meltpool_temperature_global_hot_nodes(
    meltpool_df: pd.DataFrame,
    hot_stats_df: pd.DataFrame,
    threshold: float,
    layer_thickness: float,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    threshold = float(threshold)
    layer_thickness = float(layer_thickness)
    snapshot_times = hot_stats_df["snapshot_time"].to_numpy(dtype=np.float64)

    for idx, row in meltpool_df.iterrows():
        query_time = float(row["time"])
        insert_idx = int(np.searchsorted(snapshot_times, query_time))
        if insert_idx <= 0:
            best_idx = 0
        elif insert_idx >= len(snapshot_times):
            best_idx = len(snapshot_times) - 1
        else:
            left_idx = insert_idx - 1
            right_idx = insert_idx
            if abs(snapshot_times[right_idx] - query_time) < abs(
                snapshot_times[left_idx] - query_time
            ):
                best_idx = right_idx
            else:
                best_idx = left_idx

        stats_row = hot_stats_df.iloc[best_idx]
        actual_time = float(stats_row["snapshot_time"])

        if (idx + 1) % 500 == 0:
            print(
                f"[meltpool] processed {idx + 1}/{len(meltpool_df)} "
                f"(matched snapshot index={best_idx})",
                flush=True,
            )

        if int(stats_row["n_hot_nodes"]) > 0:
            avg_temp = float(stats_row["avg_meltpool_temp"])
            max_temp = float(stats_row["max_hot_temp"])
            min_temp = float(stats_row["min_hot_temp"])
        else:
            avg_temp = float("nan")
            max_temp = float("nan")
            min_temp = float("nan")

        laser_z = float(row["laser_z"])
        layer_id = int(round(laser_z / layer_thickness))
        layer_z_mm = layer_id * layer_thickness

        rows.append(
            {
                "meltpoint_index": int(idx),
                "query_time": query_time,
                "snapshot_time": float(actual_time),
                "laser_x": float(row["laser_x"]),
                "laser_y": float(row["laser_y"]),
                "laser_z": laser_z,
                "layer_id": int(layer_id),
                "layer_z_mm": float(layer_z_mm),
                "laser_state": float(row["laser_state"])
                if "laser_state" in row.index
                else 1.0,
                "power_q_in": float(row["power_q_in"])
                if "power_q_in" in row.index
                else float("nan"),
                "n_hot_nodes": int(stats_row["n_hot_nodes"]),
                "avg_meltpool_temp": avg_temp,
                "min_hot_temp": min_temp,
                "max_hot_temp": max_temp,
                "method": "global_hot_nodes_legacy",
            }
        )

    return pd.DataFrame(rows)


def _build_local_result_row(
    idx: int,
    row: pd.Series,
    query_time: float,
    actual_time: float,
    laser_x: float,
    laser_y: float,
    laser_z: float,
    top_layer_id: int,
    top_layer_z_mm: float,
    method_name: str,
    n_top_layer_nodes_active: int,
    n_window_nodes: int,
    n_window_nodes_unique: int,
    n_interp_circle_points: int,
    avg_temp: float,
    min_temp: float,
    max_temp: float,
) -> Dict[str, Any]:
    return {
        "meltpoint_index": int(idx),
        "query_time": query_time,
        "snapshot_time": float(actual_time),
        "laser_x": laser_x,
        "laser_y": laser_y,
        "laser_z": laser_z,
        "layer_id": top_layer_id,
        "layer_z_mm": float(top_layer_z_mm),
        "top_layer_id": top_layer_id,
        "top_layer_z_mm": float(top_layer_z_mm),
        "laser_state": float(row["laser_state"]) if "laser_state" in row.index else 1.0,
        "power_q_in": float(row["power_q_in"])
        if "power_q_in" in row.index
        else float("nan"),
        "n_top_layer_nodes_active": n_top_layer_nodes_active,
        "n_window_nodes": n_window_nodes,
        "n_window_nodes_unique": n_window_nodes_unique,
        "n_interp_circle_points": n_interp_circle_points,
        "avg_meltpool_temp": avg_temp,
        "min_hot_temp": min_temp,
        "max_hot_temp": max_temp,
        "method": method_name,
    }


def compute_average_meltpool_temperature_local_interpolated(
    meltpool_df: pd.DataFrame,
    temp_loader: TemperatureSnapshotLoader,
    layer_lookup: Dict[float, Dict[str, np.ndarray]],
    layer_thickness: float,
    window_half_size_mm: float,
    interp_grid_step_mm: float,
    scan_radius_mm: float,
    interp_method: str,
    rbf_function: str,
    idw_power: float,
    local_search_radius_mm: float,
) -> pd.DataFrame:
    n_rows = int(len(meltpool_df))
    if n_rows == 0:
        return pd.DataFrame()

    layer_thickness = float(layer_thickness)
    window_half_size_mm = float(window_half_size_mm)
    interp_grid_step_mm = float(interp_grid_step_mm)
    scan_radius_mm = float(scan_radius_mm)
    search_radius_mm = float(local_search_radius_mm)
    if search_radius_mm <= 0.0:
        search_radius_mm = max(math.sqrt(2.0) * window_half_size_mm, scan_radius_mm)

    query_times = meltpool_df["time"].to_numpy(dtype=np.float64)
    laser_x_arr = meltpool_df["laser_x"].to_numpy(dtype=np.float64)
    laser_y_arr = meltpool_df["laser_y"].to_numpy(dtype=np.float64)
    laser_z_arr = meltpool_df["laser_z"].to_numpy(dtype=np.float64)
    top_layer_z_arr = (
        meltpool_df["top_layer_z_mm"].to_numpy(dtype=np.float64)
        if "top_layer_z_mm" in meltpool_df.columns
        else np.rint(laser_z_arr / layer_thickness) * layer_thickness
    )
    top_layer_id_arr = (
        meltpool_df["top_layer_id"].to_numpy(dtype=np.int64)
        if "top_layer_id" in meltpool_df.columns
        else np.rint(top_layer_z_arr / layer_thickness).astype(np.int64)
    )
    snapshot_alignment = _align_snapshot_queries(
        temp_loader=temp_loader,
        query_times=query_times,
        label="meltpool-local-time-align",
    )
    snapshot_refs = snapshot_alignment["snapshot_refs"]

    grouped_indices: Dict[Tuple[float, Tuple[int, int]], List[int]] = {}
    for idx, (top_layer_z_mm, snapshot_ref) in enumerate(
        zip(top_layer_z_arr.tolist(), snapshot_refs)
    ):
        grouped_indices.setdefault(
            (float(round(top_layer_z_mm, COORD_DECIMALS)), tuple(snapshot_ref)), []
        ).append(idx)

    circle_offsets = _get_circle_offsets(
        scan_radius_mm=scan_radius_mm, interp_grid_step_mm=interp_grid_step_mm
    )
    method_name = (
        "weighted_local_top_layer" if interp_method == "idw" else "rbf_local_top_layer"
    )
    result_rows: List[Dict[str, Any] | None] = [None] * n_rows

    for group_idx, ((layer_key, snapshot_ref), indices) in enumerate(
        grouped_indices.items(), start=1
    ):
        idx_arr = np.asarray(indices, dtype=np.int64)
        layer_data = layer_lookup.get(float(layer_key))
        temp_snapshot, actual_time = temp_loader.get_snapshot_by_ref(
            batch_idx=int(snapshot_ref[0]),
            time_idx=int(snapshot_ref[1]),
        )

        if (group_idx % 10) == 0 or group_idx == len(grouped_indices):
            print(
                f"[meltpool-local] groups {group_idx}/{len(grouped_indices)} "
                f"(layer_z={layer_key:.3f}, snapshot={actual_time:.6f}, n_points={len(idx_arr)})",
                flush=True,
            )

        if layer_data is None:
            for idx in idx_arr.tolist():
                row = meltpool_df.iloc[int(idx)]
                result_rows[int(idx)] = _build_local_result_row(
                    idx=int(idx),
                    row=row,
                    query_time=float(query_times[idx]),
                    actual_time=float(actual_time),
                    laser_x=float(laser_x_arr[idx]),
                    laser_y=float(laser_y_arr[idx]),
                    laser_z=float(laser_z_arr[idx]),
                    top_layer_id=int(top_layer_id_arr[idx]),
                    top_layer_z_mm=float(top_layer_z_arr[idx]),
                    method_name=method_name,
                    n_top_layer_nodes_active=0,
                    n_window_nodes=0,
                    n_window_nodes_unique=0,
                    n_interp_circle_points=0,
                    avg_temp=float("nan"),
                    min_temp=float("nan"),
                    max_temp=float("nan"),
                )
            continue

        birth_time = layer_data["birth_time"]
        active_mask = birth_time <= float(actual_time) + 1e-9
        n_top_layer_nodes_active = int(np.count_nonzero(active_mask))
        if n_top_layer_nodes_active == 0:
            for idx in idx_arr.tolist():
                row = meltpool_df.iloc[int(idx)]
                result_rows[int(idx)] = _build_local_result_row(
                    idx=int(idx),
                    row=row,
                    query_time=float(query_times[idx]),
                    actual_time=float(actual_time),
                    laser_x=float(laser_x_arr[idx]),
                    laser_y=float(laser_y_arr[idx]),
                    laser_z=float(laser_z_arr[idx]),
                    top_layer_id=int(top_layer_id_arr[idx]),
                    top_layer_z_mm=float(top_layer_z_arr[idx]),
                    method_name=method_name,
                    n_top_layer_nodes_active=n_top_layer_nodes_active,
                    n_window_nodes=0,
                    n_window_nodes_unique=0,
                    n_interp_circle_points=0,
                    avg_temp=float("nan"),
                    min_temp=float("nan"),
                    max_temp=float("nan"),
                )
            continue

        layer_xy = np.asarray(layer_data["xy"], dtype=np.float64)
        layer_tree = layer_data.get("tree")
        query_xy = np.column_stack([laser_x_arr[idx_arr], laser_y_arr[idx_arr]]).astype(
            np.float64
        )
        candidate_lists = (
            layer_tree.query_ball_point(query_xy, r=search_radius_mm)
            if layer_tree is not None
            else [[] for _ in idx_arr]
        )

        for local_pos, idx in enumerate(idx_arr.tolist()):
            row = meltpool_df.iloc[int(idx)]
            candidates = np.asarray(candidate_lists[local_pos], dtype=np.int64)
            if candidates.size > 0:
                candidates = candidates[active_mask[candidates]]
                if candidates.size > 0:
                    dx = np.abs(layer_xy[candidates, 0] - float(laser_x_arr[idx]))
                    dy = np.abs(layer_xy[candidates, 1] - float(laser_y_arr[idx]))
                    candidates = candidates[
                        (dx <= window_half_size_mm + 1e-9)
                        & (dy <= window_half_size_mm + 1e-9)
                    ]

            n_window_nodes = int(candidates.size)
            if n_window_nodes == 0:
                result_rows[int(idx)] = _build_local_result_row(
                    idx=int(idx),
                    row=row,
                    query_time=float(query_times[idx]),
                    actual_time=float(actual_time),
                    laser_x=float(laser_x_arr[idx]),
                    laser_y=float(laser_y_arr[idx]),
                    laser_z=float(laser_z_arr[idx]),
                    top_layer_id=int(top_layer_id_arr[idx]),
                    top_layer_z_mm=float(top_layer_z_arr[idx]),
                    method_name=method_name,
                    n_top_layer_nodes_active=n_top_layer_nodes_active,
                    n_window_nodes=0,
                    n_window_nodes_unique=0,
                    n_interp_circle_points=0,
                    avg_temp=float("nan"),
                    min_temp=float("nan"),
                    max_temp=float("nan"),
                )
                continue

            sample_xy = layer_xy[candidates]
            sample_temp = temp_snapshot[layer_data["batch_node_id"][candidates]].astype(
                np.float64
            )
            sample_xy, sample_temp = _deduplicate_xy_temperature(sample_xy, sample_temp)
            n_window_nodes_unique = int(sample_xy.shape[0])

            if interp_method == "rbf":
                avg_temp, min_temp, max_temp, n_interp_circle_points = (
                    _compute_rbf_circle_average(
                        laser_x=float(laser_x_arr[idx]),
                        laser_y=float(laser_y_arr[idx]),
                        sample_xy=sample_xy,
                        sample_temp=sample_temp,
                        window_half_size_mm=window_half_size_mm,
                        interp_grid_step_mm=interp_grid_step_mm,
                        scan_radius_mm=scan_radius_mm,
                        rbf_function=rbf_function,
                    )
                )
            else:
                avg_temp, min_temp, max_temp, n_interp_circle_points = (
                    _compute_weighted_circle_average(
                        laser_x=float(laser_x_arr[idx]),
                        laser_y=float(laser_y_arr[idx]),
                        sample_xy=sample_xy,
                        sample_temp=sample_temp,
                        circle_offsets=circle_offsets,
                        idw_power=float(idw_power),
                    )
                )

            result_rows[int(idx)] = _build_local_result_row(
                idx=int(idx),
                row=row,
                query_time=float(query_times[idx]),
                actual_time=float(actual_time),
                laser_x=float(laser_x_arr[idx]),
                laser_y=float(laser_y_arr[idx]),
                laser_z=float(laser_z_arr[idx]),
                top_layer_id=int(top_layer_id_arr[idx]),
                top_layer_z_mm=float(top_layer_z_arr[idx]),
                method_name=method_name,
                n_top_layer_nodes_active=n_top_layer_nodes_active,
                n_window_nodes=n_window_nodes,
                n_window_nodes_unique=n_window_nodes_unique,
                n_interp_circle_points=n_interp_circle_points,
                avg_temp=avg_temp,
                min_temp=min_temp,
                max_temp=max_temp,
            )

    return pd.DataFrame([row for row in result_rows if row is not None])


def compute_average_meltpool_temperature_rbf_local(
    meltpool_df: pd.DataFrame,
    temp_loader: TemperatureSnapshotLoader,
    layer_lookup: Dict[float, Dict[str, np.ndarray]],
    layer_thickness: float,
    window_half_size_mm: float,
    interp_grid_step_mm: float,
    scan_radius_mm: float,
    rbf_function: str,
) -> pd.DataFrame:
    return compute_average_meltpool_temperature_local_interpolated(
        meltpool_df=meltpool_df,
        temp_loader=temp_loader,
        layer_lookup=layer_lookup,
        layer_thickness=layer_thickness,
        window_half_size_mm=window_half_size_mm,
        interp_grid_step_mm=interp_grid_step_mm,
        scan_radius_mm=scan_radius_mm,
        interp_method="rbf",
        rbf_function=rbf_function,
        idw_power=2.0,
        local_search_radius_mm=0.0,
    )


def compute_average_meltpool_temperature_weighted_local(
    meltpool_df: pd.DataFrame,
    temp_loader: TemperatureSnapshotLoader,
    layer_lookup: Dict[float, Dict[str, np.ndarray]],
    layer_thickness: float,
    window_half_size_mm: float,
    interp_grid_step_mm: float,
    scan_radius_mm: float,
    idw_power: float,
    local_search_radius_mm: float,
) -> pd.DataFrame:
    return compute_average_meltpool_temperature_local_interpolated(
        meltpool_df=meltpool_df,
        temp_loader=temp_loader,
        layer_lookup=layer_lookup,
        layer_thickness=layer_thickness,
        window_half_size_mm=window_half_size_mm,
        interp_grid_step_mm=interp_grid_step_mm,
        scan_radius_mm=scan_radius_mm,
        interp_method="idw",
        rbf_function="thin_plate",
        idw_power=idw_power,
        local_search_radius_mm=local_search_radius_mm,
    )


def plot_layer_scatter(
    layer_df: pd.DataFrame,
    output_path: Path,
    threshold: float,
    vmin: float,
    vmax: float,
    boundary_segments: np.ndarray | None = None,
    toolpath_df: pd.DataFrame | None = None,
    plot_min_x: float | None = None,
    plot_max_x: float | None = None,
    plot_min_y: float | None = None,
    plot_max_y: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7), dpi=180)

    x = layer_df["laser_x"].to_numpy(dtype=float)
    y = layer_df["laser_y"].to_numpy(dtype=float)
    avg_temp = layer_df["avg_meltpool_temp"].to_numpy(dtype=float)

    toolpath_groups = draw_toolpath_segments(
        ax=ax,
        toolpath_df=toolpath_df if toolpath_df is not None else layer_df,
        solid_color="#b8b8b8",
        dashed_color="#b8b8b8",
        solid_linewidth=0.9,
        dashed_linewidth=0.9,
        solid_alpha=0.8,
        dashed_alpha=0.5,
        zorder=1.0,
        show_markers=False,
    )
    if boundary_segments is not None and len(boundary_segments) > 0:
        for segment in boundary_segments:
            ax.plot(
                segment[:, 0],
                segment[:, 1],
                color="black",
                linewidth=1.1,
                alpha=0.9,
                zorder=1.5,
            )

    sc = ax.scatter(
        x,
        y,
        c=avg_temp,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        s=18,
        edgecolors="none",
        zorder=2,
    )

    start_xy = (
        toolpath_groups["start_xy"]
        if len(toolpath_groups["start_xy"])
        else np.asarray([[x[0], y[0]]], dtype=np.float64)
    )
    end_xy = (
        toolpath_groups["end_xy"]
        if len(toolpath_groups["end_xy"])
        else np.asarray([[x[-1], y[-1]]], dtype=np.float64)
    )
    ax.scatter(
        [float(start_xy[0, 0])],
        [float(start_xy[0, 1])],
        c="#1a7f37",
        s=60,
        marker="o",
        label="start",
        zorder=3,
    )
    ax.scatter(
        [float(end_xy[0, 0])],
        [float(end_xy[0, 1])],
        c="#b42318",
        s=70,
        marker="x",
        label="end",
        zorder=3,
    )

    ax.set_aspect("equal", adjustable="box")
    if plot_min_x is not None and plot_max_x is not None:
        ax.set_xlim(float(plot_min_x), float(plot_max_x))
    if plot_min_y is not None and plot_max_y is not None:
        ax.set_ylim(float(plot_min_y), float(plot_max_y))
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    method_name = (
        str(layer_df["method"].iloc[0])
        if "method" in layer_df.columns
        else "global_hot_nodes_legacy"
    )
    if method_name == "rbf_local_top_layer":
        title_line_2 = "Average meltpool temperature (top-layer local RBF)"
    elif method_name == "weighted_local_top_layer":
        title_line_2 = "Average meltpool temperature (top-layer local IDW)"
    elif method_name == "threshold_gaussian_hotspot":
        title_line_2 = "Average meltpool temperature (snapshot hot nodes + Gaussian)"
    else:
        title_line_2 = f"Average meltpool temperature (> {threshold:.0f} K)"
    ax.set_title(
        f"Layer {int(layer_df['layer_id'].iloc[0]):03d} | z = {float(layer_df['layer_z_mm'].iloc[0]):.3f} mm\n"
        f"{title_line_2}"
    )
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best")

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Average meltpool temperature (K)")

    time_min = float(layer_df["query_time"].min())
    time_max = float(layer_df["query_time"].max())
    finite_avg = avg_temp[np.isfinite(avg_temp)]
    layer_temp_min = float(np.min(finite_avg)) if finite_avg.size else float("nan")
    layer_temp_max = float(np.max(finite_avg)) if finite_avg.size else float("nan")
    if method_name in {"rbf_local_top_layer", "weighted_local_top_layer"}:
        mean_window_nodes = (
            float(
                pd.to_numeric(layer_df["n_window_nodes_unique"], errors="coerce").mean()
            )
            if "n_window_nodes_unique" in layer_df.columns
            else float("nan")
        )
        note = (
            f"n_points = {len(layer_df)}\n"
            f"time = [{time_min:.3f}, {time_max:.3f}] s\n"
            f"mean unique local nodes = {mean_window_nodes:.1f}\n"
            "definition = mean(interpolated T in scan radius)\n"
            f"color scale = [{vmin:.0f}, {vmax:.0f}] K\n"
            f"layer range = [{layer_temp_min:.1f}, {layer_temp_max:.1f}] K"
        )
    elif method_name == "threshold_gaussian_hotspot":
        mean_hot_nodes = (
            float(pd.to_numeric(layer_df["n_hot_nodes"], errors="coerce").mean())
            if "n_hot_nodes" in layer_df.columns
            else float("nan")
        )
        mean_snapshot_hot_nodes = (
            float(
                pd.to_numeric(layer_df["n_snapshot_hot_nodes"], errors="coerce").mean()
            )
            if "n_snapshot_hot_nodes" in layer_df.columns
            else float("nan")
        )
        note = (
            f"n_points = {len(layer_df)}\n"
            f"time = [{time_min:.3f}, {time_max:.3f}] s\n"
            f"mean selected hot nodes = {mean_hot_nodes:.1f}\n"
            f"mean snapshot hot nodes = {mean_snapshot_hot_nodes:.1f}\n"
            f"color scale = [{vmin:.0f}, {vmax:.0f}] K\n"
            f"layer range = [{layer_temp_min:.1f}, {layer_temp_max:.1f}] K"
        )
    else:
        hot_ratio = (
            float((layer_df["n_hot_nodes"] > 0).mean()) if len(layer_df) else 0.0
        )
        note = (
            f"n_points = {len(layer_df)}\n"
            f"time = [{time_min:.3f}, {time_max:.3f}] s\n"
            f"hot-node ratio = {hot_ratio:.2%}\n"
            f"color scale = [{vmin:.0f}, {vmax:.0f}] K\n"
            f"layer range = [{layer_temp_min:.1f}, {layer_temp_max:.1f}] K"
        )
    ax.text(
        0.99,
        0.01,
        note,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.92, edgecolor="0.7"),
    )

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def export_visualizations(
    results_df: pd.DataFrame,
    output_dir: Path,
    threshold: float,
    boundary_segments_by_layer: Dict[float, np.ndarray] | None = None,
    toolpath_by_layer_id: Dict[int, pd.DataFrame] | None = None,
    colorbar_vmin: float | None = None,
    colorbar_vmax: float | None = None,
    plot_min_x: float | None = None,
    plot_max_x: float | None = None,
    plot_min_y: float | None = None,
    plot_max_y: float | None = None,
) -> pd.DataFrame:
    vis_dir = output_dir / "per_layer_visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    valid_avg = results_df["avg_meltpool_temp"].to_numpy(dtype=float)
    valid_avg = valid_avg[np.isfinite(valid_avg)]
    method_series = (
        results_df["method"]
        if "method" in results_df.columns
        else pd.Series(dtype=object)
    )
    method_name = (
        str(method_series.dropna().iloc[0])
        if len(method_series.dropna())
        else "global_hot_nodes_legacy"
    )
    if colorbar_vmin is None:
        if (
            method_name in {"rbf_local_top_layer", "weighted_local_top_layer"}
            and valid_avg.size
        ):
            vmin = float(np.min(valid_avg))
        else:
            vmin = float(threshold)
    else:
        vmin = float(colorbar_vmin)
    vmax = float(np.max(valid_avg)) if valid_avg.size else float(vmin + 1.0)
    if colorbar_vmax is not None:
        vmax = float(colorbar_vmax)
    vmax = max(vmax, vmin + 1.0)

    vis_rows: List[Dict[str, Any]] = []
    for layer_z, layer_df in results_df.groupby("layer_z_mm", sort=True):
        layer_df = layer_df.sort_values("query_time").reset_index(drop=True)
        layer_id = int(layer_df["layer_id"].iloc[0])
        out_path = vis_dir / f"layer_{layer_id:03d}_z_{float(layer_z):.3f}.png"
        boundary_segments = (
            None
            if boundary_segments_by_layer is None
            else boundary_segments_by_layer.get(float(round(layer_z, 6)))
        )
        plot_layer_scatter(
            layer_df=layer_df,
            output_path=out_path,
            threshold=threshold,
            vmin=vmin,
            vmax=vmax,
            boundary_segments=boundary_segments,
            toolpath_df=None
            if toolpath_by_layer_id is None
            else toolpath_by_layer_id.get(int(layer_id)),
            plot_min_x=plot_min_x,
            plot_max_x=plot_max_x,
            plot_min_y=plot_min_y,
            plot_max_y=plot_max_y,
        )
        vis_rows.append(
            {
                "layer_id": layer_id,
                "layer_z_mm": float(layer_z),
                "n_points": int(len(layer_df)),
                "time_min": float(layer_df["query_time"].min()),
                "time_max": float(layer_df["query_time"].max()),
                "has_boundary_segments": bool(
                    boundary_segments is not None and len(boundary_segments) > 0
                ),
                "png_path": str(out_path),
            }
        )

    vis_df = pd.DataFrame(vis_rows)
    vis_df.to_csv(output_dir / "visualization_manifest.csv", index=False)
    return vis_df


def export_power_q_in_curve(meltpool_df: pd.DataFrame, output_dir: Path) -> Path | None:
    if "power_q_in" not in meltpool_df.columns or "time" not in meltpool_df.columns:
        return None

    curve_path = output_dir / "power_q_in_vs_time.png"
    time_arr = meltpool_df["time"].to_numpy(dtype=float)
    power_arr = meltpool_df["power_q_in"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=180)
    ax.plot(time_arr, power_arr, color="#0a6c74", linewidth=1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("power_q_in (W)")
    ax.set_title("power_q_in vs time")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(float(time_arr.min()), float(time_arr.max()))

    note = (
        f"n = {len(time_arr)}\n"
        f"min = {float(np.min(power_arr)):.2f} W\n"
        f"max = {float(np.max(power_arr)):.2f} W"
    )
    ax.text(
        0.99,
        0.03,
        note,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.92, edgecolor="0.7"),
    )
    plt.tight_layout()
    fig.savefig(curve_path)
    plt.close(fig)
    return curve_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="按激光时刻计算平均熔池温度并逐层可视化"
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="案例目录，内部应包含 meltpool_metrics*.csv 和 temp_temp_batches/",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录")
    parser.add_argument(
        "--method",
        type=str,
        default="threshold_gaussian_hotspot",
        choices=[
            "threshold_gaussian_hotspot",
            "weighted_local_top_layer",
            "rbf_local_top_layer",
            "global_hot_nodes_legacy",
        ],
        help="平均熔池温度计算方法",
    )
    parser.add_argument(
        "--temperature-threshold",
        type=float,
        default=1400.0,
        help="熔池平均温度的阈值，默认 1400 K",
    )
    parser.add_argument(
        "--laser-state-threshold",
        type=float,
        default=0.5,
        help="只保留 laser_state 大于该值的激光点",
    )
    parser.add_argument(
        "--layer-thickness", type=float, default=0.5, help="层厚，默认 0.5 mm"
    )
    parser.add_argument(
        "--max-points", type=int, default=0, help="仅调试用，限制参与统计的激光点数量"
    )
    parser.add_argument(
        "--colorbar-vmin", type=float, default=None, help="可选，逐层图颜色条下限"
    )
    parser.add_argument(
        "--colorbar-vmax", type=float, default=None, help="可选，逐层图颜色条上限"
    )
    parser.add_argument(
        "--window-half-size-mm",
        type=float,
        default=3.0,
        help="RBF/IDW 局部方法里以激光点为中心的局部窗口半宽",
    )
    parser.add_argument(
        "--interp-grid-step-mm",
        type=float,
        default=0.2,
        help="RBF/IDW 局部方法里的细网格步长",
    )
    parser.add_argument(
        "--scan-radius-mm",
        type=float,
        default=0.9,
        help="RBF/IDW 局部方法里平均温度的扫描半径",
    )
    parser.add_argument(
        "--rbf-function",
        type=str,
        default="thin_plate",
        help="scipy.interpolate.Rbf 的核函数名",
    )
    parser.add_argument(
        "--idw-power",
        type=float,
        default=2.0,
        help="weighted_local_top_layer 方法里的 IDW 次方",
    )
    parser.add_argument(
        "--local-search-radius-mm",
        type=float,
        default=0.0,
        help="局部搜索半径；0 表示自动按窗口推断",
    )
    parser.add_argument(
        "--hot-radius-mm",
        type=float,
        default=4.0,
        help="threshold_gaussian_hotspot 方法里热节点到激光点的最大 3D 距离",
    )
    parser.add_argument(
        "--gaussian-sigma-mm",
        type=float,
        default=2.0,
        help="threshold_gaussian_hotspot 方法里的高斯权重 sigma",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="只导出结果 CSV/summary，不生成逐层图和功率曲线",
    )
    parser.add_argument(
        "--plot-min-x", type=float, default=None, help="逐层图 X 轴下限"
    )
    parser.add_argument(
        "--plot-max-x", type=float, default=None, help="逐层图 X 轴上限"
    )
    parser.add_argument(
        "--plot-min-y", type=float, default=None, help="逐层图 Y 轴下限"
    )
    parser.add_argument(
        "--plot-max-y", type=float, default=None, help="逐层图 Y 轴上限"
    )
    args = parser.parse_args()

    case_dir = args.case_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    meltpool_df = load_meltpool_dataframe(
        case_dir=case_dir, laser_state_threshold=float(args.laser_state_threshold)
    )
    meltpool_df = attach_top_layer_tracking(
        meltpool_df=meltpool_df, layer_thickness=float(args.layer_thickness)
    )
    if int(args.max_points) > 0:
        meltpool_df = (
            meltpool_df.iloc[: int(args.max_points)].copy().reset_index(drop=True)
        )
    if bool(args.skip_plots):
        boundary_segments_by_layer = None
        toolpath_by_layer_id = None
    else:
        full_toolpath_df = attach_top_layer_tracking(
            meltpool_df=load_full_meltpool_dataframe(case_dir=case_dir),
            layer_thickness=float(args.layer_thickness),
        )
        boundary_segments_by_layer = build_layer_boundary_segments(
            case_dir=case_dir, min_node_z=0.0
        )
        toolpath_by_layer_id = {
            int(layer_id): layer_rows.sort_values("time").reset_index(drop=True)
            for layer_id, layer_rows in full_toolpath_df.groupby(
                "top_layer_id", sort=True
            )
        }

    if args.method == "global_hot_nodes_legacy":
        batch_dir = case_dir / "temp_temp_batches"
        hot_stats_df = precompute_hot_stats_from_batches(
            batch_dir=batch_dir, threshold=float(args.temperature_threshold)
        )
        hot_stats_df.to_csv(output_dir / "snapshot_hot_stats.csv", index=False)
        results_df = compute_average_meltpool_temperature_global_hot_nodes(
            meltpool_df=meltpool_df,
            hot_stats_df=hot_stats_df,
            threshold=float(args.temperature_threshold),
            layer_thickness=float(args.layer_thickness),
        )
    elif args.method == "rbf_local_top_layer":
        nodes_df, layer_lookup = build_layer_node_lookup(
            case_dir=case_dir, min_node_z=0.0
        )
        temp_loader = TemperatureSnapshotLoader(
            temp_batch_dir=case_dir / "temp_temp_batches",
            n_nodes=len(nodes_df),
        )
        results_df = compute_average_meltpool_temperature_rbf_local(
            meltpool_df=meltpool_df,
            temp_loader=temp_loader,
            layer_lookup=layer_lookup,
            layer_thickness=float(args.layer_thickness),
            window_half_size_mm=float(args.window_half_size_mm),
            interp_grid_step_mm=float(args.interp_grid_step_mm),
            scan_radius_mm=float(args.scan_radius_mm),
            rbf_function=str(args.rbf_function),
        )
    elif args.method == "threshold_gaussian_hotspot":
        nodes_df, _ = build_layer_node_lookup(case_dir=case_dir, min_node_z=0.0)
        temp_loader = TemperatureSnapshotLoader(
            temp_batch_dir=case_dir / "temp_temp_batches",
            n_nodes=len(nodes_df),
        )
        results_df = compute_average_meltpool_temperature_threshold_gaussian_hotspot(
            meltpool_df=meltpool_df,
            temp_loader=temp_loader,
            nodes_df=nodes_df,
            layer_thickness=float(args.layer_thickness),
            temperature_threshold=float(args.temperature_threshold),
            hot_radius_mm=float(args.hot_radius_mm),
            gaussian_sigma_mm=float(args.gaussian_sigma_mm),
        )
    else:
        nodes_df, layer_lookup = build_layer_node_lookup(
            case_dir=case_dir, min_node_z=0.0
        )
        temp_loader = TemperatureSnapshotLoader(
            temp_batch_dir=case_dir / "temp_temp_batches",
            n_nodes=len(nodes_df),
        )
        results_df = compute_average_meltpool_temperature_weighted_local(
            meltpool_df=meltpool_df,
            temp_loader=temp_loader,
            layer_lookup=layer_lookup,
            layer_thickness=float(args.layer_thickness),
            window_half_size_mm=float(args.window_half_size_mm),
            interp_grid_step_mm=float(args.interp_grid_step_mm),
            scan_radius_mm=float(args.scan_radius_mm),
            idw_power=float(args.idw_power),
            local_search_radius_mm=float(args.local_search_radius_mm),
        )
    results_csv = output_dir / "meltpool_average_temperature.csv"
    results_df.to_csv(results_csv, index=False)

    if bool(args.skip_plots):
        vis_df = pd.DataFrame(
            columns=[
                "layer_id",
                "layer_z_mm",
                "n_points",
                "time_min",
                "time_max",
                "has_boundary_segments",
                "png_path",
            ]
        )
        vis_df.to_csv(output_dir / "visualization_manifest.csv", index=False)
        power_curve_path = None
    else:
        vis_df = export_visualizations(
            results_df=results_df,
            output_dir=output_dir,
            threshold=float(args.temperature_threshold),
            boundary_segments_by_layer=boundary_segments_by_layer,
            toolpath_by_layer_id=toolpath_by_layer_id,
            colorbar_vmin=args.colorbar_vmin,
            colorbar_vmax=args.colorbar_vmax,
            plot_min_x=args.plot_min_x,
            plot_max_x=args.plot_max_x,
            plot_min_y=args.plot_min_y,
            plot_max_y=args.plot_max_y,
        )
        power_curve_path = export_power_q_in_curve(
            meltpool_df=meltpool_df, output_dir=output_dir
        )

    summary = {
        "case_name": case_dir.name,
        "case_dir": str(case_dir),
        "method": str(args.method),
        "temperature_threshold": float(args.temperature_threshold),
        "laser_state_threshold": float(args.laser_state_threshold),
        "layer_thickness": float(args.layer_thickness),
        "window_half_size_mm": float(args.window_half_size_mm),
        "interp_grid_step_mm": float(args.interp_grid_step_mm),
        "scan_radius_mm": float(args.scan_radius_mm),
        "rbf_function": str(args.rbf_function),
        "idw_power": float(args.idw_power),
        "local_search_radius_mm": float(args.local_search_radius_mm),
        "hot_radius_mm": float(args.hot_radius_mm),
        "gaussian_sigma_mm": float(args.gaussian_sigma_mm),
        "n_meltpool_points": int(len(results_df)),
        "n_layers": int(results_df["layer_id"].nunique()),
        "results_csv": str(results_csv),
        "visualization_manifest_csv": str(output_dir / "visualization_manifest.csv"),
        "power_q_in_curve_png": None
        if power_curve_path is None
        else str(power_curve_path),
        "skip_plots": bool(args.skip_plots),
        "colorbar_vmin": None
        if args.colorbar_vmin is None
        else float(args.colorbar_vmin),
        "colorbar_vmax": None
        if args.colorbar_vmax is None
        else float(args.colorbar_vmax),
        "plot_min_x": None if args.plot_min_x is None else float(args.plot_min_x),
        "plot_max_x": None if args.plot_max_x is None else float(args.plot_max_x),
        "plot_min_y": None if args.plot_min_y is None else float(args.plot_min_y),
        "plot_max_y": None if args.plot_max_y is None else float(args.plot_max_y),
        "avg_meltpool_temp_min": float(
            np.nanmin(results_df["avg_meltpool_temp"].to_numpy(dtype=float))
        )
        if len(results_df)
        else float("nan"),
        "avg_meltpool_temp_max": float(
            np.nanmax(results_df["avg_meltpool_temp"].to_numpy(dtype=float))
        )
        if len(results_df)
        else float("nan"),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"已写出结果 CSV: {results_csv}")
    print(f"已写出逐层图目录: {output_dir / 'per_layer_visualizations'}")
    print(f"已写出可视化索引: {output_dir / 'visualization_manifest.csv'}")


if __name__ == "__main__":
    main()
