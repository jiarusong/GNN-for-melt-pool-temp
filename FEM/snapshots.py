"""
按 temp snapshot 的时间轴采样 CRS 激光位置/状态，再计算平均熔池温度。

这个版本和 `temperature.py` 的区别是：
- 旧版本：以 meltpool_metrics 里的 query time 为主轴，再去对齐最近的温度快照
- 新版本：直接以 temp batch 里的 snapshot time 为主轴，再去 CRS 上取激光位置/状态

当前默认复用已有的 top-layer local RBF 平均温度定义：
- 对每个 snapshot time，先在 CRS 上采样 laser x/y/z/state
- 只保留 laser on 的时刻
- 用该时刻最近的温度快照（这里通常就是精确同一时刻）在当前 top layer 上做局部 RBF
- 在 scan radius 圆域内对插值温度求平均
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from snapshot_io import TemperatureSnapshotLoader
from temperature import (
    attach_top_layer_tracking,
    build_layer_boundary_segments,
    build_layer_node_lookup,
    compute_average_meltpool_temperature_rbf_local,
    export_power_q_in_curve,
    export_visualizations,
)


def _load_crs_dataframe(crs_file: Path) -> pd.DataFrame:
    df = pd.read_table(
        crs_file,
        sep=r"\s+",
        header=None,
        names=["time", "x", "y", "z", "state"],
    )
    if df.empty:
        raise ValueError(f"CRS 文件为空: {crs_file}")
    for col in ["time", "x", "y", "z", "state"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["time", "x", "y", "z", "state"]).copy()
    df = df.sort_values("time").reset_index(drop=True)
    if df.empty:
        raise ValueError(f"CRS 文件没有可用数据行: {crs_file}")
    return df


def _sample_crs_at_times(crs_df: pd.DataFrame, query_times: np.ndarray) -> pd.DataFrame:
    query_times = np.asarray(query_times, dtype=np.float64)
    raw_time = crs_df["time"].to_numpy(dtype=np.float64)
    raw_x = crs_df["x"].to_numpy(dtype=np.float64)
    raw_y = crs_df["y"].to_numpy(dtype=np.float64)
    raw_z = crs_df["z"].to_numpy(dtype=np.float64)
    raw_state = crs_df["state"].to_numpy(dtype=np.float64)

    x = np.interp(query_times, raw_time, raw_x)
    y = np.interp(query_times, raw_time, raw_y)
    z = np.interp(query_times, raw_time, raw_z)

    right_idx = np.searchsorted(raw_time, query_times, side="left")
    right_idx = np.clip(right_idx, 0, len(raw_state) - 1)
    state = raw_state[right_idx].astype(np.float64)
    state = state * (query_times <= raw_time[-1])

    return pd.DataFrame(
        {
            "time": query_times.astype(np.float64),
            "laser_x": x.astype(np.float64),
            "laser_y": y.astype(np.float64),
            "laser_z": z.astype(np.float64),
            "laser_state": state.astype(np.float64),
        }
    )


def _load_power_trace_from_rerun_metrics(
    rerun_metrics_csv: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(rerun_metrics_csv)
    if df.empty:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    time_col = None
    for candidate in ["actual_time_s", "query_time_s", "time"]:
        if candidate in df.columns:
            time_col = candidate
            break
    if time_col is None:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    power_col = None
    for candidate in ["rerun_power_q_in_w", "power_q_in", "power"]:
        if candidate in df.columns:
            power_col = candidate
            break
    if power_col is None:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    times = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
    powers = pd.to_numeric(df[power_col], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(times) & np.isfinite(powers)
    times = times[valid]
    powers = powers[valid]
    if times.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    order = np.argsort(times, kind="stable")
    return times[order], powers[order]


def _attach_power_trace(
    sampled_df: pd.DataFrame,
    rerun_metrics_csv: Path | None,
) -> pd.DataFrame:
    out = sampled_df.copy()
    if rerun_metrics_csv is None or not rerun_metrics_csv.exists():
        out["power_q_in"] = np.nan
        return out

    power_times, power_values = _load_power_trace_from_rerun_metrics(rerun_metrics_csv)
    if power_times.size == 0:
        out["power_q_in"] = np.nan
        return out

    out["power_q_in"] = np.interp(
        out["time"].to_numpy(dtype=np.float64),
        power_times.astype(np.float64),
        power_values.astype(np.float64),
    )
    return out


def _discover_default_crs(case_dir: Path) -> Path:
    crs_files = sorted(case_dir.glob("*.crs"))
    if not crs_files:
        raise FileNotFoundError(f"在 {case_dir} 下未找到 .crs 文件")
    return crs_files[0]


def _discover_default_rerun_metrics(rerun_dir: Path | None) -> Path | None:
    if rerun_dir is None:
        return None
    candidates = sorted(rerun_dir.glob("rerun_meltpool_metrics*.csv"))
    if candidates:
        return candidates[0]
    return None


def _build_snapshot_time_meltpool_dataframe(
    case_dir: Path,
    temp_batch_dir: Path,
    crs_file: Path,
    rerun_metrics_csv: Path | None,
    layer_thickness: float,
    laser_state_threshold: float,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    TemperatureSnapshotLoader,
    pd.DataFrame,
    Dict[float, Dict[str, np.ndarray]],
]:
    nodes_df, layer_lookup = build_layer_node_lookup(case_dir=case_dir, min_node_z=0.0)
    temp_loader = TemperatureSnapshotLoader(
        temp_batch_dir=temp_batch_dir, n_nodes=len(nodes_df)
    )
    snapshot_times = np.asarray(temp_loader.global_snapshot_times, dtype=np.float64)

    crs_df = _load_crs_dataframe(crs_file=crs_file)
    sampled_all_df = _sample_crs_at_times(crs_df=crs_df, query_times=snapshot_times)
    sampled_all_df = _attach_power_trace(
        sampled_df=sampled_all_df, rerun_metrics_csv=rerun_metrics_csv
    )
    sampled_all_df = attach_top_layer_tracking(
        meltpool_df=sampled_all_df,
        layer_thickness=float(layer_thickness),
    )

    sampled_on_df = sampled_all_df[
        pd.to_numeric(sampled_all_df["laser_state"], errors="coerce").fillna(0.0)
        > float(laser_state_threshold)
    ].copy()
    sampled_on_df = sampled_on_df.sort_values("time").reset_index(drop=True)
    if sampled_on_df.empty:
        raise ValueError("按 temp snapshot time 采样后，所有点都处于 laser off。")

    return sampled_on_df, sampled_all_df, temp_loader, nodes_df, layer_lookup


def main() -> None:
    parser = argparse.ArgumentParser(
        description="按 temp snapshot time 采样 CRS 并导出平均熔池温度"
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="原始 case 目录，内部应有 node_xyz / .k / .crs",
    )
    parser.add_argument(
        "--temp-batch-dir",
        type=Path,
        required=True,
        help="温度快照目录，例如 rerun_temp_batches/",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录")
    parser.add_argument(
        "--rerun-dir",
        type=Path,
        default=None,
        help="可选，rerun 目录，用于自动发现 rerun_meltpool_metrics*.csv",
    )
    parser.add_argument(
        "--crs-file", type=Path, default=None, help="可选，显式指定 CRS 文件"
    )
    parser.add_argument(
        "--rerun-metrics-csv",
        type=Path,
        default=None,
        help="可选，显式指定 rerun_meltpool_metrics*.csv",
    )
    parser.add_argument(
        "--layer-thickness", type=float, default=0.5, help="层厚，默认 0.5 mm"
    )
    parser.add_argument(
        "--laser-state-threshold",
        type=float,
        default=0.5,
        help="只保留 laser_state 大于该值的 snapshot",
    )
    parser.add_argument(
        "--temperature-threshold",
        type=float,
        default=1400.0,
        help="仅用于逐层图标题/summary 记录",
    )
    parser.add_argument(
        "--window-half-size-mm", type=float, default=3.0, help="局部窗口半宽"
    )
    parser.add_argument(
        "--interp-grid-step-mm", type=float, default=0.2, help="RBF 细网格步长"
    )
    parser.add_argument(
        "--scan-radius-mm", type=float, default=0.9, help="平均温度扫描半径"
    )
    parser.add_argument(
        "--rbf-function",
        type=str,
        default="thin_plate",
        help="scipy.interpolate.Rbf 核函数",
    )
    parser.add_argument(
        "--colorbar-vmin", type=float, default=None, help="逐层图颜色条下限"
    )
    parser.add_argument(
        "--colorbar-vmax", type=float, default=None, help="逐层图颜色条上限"
    )
    parser.add_argument(
        "--skip-plots", action="store_true", help="只导出 CSV 和 summary，不画图"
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
    temp_batch_dir = args.temp_batch_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    crs_file = (
        args.crs_file.resolve()
        if args.crs_file is not None
        else _discover_default_crs(case_dir=case_dir)
    )
    rerun_dir = args.rerun_dir.resolve() if args.rerun_dir is not None else None
    rerun_metrics_csv = (
        args.rerun_metrics_csv.resolve()
        if args.rerun_metrics_csv is not None
        else _discover_default_rerun_metrics(rerun_dir=rerun_dir)
    )

    meltpool_df, sampled_all_df, temp_loader, nodes_df, layer_lookup = (
        _build_snapshot_time_meltpool_dataframe(
            case_dir=case_dir,
            temp_batch_dir=temp_batch_dir,
            crs_file=crs_file,
            rerun_metrics_csv=rerun_metrics_csv,
            layer_thickness=float(args.layer_thickness),
            laser_state_threshold=float(args.laser_state_threshold),
        )
    )

    print(
        f"[snapshot-time] total snapshots={len(sampled_all_df)} laser-on snapshots={len(meltpool_df)} "
        f"time_range=[{float(sampled_all_df['time'].min()):.6f}, {float(sampled_all_df['time'].max()):.6f}]",
        flush=True,
    )
    if rerun_metrics_csv is not None:
        print(f"[snapshot-time] power trace source: {rerun_metrics_csv}", flush=True)
    print(f"[snapshot-time] crs source: {crs_file}", flush=True)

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
    if results_df.empty:
        raise ValueError("未生成任何平均熔池温度结果。")

    results_csv = output_dir / "meltpool_average_temperature.csv"
    results_df.to_csv(results_csv, index=False)

    power_curve_path = None
    vis_df = None
    if not bool(args.skip_plots):
        boundary_segments_by_layer = build_layer_boundary_segments(
            case_dir=case_dir, min_node_z=0.0
        )
        toolpath_by_layer_id: Dict[int, pd.DataFrame] = {}
        for layer_id, layer_df in sampled_all_df.groupby("top_layer_id", sort=True):
            toolpath_by_layer_id[int(layer_id)] = layer_df.sort_values(
                "time"
            ).reset_index(drop=True)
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

    valid_avg = pd.to_numeric(
        results_df["avg_meltpool_temp"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    finite_avg = valid_avg[np.isfinite(valid_avg)]
    summary = {
        "case_dir": str(case_dir),
        "temp_batch_dir": str(temp_batch_dir),
        "output_dir": str(output_dir),
        "crs_file": str(crs_file),
        "rerun_metrics_csv": str(rerun_metrics_csv)
        if rerun_metrics_csv is not None
        else None,
        "method": "rbf_local_top_layer_from_temp_snapshots",
        "time_axis": "temp_snapshot_time",
        "n_total_snapshots": int(len(sampled_all_df)),
        "n_laser_on_snapshots": int(len(meltpool_df)),
        "time_min_s": float(sampled_all_df["time"].min()),
        "time_max_s": float(sampled_all_df["time"].max()),
        "layer_ids": sorted(int(v) for v in pd.unique(results_df["layer_id"])),
        "n_result_rows": int(len(results_df)),
        "avg_temp_min_k": float(np.min(finite_avg)) if finite_avg.size else None,
        "avg_temp_max_k": float(np.max(finite_avg)) if finite_avg.size else None,
        "temperature_threshold_k": float(args.temperature_threshold),
        "layer_thickness_mm": float(args.layer_thickness),
        "window_half_size_mm": float(args.window_half_size_mm),
        "interp_grid_step_mm": float(args.interp_grid_step_mm),
        "scan_radius_mm": float(args.scan_radius_mm),
        "rbf_function": str(args.rbf_function),
        "results_csv": str(results_csv),
        "visualization_manifest_csv": str(output_dir / "visualization_manifest.csv")
        if vis_df is not None
        else None,
        "power_curve_png": str(power_curve_path)
        if power_curve_path is not None
        else None,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[snapshot-time] wrote results to {results_csv}", flush=True)
    print(f"[snapshot-time] wrote summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
