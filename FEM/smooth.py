from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


from tracks import (
    first_existing,
    assign_continuous_part_ids,
    build_active_segment_table_from_crs,
    read_crs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smooth meltpool temperature within continuous parts for one FEM5 case"
    )
    parser.add_argument(
        "--case-name",
        type=str,
        default=None,
        help="Optional case name for output naming",
    )
    parser.add_argument(
        "--case-dir", type=Path, required=True, help="Case directory containing CRS"
    )
    parser.add_argument(
        "--meltpool-csv",
        type=Path,
        required=True,
        help="meltpool_average_temperature.csv path",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory"
    )
    parser.add_argument("--layer-thickness-mm", type=float, default=0.5)
    parser.add_argument("--contour-boundary-threshold-mm", type=float, default=1.2)
    parser.add_argument("--contour-window-mm", type=float, default=3.0)
    parser.add_argument("--hatch-window-mm", type=float, default=5.0)
    parser.add_argument("--polyorder", type=int, default=2)
    parser.add_argument("--min-points-contour", type=int, default=5)
    parser.add_argument("--min-points-hatch", type=int, default=7)
    parser.add_argument("--spike-window-points", type=int, default=5)
    parser.add_argument("--spike-z-threshold", type=float, default=3.0)
    parser.add_argument("--plot-vmin", type=float, default=1200.0)
    parser.add_argument("--plot-vmax", type=float, default=2200.0)
    return parser


def read_meltpool_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = [
        "meltpoint_index",
        "query_time",
        "laser_x",
        "laser_y",
        "layer_id",
        "avg_meltpool_temp",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    out = df.copy()
    if "laser_state" in out:
        out = out[pd.to_numeric(out.laser_state, errors="coerce") > 0.5].copy()
    for col in required + ["laser_z", "layer_z_mm", "power_q_in"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(
        subset=["query_time", "laser_x", "laser_y", "layer_id", "avg_meltpool_temp"]
    ).copy()
    out["layer_id"] = out["layer_id"].astype(int)
    return out.sort_values(["layer_id", "query_time", "meltpoint_index"]).reset_index(
        drop=True
    )


def assign_points_to_segments(points: pd.DataFrame, segs: pd.DataFrame) -> pd.DataFrame:
    px = points["laser_x"].to_numpy(dtype=np.float64)
    py = points["laser_y"].to_numpy(dtype=np.float64)
    best_dist2 = np.full(len(points), np.inf, dtype=np.float64)
    best_u = np.zeros(len(points), dtype=np.float64)
    best_idx = np.full(len(points), -1, dtype=np.int64)

    seg_records = segs.reset_index(drop=True)
    for idx, seg in enumerate(seg_records.itertuples(index=False)):
        vx = float(seg.dx)
        vy = float(seg.dy)
        denom = max(vx * vx + vy * vy, 1e-24)
        u = ((px - float(seg.x1)) * vx + (py - float(seg.y1)) * vy) / denom
        u_clip = np.clip(u, 0.0, 1.0)
        cx = float(seg.x1) + u_clip * vx
        cy = float(seg.y1) + u_clip * vy
        dist2 = (px - cx) ** 2 + (py - cy) ** 2
        update = dist2 < best_dist2
        best_dist2[update] = dist2[update]
        best_u[update] = u_clip[update]
        best_idx[update] = idx

    if np.any(best_idx < 0):
        raise ValueError("Some points could not be assigned to any segment")

    meta = seg_records.iloc[best_idx].reset_index(drop=True)
    out = points.reset_index(drop=True).copy()
    out["assigned_active_segment_id"] = meta["active_segment_id"].to_numpy(
        dtype=np.int64
    )
    out["assigned_segment_order"] = meta["segment_order"].to_numpy(dtype=np.int64)
    out["assigned_segment_kind"] = meta["kind"].astype(str).to_numpy()
    out["assigned_x1"] = meta["x1"].to_numpy(dtype=np.float64)
    out["assigned_y1"] = meta["y1"].to_numpy(dtype=np.float64)
    out["assigned_x2"] = meta["x2"].to_numpy(dtype=np.float64)
    out["assigned_y2"] = meta["y2"].to_numpy(dtype=np.float64)
    out["track_id"] = meta["track_id"].to_numpy(dtype=np.int64)
    out["continuous_part_id"] = meta["continuous_part_id"].to_numpy(dtype=np.int64)
    out["u_in_segment"] = best_u.astype(np.float64)
    out["segment_assignment_distance_mm"] = np.sqrt(best_dist2).astype(np.float64)
    return out


def compute_part_offsets(seg_df: pd.DataFrame) -> Dict[Tuple[int, int, int], float]:
    offsets: Dict[Tuple[int, int, int], float] = {}
    for (layer_id, part_id), g in seg_df.groupby(
        ["layer_id", "continuous_part_id"], sort=True
    ):
        running = 0.0
        for row in g.sort_values("segment_order").itertuples(index=False):
            offsets[(int(layer_id), int(part_id), int(row.active_segment_id))] = float(
                running
            )
            running += float(row.length_mm)
    return offsets


def bbox_boundary_distance(
    x: np.ndarray, y: np.ndarray, bounds: Tuple[float, float, float, float]
) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    dist = np.minimum.reduce([x - xmin, xmax - x, y - ymin, ymax - y])
    return np.maximum(dist, 0.0).astype(np.float64)


def compute_layer_bounds(
    seg_df: pd.DataFrame,
) -> Dict[int, Tuple[float, float, float, float]]:
    out: Dict[int, Tuple[float, float, float, float]] = {}
    for layer_id, g in seg_df.groupby("layer_id", sort=True):
        xs = np.concatenate(
            [g["x1"].to_numpy(dtype=np.float64), g["x2"].to_numpy(dtype=np.float64)]
        )
        ys = np.concatenate(
            [g["y1"].to_numpy(dtype=np.float64), g["y2"].to_numpy(dtype=np.float64)]
        )
        out[int(layer_id)] = (
            float(xs.min()),
            float(xs.max()),
            float(ys.min()),
            float(ys.max()),
        )
    return out


def rolling_median_spike_filter(
    values: np.ndarray, window_points: int, z_threshold: float
) -> np.ndarray:
    n = len(values)
    if n < 3:
        return values.copy()
    window_points = max(3, int(window_points))
    if window_points % 2 == 0:
        window_points += 1
    half = window_points // 2
    out = values.astype(np.float64).copy()
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        window = values[lo:hi]
        med = float(np.median(window))
        mad = float(np.median(np.abs(window - med)))
        sigma = max(1.4826 * mad, 1.0)
        if abs(float(values[i]) - med) > float(z_threshold) * sigma:
            out[i] = med
    return out


def compute_window_points(
    s_values: np.ndarray, window_mm: float, min_points: int, polyorder: int
) -> int:
    if len(s_values) < max(min_points, polyorder + 3):
        return 0
    diffs = np.diff(np.sort(np.unique(np.round(s_values.astype(np.float64), 6))))
    diffs = diffs[diffs > 1e-9]
    median_ds = float(np.median(diffs)) if diffs.size else float("nan")
    if not np.isfinite(median_ds) or median_ds <= 1e-9:
        target = int(min_points)
    else:
        target = int(round(float(window_mm) / median_ds)) + 1
    target = max(int(min_points), int(polyorder) + 3, target)
    if target % 2 == 0:
        target += 1
    if target > len(s_values):
        target = len(s_values) if len(s_values) % 2 == 1 else len(s_values) - 1
    if target < max(int(min_points), int(polyorder) + 3):
        return 0
    return int(target)


def smooth_one_part(
    part_df: pd.DataFrame,
    part_type: str,
    contour_window_mm: float,
    hatch_window_mm: float,
    polyorder: int,
    min_points_contour: int,
    min_points_hatch: int,
    spike_window_points: int,
    spike_z_threshold: float,
) -> Tuple[np.ndarray, Dict[str, float | int | str]]:
    ordered = part_df.sort_values(
        ["s_along_part_mm", "query_time", "meltpoint_index"]
    ).reset_index(drop=True)
    raw = ordered["avg_meltpool_temp"].to_numpy(dtype=np.float64)
    s_values = ordered["s_along_part_mm"].to_numpy(dtype=np.float64)

    filtered = rolling_median_spike_filter(
        raw,
        window_points=int(spike_window_points),
        z_threshold=float(spike_z_threshold),
    )
    if part_type == "contour_like":
        window_mm = float(contour_window_mm)
        min_points = int(min_points_contour)
    else:
        window_mm = float(hatch_window_mm)
        min_points = int(min_points_hatch)

    window_points = compute_window_points(
        s_values, window_mm=window_mm, min_points=min_points, polyorder=int(polyorder)
    )
    if window_points <= 0 or len(raw) < window_points:
        return filtered, {
            "part_type": part_type,
            "window_points": 0,
            "window_mm_target": window_mm,
            "polyorder": int(polyorder),
            "smoothed": "no",
        }

    smoothed = savgol_filter(
        filtered,
        window_length=int(window_points),
        polyorder=int(polyorder),
        mode="interp",
    )
    return smoothed.astype(np.float64), {
        "part_type": part_type,
        "window_points": int(window_points),
        "window_mm_target": window_mm,
        "polyorder": int(polyorder),
        "smoothed": "yes",
    }


def smooth_series_with_same_rule(
    ordered_s: np.ndarray,
    ordered_values: np.ndarray,
    part_type: str,
    contour_window_mm: float,
    hatch_window_mm: float,
    polyorder: int,
    min_points_contour: int,
    min_points_hatch: int,
    spike_window_points: int,
    spike_z_threshold: float,
) -> np.ndarray:
    filtered = rolling_median_spike_filter(
        ordered_values,
        window_points=int(spike_window_points),
        z_threshold=float(spike_z_threshold),
    )
    if part_type == "contour_like":
        window_mm = float(contour_window_mm)
        min_points = int(min_points_contour)
    else:
        window_mm = float(hatch_window_mm)
        min_points = int(min_points_hatch)

    window_points = compute_window_points(
        ordered_s,
        window_mm=window_mm,
        min_points=min_points,
        polyorder=int(polyorder),
    )
    if window_points <= 0 or len(ordered_values) < window_points:
        return filtered.astype(np.float64)
    return savgol_filter(
        filtered,
        window_length=int(window_points),
        polyorder=int(polyorder),
        mode="interp",
    ).astype(np.float64)


def plot_layer_spatial(
    layer_df: pd.DataFrame,
    out_path: Path,
    vmin: float,
    vmax: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), constrained_layout=True)
    fields = [("avg_meltpool_temp", "Raw"), ("avg_meltpool_temp_smooth", "Smoothed")]
    for ax, (field, title) in zip(axes, fields):
        sc = ax.scatter(
            layer_df["laser_x"].to_numpy(dtype=np.float64),
            layer_df["laser_y"].to_numpy(dtype=np.float64),
            c=layer_df[field].to_numpy(dtype=np.float64),
            s=18,
            cmap="inferno",
            vmin=float(vmin),
            vmax=float(vmax),
            linewidths=0,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_layer_smooth_only(
    layer_df: pd.DataFrame,
    out_path: Path,
    vmin: float,
    vmax: float,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    sc = ax.scatter(
        layer_df["laser_x"].to_numpy(dtype=np.float64),
        layer_df["laser_y"].to_numpy(dtype=np.float64),
        c=layer_df["avg_meltpool_temp_smooth"].to_numpy(dtype=np.float64),
        s=18,
        cmap="inferno",
        vmin=float(vmin),
        vmax=float(vmax),
        linewidths=0,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Smoothed avg meltpool temp")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_layer_curves(layer_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8), constrained_layout=True)
    for part_id, g in layer_df.groupby("continuous_part_id", sort=True):
        ordered = g.sort_values("s_along_part_mm")
        s = ordered["s_along_part_mm"].to_numpy(dtype=np.float64)
        raw = ordered["avg_meltpool_temp"].to_numpy(dtype=np.float64)
        smooth = ordered["avg_meltpool_temp_smooth"].to_numpy(dtype=np.float64)
        color = (
            "#b42318"
            if str(ordered["part_type"].iloc[0]) == "contour_like"
            else "#175cd3"
        )
        ax.plot(s, raw, color=color, alpha=0.18, linewidth=1.0)
        ax.plot(s, smooth, color=color, alpha=0.95, linewidth=1.6)
    ax.set_xlabel("s along continuous part (mm)")
    ax.set_ylabel("avg meltpool temp (K)")
    ax.set_title("Raw faint, smoothed bold; red=contour_like, blue=hatch_like")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    case_dir = args.case_dir.resolve()
    case_name = str(args.case_name).strip() if args.case_name else case_dir.name
    meltpool_csv = args.meltpool_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    crs_path = first_existing(
        case_dir,
        ["toolpath_equalized_first10.crs", "toolpath.crs", "toolpath/toolpath.crs"],
    )
    crs_df = read_crs(crs_path)
    seg_df = build_active_segment_table_from_crs(
        crs_df, layer_thickness_mm=float(args.layer_thickness_mm)
    ).copy()
    seg_df = assign_continuous_part_ids(seg_df)
    layer_bounds = compute_layer_bounds(seg_df)

    melt_df = read_meltpool_csv(meltpool_csv)
    assigned_layers = []
    for layer_id, layer_points in melt_df.groupby("layer_id", sort=True):
        layer_segments = seg_df[seg_df["layer_id"] == int(layer_id)].copy()
        if layer_segments.empty:
            continue
        assigned = assign_points_to_segments(layer_points.copy(), layer_segments)
        bounds = layer_bounds[int(layer_id)]
        assigned["boundary_distance_mm"] = bbox_boundary_distance(
            assigned["laser_x"].to_numpy(dtype=np.float64),
            assigned["laser_y"].to_numpy(dtype=np.float64),
            bounds,
        )
        assigned_layers.append(assigned)
    assigned_df = pd.concat(assigned_layers, ignore_index=True)

    offsets = compute_part_offsets(seg_df)
    assigned_df["part_segment_offset_mm"] = [
        offsets[(int(layer_id), int(part_id), int(seg_id))]
        for layer_id, part_id, seg_id in zip(
            assigned_df["layer_id"].tolist(),
            assigned_df["continuous_part_id"].tolist(),
            assigned_df["assigned_active_segment_id"].tolist(),
        )
    ]
    seg_lengths = seg_df.set_index("active_segment_id")["length_mm"].to_dict()
    assigned_df["assigned_segment_length_mm"] = (
        assigned_df["assigned_active_segment_id"].map(seg_lengths).astype(float)
    )
    assigned_df["s_along_part_mm"] = assigned_df["part_segment_offset_mm"].astype(
        float
    ) + assigned_df["u_in_segment"].astype(float) * assigned_df[
        "assigned_segment_length_mm"
    ].astype(float)

    part_summary_rows = []
    smooth_values = np.full(len(assigned_df), np.nan, dtype=np.float64)
    qin_smooth_values = np.full(len(assigned_df), np.nan, dtype=np.float64)
    part_type_map: Dict[Tuple[int, int], str] = {}

    for (layer_id, part_id), g in assigned_df.groupby(
        ["layer_id", "continuous_part_id"], sort=True
    ):
        median_boundary = float(
            np.median(g["boundary_distance_mm"].to_numpy(dtype=np.float64))
        )
        p75_boundary = float(
            np.quantile(g["boundary_distance_mm"].to_numpy(dtype=np.float64), 0.75)
        )
        part_type = (
            "contour_like"
            if (
                median_boundary <= float(args.contour_boundary_threshold_mm)
                or p75_boundary <= float(args.contour_boundary_threshold_mm) * 1.2
            )
            else "hatch_like"
        )
        part_type_map[(int(layer_id), int(part_id))] = part_type

        smoothed, meta = smooth_one_part(
            part_df=g,
            part_type=part_type,
            contour_window_mm=float(args.contour_window_mm),
            hatch_window_mm=float(args.hatch_window_mm),
            polyorder=int(args.polyorder),
            min_points_contour=int(args.min_points_contour),
            min_points_hatch=int(args.min_points_hatch),
            spike_window_points=int(args.spike_window_points),
            spike_z_threshold=float(args.spike_z_threshold),
        )
        ordered_idx = g.sort_values(
            ["s_along_part_mm", "query_time", "meltpoint_index"]
        ).index.to_numpy(dtype=np.int64)
        smooth_values[ordered_idx] = smoothed
        ordered_g = g.sort_values(
            ["s_along_part_mm", "query_time", "meltpoint_index"]
        ).reset_index(drop=True)
        if "power_q_in" in ordered_g.columns:
            qin_raw = ordered_g["power_q_in"].to_numpy(dtype=np.float64)
            qin_smoothed = smooth_series_with_same_rule(
                ordered_s=ordered_g["s_along_part_mm"].to_numpy(dtype=np.float64),
                ordered_values=qin_raw,
                part_type=part_type,
                contour_window_mm=float(args.contour_window_mm),
                hatch_window_mm=float(args.hatch_window_mm),
                polyorder=int(args.polyorder),
                min_points_contour=int(args.min_points_contour),
                min_points_hatch=int(args.min_points_hatch),
                spike_window_points=int(args.spike_window_points),
                spike_z_threshold=float(args.spike_z_threshold),
            )
            qin_smooth_values[ordered_idx] = qin_smoothed

        raw = g["avg_meltpool_temp"].to_numpy(dtype=np.float64)
        part_summary_rows.append(
            {
                "layer_id": int(layer_id),
                "continuous_part_id": int(part_id),
                "part_type": part_type,
                "n_points": int(len(g)),
                "length_mm": float(
                    g["s_along_part_mm"].max() - g["s_along_part_mm"].min()
                )
                if len(g) > 1
                else 0.0,
                "median_boundary_distance_mm": median_boundary,
                "p75_boundary_distance_mm": p75_boundary,
                "raw_temp_min": float(np.min(raw)),
                "raw_temp_max": float(np.max(raw)),
                "raw_temp_std": float(np.std(raw)),
                "smooth_temp_std": float(np.std(smoothed)),
                **meta,
            }
        )

    assigned_df["avg_meltpool_temp_smooth"] = smooth_values
    if "power_q_in" in assigned_df.columns:
        assigned_df["power_q_in_smooth"] = qin_smooth_values
    assigned_df["part_type"] = [
        part_type_map[(int(layer_id), int(part_id))]
        for layer_id, part_id in zip(
            assigned_df["layer_id"].tolist(), assigned_df["continuous_part_id"].tolist()
        )
    ]

    assigned_df.to_csv(
        output_dir / f"{case_name}_meltpool_points_smoothed_by_continuous_part.csv",
        index=False,
    )
    pd.DataFrame(part_summary_rows).to_csv(
        output_dir / f"{case_name}_continuous_part_smoothing_summary.csv", index=False
    )

    for layer_id, layer_df in assigned_df.groupby("layer_id", sort=True):
        plot_layer_spatial(
            layer_df=layer_df.sort_values("query_time"),
            out_path=output_dir
            / "per_layer_spatial_raw_vs_smooth"
            / f"layer_{int(layer_id):03d}_raw_vs_smooth.png",
            vmin=float(args.plot_vmin),
            vmax=float(args.plot_vmax),
        )
        plot_layer_smooth_only(
            layer_df=layer_df.sort_values("query_time"),
            out_path=output_dir
            / "per_layer_spatial_smooth_only"
            / f"layer_{int(layer_id):03d}_smooth_only.png",
            vmin=float(args.plot_vmin),
            vmax=float(args.plot_vmax),
        )
        plot_layer_curves(
            layer_df=layer_df,
            out_path=output_dir
            / "per_layer_curves"
            / f"layer_{int(layer_id):03d}_continuous_part_curves.png",
        )

    summary = {
        "case_dir": str(case_dir),
        "meltpool_csv": str(meltpool_csv),
        "crs_path": str(crs_path),
        "output_dir": str(output_dir),
        "n_points": int(len(assigned_df)),
        "n_layers": int(assigned_df["layer_id"].nunique()),
        "n_contour_like_parts": int(
            sum(1 for v in part_type_map.values() if v == "contour_like")
        ),
        "n_hatch_like_parts": int(
            sum(1 for v in part_type_map.values() if v == "hatch_like")
        ),
        "contour_boundary_threshold_mm": float(args.contour_boundary_threshold_mm),
        "contour_window_mm": float(args.contour_window_mm),
        "hatch_window_mm": float(args.hatch_window_mm),
        "polyorder": int(args.polyorder),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
