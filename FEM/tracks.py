from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd


def read_crs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["time_s", "x", "y", "z", "laser"],
        engine="python",
    )
    for col in ["time_s", "x", "y", "z", "laser"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["time_s", "x", "y", "z", "laser"]).copy()
    df["laser"] = df["laser"].astype(int)
    return df.sort_values("time_s").reset_index(drop=True)


def _axial_angle_diff(theta: np.ndarray, reference: float) -> np.ndarray:
    diff = np.abs(np.arctan2(np.sin(theta - reference), np.cos(theta - reference)))
    return np.minimum(diff, np.pi - diff)


def _dominant_axial_angle(theta: np.ndarray, weight: np.ndarray) -> float:
    sin2 = np.sum(weight * np.sin(2.0 * theta))
    cos2 = np.sum(weight * np.cos(2.0 * theta))
    return 0.5 * float(np.arctan2(sin2, cos2))


def _estimate_line_group_tolerance(rho: np.ndarray) -> float:
    vals = np.sort(np.unique(np.round(np.asarray(rho, dtype=np.float64), 6)))
    if vals.size <= 1:
        return 1e-3
    diffs = np.diff(vals)
    diffs = diffs[diffs > 1e-6]
    if diffs.size == 0:
        return 1e-3
    return max(float(np.median(diffs)) * 0.25, 1e-3)


def _assign_hatch_track_ids_within_layer(layer_df: pd.DataFrame) -> pd.DataFrame:
    out = layer_df.copy().reset_index(drop=True)
    if out.empty:
        return out

    theta = np.arctan2(
        out["dy"].to_numpy(dtype=np.float64), out["dx"].to_numpy(dtype=np.float64)
    )
    weight = out["length_mm"].to_numpy(dtype=np.float64)

    hatch_mask = out["kind"].astype(str).to_numpy() == "hatch"
    if np.any(hatch_mask):
        hatch_theta = theta[hatch_mask]
        hatch_weight = weight[hatch_mask]
        hatch_angle = _dominant_axial_angle(hatch_theta, hatch_weight)
    else:
        hatch_angle = _dominant_axial_angle(theta, weight)

    normal = np.asarray(
        [-math.sin(hatch_angle), math.cos(hatch_angle)], dtype=np.float64
    )
    mids = np.column_stack(
        [
            0.5
            * (
                out["x1"].to_numpy(dtype=np.float64)
                + out["x2"].to_numpy(dtype=np.float64)
            ),
            0.5
            * (
                out["y1"].to_numpy(dtype=np.float64)
                + out["y2"].to_numpy(dtype=np.float64)
            ),
        ]
    )
    rho = mids @ normal
    out["line_rho"] = rho
    out["track_id"] = -1

    hatch_df = out.loc[hatch_mask, ["segment_order", "line_rho"]].copy()
    if hatch_df.empty:
        return out

    tol = _estimate_line_group_tolerance(
        hatch_df["line_rho"].to_numpy(dtype=np.float64)
    )
    hatch_df = hatch_df.sort_values("line_rho").reset_index()

    line_group_ids = np.full(len(hatch_df), -1, dtype=np.int64)
    current_group = 0
    current_center = float(hatch_df.loc[0, "line_rho"])
    line_group_ids[0] = current_group
    for i in range(1, len(hatch_df)):
        value = float(hatch_df.loc[i, "line_rho"])
        if abs(value - current_center) <= tol:
            line_group_ids[i] = current_group
            current_center = 0.5 * (current_center + value)
        else:
            current_group += 1
            line_group_ids[i] = current_group
            current_center = value
    hatch_df["line_group_id"] = line_group_ids

    first_order = (
        hatch_df.groupby("line_group_id", as_index=False)["segment_order"]
        .min()
        .sort_values("segment_order")
        .reset_index(drop=True)
    )
    ordered_groups = {
        int(row.line_group_id): idx
        for idx, row in enumerate(first_order.itertuples(index=False))
    }
    hatch_df["track_id"] = hatch_df["line_group_id"].map(ordered_groups).astype(int)

    out.loc[hatch_df["index"].to_numpy(dtype=np.int64), "track_id"] = hatch_df[
        "track_id"
    ].to_numpy(dtype=np.int64)
    return out


def build_active_segment_table_from_crs(
    crs_df: pd.DataFrame,
    layer_thickness_mm: float = 0.5,
    hatch_angle_tolerance_deg: float = 25.0,
) -> pd.DataFrame:
    if len(crs_df) < 2:
        raise ValueError("CRS has fewer than 2 waypoints")

    rows = []
    values = crs_df[["time_s", "x", "y", "z", "laser"]].to_numpy(dtype=np.float64)
    for i in range(len(values) - 1):
        t1, x1, y1, z1, _laser1 = values[i]
        t2, x2, y2, z2, laser2 = values[i + 1]
        if int(round(laser2)) != 1:
            continue
        if not np.isclose(z1, z2, atol=1e-6):
            continue
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length <= 1e-9:
            continue
        layer_id = int(round(float(z2) / float(layer_thickness_mm)))
        rows.append(
            {
                "active_segment_id": len(rows),
                "segment_order": int(i),
                "layer_id": layer_id,
                "x1": float(x1),
                "y1": float(y1),
                "z1": float(z1),
                "x2": float(x2),
                "y2": float(y2),
                "z2": float(z2),
                "t1": float(t1),
                "t2": float(t2),
                "dx": dx,
                "dy": dy,
                "length_mm": length,
                "theta": float(np.arctan2(dy, dx)),
            }
        )

    active = pd.DataFrame(rows)
    if active.empty:
        raise ValueError("No laser-on same-layer CRS segments found")

    classified = []
    tol = np.deg2rad(float(hatch_angle_tolerance_deg))
    for _layer_id, g in active.groupby("layer_id", sort=True):
        theta = g["theta"].to_numpy(dtype=np.float64)
        weight = g["length_mm"].to_numpy(dtype=np.float64)
        dominant = _dominant_axial_angle(theta, weight)
        diff = _axial_angle_diff(theta, dominant)
        gg = g.copy()
        gg["angle_to_hatch_rad"] = diff
        gg["kind"] = np.where(diff <= tol, "hatch", "connector")
        gg["is_hatch"] = (gg["kind"] == "hatch").astype(int)
        gg["is_connector"] = (gg["kind"] == "connector").astype(int)
        classified.append(_assign_hatch_track_ids_within_layer(gg))

    return (
        pd.concat(classified, ignore_index=True)
        .sort_values("segment_order")
        .reset_index(drop=True)
    )


def assign_continuous_part_ids(
    seg_df: pd.DataFrame,
    xy_tol_mm: float = 1e-6,
) -> pd.DataFrame:
    out = (
        seg_df.copy().sort_values(["layer_id", "segment_order"]).reset_index(drop=True)
    )
    out["continuous_part_id"] = -1
    out["continuous_part_local_order"] = -1

    for layer_id, g in out.groupby("layer_id", sort=True):
        layer_idx = g.index.to_numpy(dtype=np.int64)
        g_sorted = g.sort_values("segment_order").reset_index(drop=True)
        prev_end = None
        prev_segment_order = None
        current_part = -1
        local_order = 0

        for local_i, row in enumerate(g_sorted.itertuples(index=False)):
            start_xy = np.asarray([float(row.x1), float(row.y1)], dtype=np.float64)
            end_xy = np.asarray([float(row.x2), float(row.y2)], dtype=np.float64)
            segment_order = int(row.segment_order)

            is_continuous = False
            if prev_end is not None and prev_segment_order is not None:
                same_endpoint = float(np.linalg.norm(start_xy - prev_end)) <= float(
                    xy_tol_mm
                )
                consecutive_order = segment_order == (prev_segment_order + 1)
                is_continuous = same_endpoint and consecutive_order

            if not is_continuous:
                current_part += 1
                local_order = 0

            src_idx = int(layer_idx[local_i])
            out.at[src_idx, "continuous_part_id"] = int(current_part)
            out.at[src_idx, "continuous_part_local_order"] = int(local_order)

            prev_end = end_xy
            prev_segment_order = segment_order
            local_order += 1

    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize hatch track ids from a case CRS file"
    )
    parser.add_argument(
        "--case-name",
        type=str,
        default=None,
        help="Optional case name for output naming",
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="Case directory containing a CRS file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for CSV and PNG outputs",
    )
    parser.add_argument(
        "--layer-thickness-mm",
        type=float,
        default=0.5,
        help="Layer thickness used to infer layer ids",
    )
    parser.add_argument(
        "--figsize-scale", type=float, default=1.0, help="Scale factor for figure size"
    )
    return parser


def first_existing(case_dir: Path, candidates: list[str]) -> Path:
    for rel in candidates:
        path = case_dir / rel
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{case_dir} missing CRS file from candidates: {candidates}"
    )


def color_for_track(track_id: int, n_tracks: int) -> Tuple[float, float, float, float]:
    cmap = plt.get_cmap("tab20" if n_tracks <= 20 else "gist_ncar")
    if n_tracks <= 1:
        return cmap(0.0)
    return cmap(float(track_id % max(n_tracks, 1)) / float(max(n_tracks - 1, 1)))


def compute_layer_bounds(
    layer_df: pd.DataFrame, margin_mm: float = 1.0
) -> Tuple[float, float, float, float]:
    xs = np.concatenate(
        [
            layer_df["x1"].to_numpy(dtype=np.float64),
            layer_df["x2"].to_numpy(dtype=np.float64),
        ]
    )
    ys = np.concatenate(
        [
            layer_df["y1"].to_numpy(dtype=np.float64),
            layer_df["y2"].to_numpy(dtype=np.float64),
        ]
    )
    return (
        float(xs.min()) - margin_mm,
        float(xs.max()) + margin_mm,
        float(ys.min()) - margin_mm,
        float(ys.max()) + margin_mm,
    )


def plot_one_layer(
    layer_df: pd.DataFrame, out_path: Path, title: str, figsize_scale: float = 1.0
) -> None:
    hatch_df = layer_df[layer_df["track_id"].astype(int) >= 0].copy()
    connector_df = layer_df[layer_df["track_id"].astype(int) < 0].copy()
    n_tracks = int(hatch_df["track_id"].nunique()) if not hatch_df.empty else 0

    fig, ax = plt.subplots(
        figsize=(7.0 * figsize_scale, 6.0 * figsize_scale), constrained_layout=True
    )

    if not connector_df.empty:
        connector_segments = np.stack(
            [
                connector_df[["x1", "y1"]].to_numpy(dtype=np.float64),
                connector_df[["x2", "y2"]].to_numpy(dtype=np.float64),
            ],
            axis=1,
        )
        ax.add_collection(
            LineCollection(
                connector_segments,
                colors="#b0b0b0",
                linewidths=0.9,
                linestyles="dashed",
                alpha=0.7,
                zorder=1,
            )
        )

    for track_id, g in hatch_df.groupby("track_id", sort=True):
        color = color_for_track(int(track_id), max(n_tracks, 1))
        segments = np.stack(
            [
                g[["x1", "y1"]].to_numpy(dtype=np.float64),
                g[["x2", "y2"]].to_numpy(dtype=np.float64),
            ],
            axis=1,
        )
        ax.add_collection(
            LineCollection(
                segments,
                colors=[color],
                linewidths=2.4,
                linestyles="solid",
                alpha=0.95,
                zorder=2,
            )
        )

        mid_x = 0.5 * (
            g["x1"].to_numpy(dtype=np.float64) + g["x2"].to_numpy(dtype=np.float64)
        )
        mid_y = 0.5 * (
            g["y1"].to_numpy(dtype=np.float64) + g["y2"].to_numpy(dtype=np.float64)
        )
        label_idx = int(len(g) // 2)
        ax.text(
            float(mid_x[label_idx]),
            float(mid_y[label_idx]),
            str(int(track_id)),
            fontsize=7,
            ha="center",
            va="center",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
            zorder=3,
        )

    x_min, x_max, y_min, y_max = compute_layer_bounds(layer_df)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    ax.grid(False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_one_layer_continuous_parts(
    layer_df: pd.DataFrame,
    out_path: Path,
    title: str,
    figsize_scale: float = 1.0,
) -> None:
    part_df = layer_df[layer_df["continuous_part_id"].astype(int) >= 0].copy()
    n_parts = int(part_df["continuous_part_id"].nunique()) if not part_df.empty else 0

    fig, ax = plt.subplots(
        figsize=(7.0 * figsize_scale, 6.0 * figsize_scale), constrained_layout=True
    )

    for part_id, g in part_df.groupby("continuous_part_id", sort=True):
        color = color_for_track(int(part_id), max(n_parts, 1))
        segments = np.stack(
            [
                g[["x1", "y1"]].to_numpy(dtype=np.float64),
                g[["x2", "y2"]].to_numpy(dtype=np.float64),
            ],
            axis=1,
        )
        ax.add_collection(
            LineCollection(
                segments,
                colors=[color],
                linewidths=2.4,
                linestyles="solid",
                alpha=0.97,
                zorder=2,
            )
        )

        g_ordered = g.sort_values("continuous_part_local_order").reset_index(drop=True)
        label_idx = int(len(g_ordered) // 2)
        label_x = 0.5 * float(
            g_ordered.loc[label_idx, "x1"] + g_ordered.loc[label_idx, "x2"]
        )
        label_y = 0.5 * float(
            g_ordered.loc[label_idx, "y1"] + g_ordered.loc[label_idx, "y2"]
        )
        ax.text(
            label_x,
            label_y,
            str(int(part_id)),
            fontsize=7,
            ha="center",
            va="center",
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
            zorder=3,
        )

    x_min, x_max, y_min, y_max = compute_layer_bounds(layer_df)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    ax.grid(False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_contact_sheet(
    seg_df: pd.DataFrame, out_path: Path, figsize_scale: float = 1.0
) -> None:
    layers = sorted(int(v) for v in seg_df["layer_id"].unique().tolist())
    n = len(layers)
    ncols = min(3, max(1, n))
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.0 * ncols * figsize_scale, 4.4 * nrows * figsize_scale),
        constrained_layout=True,
        squeeze=False,
    )

    for idx, layer_id in enumerate(layers):
        ax = axes[idx // ncols][idx % ncols]
        layer_df = seg_df[seg_df["layer_id"] == layer_id].copy()
        hatch_df = layer_df[layer_df["track_id"].astype(int) >= 0].copy()
        connector_df = layer_df[layer_df["track_id"].astype(int) < 0].copy()
        n_tracks = int(hatch_df["track_id"].nunique()) if not hatch_df.empty else 0

        if not connector_df.empty:
            connector_segments = np.stack(
                [
                    connector_df[["x1", "y1"]].to_numpy(dtype=np.float64),
                    connector_df[["x2", "y2"]].to_numpy(dtype=np.float64),
                ],
                axis=1,
            )
            ax.add_collection(
                LineCollection(
                    connector_segments,
                    colors="#c8c8c8",
                    linewidths=0.7,
                    linestyles="dashed",
                    alpha=0.6,
                    zorder=1,
                )
            )

        for track_id, g in hatch_df.groupby("track_id", sort=True):
            color = color_for_track(int(track_id), max(n_tracks, 1))
            segments = np.stack(
                [
                    g[["x1", "y1"]].to_numpy(dtype=np.float64),
                    g[["x2", "y2"]].to_numpy(dtype=np.float64),
                ],
                axis=1,
            )
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=[color],
                    linewidths=1.7,
                    alpha=0.95,
                    zorder=2,
                )
            )

        x_min, x_max, y_min, y_max = compute_layer_bounds(layer_df)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"layer {layer_id} | tracks={n_tracks}", fontsize=10)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_continuous_part_contact_sheet(
    seg_df: pd.DataFrame, out_path: Path, figsize_scale: float = 1.0
) -> None:
    layers = sorted(int(v) for v in seg_df["layer_id"].unique().tolist())
    n = len(layers)
    ncols = min(3, max(1, n))
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.0 * ncols * figsize_scale, 4.4 * nrows * figsize_scale),
        constrained_layout=True,
        squeeze=False,
    )

    for idx, layer_id in enumerate(layers):
        ax = axes[idx // ncols][idx % ncols]
        layer_df = seg_df[seg_df["layer_id"] == layer_id].copy()
        part_df = layer_df[layer_df["continuous_part_id"].astype(int) >= 0].copy()
        n_parts = (
            int(part_df["continuous_part_id"].nunique()) if not part_df.empty else 0
        )

        for part_id, g in part_df.groupby("continuous_part_id", sort=True):
            color = color_for_track(int(part_id), max(n_parts, 1))
            segments = np.stack(
                [
                    g[["x1", "y1"]].to_numpy(dtype=np.float64),
                    g[["x2", "y2"]].to_numpy(dtype=np.float64),
                ],
                axis=1,
            )
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=[color],
                    linewidths=1.7,
                    alpha=0.97,
                    zorder=2,
                )
            )

        x_min, x_max, y_min, y_max = compute_layer_bounds(layer_df)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"layer {layer_id} | continuous parts={n_parts}", fontsize=10)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    case_dir = args.case_dir.resolve()
    case_name = str(args.case_name).strip() if args.case_name else case_dir.name
    output_dir = args.output_dir.resolve()
    crs_path = first_existing(
        case_dir,
        ["toolpath_equalized_first10.crs", "toolpath.crs", "toolpath/toolpath.crs"],
    )

    crs_df = read_crs(crs_path)
    seg_df = build_active_segment_table_from_crs(
        crs_df=crs_df,
        layer_thickness_mm=float(args.layer_thickness_mm),
    ).copy()
    seg_df = assign_continuous_part_ids(seg_df)

    seg_df["mid_x"] = 0.5 * (
        seg_df["x1"].to_numpy(dtype=np.float64)
        + seg_df["x2"].to_numpy(dtype=np.float64)
    )
    seg_df["mid_y"] = 0.5 * (
        seg_df["y1"].to_numpy(dtype=np.float64)
        + seg_df["y2"].to_numpy(dtype=np.float64)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    seg_df.to_csv(
        output_dir / f"{case_name}_active_segments_with_track_id.csv", index=False
    )

    layer_rows = []
    continuous_layer_rows = []
    for layer_id, layer_df in seg_df.groupby("layer_id", sort=True):
        hatch_df = layer_df[layer_df["track_id"].astype(int) >= 0].copy()
        part_df = layer_df[layer_df["continuous_part_id"].astype(int) >= 0].copy()
        layer_rows.append(
            {
                "layer_id": int(layer_id),
                "n_active_segments": int(len(layer_df)),
                "n_hatch_segments": int(len(hatch_df)),
                "n_connector_segments": int(len(layer_df) - len(hatch_df)),
                "n_tracks": int(hatch_df["track_id"].nunique())
                if not hatch_df.empty
                else 0,
                "track_ids": ",".join(
                    str(int(v)) for v in sorted(hatch_df["track_id"].unique().tolist())
                )
                if not hatch_df.empty
                else "",
            }
        )
        continuous_layer_rows.append(
            {
                "layer_id": int(layer_id),
                "n_active_segments": int(len(layer_df)),
                "n_continuous_parts": int(part_df["continuous_part_id"].nunique())
                if not part_df.empty
                else 0,
                "continuous_part_ids": ",".join(
                    str(int(v))
                    for v in sorted(part_df["continuous_part_id"].unique().tolist())
                )
                if not part_df.empty
                else "",
            }
        )
        plot_one_layer(
            layer_df=layer_df,
            out_path=output_dir
            / "per_layer_track_id_plots"
            / f"layer_{int(layer_id):03d}_track_ids.png",
            title=f"Case 401 layer {int(layer_id)} track ids",
            figsize_scale=float(args.figsize_scale),
        )
        plot_one_layer_continuous_parts(
            layer_df=layer_df,
            out_path=output_dir
            / "per_layer_continuous_part_plots"
            / f"layer_{int(layer_id):03d}_continuous_parts.png",
            title=f"Case 401 layer {int(layer_id)} continuous parts",
            figsize_scale=float(args.figsize_scale),
        )

    pd.DataFrame(layer_rows).to_csv(
        output_dir / f"{case_name}_track_id_summary.csv", index=False
    )
    pd.DataFrame(continuous_layer_rows).to_csv(
        output_dir / f"{case_name}_continuous_part_summary.csv", index=False
    )
    plot_contact_sheet(
        seg_df,
        output_dir / f"{case_name}_track_id_contact_sheet.png",
        figsize_scale=float(args.figsize_scale),
    )
    plot_continuous_part_contact_sheet(
        seg_df,
        output_dir / f"{case_name}_continuous_part_contact_sheet.png",
        figsize_scale=float(args.figsize_scale),
    )

    print(
        {
            "case_dir": str(case_dir),
            "crs_path": str(crs_path),
            "output_dir": str(output_dir),
            "n_layers": int(seg_df["layer_id"].nunique()),
            "n_active_segments": int(len(seg_df)),
        }
    )


if __name__ == "__main__":
    main()
