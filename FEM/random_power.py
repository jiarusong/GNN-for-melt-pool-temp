#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a random per-track power curve from CRS active segments. "
            "Turning points are treated as segment switches."
        )
    )
    parser.add_argument(
        "--segments-csv",
        type=Path,
        required=True,
        help="continuous_active_segments CSV",
    )
    parser.add_argument(
        "--output-csv", type=Path, required=True, help="output sampled power CSV"
    )
    parser.add_argument(
        "--output-plot", type=Path, required=True, help="output power plot PNG"
    )
    parser.add_argument(
        "--output-summary", type=Path, required=True, help="output summary JSON"
    )
    parser.add_argument(
        "--dt", type=float, default=0.1, help="sampling interval in seconds"
    )
    parser.add_argument(
        "--power-min", type=float, default=400.0, help="minimum power (W)"
    )
    parser.add_argument(
        "--power-max", type=float, default=600.0, help="maximum power (W)"
    )
    parser.add_argument(
        "--max-delta-per-0p1s",
        type=float,
        default=10.0,
        help="max power change per 0.1 s",
    )
    parser.add_argument("--seed", type=int, default=4017, help="random seed")
    parser.add_argument(
        "--base-power-layer1",
        type=float,
        default=560.0,
        help="baseline for first layer (W)",
    )
    parser.add_argument(
        "--layer-drop-w", type=float, default=30.0, help="baseline drop per layer (W)"
    )
    parser.add_argument(
        "--noise-sigma-w", type=float, default=14.0, help="Gaussian noise sigma (W)"
    )
    parser.add_argument(
        "--start-shock-abs-range",
        type=float,
        nargs=2,
        default=(45.0, 90.0),
        metavar=("MIN", "MAX"),
        help="absolute random shock range at segment starts (W)",
    )
    parser.add_argument(
        "--start-shock-steps", type=int, default=5, help="decay steps at segment start"
    )
    parser.add_argument(
        "--turning-drop-w",
        type=float,
        default=55.0,
        help="power reduction near segment end (W)",
    )
    parser.add_argument(
        "--turning-drop-steps",
        type=int,
        default=4,
        help="number of end steps for turning reduction",
    )
    return parser


def sample_segments(segments_df: pd.DataFrame, dt: float) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for _, seg in segments_df.iterrows():
        t0 = float(seg["time_start_s"])
        t1 = float(seg["time_end_s"])
        duration = max(t1 - t0, 0.0)
        if duration <= 1e-12:
            times = np.asarray([t0], dtype=np.float64)
        else:
            n = int(np.floor(duration / dt)) + 1
            times = t0 + np.arange(n, dtype=np.float64) * float(dt)
            if times[-1] < t1 - 1e-9:
                times = np.concatenate([times, np.asarray([t1], dtype=np.float64)])

        denom = max(duration, 1e-12)
        u = np.clip((times - t0) / denom, 0.0, 1.0)
        x0, y0, z0 = (
            float(seg["x_start_mm"]),
            float(seg["y_start_mm"]),
            float(seg["z_start_mm"]),
        )
        x1, y1, z1 = (
            float(seg["x_end_mm"]),
            float(seg["y_end_mm"]),
            float(seg["z_end_mm"]),
        )
        x = x0 + u * (x1 - x0)
        y = y0 + u * (y1 - y0)
        z = z0 + u * (z1 - z0)

        for i in range(len(times)):
            rows.append(
                {
                    "time_s": float(times[i]),
                    "segment_id": int(seg["segment_id"]),
                    "segment_label": str(seg["segment_label"]),
                    "layer_index": int(seg["layer_index"]),
                    "segment_in_layer": int(seg["segment_in_layer"]),
                    "u_in_segment": float(u[i]),
                    "laser_state": 1.0,
                    "laser_x": float(x[i]),
                    "laser_y": float(y[i]),
                    "laser_z": float(z[i]),
                }
            )
    out = pd.DataFrame(rows)
    out = out.sort_values(["time_s", "segment_id"]).reset_index(drop=True)
    return out


def generate_power_curve(
    sampled_df: pd.DataFrame, args: argparse.Namespace
) -> pd.DataFrame:
    rng = np.random.default_rng(int(args.seed))
    df = sampled_df.copy()

    layers = sorted(df["layer_index"].unique().tolist())
    layer_base = {
        layer: float(args.base_power_layer1) - float(args.layer_drop_w) * float(idx)
        for idx, layer in enumerate(layers)
    }
    df["layer_base_power_w"] = df["layer_index"].map(layer_base).astype(np.float64)
    desired = df["layer_base_power_w"].to_numpy(dtype=np.float64)
    desired += rng.normal(loc=0.0, scale=float(args.noise_sigma_w), size=len(df))

    seg_ids = df["segment_id"].to_numpy(dtype=np.int64)
    min_shock, max_shock = (
        float(args.start_shock_abs_range[0]),
        float(args.start_shock_abs_range[1]),
    )
    for seg_id in np.unique(seg_ids):
        idx = np.flatnonzero(seg_ids == seg_id)
        if idx.size == 0:
            continue

        start_steps = min(int(args.start_shock_steps), idx.size)
        shock_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(min_shock, max_shock))
        decay = np.exp(-np.arange(start_steps, dtype=np.float64) / 1.4)
        desired[idx[:start_steps]] += shock_amp * decay

        end_steps = min(int(args.turning_drop_steps), idx.size)
        turning_drop = np.linspace(
            0.45 * float(args.turning_drop_w), float(args.turning_drop_w), end_steps
        )
        desired[idx[-end_steps:]] -= turning_drop

    power = np.empty_like(desired)
    p_min, p_max = float(args.power_min), float(args.power_max)
    base_delta = float(args.max_delta_per_0p1s)
    dt = float(args.dt)
    times = df["time_s"].to_numpy(dtype=np.float64)

    power[0] = np.clip(desired[0], p_min, p_max)
    for i in range(1, len(power)):
        elapsed = max(times[i] - times[i - 1], 1e-9)
        allowed = base_delta * max(elapsed / dt, 1.0)
        lo = max(p_min, power[i - 1] - allowed)
        hi = min(p_max, power[i - 1] + allowed)
        power[i] = np.clip(desired[i], lo, hi)

    df["desired_power_w"] = desired
    df["power_w"] = power
    return df


def save_plot(df: pd.DataFrame, output_plot: Path) -> None:
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, constrained_layout=True
    )

    axes[0].plot(df["time_s"], df["power_w"], color="#dc2626", linewidth=1.4)
    axes[0].set_ylabel("Power (W)")
    axes[0].set_title("Random Power Curve (case 401)")
    axes[0].grid(True, alpha=0.25)

    layers = sorted(df["layer_index"].unique().tolist())
    means = df.groupby("layer_index", sort=True)["power_w"].mean().reindex(layers)
    axes[1].plot(
        layers,
        means.to_numpy(dtype=np.float64),
        marker="o",
        color="#2563eb",
        linewidth=1.8,
    )
    axes[1].set_xlabel("Layer Index")
    axes[1].set_ylabel("Mean Power (W)")
    axes[1].set_title("Per-layer Mean Power (should decrease layer by layer)")
    axes[1].grid(True, alpha=0.25)

    fig.savefig(output_plot, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    segments_df = pd.read_csv(args.segments_csv)
    required_cols = {
        "segment_id",
        "segment_label",
        "layer_index",
        "segment_in_layer",
        "time_start_s",
        "time_end_s",
        "x_start_mm",
        "y_start_mm",
        "z_start_mm",
        "x_end_mm",
        "y_end_mm",
        "z_end_mm",
    }
    missing = sorted(required_cols - set(segments_df.columns))
    if missing:
        raise ValueError(f"Missing columns in segments csv: {missing}")

    segments_df = segments_df.sort_values(["time_start_s", "segment_id"]).reset_index(
        drop=True
    )
    sampled_df = sample_segments(segments_df=segments_df, dt=float(args.dt))
    out_df = generate_power_curve(sampled_df=sampled_df, args=args)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)
    save_plot(df=out_df, output_plot=args.output_plot)

    layer_means = out_df.groupby("layer_index", sort=True)["power_w"].mean().to_dict()
    sorted_layers = sorted(layer_means.keys())
    is_monotone_decreasing = all(
        layer_means[sorted_layers[i]] > layer_means[sorted_layers[i + 1]]
        for i in range(len(sorted_layers) - 1)
    )

    summary = {
        "rows": int(len(out_df)),
        "time_min_s": float(out_df["time_s"].min()),
        "time_max_s": float(out_df["time_s"].max()),
        "power_min_w": float(out_df["power_w"].min()),
        "power_max_w": float(out_df["power_w"].max()),
        "layer_mean_power_w": {str(int(k)): float(v) for k, v in layer_means.items()},
        "layer_mean_strictly_decreasing": bool(is_monotone_decreasing),
        "segments_csv": str(args.segments_csv),
        "output_csv": str(args.output_csv),
        "output_plot": str(args.output_plot),
        "seed": int(args.seed),
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"saved csv: {args.output_csv}")
    print(f"saved plot: {args.output_plot}")
    print(f"saved summary: {args.output_summary}")
    print(
        f"power range: [{summary['power_min_w']:.3f}, {summary['power_max_w']:.3f}] W; "
        f"layer means decreasing: {summary['layer_mean_strictly_decreasing']}"
    )


if __name__ == "__main__":
    main()
