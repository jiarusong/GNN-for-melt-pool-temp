"""Plot a single layer from evaluate or optimize, with the original query times."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nodes", type=Path, required=True)
    cli.add_argument("--case", required=True)
    cli.add_argument("--layer", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    df = pd.read_csv(args.nodes, dtype={"case_name": str})
    if "original_reference_k" in df and "true_k" not in df:
        df["true_k"] = df["original_reference_k"]
        df["valid"] = df.true_k.between(1000, 2400)
    d = df[(df.case_name == args.case) & (df.layer_id == args.layer)].sort_values(
        "query_time_s"
    )
    if d.empty or d.source.nunique() != 1 or d.query_time_s.duplicated().any():
        cli.error("Choose exactly one source, case and layer")
    optimized = "q_optimized" in d
    fig, ax = plt.subplots(
        2 if optimized else 1,
        1,
        sharex=True,
        squeeze=False,
        figsize=(10, 6 if optimized else 4),
        layout="constrained",
    )
    top = ax[0, 0]
    t = d.query_time_s
    top.plot(
        t, d.true_k.where(d.valid), color="#34465d", label="Valid FEM labels", lw=1.4
    )
    top.plot(t, d.pred_initial_k, color="#247f88", label="Initial prediction", lw=1.1)
    if optimized:
        top.plot(
            t, d.pred_optimized_k, color="#bd511f", label="Optimized prediction", lw=1.2
        )
        top.plot(t, d.target_k, "--", color="#777777", label="Target")
        bottom = ax[1, 0]
        bottom.plot(t, d.q_initial, color="#247f88", label="Initial")
        bottom.plot(t, d.q_optimized, color="#bd511f", label="Optimized")
        bottom.set_ylabel("Absorbed power (W)")
    for panel in ax[:, 0]:
        panel.legend(ncol=2, fontsize=8)
        panel.grid(axis="y", alpha=0.2)
        panel.spines[["top", "right"]].set_visible(False)
    top.set_title(
        f"{d.source.iloc[0].upper()}   /   Case {args.case}   /   Layer {args.layer}",
        loc="left",
    )
    top.set_ylabel("Temperature (K)")
    ax[-1, 0].set_xlabel("Query time (s)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
