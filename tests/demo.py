"""Run the CPU path through restart preparation, without a CUDA solver."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def run(script, *args):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    subprocess.run(
        [sys.executable, script, *map(str, args)], cwd=ROOT, check=True, env=env
    )


def demo(out):
    out.mkdir(parents=True, exist_ok=False)
    model = out / "model"
    ckpt = model / "best.pt"
    workflow = "code/GNN/workflow.py"
    run(
        workflow,
        "train",
        "--demo",
        "--epochs",
        1,
        "--hidden",
        16,
        "--depth",
        1,
        "--out",
        model,
        "--cpu",
    )
    run(workflow, "evaluate", "--checkpoint", ckpt, "--out", out / "test", "--cpu")
    run(
        workflow,
        "optimize",
        "--checkpoint",
        ckpt,
        "--out",
        out / "power",
        "--case",
        210,
        "--layer",
        2,
        "--steps",
        2,
        "--cpu",
    )
    nodes = out / "power/nodes.csv"
    run(
        "code/GNN/plot.py",
        "--nodes",
        nodes,
        "--case",
        210,
        "--layer",
        2,
        "--output",
        out / "layer2.png",
    )
    case = "data/fem/210"
    run(
        "code/FEM/schedule.py",
        "--case-dir",
        case,
        "--nodes",
        nodes,
        "--out",
        out / "curve",
        "--restart-layer",
        2,
    )
    csv = out / "curve/optimized_power_schedule.csv"
    df = pd.read_csv(csv)
    assert (
        len(df) == 678
        and (df.loc[df.laser_state > 0.5, "power_q_in"].between(150, 260)).all()
    )
    run(
        "code/FEM/restart.py",
        "--case-dir",
        case,
        "--schedule-csv",
        csv,
        "--output-dir",
        out / "restart",
        "--prepare-only",
    )
    print("PASS", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "result/runs/demo")
    demo(cli.parse_args().out.resolve())
