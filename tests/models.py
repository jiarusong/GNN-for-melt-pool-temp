"""Check the indexed weights against the saved architecture on CPU."""

from pathlib import Path
import csv
import hashlib
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/GNN"))
from model import build_model  # noqa: E402


def check():
    base = ROOT / "result/models"
    with (base / "index.csv").open() as fp:
        records = list(csv.DictReader(fp))
    assert len(records) == len(set(r["sha256"] for r in records)) == 7
    for row in records:
        file = base / row["directory"] / row["weight"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row["sha256"]
        assert (file.parent / row["configuration"]).is_file()
        obj = torch.load(file, map_location="cpu", weights_only=True)
        cfg = obj["config"]["model"].copy()
        if "model_state" in obj:
            cfg["model_type"] = cfg.pop("type")
            cfg.update(node_dim=obj["node_dim"], edge_dim=obj["edge_dim"])
            state = obj["model_state"]
            epoch = obj["best_epoch"]
        else:
            state = obj["state"]
            epoch = obj["config"]["best_epoch"]
        assert epoch == int(row["best_epoch"])
        model = build_model(**cfg)
        model.load_state_dict(state, strict=True)
        assert all(torch.isfinite(t).all() for t in model.parameters())
        print(
            row["directory"],
            cfg["node_dim"],
            "features",
            sum(t.numel() for t in model.parameters()),
            "parameters",
        )
    print("PASS")


if __name__ == "__main__":
    check()
