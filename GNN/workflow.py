"""Shared training, prediction, evaluation and power fitting for layer graphs."""

import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from graphs import NODES, EDGES, read_graph, select
from model import build_model


def split(df, mode, seed):
    labels = df["case_name" if mode == "case" else "sample"]
    ids = sorted(labels.unique()) if mode == "case" else list(labels)
    if len(ids) < 3:
        raise ValueError("Need at least 3 distinct split units")
    random.Random(seed).shuffle(ids)
    n = len(ids)
    i = min(n - 2, max(1, round(0.7 * n)))
    j = min(n - 1, i + max(1, round(0.15 * n)))
    return {
        key: df[labels.isin(items)]
        for key, items in zip(("train", "val", "test"), (ids[:i], ids[i:j], ids[j:]))
    }


def valid(y):
    return (y >= 1000) & (y <= 2400) & np.isfinite(y)


def statistics(graphs, features):
    def standard(a, keys):
        mean = a.mean(axis=0, dtype=np.float64)
        std = a.std(axis=0, dtype=np.float64)
        std[std < 1e-12] = 1.0
        for i, k in enumerate(keys):
            if k in ("segment_type_code", "is_causal_path", "is_local_geometry"):
                mean[i], std[i] = 0.0, 1.0
        return mean.tolist(), std.tolist()

    y = np.concatenate([g["y"][valid(g["y"])] for g in graphs])
    if not len(y):
        raise ValueError("No valid training targets")
    return dict(
        x=standard(np.concatenate([g["x"] for g in graphs]), features),
        edge_attr=standard(np.concatenate([g["edge_attr"] for g in graphs]), EDGES),
        y=standard(y[:, None], ["temperature"]),
    )


def prepare(g, stats):
    b = {}
    for key in ["x", "edge_attr", "y"]:
        mu, s = stats[key]
        b[key] = torch.tensor((g[key] - mu) / s, dtype=torch.float32)
    b["edge_index"] = torch.from_numpy(g["edge_index"]).long()
    b["mask"] = torch.from_numpy(valid(g["y"]))
    return b


def batch(items, device):
    edges = []
    offset = 0
    for b in items:
        edges.append(b["edge_index"] + offset)
        offset += len(b["x"])
    out = {
        k: torch.cat([b[k] for b in items]).to(device)
        for k in ("x", "edge_attr", "y", "mask")
    }
    out["edge_index"] = torch.cat(edges, dim=1).to(device)
    return out


def predict(model, b, stats):
    mu, std = stats["y"]
    return model(b).flatten() * std[0] + mu[0]


def metrics(true, pred):
    mask = valid(true)
    y = true[mask].astype(float)
    err = pred[mask] - y
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite predictions")
    if not len(y):
        return dict(n_valid=0, mae_k=None, rmse_k=None, bias_k=None, r2=None)
    mse = float((err**2).mean())
    return dict(
        n_valid=len(y),
        mae_k=float(abs(err).mean()),
        rmse_k=mse**0.5,
        bias_k=float(err.mean()),
        r2=float(1 - mse / y.var()) if y.var() > 1e-12 else None,
    )


def dataset(table, cfg):
    return [
        read_graph(cfg["source"], r, cfg["features"], cfg["edges"])
        for r in table.itertuples()
    ]


def train(a, device):
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    features = [v for v in (NODES if a.history else NODES[:-1]) if v not in a.drop]
    if not features:
        raise ValueError("Empty feature selection")
    cfg = dict(
        source=a.source,
        features=features,
        edges=a.edges,
        split=a.split,
        seed=a.seed,
        model=dict(
            model_type=a.model,
            node_dim=len(features),
            edge_dim=len(EDGES),
            hidden_dim=a.hidden,
            num_layers=a.depth,
            dropout=0.1,
        ),
    )
    df = select(a.source)
    if a.demo:
        df = df[df.layer_id <= 2]
        df = df[df.case_name.isin(sorted(df.case_name.unique())[:5])]
    parts = split(df, a.split, a.seed)
    cfg["samples"] = {key: part["sample"].tolist() for key, part in parts.items()}
    cfg["training"] = dict(
        epochs=a.epochs,
        lr=a.lr,
        batch_size=a.batch_size,
        patience=a.patience,
        demo=a.demo,
    )
    raw = {key: dataset(rows, cfg) for key, rows in parts.items() if key != "test"}
    stats = cfg["stats"] = statistics(raw["train"], features)
    batches = {k: [prepare(g, stats) for g in v] for k, v in raw.items()}
    model = build_model(**cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=max(5, a.patience // 4)
    )
    best = float("inf")
    history = []
    for epoch in range(1, a.epochs + 1):
        model.train()
        random.shuffle(batches["train"])
        losses = []
        for start in range(0, len(batches["train"]), a.batch_size):
            b = batch(batches["train"][start : start + a.batch_size], device)
            if not b["mask"].any():
                continue
            opt.zero_grad(set_to_none=True)
            err = (model(b).flatten() - b["y"])[b["mask"]]
            loss = err.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            pred = np.concatenate(
                [
                    predict(model, batch([b], device), stats).cpu().numpy()
                    for b in batches["val"]
                ]
            )
        scores = metrics(np.concatenate([g["y"] for g in raw["val"]]), pred)
        rmse = scores["rmse_k"]
        if rmse is None:
            raise ValueError("No valid validation labels")
        sched.step(rmse)
        history.append(
            dict(
                epoch=epoch,
                train_mse_norm=np.mean(losses),
                val_rmse_k=rmse,
                val_mae_k=scores["mae_k"],
            )
        )
        if rmse < best:
            best, best_epoch = rmse, epoch
            cfg.update(best_epoch=epoch, val_rmse_k=rmse)
            torch.save(dict(config=cfg, state=model.state_dict()), a.out / "best.pt")
            (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
        if epoch == 1 or epoch % 10 == 0:
            print(history[-1], flush=True)
        if a.patience and epoch - best_epoch >= a.patience:
            break
    pd.DataFrame(history).to_csv(a.out / "history.csv", index=False)
    print("Best epoch", best_epoch, "validation RMSE (K)", best)


def fit_power(model, b, g, cfg, a):
    idx = cfg["features"].index("q_smooth_i")
    q0 = torch.as_tensor(g["x"][:, idx], device=b["x"].device)
    span = a.q_max - a.q_min
    z = torch.nn.Parameter(torch.logit(((q0 - a.q_min) / span).clamp(1e-5, 1 - 1e-5)))
    optimizer = torch.optim.Adam([z], lr=a.lr)
    mu, std = cfg["stats"]["x"]

    def forward():
        q = a.q_min + span * torch.sigmoid(z)
        x = b["x"].clone()
        x[:, idx] = (q - mu[idx]) / std[idx]
        return q, predict(model, dict(b, x=x), cfg["stats"])

    log = []
    for step in range(a.steps):
        optimizer.zero_grad(set_to_none=True)
        q, p = forward()
        loss = ((p - a.target) / 100).square().mean()
        if a.smooth and len(q) > 1:
            loss = loss + a.smooth * (q.diff() / span).square().mean()
        if a.change:
            loss = (
                loss
                + a.change * ((q - q0.clamp(a.q_min, a.q_max)) / span).square().mean()
            )
        if not loss.isfinite():
            raise ValueError("Nonfinite objective")
        loss.backward()
        optimizer.step()
        log.append(dict(layer_id=g["layer"], step_before_update=step, loss=loss.item()))
    with torch.no_grad():
        q, p = forward()
    return q.cpu().numpy(), p.cpu().numpy(), log


def infer(a, device):
    obj = torch.load(a.checkpoint, map_location=device, weights_only=True)
    cfg = obj["config"]
    model = build_model(**cfg["model"]).to(device)
    model.load_state_dict(obj["state"])
    model.eval().requires_grad_(False)
    source = a.source or cfg["source"]
    table = select(source, a.case, a.layer)
    if a.action == "evaluate":
        if a.split != "all":
            if source != cfg["source"]:
                raise ValueError("For an external source use --split all")
            table = table[table["sample"].isin(cfg["samples"][a.split])]
    else:
        if NODES[-1] in cfg["features"] and a.layer is None:
            raise ValueError("Use --layer with fixed previous-layer temperatures")
        if "q_smooth_i" not in cfg["features"]:
            raise ValueError("Missing power feature")
        if source != cfg["source"]:
            raise ValueError("Optimization requires the original source")
    if table.empty:
        raise ValueError(
            "No graphs in this selection. Use --split all for explicit predictions."
        )
    frames, summary, log = [], [], []
    for g in dataset(table, dict(cfg, source=source)):
        b = batch([prepare(g, cfg["stats"])], device)
        with torch.no_grad():
            pred = predict(model, b, cfg["stats"]).cpu().numpy()
        x, y, z = g["xyz"].T
        frame = pd.DataFrame(
            dict(
                source=source,
                case_name=g["case"],
                layer_id=g["layer"],
                node_local_index=np.arange(len(x)),
                x=x,
                y=y,
                z=z,
                query_time_s=g["time"],
                true_k=g["y"],
                valid=valid(g["y"]),
                pred_initial_k=pred,
            )
        )
        row = dict(case_name=g["case"], layer_id=g["layer"], **metrics(g["y"], pred))
        if a.action == "optimize":
            q, p, trace = fit_power(model, b, g, cfg, a)
            log.extend(trace)
            frame["q_initial"] = g["x"][:, cfg["features"].index("q_smooth_i")]
            frame["q_optimized"] = q
            frame["q_delta"] = q - frame.q_initial
            frame["pred_optimized_k"] = p
            frame["target_k"] = a.target
            row.update(
                before_rmse_to_target_k=np.mean((pred - a.target) ** 2) ** 0.5,
                after_rmse_to_target_k=np.mean((p - a.target) ** 2) ** 0.5,
            )
        summary.append(row)
        frames.append(frame)
    nodes = pd.concat(frames, ignore_index=True)
    scores = metrics(nodes.true_k.values, nodes.pred_initial_k.values)
    nodes.to_csv(a.out / "nodes.csv", index=False)
    pd.DataFrame(summary).to_csv(a.out / "layers.csv", index=False)
    if log:
        pd.DataFrame(log).to_csv(a.out / "loss.csv", index=False)
    (a.out / "metrics.json").write_text(
        json.dumps(dict(baseline=scores, arguments=vars(a)), default=str, indent=2)
    )
    print(a.out, len(nodes), "nodes", scores)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    t = sub.add_parser("train")
    t.add_argument(
        "--history", action="store_true", help="Keep previous_layer_start_temperature"
    )
    t.add_argument("--drop", nargs="+", choices=NODES, default=[])
    t.add_argument("--edges", choices=["all", *EDGES[-2:]], default="all")
    t.add_argument("--split", choices=["case", "layer"], default="case")
    t.add_argument("--model", choices=["edge_gnn", "mlp"], default="edge_gnn")
    t.add_argument("--demo", action="store_true", help="First two layers of five cases")
    for name, default in [
        ("epochs", 300),
        ("seed", 42),
        ("patience", 40),
        ("batch-size", 8),
        ("hidden", 128),
        ("depth", 4),
    ]:
        t.add_argument("--" + name, type=int, default=default)
    t.add_argument("--lr", type=float, default=0.001)
    v = sub.add_parser("evaluate")
    v.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    o = sub.add_parser("optimize")
    o.add_argument("--steps", type=int, default=600)
    for name, default in [
        ("target", 1700.0),
        ("q-min", 150.0),
        ("q-max", 260.0),
        ("lr", 0.05),
        ("smooth", 0.0),
        ("change", 0.0),
    ]:
        o.add_argument("--" + name, type=float, default=default)
    for p in [t, v, o]:
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--cpu", action="store_true")
        p.add_argument(
            "--source", choices=["fem5", "fem6"], default="fem5" if p == t else None
        )
        if p != t:
            p.add_argument("--case", required=p == o)
            p.add_argument("--layer", type=int)
            p.add_argument("--checkpoint", type=Path, required=True)
    a = cli.parse_args()
    if (
        a.action == "train"
        and min(a.epochs, a.batch_size, a.hidden, a.depth, a.lr) <= 0
    ):
        cli.error("Invalid training setting")
    if a.action == "optimize" and (
        not 0 <= a.q_min < a.q_max
        or a.steps < 1
        or a.lr <= 0
        or min(a.change, a.smooth) < 0
    ):
        cli.error("Invalid optimization setting")
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    a.out.mkdir(parents=True, exist_ok=False)
    (train if a.action == "train" else infer)(a, device)


if __name__ == "__main__":
    main()
