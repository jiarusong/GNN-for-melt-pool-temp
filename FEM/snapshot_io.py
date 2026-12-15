from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

Z_TOL = 1e-6
COORD_DECIMALS = 6
TEMP_MIN = 300.0

HEX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


class TemperatureSnapshotLoader:
    def __init__(self, temp_batch_dir: Path, n_nodes: int, max_cached_batches: int = 2):
        self.temp_batch_dir = temp_batch_dir
        self.n_nodes = int(n_nodes)
        self.max_cached_batches = max(int(max_cached_batches), 1)
        self.batch_meta: List[Dict[str, Any]] = []
        self.batch_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self.global_snapshot_times = np.empty(0, dtype=np.float64)
        self.global_snapshot_refs: List[Tuple[int, int]] = []
        self._discover_batch_metadata()
        self._build_global_snapshot_index()

    def _discover_batch_metadata(self) -> None:
        batch_files = sorted(self.temp_batch_dir.glob("batch_*.csv"))
        if not batch_files:
            raise FileNotFoundError(f"未找到温度 batch 文件: {self.temp_batch_dir}")

        for batch_file in batch_files:
            header = pd.read_csv(batch_file, nrows=0)
            time_col_names = [
                str(col) for col in header.columns if str(col) != "Node_ID"
            ]
            if not time_col_names:
                continue
            time_values = np.asarray(
                [float(col) for col in time_col_names], dtype=np.float64
            )
            self.batch_meta.append(
                {
                    "path": batch_file,
                    "time_col_names": time_col_names,
                    "time_values": time_values,
                    "time_start": float(time_values[0]),
                    "time_end": float(time_values[-1]),
                }
            )

        if not self.batch_meta:
            raise ValueError(f"未能解析任何温度 batch 文件: {self.temp_batch_dir}")

    def _build_global_snapshot_index(self) -> None:
        items: List[Tuple[float, int, int]] = []
        for batch_idx, meta in enumerate(self.batch_meta):
            time_values = np.asarray(meta["time_values"], dtype=np.float64)
            for time_idx, time_value in enumerate(time_values.tolist()):
                items.append((float(time_value), int(batch_idx), int(time_idx)))

        if not items:
            raise ValueError(f"未能建立任何温度快照索引: {self.temp_batch_dir}")

        items.sort(key=lambda item: item[0])
        self.global_snapshot_times = np.asarray(
            [item[0] for item in items], dtype=np.float64
        )
        self.global_snapshot_refs = [(int(item[1]), int(item[2])) for item in items]

    def _pick_batch_for_time(self, query_time: float) -> Dict[str, Any]:
        for meta in self.batch_meta:
            if meta["time_start"] - 1e-9 <= query_time <= meta["time_end"] + 1e-9:
                return meta

        def batch_distance(meta: Dict[str, Any]) -> float:
            if query_time < meta["time_start"]:
                return float(meta["time_start"] - query_time)
            return float(query_time - meta["time_end"])

        return min(self.batch_meta, key=batch_distance)

    def _load_batch_matrix(self, batch_file: Path) -> Dict[str, Any]:
        cache_key = str(batch_file)
        cached = self.batch_cache.get(cache_key)
        if cached is not None:
            self.batch_cache.move_to_end(cache_key)
            return cached

        df = pd.read_csv(batch_file)
        if "Node_ID" not in df.columns:
            raise ValueError(f"{batch_file.name} 缺少 Node_ID 列")

        time_col_names = [str(col) for col in df.columns if str(col) != "Node_ID"]
        if not time_col_names:
            raise ValueError(f"{batch_file.name} 不包含任何温度时间列")

        node_ids = df["Node_ID"].to_numpy(dtype=np.int64)
        temps = df[time_col_names].to_numpy(dtype=np.float32, copy=False)

        order = np.argsort(node_ids)
        if not np.array_equal(order, np.arange(len(node_ids), dtype=np.int64)):
            node_ids = node_ids[order]
            temps = temps[order]

        expected_ids = np.arange(self.n_nodes, dtype=np.int64)
        if len(node_ids) != self.n_nodes or not np.array_equal(node_ids, expected_ids):
            raise ValueError(
                f"{batch_file.name} 的 Node_ID 不是完整的 0..{self.n_nodes - 1}，"
                "当前二维分层脚本要求全节点 batch 文件。"
            )

        batch_data = {
            "time_col_names": time_col_names,
            "time_col_to_idx": {
                str(name): idx for idx, name in enumerate(time_col_names)
            },
            "temps": temps,
        }
        self.batch_cache[cache_key] = batch_data
        self.batch_cache.move_to_end(cache_key)
        while len(self.batch_cache) > self.max_cached_batches:
            self.batch_cache.popitem(last=False)
        return batch_data

    def _load_snapshot_column(self, batch_file: Path, time_col_name: str) -> np.ndarray:
        batch_data = self._load_batch_matrix(batch_file)
        col_idx = batch_data["time_col_to_idx"].get(str(time_col_name))
        if col_idx is None:
            raise KeyError(f"{batch_file.name} 中不存在时间列 {time_col_name}")
        return np.asarray(batch_data["temps"][:, int(col_idx)], dtype=np.float32)

    def get_snapshot_by_ref(
        self, batch_idx: int, time_idx: int
    ) -> Tuple[np.ndarray, float]:
        meta = self.batch_meta[int(batch_idx)]
        batch_data = self._load_batch_matrix(Path(meta["path"]))
        time_idx = int(time_idx)
        actual_time = float(np.asarray(meta["time_values"], dtype=np.float64)[time_idx])
        return np.asarray(
            batch_data["temps"][:, time_idx], dtype=np.float32
        ), actual_time

    def align_query_times(
        self,
        query_times: np.ndarray,
        exact_tol: float = 1e-6,
    ) -> Dict[str, Any]:
        query_times = np.asarray(query_times, dtype=np.float64)
        n_queries = int(len(query_times))
        if n_queries == 0:
            return {
                "snapshot_time_arr": np.empty(0, dtype=np.float64),
                "snapshot_refs": [],
                "grouped_indices": OrderedDict(),
                "exact_match_count": 0,
                "nearest_fallback_count": 0,
                "max_abs_time_delta": 0.0,
            }

        order = np.argsort(query_times, kind="stable")
        sorted_query_times = query_times[order]
        snapshot_times = self.global_snapshot_times
        snapshot_refs = self.global_snapshot_refs

        actual_time_arr = np.empty(n_queries, dtype=np.float64)
        query_snapshot_refs: List[Tuple[int, int]] = [(-1, -1)] * n_queries
        grouped_indices: OrderedDict[Tuple[int, int], List[int]] = OrderedDict()
        exact_match_count = 0
        max_abs_time_delta = 0.0

        snap_ptr = 0
        for sorted_pos, query_time in enumerate(sorted_query_times.tolist()):
            while snap_ptr + 1 < len(snapshot_times) and snapshot_times[
                snap_ptr + 1
            ] <= float(query_time):
                snap_ptr += 1

            best_idx = int(snap_ptr)
            best_diff = abs(float(snapshot_times[best_idx]) - float(query_time))
            if snap_ptr + 1 < len(snapshot_times):
                right_diff = abs(
                    float(snapshot_times[snap_ptr + 1]) - float(query_time)
                )
                if right_diff < best_diff:
                    best_idx = int(snap_ptr + 1)
                    best_diff = float(right_diff)

            if best_diff <= float(exact_tol):
                exact_match_count += 1

            original_idx = int(order[sorted_pos])
            actual_time_arr[original_idx] = float(snapshot_times[best_idx])
            query_snapshot_refs[original_idx] = tuple(snapshot_refs[best_idx])
            grouped_indices.setdefault(tuple(snapshot_refs[best_idx]), []).append(
                original_idx
            )
            if best_diff > max_abs_time_delta:
                max_abs_time_delta = float(best_diff)

        return {
            "snapshot_time_arr": actual_time_arr,
            "snapshot_refs": query_snapshot_refs,
            "grouped_indices": grouped_indices,
            "exact_match_count": int(exact_match_count),
            "nearest_fallback_count": int(n_queries - exact_match_count),
            "max_abs_time_delta": float(max_abs_time_delta),
        }

    def get_snapshot(self, query_time: float) -> Tuple[np.ndarray, float]:
        aligned = self.align_query_times(
            np.asarray([float(query_time)], dtype=np.float64), exact_tol=1e-6
        )
        batch_idx, time_idx = aligned["snapshot_refs"][0]
        return self.get_snapshot_by_ref(
            batch_idx=int(batch_idx), time_idx=int(time_idx)
        )


class SnapshotWriter:
    """Stream solver snapshots in node_xyz order with bounded buffering."""

    def __init__(self, output_dir, batch_to_solver, batch_size=200):
        self.directory = Path(output_dir) / "rerun_temp_batches"
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.glob("batch_*.csv")):
            raise FileExistsError(
                f"Choose a fresh snapshot directory: {self.directory}"
            )
        self.order = np.asarray(batch_to_solver, dtype=np.int64)
        self.size = int(batch_size)
        if self.size < 1:
            raise ValueError("Snapshot batch size must be positive")
        self.times = []
        self.files = []
        self.pending = {}

    def append(self, time, vector):
        if not np.isfinite(time) or (self.times and time <= self.times[-1]):
            raise ValueError("Snapshot times must increase")
        v = np.asarray(vector, dtype=np.float64).reshape(-1)
        if len(v) != len(self.order):
            raise ValueError("Unexpected node count")
        self.times.append(float(time))
        self.pending[f"{time:.12f}"] = v[self.order]
        if len(self.pending) >= self.size:
            self.flush()

    def flush(self):
        if not self.pending and self.files:
            return
        path = self.directory / f"batch_{len(self.files):04d}.csv"
        pd.DataFrame(
            {"Node_ID": np.arange(len(self.order)), **self.pending}, copy=False
        ).to_csv(path, index=False)
        self.files.append(str(path))
        self.pending.clear()

    def finish(self, **metadata):
        import json

        self.flush()
        path = self.directory.parent / "rerun_temp_batches_manifest.json"
        path.write_text(
            json.dumps(
                dict(metadata, batch_files=self.files, snapshot_times_s=self.times),
                indent=2,
            )
        )
        return path
