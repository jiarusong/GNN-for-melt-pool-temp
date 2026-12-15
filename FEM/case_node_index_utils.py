"""
统一管理 case 的节点索引体系。

核心目标:
1. 若缺少 node_xyz_*.csv，则根据 k 文件与 birth 信息生成
2. 统一输出与 temp_temp_batches/batch_*.csv 对应的 csv/gamma2 节点顺序
3. 生成或复用 preprocessed_batch5 中的:
   - nodes_xyz.npy
   - node_birth.npy
   - elements_csv.npy
   - element_birth.npy

说明:
- batch_*.csv 中的 Node_ID 应与 node_xyz_*.csv 的 Node_ID 对齐
- 若已有 node_xyz_*.csv，则按该文件坐标顺序构建 k -> csv 映射
- 若没有 node_xyz_*.csv，则按 gamma2 的思路:
  先计算 node_birth，再按 np.argsort(node_birth) 重新编号
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

COORD_ROUND_DECIMALS = 6
NODE_MATCH_TOL = 1e-6


def find_single_file(case_dir: Path, pattern: str) -> Path:
    files = sorted(case_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到文件: {case_dir / pattern}")
    return files[0]


def discover_case_dirs(
    base_dir: Path, case_names: Sequence[str] | None = None
) -> List[Path]:
    if case_names:
        case_dirs = [base_dir / name for name in case_names]
    else:
        case_dirs = sorted(
            [
                d
                for d in base_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".") and any(d.glob("*.k"))
            ]
        )

    missing = [str(case_dir) for case_dir in case_dirs if not case_dir.exists()]
    if missing:
        raise FileNotFoundError(f"以下 case 目录不存在: {missing}")
    return case_dirs


def parse_k_case(kfile: Path) -> Dict[str, np.ndarray]:
    node_ids: List[int] = []
    node_xyz: List[Tuple[float, float, float]] = []
    element_ids: List[int] = []
    element_node_ids: List[List[int]] = []

    tool_file_name: str | None = None

    with kfile.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        if line.startswith("*NODE"):
            i += 1
            while i < len(lines):
                raw = lines[i].strip()
                if not raw:
                    i += 1
                    continue
                if raw.startswith("*"):
                    break
                if raw.startswith("$"):
                    i += 1
                    continue
                parts = raw.split()
                if len(parts) >= 4:
                    node_ids.append(int(parts[0]))
                    node_xyz.append((float(parts[1]), float(parts[2]), float(parts[3])))
                i += 1
            continue

        if line.startswith("*ELEMENT_SOLID"):
            i += 1
            while i < len(lines):
                raw = lines[i].strip()
                if not raw:
                    i += 1
                    continue
                if raw.startswith("*"):
                    break
                if raw.startswith("$"):
                    i += 1
                    continue
                parts = raw.split()
                if len(parts) >= 10:
                    element_ids.append(int(parts[0]))
                    element_node_ids.append([int(parts[j]) for j in range(2, 10)])
                i += 1
            continue

        if line.startswith("*TOOL_FILE"):
            i += 1
            while i < len(lines):
                raw = lines[i].strip()
                if not raw or raw.startswith("$"):
                    i += 1
                    continue
                if raw.startswith("*"):
                    break
                tool_file_name = raw.split()[0]
                i += 1
                break
            continue

        i += 1

    if not node_xyz:
        raise ValueError(f"在 k 文件中未读取到节点: {kfile}")
    if not element_node_ids:
        raise ValueError(f"在 k 文件中未读取到 *ELEMENT_SOLID: {kfile}")

    return {
        "node_ids": np.asarray(node_ids, dtype=np.int64),
        "node_xyz": np.asarray(node_xyz, dtype=np.float64),
        "element_ids": np.asarray(element_ids, dtype=np.int64),
        "element_node_ids": np.asarray(element_node_ids, dtype=np.int64),
        "tool_file_name": tool_file_name,
    }


def load_element_birth_from_birth_csv(
    birth_csv: Path, element_ids: np.ndarray
) -> np.ndarray:
    df = pd.read_csv(birth_csv)
    if "element_id" not in df.columns or "birth_time" not in df.columns:
        raise ValueError(f"{birth_csv} 缺少 element_id / birth_time 列")

    element_birth = np.zeros(len(element_ids), dtype=np.float64)
    eid_to_idx = {int(eid): idx for idx, eid in enumerate(element_ids.tolist())}
    for _, row in df.iterrows():
        element_id = int(row["element_id"])
        birth_time = float(row["birth_time"])
        idx = eid_to_idx.get(element_id)
        if idx is not None:
            element_birth[idx] = birth_time
    return element_birth


def load_element_birth_from_k_define_curve(
    kfile: Path, element_ids: np.ndarray
) -> np.ndarray:
    """
    尽量匹配 gamma2 的行为:
    - 默认 element_birth = 0.0
    - 再用 *DEFINE_CURVE 中的记录覆盖
    """
    element_birth = np.zeros(len(element_ids), dtype=np.float64)
    eid_to_idx = {int(eid): idx for idx, eid in enumerate(element_ids.tolist())}

    with kfile.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("*DEFINE_CURVE"):
            i += 1
            while i < len(lines):
                raw = lines[i].strip()
                if not raw:
                    i += 1
                    continue
                if raw.startswith("*"):
                    break
                if raw.startswith("$"):
                    i += 1
                    continue
                parts = raw.split()
                if len(parts) >= 2:
                    birth_time = float(parts[0])
                    element_id = int(float(parts[1]))
                    idx = eid_to_idx.get(element_id)
                    if idx is not None:
                        element_birth[idx] = birth_time
                i += 1
            continue
        i += 1

    return element_birth


def load_element_birth(
    case_dir: Path, kfile: Path, element_ids: np.ndarray
) -> Tuple[np.ndarray, str]:
    birth_csvs = sorted(case_dir.glob("*_birth.csv"))
    if birth_csvs:
        birth_csv = birth_csvs[0]
        return load_element_birth_from_birth_csv(birth_csv, element_ids), str(
            birth_csv.name
        )
    return load_element_birth_from_k_define_curve(
        kfile, element_ids
    ), f"{kfile.name}:*DEFINE_CURVE"


def build_k_node_id_to_index(k_node_ids: np.ndarray) -> Dict[int, int]:
    return {int(node_id): idx for idx, node_id in enumerate(k_node_ids.tolist())}


def remap_elements_to_k_index(
    element_node_ids: np.ndarray, k_node_ids: np.ndarray
) -> np.ndarray:
    k_node_id_to_idx = build_k_node_id_to_index(k_node_ids)
    elements_k = np.full_like(element_node_ids, fill_value=-1, dtype=np.int64)
    for elem_idx, elem in enumerate(element_node_ids):
        for local_idx, node_id in enumerate(elem.tolist()):
            elements_k[elem_idx, local_idx] = k_node_id_to_idx.get(int(node_id), -1)
    return elements_k


def compute_node_birth(
    elements_nodes: np.ndarray, element_birth: np.ndarray, n_nodes: int
) -> np.ndarray:
    node_birth = np.full(n_nodes, -1.0, dtype=np.float64)
    for elem_idx, elem in enumerate(elements_nodes):
        birth = float(element_birth[elem_idx])
        if birth < 0.0:
            continue
        for node_idx in elem.tolist():
            if node_idx < 0 or node_idx >= n_nodes:
                continue
            if node_birth[node_idx] < 0.0 or birth < node_birth[node_idx]:
                node_birth[node_idx] = birth
    return node_birth


def rounded_key(
    xyz: Sequence[float], decimals: int = COORD_ROUND_DECIMALS
) -> Tuple[float, float, float]:
    return tuple(
        np.round(np.asarray(xyz, dtype=np.float64), decimals=decimals).tolist()
    )


def build_k_to_csv_mapping(
    csv_xyz: np.ndarray,
    k_node_ids: np.ndarray,
    k_node_xyz: np.ndarray,
    decimals: int = COORD_ROUND_DECIMALS,
    tol: float = NODE_MATCH_TOL,
) -> Dict[int, int]:
    coord_to_csv: Dict[Tuple[float, float, float], List[int]] = {}
    for idx, xyz in enumerate(csv_xyz):
        coord_to_csv.setdefault(rounded_key(xyz, decimals=decimals), []).append(idx)

    mapping: Dict[int, int] = {}
    for node_id, xyz in zip(k_node_ids.tolist(), k_node_xyz):
        key = rounded_key(xyz, decimals=decimals)
        candidates = coord_to_csv.get(key, [])
        if len(candidates) == 1:
            mapping[int(node_id)] = int(candidates[0])
            continue

        if len(candidates) > 1:
            cand_xyz = csv_xyz[candidates]
            local_idx = int(np.argmin(np.linalg.norm(cand_xyz - xyz, axis=1)))
            mapping[int(node_id)] = int(candidates[local_idx])
            continue

        dists = np.linalg.norm(csv_xyz - xyz, axis=1)
        csv_idx = int(np.argmin(dists))
        if dists[csv_idx] <= tol:
            mapping[int(node_id)] = csv_idx

    if len(mapping) != len(k_node_ids):
        missing = len(k_node_ids) - len(mapping)
        raise ValueError(f"k -> csv 节点映射不完整，缺少 {missing} 个节点")

    return mapping


def remap_elements_to_csv_from_k_ids(
    element_node_ids: np.ndarray, k_to_csv: Dict[int, int]
) -> np.ndarray:
    elements_csv = np.full_like(element_node_ids, fill_value=-1, dtype=np.int64)
    for elem_idx, elem in enumerate(element_node_ids):
        for local_idx, k_node_id in enumerate(elem.tolist()):
            elements_csv[elem_idx, local_idx] = k_to_csv.get(int(k_node_id), -1)
    return elements_csv


def sort_elements_by_birth(
    elements_csv: np.ndarray,
    element_birth: np.ndarray,
    element_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(element_birth)
    return elements_csv[order], element_birth[order], element_ids[order]


def build_generated_node_xyz_from_k(
    k_node_ids: np.ndarray,
    k_node_xyz: np.ndarray,
    element_node_ids: np.ndarray,
    element_birth: np.ndarray,
    element_ids: np.ndarray,
) -> Dict[str, np.ndarray]:
    elements_k = remap_elements_to_k_index(element_node_ids, k_node_ids)
    node_birth_k = compute_node_birth(
        elements_k, element_birth, n_nodes=len(k_node_ids)
    )

    sort_order = np.argsort(node_birth_k)
    inverse_map = np.empty_like(sort_order)
    inverse_map[sort_order] = np.arange(len(sort_order), dtype=np.int64)

    nodes_xyz = k_node_xyz[sort_order]
    node_birth_csv = node_birth_k[sort_order]
    k_node_ids_by_csv = k_node_ids[sort_order]
    elements_csv = inverse_map[elements_k]
    elements_csv, element_birth_sorted, element_ids_sorted = sort_elements_by_birth(
        elements_csv=elements_csv,
        element_birth=element_birth,
        element_ids=element_ids,
    )

    node_df = pd.DataFrame(
        {
            "Node_ID": np.arange(len(nodes_xyz), dtype=np.int64),
            "x": nodes_xyz[:, 0],
            "y": nodes_xyz[:, 1],
            "z": nodes_xyz[:, 2],
        }
    )

    k_to_csv = {
        int(k_node_id): int(csv_idx)
        for csv_idx, k_node_id in enumerate(k_node_ids_by_csv.tolist())
    }

    return {
        "node_df": node_df,
        "nodes_xyz": nodes_xyz,
        "node_birth": node_birth_csv,
        "k_node_ids_by_csv": k_node_ids_by_csv,
        "elements_csv": elements_csv,
        "element_birth": element_birth_sorted,
        "element_ids": element_ids_sorted,
        "k_to_csv": k_to_csv,
        "source_mode": "generated_from_k_sort",
    }


def load_existing_node_xyz(node_xyz_path: Path) -> pd.DataFrame:
    df = pd.read_csv(node_xyz_path)
    required_cols = {"x", "y", "z"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"{node_xyz_path} 缺少坐标列 x/y/z")

    if "Node_ID" in df.columns:
        df = df.sort_values("Node_ID").reset_index(drop=True)
    else:
        df = df.copy()
        df.insert(0, "Node_ID", np.arange(len(df), dtype=np.int64))
    return df[["Node_ID", "x", "y", "z"]].copy()


def build_case_index_data(
    case_dir: Path, node_xyz_path: Path | None = None
) -> Dict[str, object]:
    kfile = find_single_file(case_dir, "*.k")
    k_info = parse_k_case(kfile)
    element_birth_raw, birth_source = load_element_birth(
        case_dir=case_dir,
        kfile=kfile,
        element_ids=k_info["element_ids"],
    )

    if node_xyz_path is not None and node_xyz_path.exists():
        node_df = load_existing_node_xyz(node_xyz_path)
        nodes_xyz = node_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
        k_to_csv = build_k_to_csv_mapping(
            csv_xyz=nodes_xyz,
            k_node_ids=k_info["node_ids"],
            k_node_xyz=k_info["node_xyz"],
        )
        elements_csv = remap_elements_to_csv_from_k_ids(
            element_node_ids=k_info["element_node_ids"],
            k_to_csv=k_to_csv,
        )
        node_birth_csv = compute_node_birth(
            elements_csv, element_birth_raw, n_nodes=len(nodes_xyz)
        )
        elements_csv, element_birth_sorted, element_ids_sorted = sort_elements_by_birth(
            elements_csv=elements_csv,
            element_birth=element_birth_raw,
            element_ids=k_info["element_ids"],
        )

        k_node_ids_by_csv = np.full(len(nodes_xyz), -1, dtype=np.int64)
        for k_node_id, csv_idx in k_to_csv.items():
            k_node_ids_by_csv[int(csv_idx)] = int(k_node_id)

        return {
            "kfile": kfile,
            "node_xyz_path": node_xyz_path,
            "node_df": node_df,
            "nodes_xyz": nodes_xyz,
            "node_birth": node_birth_csv,
            "k_node_ids_by_csv": k_node_ids_by_csv,
            "elements_csv": elements_csv,
            "element_birth": element_birth_sorted,
            "element_ids": element_ids_sorted,
            "k_to_csv": k_to_csv,
            "birth_source": birth_source,
            "source_mode": "existing_node_xyz",
        }

    generated = build_generated_node_xyz_from_k(
        k_node_ids=k_info["node_ids"],
        k_node_xyz=k_info["node_xyz"],
        element_node_ids=k_info["element_node_ids"],
        element_birth=element_birth_raw,
        element_ids=k_info["element_ids"],
    )
    generated.update(
        {
            "kfile": kfile,
            "node_xyz_path": node_xyz_path,
            "birth_source": birth_source,
            "source_mode": "generated_node_xyz",
        }
    )
    return generated


def default_node_xyz_path(case_dir: Path) -> Path:
    kfile = find_single_file(case_dir, "*.k")
    return case_dir / f"node_xyz_{kfile.stem}.csv"


def save_case_index_data(
    case_dir: Path,
    case_data: Dict[str, object],
    node_xyz_path: Path | None = None,
    preprocessed_dir_name: str = "preprocessed_batch5",
) -> Dict[str, str]:
    node_xyz_path = node_xyz_path or default_node_xyz_path(case_dir)
    preprocessed_dir = case_dir / preprocessed_dir_name
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    node_df = case_data["node_df"]
    nodes_xyz = np.asarray(case_data["nodes_xyz"], dtype=np.float64)
    node_birth = np.asarray(case_data["node_birth"], dtype=np.float64)
    elements_csv = np.asarray(case_data["elements_csv"], dtype=np.int64)
    element_birth = np.asarray(case_data["element_birth"], dtype=np.float64)
    element_ids = np.asarray(case_data["element_ids"], dtype=np.int64)
    k_node_ids_by_csv = np.asarray(case_data["k_node_ids_by_csv"], dtype=np.int64)
    k_to_csv = case_data["k_to_csv"]

    node_df.to_csv(node_xyz_path, index=False)
    np.save(preprocessed_dir / "nodes_xyz.npy", nodes_xyz)
    np.save(preprocessed_dir / "node_birth.npy", node_birth)
    np.save(preprocessed_dir / "elements_csv.npy", elements_csv)
    np.save(preprocessed_dir / "element_birth.npy", element_birth)
    np.save(preprocessed_dir / "element_ids.npy", element_ids)
    np.save(preprocessed_dir / "k_node_ids_by_csv.npy", k_node_ids_by_csv)
    np.save(preprocessed_dir / "k_to_csv_mapping.npy", k_to_csv)

    info = {
        "case_name": case_dir.name,
        "k_file": str(Path(case_data["kfile"]).name),
        "node_xyz_file": str(node_xyz_path.name),
        "preprocessed_dir": preprocessed_dir_name,
        "source_mode": str(case_data["source_mode"]),
        "birth_source": str(case_data["birth_source"]),
        "n_nodes": int(len(nodes_xyz)),
        "n_elements": int(len(elements_csv)),
        "mapped_nodes": int(len(k_to_csv)),
    }
    with (preprocessed_dir / "preprocessing_info.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    return {
        "node_xyz_path": str(node_xyz_path),
        "preprocessed_dir": str(preprocessed_dir),
    }


def prepare_case_node_index(
    case_dir: Path,
    overwrite_node_xyz: bool = False,
    preprocessed_dir_name: str = "preprocessed_batch5",
) -> Dict[str, object]:
    existing_node_xyz_files = sorted(case_dir.glob("node_xyz_*.csv"))
    existing_node_xyz = existing_node_xyz_files[0] if existing_node_xyz_files else None
    target_node_xyz = existing_node_xyz or default_node_xyz_path(case_dir)

    use_existing_node_xyz = existing_node_xyz is not None and not overwrite_node_xyz
    case_data = build_case_index_data(
        case_dir=case_dir,
        node_xyz_path=target_node_xyz if use_existing_node_xyz else None,
    )
    save_paths = save_case_index_data(
        case_dir=case_dir,
        case_data=case_data,
        node_xyz_path=target_node_xyz,
        preprocessed_dir_name=preprocessed_dir_name,
    )
    case_data.update(save_paths)
    return case_data


def load_case_graph_in_csv_index(
    case_dir: Path,
    min_node_z: float = 0.0,
    z_tol: float = 1e-6,
    preprocessed_dir_name: str = "preprocessed_batch5",
) -> Dict[str, object]:
    case_data = prepare_case_node_index(
        case_dir=case_dir,
        overwrite_node_xyz=False,
        preprocessed_dir_name=preprocessed_dir_name,
    )

    nodes_xyz = np.asarray(case_data["nodes_xyz"], dtype=np.float64)
    node_birth = np.asarray(case_data["node_birth"], dtype=np.float64).copy()
    node_birth[nodes_xyz[:, 2] <= min_node_z + z_tol] = 0.0

    k_node_ids_by_csv = np.asarray(case_data["k_node_ids_by_csv"], dtype=np.int64)
    nodes_df = pd.DataFrame(
        {
            "batch_node_id": np.arange(len(nodes_xyz), dtype=np.int64),
            "k_node_id": k_node_ids_by_csv,
            "x": nodes_xyz[:, 0],
            "y": nodes_xyz[:, 1],
            "z": nodes_xyz[:, 2],
            "birth_time": node_birth,
        }
    )

    return {
        "nodes_df": nodes_df,
        "elements_batch": np.asarray(case_data["elements_csv"], dtype=np.int64),
        "element_birth": np.asarray(case_data["element_birth"], dtype=np.float64),
        "node_xyz_path": Path(str(case_data["node_xyz_path"])),
        "preprocessed_dir": Path(str(case_data["preprocessed_dir"])),
        "birth_source": str(case_data["birth_source"]),
        "source_mode": str(case_data["source_mode"]),
    }
