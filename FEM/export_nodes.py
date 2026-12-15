"""
Export node_xyz_<case>.csv in the same node order used by gamma2 temperature
batch outputs.

This script intentionally reads element birth from the .k file *DEFINE_CURVE
section and ignores any sibling *_birth.csv file. That matches gamma2/domain_mgr
solver ordering for the temp_temp_batches Node_ID index.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


from case_node_index_utils import (  # noqa: E402
    build_generated_node_xyz_from_k,
    find_single_file,
    load_element_birth_from_k_define_curve,
    parse_k_case,
)


def compare_node_xyz(output_csv: Path, reference_csv: Path) -> Dict[str, Any]:
    out_df = pd.read_csv(output_csv)
    ref_df = pd.read_csv(reference_csv)

    if "Node_ID" in out_df.columns:
        out_df = out_df.sort_values("Node_ID").reset_index(drop=True)
    if "Node_ID" in ref_df.columns:
        ref_df = ref_df.sort_values("Node_ID").reset_index(drop=True)

    required = ["x", "y", "z"]
    for path, df in [(output_csv, out_df), (reference_csv, ref_df)]:
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")

    out_xyz = out_df[required].to_numpy(dtype=np.float64)
    ref_xyz = ref_df[required].to_numpy(dtype=np.float64)
    same_shape = out_xyz.shape == ref_xyz.shape
    comparison: Dict[str, Any] = {
        "reference_csv": str(reference_csv),
        "same_shape": bool(same_shape),
        "output_rows": int(out_xyz.shape[0]),
        "reference_rows": int(ref_xyz.shape[0]),
    }
    if not same_shape:
        return comparison

    diff = np.linalg.norm(out_xyz - ref_xyz, axis=1)
    comparison.update(
        {
            "same_by_row_strict": bool(np.array_equal(out_xyz, ref_xyz)),
            "same_by_row_allclose_atol_1e-9": bool(
                np.allclose(out_xyz, ref_xyz, atol=1e-9, rtol=0.0)
            ),
            "different_rows_gt_1e-9": int(np.count_nonzero(diff > 1e-9)),
            "max_same_index_distance": float(diff.max()) if diff.size else 0.0,
            "mean_same_index_distance": float(diff.mean()) if diff.size else 0.0,
        }
    )
    return comparison


def export_gamma2_node_xyz(
    case_dir: Path, output_csv: Path, overwrite: bool
) -> Dict[str, Any]:
    case_dir = case_dir.resolve()
    kfile = find_single_file(case_dir, "*.k")
    if output_csv.exists() and not overwrite:
        raise FileExistsError(
            f"Output exists, pass --overwrite to replace: {output_csv}"
        )

    k_info = parse_k_case(kfile)
    element_birth = load_element_birth_from_k_define_curve(kfile, k_info["element_ids"])
    generated = build_generated_node_xyz_from_k(
        k_node_ids=k_info["node_ids"],
        k_node_xyz=k_info["node_xyz"],
        element_node_ids=k_info["element_node_ids"],
        element_birth=element_birth,
        element_ids=k_info["element_ids"],
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    generated["node_df"].to_csv(output_csv, index=False)

    return {
        "case_dir": str(case_dir),
        "kfile": str(kfile),
        "output_csv": str(output_csv),
        "source": f"{kfile.name}:*DEFINE_CURVE",
        "node_order": "gamma2_domain_mgr_temp_batch_node_id",
        "n_nodes": int(len(generated["node_df"])),
        "n_elements": int(len(k_info["element_ids"])),
        "element_birth_min": float(np.min(element_birth))
        if len(element_birth)
        else None,
        "element_birth_max": float(np.max(element_birth))
        if len(element_birth)
        else None,
        "node_birth_min": float(np.min(generated["node_birth"]))
        if len(generated["node_birth"])
        else None,
        "node_birth_max": float(np.max(generated["node_birth"]))
        if len(generated["node_birth"])
        else None,
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export node_xyz CSV in gamma2 temp_temp_batches Node_ID order."
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="Case directory containing a .k file",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Output CSV path. Default: <case-dir>/node_xyz_<k-stem>_gamma2.csv",
    )
    parser.add_argument(
        "--compare-csv",
        type=Path,
        default=None,
        help="Optional existing node_xyz CSV to compare",
    )
    parser.add_argument(
        "--summary-json", type=Path, default=None, help="Optional summary JSON path"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV if it already exists",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    case_dir = args.case_dir.resolve()
    kfile = find_single_file(case_dir, "*.k")
    output_csv = (
        args.output_csv.resolve()
        if args.output_csv is not None
        else (case_dir / f"node_xyz_{kfile.stem}_gamma2.csv").resolve()
    )
    summary_json = (
        args.summary_json.resolve()
        if args.summary_json is not None
        else output_csv.with_suffix(".summary.json")
    )

    summary = export_gamma2_node_xyz(
        case_dir=case_dir, output_csv=output_csv, overwrite=bool(args.overwrite)
    )
    if args.compare_csv is not None:
        summary["comparison"] = compare_node_xyz(
            output_csv=output_csv, reference_csv=args.compare_csv.resolve()
        )

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
