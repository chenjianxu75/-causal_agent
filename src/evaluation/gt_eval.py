from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _doc_stem_from_manifest_row(row: dict[str, Any]) -> str:
    return Path(row["ocr_filename"]).stem.rstrip(" .") or "document"


def _edge_map(edges: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {edge["edge_id"]: edge for edge in edges if "edge_id" in edge}


def _compare_fields(pred: dict[str, Any], gt: dict[str, Any]) -> dict[str, bool]:
    return {
        "edge_id": pred.get("edge_id") == gt.get("edge_id"),
        "paper_title": pred.get("paper_title") == gt.get("paper_title"),
        "equation_type": pred.get("equation_type") == gt.get("equation_type"),
        "equation_formula.formula": (
            pred.get("equation_formula", {}).get("formula")
            == gt.get("equation_formula", {}).get("formula")
        ),
        "equation_formula_reported": (
            pred.get("equation_formula_reported") == gt.get("equation_formula_reported")
        ),
        "literature_estimate": (
            pred.get("literature_estimate") == gt.get("literature_estimate")
        ),
        "paper_abstract_present": bool(pred.get("paper_abstract")),
    }


def evaluate_outputs(
    *,
    output_dir: Path,
    gt_dir: Path,
    manifest_path: Path,
    report_path: Path | None = None,
) -> dict[str, Any]:
    manifest = _load_json(manifest_path)

    documents: list[dict[str, Any]] = []
    available_gt_outputs = 0
    missing_gt_outputs = 0
    smoke_only_docs = 0

    for row in manifest:
        doc_stem = _doc_stem_from_manifest_row(row)
        doc_output = output_dir / doc_stem / "edges.json"
        doc_report: dict[str, Any] = {
            "ocr_filename": row["ocr_filename"],
            "doc_stem": doc_stem,
            "has_gt": row["has_gt"],
            "output_exists": doc_output.exists(),
        }

        if not row["has_gt"]:
            smoke_only_docs += 1
            doc_report["status"] = "smoke_only"
            documents.append(doc_report)
            continue

        gt_path = gt_dir / row["gt_filename"]
        doc_report["gt_filename"] = row["gt_filename"]

        if not doc_output.exists():
            missing_gt_outputs += 1
            doc_report["status"] = "missing_output"
            documents.append(doc_report)
            continue

        available_gt_outputs += 1
        pred_edges = _load_json(doc_output)
        gt_edges = _load_json(gt_path)
        pred_map = _edge_map(pred_edges)
        gt_map = _edge_map(gt_edges)

        matched_ids = sorted(set(pred_map) & set(gt_map))
        pred_only = sorted(set(pred_map) - set(gt_map))
        gt_only = sorted(set(gt_map) - set(pred_map))

        per_edge = []
        field_totals = {
            "edge_id": 0,
            "paper_title": 0,
            "equation_type": 0,
            "equation_formula.formula": 0,
            "equation_formula_reported": 0,
            "literature_estimate": 0,
            "paper_abstract_present": 0,
        }

        for edge_id in matched_ids:
            fields = _compare_fields(pred_map[edge_id], gt_map[edge_id])
            for key, matched in fields.items():
                field_totals[key] += int(bool(matched))
            per_edge.append(
                {
                    "edge_id": edge_id,
                    "field_matches": fields,
                    "all_gt_fields_match": all(
                        fields[key]
                        for key in (
                            "edge_id",
                            "paper_title",
                            "equation_type",
                            "equation_formula.formula",
                            "equation_formula_reported",
                            "literature_estimate",
                        )
                    ),
                }
            )

        doc_report.update(
            {
                "status": "evaluated",
                "predicted_edge_count": len(pred_edges),
                "gt_edge_count": len(gt_edges),
                "matched_edge_count": len(matched_ids),
                "pred_only_edge_ids": pred_only,
                "gt_only_edge_ids": gt_only,
                "field_match_counts": field_totals,
                "per_edge": per_edge,
            }
        )
        documents.append(doc_report)

    report = {
        "manifest_total": len(manifest),
        "gt_docs": sum(1 for row in manifest if row["has_gt"]),
        "available_gt_outputs": available_gt_outputs,
        "missing_gt_outputs": missing_gt_outputs,
        "smoke_only_docs": smoke_only_docs,
        "documents": documents,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate pipeline outputs against GT JSON.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=Path("gt") / "output",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "tests" / "fixtures" / "gt_manifest.json",
    )
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate_outputs(
        output_dir=args.output_dir,
        gt_dir=args.gt_dir,
        manifest_path=args.manifest,
        report_path=args.report,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
