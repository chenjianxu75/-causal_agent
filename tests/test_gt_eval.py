from __future__ import annotations

from pathlib import Path

from src.evaluation.gt_eval import evaluate_outputs


def test_gt_evaluation_reports_available_and_missing_outputs(
    copied_cached_output: dict[str, Path],
    gt_root: Path,
    gt_manifest_path: Path,
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "gt_eval_report.json"
    report = evaluate_outputs(
        output_dir=copied_cached_output["output_dir"],
        gt_dir=gt_root,
        manifest_path=gt_manifest_path,
        report_path=report_path,
    )

    assert report["manifest_total"] == 10
    assert report["gt_docs"] == 9
    assert report["available_gt_outputs"] == 1
    assert report["missing_gt_outputs"] == 8
    assert report["smoke_only_docs"] == 1
    assert report_path.exists()

    jaiswal = next(
        doc
        for doc in report["documents"]
        if doc["doc_stem"] == "Association of Sleep Duration and Variability With Body Mass Index"
    )
    assert jaiswal["status"] == "evaluated"
    assert jaiswal["predicted_edge_count"] == 4
    assert jaiswal["gt_edge_count"] == 2
    assert jaiswal["matched_edge_count"] == 2
    assert jaiswal["pred_only_edge_ids"] == ["EV-2020-Jaiswal#3", "EV-2020-Jaiswal#4"]
