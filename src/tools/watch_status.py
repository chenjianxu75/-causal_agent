"""Read-only viewer for ``run_state.json`` and per-attempt status files."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_attempt_status_path(doc_dir: Path, run_state: dict[str, Any]) -> Path | None:
    stage = run_state.get("current_stage")
    if not stage:
        return None

    if stage == "step2":
        edge_index = run_state.get("step2", {}).get("current_edge_index")
        if edge_index is None:
            return None
        artifact_dir = doc_dir / "artifacts" / "step2" / f"edge_{edge_index}"
    else:
        artifact_dir = doc_dir / "artifacts" / stage

    if not artifact_dir.exists():
        return None

    statuses = sorted(artifact_dir.glob("status_attempt*.json"))
    return statuses[-1] if statuses else None


def _render_summary(doc_dir: Path) -> str:
    run_state_path = doc_dir / "run_state.json"
    run_state = _load_json(run_state_path)
    if run_state is None:
        return f"run_state.json not found: {run_state_path}"

    lines = [
        f"Document: {run_state.get('doc_name')}",
        f"State: {run_state.get('state')}",
        f"Current stage: {run_state.get('current_stage') or 'none'}",
        f"Elapsed: {run_state.get('total_elapsed_seconds')}s",
        f"Last update: {run_state.get('last_update_at')}",
    ]

    current_stage = run_state.get("current_stage")
    if current_stage == "step2":
        step2 = run_state.get("step2", {})
        lines.extend([
            "",
            "Step 2 progress:",
            f"  completed: {step2.get('completed_edges')} / {step2.get('total_edges')}",
            f"  current edge: {step2.get('current_edge_id')}",
            f"  current edge index: {step2.get('current_edge_index')}",
        ])

    status_path = _resolve_attempt_status_path(doc_dir, run_state)
    if status_path is not None:
        call_status = _load_json(status_path)
        if call_status is not None:
            lines.extend([
                "",
                "Current codex call:",
                f"  status file: {status_path.name}",
                f"  stage: {call_status.get('stage')}",
                f"  attempt: {call_status.get('attempt')}",
                f"  pid: {call_status.get('pid')}",
                f"  state: {call_status.get('state')}",
                f"  timeout: {call_status.get('timeout_seconds')}s",
                f"  stdout: {call_status.get('stdout_bytes')}B",
                f"  stderr: {call_status.get('stderr_bytes')}B",
                f"  last output change: {call_status.get('last_output_change_at')}",
                f"  no output change: {call_status.get('seconds_since_output_change')}s",
            ])
            if call_status.get("edge_id") is not None:
                lines.append(f"  edge id: {call_status.get('edge_id')}")
            if call_status.get("edge_index") is not None:
                lines.append(f"  edge index: {call_status.get('edge_index')}")
            if call_status.get("error"):
                lines.append(f"  error: {call_status.get('error')}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Watch run_state.json for one document.")
    p.add_argument("doc_dir", type=Path, help="Per-document output directory.")
    p.add_argument("--follow", action="store_true", help="Refresh until interrupted.")
    p.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Follow refresh interval in seconds. Default: 2.0",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    while True:
        print(_render_summary(args.doc_dir))
        if not args.follow:
            return 0
        print("\n---\n", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
