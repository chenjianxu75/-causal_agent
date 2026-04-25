"""Document-level runtime status tracking.

Writes a single ``run_state.json`` per document so operators can see:

- which stage is currently running
- how far Step 2 has progressed through per-edge extraction
- whether the document succeeded or failed

The file is updated atomically so external readers never observe a
half-written JSON payload. All public methods take the instance's
``RLock`` so parallel callers (e.g. ``ThreadPoolExecutor`` edge workers
under ``--edge-workers > 1``) cannot tear the in-memory state or the
on-disk JSON.
"""

from __future__ import annotations

import json
import os
import threading
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

_STAGES = ["step0", "step1", "step1_5", "step1_6", "step2", "step2_5", "step3", "step4", "final"]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for _ in range(10):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp_path, path)


def _default_stage_state() -> dict[str, Any]:
    return {
        "state": "pending",
        "attempt": None,
        "elapsed_seconds": None,
    }


class RunStateTracker:
    """Mutable helper that maintains ``run_state.json`` for one document.

    Thread-safe: every public method acquires ``self._lock`` (an ``RLock``
    so helpers that call other methods don't self-deadlock).
    """

    def __init__(self, *, doc_dir: Path, doc_name: str, doc_path: str) -> None:
        self.doc_dir = doc_dir
        self.path = doc_dir / "run_state.json"
        self._lock = threading.RLock()
        self.state: dict[str, Any] = {
            "doc_name": doc_name,
            "doc_path": doc_path,
            "doc_dir": str(doc_dir),
            "state": "pending",
            "current_stage": None,
            "stage_started_at": None,
            "total_elapsed_seconds": 0.0,
            "last_update_at": _now_iso(),
        }
        for stage in _STAGES:
            self.state[stage] = _default_stage_state()
        self.write()

    def write(self) -> None:
        with self._lock:
            self.state["last_update_at"] = _now_iso()
            _write_json_atomic(self.path, self.state)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self.state)

    def start_document(self) -> None:
        with self._lock:
            self.state["state"] = "running"
            self.write()

    def start_stage(
        self,
        stage: str,
        *,
        total_elapsed_seconds: float | None = None,
        **fields: Any,
    ) -> None:
        with self._lock:
            slot = self.state[stage]
            slot["state"] = "running"
            slot.update(fields)
            # Initialize edge tracking fields on stages that do per-edge work.
            slot.setdefault("in_flight_edge_ids", [])
            slot.setdefault("in_flight_edge_indices", [])
            slot.setdefault("last_completed_edge_id", None)
            slot.setdefault("last_completed_edge_index", None)
            slot.setdefault("failed_edge_ids", [])
            self.state["state"] = "running"
            self.state["current_stage"] = stage
            self.state["stage_started_at"] = _now_iso()
            if total_elapsed_seconds is not None:
                self.state["total_elapsed_seconds"] = round(total_elapsed_seconds, 2)
            self.write()

    def update_stage(
        self,
        stage: str,
        *,
        total_elapsed_seconds: float | None = None,
        **fields: Any,
    ) -> None:
        with self._lock:
            slot = self.state[stage]
            slot.update(fields)
            if slot.get("state") == "pending":
                slot["state"] = "running"
            self.state["current_stage"] = stage
            if total_elapsed_seconds is not None:
                self.state["total_elapsed_seconds"] = round(total_elapsed_seconds, 2)
            self.write()

    def finish_stage(
        self,
        stage: str,
        *,
        state: str = "succeeded",
        elapsed_seconds: float | None = None,
        total_elapsed_seconds: float | None = None,
        **fields: Any,
    ) -> None:
        with self._lock:
            slot = self.state[stage]
            slot["state"] = state
            if elapsed_seconds is not None:
                slot["elapsed_seconds"] = round(elapsed_seconds, 2)
            slot.update(fields)
            if total_elapsed_seconds is not None:
                self.state["total_elapsed_seconds"] = round(total_elapsed_seconds, 2)
            if self.state.get("current_stage") == stage and state != "running":
                self.state["current_stage"] = None
            self.write()

    def finish_document(
        self,
        *,
        success: bool,
        error: str | None,
        stage_reached: str,
        elapsed_seconds: float,
        num_edges: int | None = None,
    ) -> None:
        with self._lock:
            self.state["state"] = "succeeded" if success else "failed"
            self.state["current_stage"] = None
            self.state["total_elapsed_seconds"] = round(elapsed_seconds, 2)
            self.state["error"] = error
            self.state["stage_reached"] = stage_reached
            if num_edges is not None:
                self.state["num_edges"] = num_edges
            self.write()

    # ------------------------------------------------------------------
    # Per-edge parallel progress tracking (Step 2 / Step 4B)
    # ------------------------------------------------------------------

    def mark_edge_started(
        self,
        stage: str,
        edge_id: str,
        edge_index: int,
    ) -> None:
        """Record that an edge has started running in ``stage``.

        Appends to the stage's ``in_flight`` lists and refreshes the legacy
        ``current_edge_*`` fields so older monitoring UIs keep working.
        """
        with self._lock:
            slot = self.state[stage]
            slot.setdefault("in_flight_edge_ids", []).append(edge_id)
            slot.setdefault("in_flight_edge_indices", []).append(edge_index)
            self._refresh_current_edge_fields(slot)
            self.state["current_stage"] = stage
            self.write()

    def mark_edge_finished(
        self,
        stage: str,
        edge_id: str,
        edge_index: int,
        *,
        success: bool = True,
    ) -> None:
        """Record edge completion. Handles both success and failure paths.

        - Always removes the edge from ``in_flight_*`` lists.
        - On ``success`` updates ``last_completed_edge_*``.
        - On failure appends to ``failed_edge_ids``.
        - Increments ``completed_edges`` (counts both outcomes — consistent
          with how callers report "processed N/M edges so far").
        """
        with self._lock:
            slot = self.state[stage]
            in_flight_ids = slot.setdefault("in_flight_edge_ids", [])
            in_flight_indices = slot.setdefault("in_flight_edge_indices", [])
            try:
                in_flight_ids.remove(edge_id)
            except ValueError:
                pass
            try:
                in_flight_indices.remove(edge_index)
            except ValueError:
                pass

            if success:
                slot["last_completed_edge_id"] = edge_id
                slot["last_completed_edge_index"] = edge_index
            else:
                slot.setdefault("failed_edge_ids", []).append(edge_id)

            slot["completed_edges"] = slot.get("completed_edges", 0) + 1
            self._refresh_current_edge_fields(slot)
            self.write()

    def _refresh_current_edge_fields(self, slot: dict[str, Any]) -> None:
        """Update legacy ``current_edge_*`` fields so pre-parallel monitors
        keep rendering sensible values."""
        in_flight_ids = slot.get("in_flight_edge_ids") or []
        in_flight_indices = slot.get("in_flight_edge_indices") or []
        if in_flight_ids:
            slot["current_edge_id"] = in_flight_ids[0]
        else:
            slot["current_edge_id"] = slot.get("last_completed_edge_id")
        if in_flight_indices:
            slot["current_edge_index"] = in_flight_indices[0]
        else:
            slot["current_edge_index"] = slot.get("last_completed_edge_index")
