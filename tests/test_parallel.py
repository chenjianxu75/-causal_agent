"""Tests for the parallel-execution layer.

Covers (per PLAN3 §Tests):

- ``test_step2_parallel_preserves_order``
- ``test_step2_parallel_failure_isolated``
- ``test_step2_cache_hit_does_not_create_executor``
- ``test_step4b_parallel_preserves_decisions_order``
- ``test_run_batch_parallel_input_order``
- ``test_run_batch_stem_collision_detected``
- ``test_runstate_thread_safety``
- ``test_cli_parallel_flags``
- ``test_codex_limiter_peak_concurrency``

All tests run with mocked codex calls — no real subprocess work.
A real-codex parallel smoke is gated by ``RUN_PARALLEL_SMOKE=1``
elsewhere (not part of this file).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from src.cli import build_parser
from src.executors.codex_runner import (
    CodexConfig,
    CodexResult,
    _codex_permit,
    configure_codex_limiter,
)
from src.pipeline import orchestrator, step2_extract, step4_audit
from src.pipeline.orchestrator import (
    BatchResult,
    DocumentResult,
    run_batch,
)
from src.pipeline.run_state import RunStateTracker
from src.pipeline.step2_extract import run_step2
from src.pipeline.step4_audit import run_step4
from src.validation.models import (
    EquationFormula,
    EquationFormulaReported,
    HardCheckResult,
    LiteratureEstimate,
    MinimalEdge,
    MuCore,
    PaperInfo,
    PrevalidationRecord,
    Step1Edge,
    Step1Output,
    Step1_5Output,
    Step4ReconstructionOutput,
)


# ---------------------------------------------------------------------------
# Reusable builders (mirror the ones in test_step4_llm.py)
# ---------------------------------------------------------------------------

def _make_step1_edge(
    *,
    edge_index: int,
    edge_id: str | None = None,
    notes: str | None = None,
    has_numeric_estimate: bool | None = True,
    p_value: float | str | None = 0.001,
    effect_scale: str | None = "MD",
    estimate: float | None = -0.25,
    statistical_method: str | None = "linear",
) -> Step1Edge:
    s1 = Step1Edge(
        edge_index=edge_index,
        X="exposure",
        Y="outcome",
        C="control",
        outcome_type="continuous",
        effect_scale=effect_scale,
        estimate=estimate,
        ci=None,
        p_value=p_value,
        significant=True,
        source="Table 2",
        has_numeric_estimate=has_numeric_estimate,
        statistical_method=statistical_method,
        adjustment_variables=[],
        priority="primary",
        notes=notes,
    )
    s1.__dict__["edge_id"] = edge_id or f"EV-2024-Foo#{edge_index}"
    return s1


def _make_preval(
    *,
    edge_index: int,
    family: str = "difference",
    mu_type: str = "MD",
    scale: str = "identity",
) -> PrevalidationRecord:
    return PrevalidationRecord(
        edge_index=edge_index,
        equation_type="E1",
        model="linear",
        mu=MuCore(family=family, type=mu_type, scale=scale),
        formula_skeleton="E[Y] = α + β·X",
        id_strategy="observational",
        theta_hat=None,
        ci=[None, None],
        reported_value=None,
        reported_ci=None,
        hard_check=HardCheckResult(
            edge_index=edge_index, checks=[], passed=True, missing_values=[],
        ),
        soft_issues=[],
        reasoning_chain=[],
        adjustment_variables=[],
    )


def _make_minimal_edge(
    *,
    edge_id: str,
    theta_hat: float | None = None,
) -> MinimalEdge:
    return MinimalEdge(
        edge_id=edge_id,
        paper_title="Test paper",
        paper_abstract="Abstract.",
        equation_type="E1",
        equation_formula=EquationFormula(formula="E[Y] = α + β·X"),
        equation_formula_reported=EquationFormulaReported(
            equation="E[Y] = α + β·X",
            source="extracted",
            model_type="linear",
            link_function="identity",
            effect_measure="MD",
            X="X",
            Y="Y",
            Z=[],
        ),
        literature_estimate=LiteratureEstimate(
            theta_hat=theta_hat,
            ci=[None, None],
            ci_level=0.95,
            design="cohort",
            grade="B",
            model="linear",
            adjustment_set=[],
            equation_type="E1",
            equation_formula="E[Y] = α + β·X",
        ),
    )


def _build_step1_inputs(
    n_edges: int,
) -> tuple[Step1Output, Step1_5Output, list[Step1Edge], list[PrevalidationRecord]]:
    edges = [_make_step1_edge(edge_index=i + 1) for i in range(n_edges)]
    prevals = [_make_preval(edge_index=i + 1) for i in range(n_edges)]
    paper_info = PaperInfo(
        first_author="Foo",
        year=2024,
        doi=None,
        short_title=None,
        paper_title="Test paper",
        paper_abstract="Abstract.",
    )
    s1 = Step1Output(paper_info=paper_info, edges=edges)
    s15 = Step1_5Output(
        total_edges=n_edges,
        hard_check_passed=n_edges,
        hard_check_failed=0,
        equation_type_distribution={"E1": n_edges},
        records=prevals,
    )
    return s1, s15, edges, prevals


# ---------------------------------------------------------------------------
# 1. Step 2 parallel correctness
# ---------------------------------------------------------------------------

class TestStep2Parallel:
    def test_step2_parallel_preserves_order(self, tmp_path: Path):
        """8 edges, edge_workers=4, completion order varies but
        extracted_edges is sorted by edge_index."""
        n = 8
        s1, s15, _, _ = _build_step1_inputs(n)

        # Each call sleeps a per-edge amount so completion order is shuffled.
        # Edge 1 sleeps longest, edge 8 shortest → completion order ≠ submit
        # order.
        delays = {i + 1: (n - i) * 0.05 for i in range(n)}

        def fake_codex(*, prompt, schema, artifact_dir, config,
                       pydantic_model, max_retries, status_extras):
            edge_idx = status_extras["edge_index"]
            time.sleep(delays[edge_idx])
            edge = _make_minimal_edge(
                edge_id=status_extras["edge_id"],
                theta_hat=-0.25,
            )
            return CodexResult(success=True, validated=edge, returncode=0)

        with patch.object(step2_extract, "run_codex_exec", side_effect=fake_codex):
            edges = run_step2(
                ocr_text="some ocr text",
                step1_output=s1,
                step1_5_output=s15,
                evidence_type="associational",
                doc_dir=tmp_path,
                config=CodexConfig(),
                edge_workers=4,
            )

        # Output ordered by edge_index (not completion order).
        assert [e.edge_id for e in edges] == [
            f"EV-2024-Foo#{i + 1}" for i in range(n)
        ]
        # Every slot filled — no edge silently dropped.
        assert len(edges) == n

    def test_step2_parallel_failure_isolated(self, tmp_path: Path):
        """One edge worker raises; the other 7 still complete and produce
        a deterministic shell-edge for the failed one."""
        n = 8
        s1, s15, _, _ = _build_step1_inputs(n)

        def fake_codex(*, prompt, schema, artifact_dir, config,
                       pydantic_model, max_retries, status_extras):
            if status_extras["edge_index"] == 3:
                raise RuntimeError("synthetic worker failure")
            edge = _make_minimal_edge(
                edge_id=status_extras["edge_id"],
                theta_hat=-0.25,
            )
            return CodexResult(success=True, validated=edge, returncode=0)

        with patch.object(step2_extract, "run_codex_exec", side_effect=fake_codex):
            edges = run_step2(
                ocr_text="ocr",
                step1_output=s1,
                step1_5_output=s15,
                evidence_type="associational",
                doc_dir=tmp_path,
                config=CodexConfig(),
                edge_workers=4,
            )

        assert len(edges) == n
        # Edge 3 is a shell edge — non-failing edges have theta_hat=-0.25
        # from the mock, edge 3 has whatever the shell-edge fallback sets.
        for i, e in enumerate(edges, 1):
            assert e.edge_id == f"EV-2024-Foo#{i}"

    def test_step2_cache_hit_does_not_create_executor(self, tmp_path: Path):
        """When resume hits the cache, no ThreadPoolExecutor is created
        and run_codex_exec is never called."""
        n = 4
        s1, s15, _, _ = _build_step1_inputs(n)

        # Pre-populate cache: run once with edge_workers=1 + mocked codex.
        def fake_codex(*, prompt, schema, artifact_dir, config,
                       pydantic_model, max_retries, status_extras):
            edge = _make_minimal_edge(
                edge_id=status_extras["edge_id"],
                theta_hat=-0.25,
            )
            return CodexResult(success=True, validated=edge, returncode=0)

        with patch.object(step2_extract, "run_codex_exec", side_effect=fake_codex):
            run_step2(
                ocr_text="ocr",
                step1_output=s1,
                step1_5_output=s15,
                evidence_type="associational",
                doc_dir=tmp_path,
                config=CodexConfig(),
                edge_workers=1,
            )

        # Now resume — neither codex nor the executor should be touched.
        with patch.object(step2_extract, "run_codex_exec") as mock_codex, \
             patch.object(step2_extract.futures, "ThreadPoolExecutor") as mock_pool:
            edges = run_step2(
                ocr_text="ocr",
                step1_output=s1,
                step1_5_output=s15,
                evidence_type="associational",
                doc_dir=tmp_path,
                config=CodexConfig(),
                resume=True,
                edge_workers=8,  # would build a pool if cache missed
            )

        mock_codex.assert_not_called()
        mock_pool.assert_not_called()
        assert len(edges) == n


# ---------------------------------------------------------------------------
# 2. Step 4B parallel
# ---------------------------------------------------------------------------

class TestStep4BParallel:
    def test_step4b_parallel_preserves_decisions_order(self, tmp_path: Path):
        """4 missing-theta edges, edge_workers=4, mocked LLM returns vary
        per edge. edge_decisions stays in input order."""
        n = 4
        s1, s15, _, _ = _build_step1_inputs(n)

        edges_in = [
            _make_minimal_edge(edge_id=f"EV-2024-Foo#{i + 1}", theta_hat=None)
            for i in range(n)
        ]

        def make_proposal(idx: int, accepted: bool) -> Step4ReconstructionOutput:
            # Even idx → good (will pass), odd → bad (no evidence)
            if accepted:
                return Step4ReconstructionOutput(
                    can_reconstruct=True,
                    reported_effect_value=-0.25,
                    theta_hat=-0.25,
                    evidence_text="6.62 vs 6.87",
                    calculation="6.62 - 6.87 = -0.25",
                    confidence="high",
                )
            return Step4ReconstructionOutput(
                can_reconstruct=True,
                reported_effect_value=-0.25,
                theta_hat=-0.25,
                evidence_text="9.99 vs 8.88",  # not in OCR
                calculation="9.99 - 8.88 = 1.11",
                confidence="high",
            )

        ocr = "Group means 6.62 vs 6.87 hours per night; P < 0.001"

        # Vary delays so completion order is reversed from submit order.
        delays = {i: (n - i) * 0.04 for i in range(n)}

        def fake_llm(*, edge, step1_edge, preval, ocr_text, doc_dir, config):
            edge_idx = edge.edge_id  # "EV-2024-Foo#k"
            k = int(edge_idx.rsplit("#", 1)[-1])
            time.sleep(delays[k - 1])
            return make_proposal(k, accepted=(k % 2 == 0)), None

        with patch.object(step4_audit, "run_step4_llm_reconstruction", side_effect=fake_llm):
            kept, report = run_step4(
                edges=edges_in,
                step1_output=s1,
                step1_5_output=s15,
                ocr_text=ocr,
                doc_dir=tmp_path,
                enable_llm_audit=True,
                config=CodexConfig(),
                edge_workers=4,
            )

        decisions = report["edge_decisions"]
        # Order = input order, NOT completion order.
        assert [d["edge_id"] for d in decisions] == [
            f"EV-2024-Foo#{i + 1}" for i in range(n)
        ]
        # Even idx kept, odd dropped.
        accepted_ids = [
            d["edge_id"] for d in decisions if d["llm_reconstruction_accepted"]
        ]
        assert sorted(accepted_ids) == ["EV-2024-Foo#2", "EV-2024-Foo#4"]
        assert len(kept) == 2


# ---------------------------------------------------------------------------
# 3. run_batch parallel
# ---------------------------------------------------------------------------

class TestRunBatchParallel:
    def test_run_batch_parallel_input_order(self, tmp_path: Path):
        """3 documents, doc_workers=3; BatchResult.documents in input order
        regardless of completion timing."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"

        names = ["a_paper.md", "b_paper.md", "c_paper.md"]
        delays = {"a_paper.md": 0.10, "b_paper.md": 0.02, "c_paper.md": 0.06}
        for name in names:
            (input_dir / name).write_text("ocr content", encoding="utf-8-sig")

        def fake_run_doc(*, doc_path, output_dir, codex_config, **kwargs):
            time.sleep(delays[doc_path.name])
            return DocumentResult(
                doc_name=doc_path.name,
                doc_path=str(doc_path),
                doc_dir=str(output_dir / doc_path.stem),
                success=True,
                num_edges=1,
                elapsed_seconds=delays[doc_path.name],
            )

        with patch.object(orchestrator, "run_document", side_effect=fake_run_doc):
            batch = run_batch(
                input_dir=input_dir,
                output_dir=output_dir,
                codex_config=CodexConfig(),
                doc_workers=3,
            )

        assert isinstance(batch, BatchResult)
        assert batch.total == 3
        assert batch.succeeded == 3
        assert [d.doc_name for d in batch.documents] == names

    def test_run_batch_stem_collision_detected(self, tmp_path: Path):
        """Two OCR files that sanitize to the same stem → ValueError."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        # Both '_safe_doc_stem' implementations strip trailing space/dot, so
        # 'paper.md' and 'paper .md' both become 'paper'.
        (input_dir / "paper.md").write_text("a", encoding="utf-8-sig")
        (input_dir / "paper .md").write_text("b", encoding="utf-8-sig")

        with pytest.raises(ValueError, match="collision"):
            run_batch(
                input_dir=input_dir,
                output_dir=tmp_path / "output",
                codex_config=CodexConfig(),
                doc_workers=2,
            )


# ---------------------------------------------------------------------------
# 4. RunStateTracker thread-safety
# ---------------------------------------------------------------------------

class TestRunStateThreadSafety:
    def test_runstate_thread_safety(self, tmp_path: Path):
        """50 threads slamming start_stage / mark_edge_started/finished /
        finish_stage; final run_state.json is valid JSON with consistent
        bookkeeping."""
        import json as _json

        rs = RunStateTracker(
            doc_dir=tmp_path,
            doc_name="test.md",
            doc_path=str(tmp_path / "test.md"),
        )
        rs.start_document()
        rs.start_stage("step2", total_edges=50)

        def worker(i: int) -> None:
            edge_id = f"E#{i}"
            rs.mark_edge_started("step2", edge_id, i)
            time.sleep(0.001)  # encourage interleaving
            rs.mark_edge_finished("step2", edge_id, i, success=(i % 5 != 0))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        rs.finish_stage("step2", elapsed_seconds=1.0)

        # File is valid JSON
        data = _json.loads(rs.path.read_text(encoding="utf-8"))
        step2 = data["step2"]
        # Every edge accounted for
        assert step2["completed_edges"] == 50
        # In-flight emptied at end
        assert step2["in_flight_edge_ids"] == []
        assert step2["in_flight_edge_indices"] == []
        # Every 5th edge (i=0,5,10,...,45) failed → 10 failures
        assert len(step2["failed_edge_ids"]) == 10


# ---------------------------------------------------------------------------
# 5. CLI parallel flags
# ---------------------------------------------------------------------------

class TestCliParallelFlags:
    def test_cli_parallel_flags(self):
        parser = build_parser()
        args = parser.parse_args([
            "--doc-workers", "3",
            "--edge-workers", "5",
            "--max-codex-concurrent", "96",
            "--preflight-only",
        ])
        assert args.doc_workers == 3
        assert args.edge_workers == 5
        assert args.max_codex_concurrent == 96

    def test_cli_workers_flag_removed(self):
        """--workers is gone; argparse should reject it."""
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--workers", "4"])

    def test_cli_parallel_defaults_are_serial(self):
        """No flags → serial behavior (1, 1, 0)."""
        parser = build_parser()
        args = parser.parse_args([])
        assert args.doc_workers == 1
        assert args.edge_workers == 1
        assert args.max_codex_concurrent == 0


# ---------------------------------------------------------------------------
# 6. Codex limiter peak concurrency
# ---------------------------------------------------------------------------

class TestCodexLimiter:
    def test_codex_limiter_peak_concurrency(self):
        """20 threads all enter `_codex_permit`; limiter capped at 4 ⇒
        peak observed concurrency never exceeds 4."""
        configure_codex_limiter(4)
        try:
            peak = 0
            current = 0
            lock = threading.Lock()

            def worker() -> None:
                nonlocal peak, current
                with _codex_permit():
                    with lock:
                        current += 1
                        peak = max(peak, current)
                    time.sleep(0.05)
                    with lock:
                        current -= 1

            threads = [threading.Thread(target=worker) for _ in range(20)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert peak <= 4
            assert peak >= 1  # sanity: limiter didn't deadlock everyone
        finally:
            configure_codex_limiter(0)  # reset

    def test_codex_limiter_unlimited_when_zero(self):
        """When configured with 0, the permit is a no-op."""
        configure_codex_limiter(0)
        peak = 0
        current = 0
        lock = threading.Lock()

        def worker() -> None:
            nonlocal peak, current
            with _codex_permit():
                with lock:
                    current += 1
                    peak = max(peak, current)
                time.sleep(0.02)
                with lock:
                    current -= 1

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # No limiter, so peak should approach 10 (allow some scheduling slack).
        assert peak >= 5

    def test_codex_limiter_releases_on_exception(self):
        """Permit is released even when the protected block raises."""
        configure_codex_limiter(2)
        try:
            with pytest.raises(RuntimeError):
                with _codex_permit():
                    raise RuntimeError("boom")

            # If the permit leaked, this 3rd acquire would block forever.
            ok = []

            def worker() -> None:
                with _codex_permit():
                    ok.append(1)

            threads = [threading.Thread(target=worker) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=2)

            assert all(not t.is_alive() for t in threads)
            assert len(ok) == 3
        finally:
            configure_codex_limiter(0)
