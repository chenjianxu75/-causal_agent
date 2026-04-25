"""Smoke test for the codex_runner A1 fix.

Run with::

    .venv\\Scripts\\python.exe tests\\smoke_codex_runner.py

Test 1 verifies _kill_process_tree on a synthetic sleep process (no codex
cost). Test 2 verifies the success path with a tiny real codex call.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.executors.codex_runner import (  # noqa: E402
    CodexConfig,
    _kill_process_tree,
    run_codex_exec,
)


def test_kill_tree_on_sleep() -> bool:
    """Spawn powershell Start-Sleep 60s, kill its tree, expect <2s wallclock."""
    print("\n[test 1] _kill_process_tree on powershell Start-Sleep 60 ...")
    proc = subprocess.Popen(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", "Start-Sleep -Seconds 60"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    print(f"  spawned pid={proc.pid}")
    t0 = time.monotonic()
    _kill_process_tree(proc.pid)
    proc.wait(timeout=10)
    elapsed = time.monotonic() - t0
    print(f"  killed + reaped in {elapsed:.2f}s (rc={proc.returncode})")
    ok = elapsed < 5 and proc.returncode is not None
    print(f"  result: {'PASS' if ok else 'FAIL'}")
    return ok


def test_codex_success_path() -> bool:
    """Tiny real codex call, verify Popen + communicate + artifact write + parse."""
    print("\n[test 2] run_codex_exec success path with a trivial prompt ...")
    with tempfile.TemporaryDirectory() as td:
        artifact_dir = Path(td) / "step_smoke"
        config = CodexConfig(
            reasoning_effort="low",
            sandbox="read-only",
            timeout_seconds=120,
        )
        schema = {
            "type": "object",
            "properties": {"reply": {"type": "string"}},
            "required": ["reply"],
            "additionalProperties": False,
        }
        prompt = (
            "Respond with EXACTLY this JSON object and nothing else: "
            '{"reply": "ok"}'
        )
        t0 = time.monotonic()
        result = run_codex_exec(
            prompt=prompt,
            schema=schema,
            artifact_dir=artifact_dir,
            config=config,
            max_retries=1,
        )
        elapsed = time.monotonic() - t0
        print(f"  elapsed: {elapsed:.1f}s")
        print(f"  success: {result.success}")
        print(f"  returncode: {result.returncode}")
        print(f"  parsed: {result.parsed}")
        print(f"  error: {result.error}")
        artifacts = sorted(p.name for p in artifact_dir.iterdir())
        print(f"  artifacts: {artifacts}")
        ok = (
            result.success
            and result.parsed is not None
            and "reply" in result.parsed
            and "stdout_attempt1.log" in artifacts
            and "stderr_attempt1.log" in artifacts
        )
        print(f"  result: {'PASS' if ok else 'FAIL'}")
        return ok


if __name__ == "__main__":
    results = [
        test_kill_tree_on_sleep(),
        test_codex_success_path(),
    ]
    print("\n=== summary ===")
    print(f"  passed: {sum(results)}/{len(results)}")
    sys.exit(0 if all(results) else 1)
