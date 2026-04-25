"""Preflight checks – verify codex CLI availability before pipeline run.

Run all checks via ``run_preflight(config) -> PreflightResult``.
If any check fails, the pipeline should abort early with a clear message.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from src.executors.codex_runner import CodexConfig, run_codex_exec

logger = logging.getLogger(__name__)


@dataclass
class PreflightCheck:
    """Result of one preflight check."""

    name: str
    passed: bool
    message: str = ""


@dataclass
class PreflightResult:
    """Aggregate result of all preflight checks."""

    checks: list[PreflightCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks)

    def summary(self) -> str:
        lines = []
        for c in self.checks:
            icon = "✅" if c.passed else "❌"
            lines.append(f"  {icon} {c.name}: {c.message}")
        header = "Preflight PASSED" if self.ok else "Preflight FAILED"
        return f"{header}\n" + "\n".join(lines)


def _check_codex_exists(config: CodexConfig) -> PreflightCheck:
    """Verify that the codex command is on PATH."""
    found = shutil.which(config.codex_command)
    if found:
        return PreflightCheck(
            name="codex-on-path",
            passed=True,
            message=f"Found at {found}",
        )
    return PreflightCheck(
        name="codex-on-path",
        passed=False,
        message=(
            f"'{config.codex_command}' not found on PATH. "
            "Install codex or use --codex-command to specify the path."
        ),
    )


def _check_codex_login(config: CodexConfig) -> PreflightCheck:
    """Verify that ``codex login status`` succeeds."""
    try:
        proc = subprocess.run(
            [config.codex_command, "login", "status"],
            capture_output=True,
            text=True,
            timeout=15,
            shell=(sys.platform == "win32"),
        )
    except FileNotFoundError:
        return PreflightCheck(
            name="codex-login",
            passed=False,
            message="Could not run 'codex login status' (command not found)",
        )
    except subprocess.TimeoutExpired:
        return PreflightCheck(
            name="codex-login",
            passed=False,
            message="'codex login status' timed out",
        )

    if proc.returncode == 0:
        status = (proc.stdout.strip() or proc.stderr.strip())
        return PreflightCheck(
            name="codex-login",
            passed=True,
            message=status or "OK",
        )

    return PreflightCheck(
        name="codex-login",
        passed=False,
        message=f"codex login status failed (rc={proc.returncode}): {proc.stderr.strip()}",
    )


def _check_input_dir(input_dir: Path) -> PreflightCheck:
    """Verify that the OCR input directory exists and has readable files."""
    if not input_dir.exists():
        return PreflightCheck(
            name="input-dir",
            passed=False,
            message=f"Input directory does not exist: {input_dir}",
        )
    if not input_dir.is_dir():
        return PreflightCheck(
            name="input-dir",
            passed=False,
            message=f"Input path is not a directory: {input_dir}",
        )
    files = [
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".md", ".txt")
    ]
    if not files:
        return PreflightCheck(
            name="input-dir",
            passed=False,
            message=f"No .md/.txt files found in {input_dir}",
        )
    return PreflightCheck(
        name="input-dir",
        passed=True,
        message=f"{len(files)} document(s) found in {input_dir}",
    )


def _check_output_dir(output_dir: Path) -> PreflightCheck:
    """Verify output directory is writable (create if needed)."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        # Quick write test
        test_file = output_dir / ".preflight_test"
        test_file.write_text("ok")
        test_file.unlink()
        return PreflightCheck(
            name="output-dir",
            passed=True,
            message=f"Writable: {output_dir}",
        )
    except OSError as exc:
        return PreflightCheck(
            name="output-dir",
            passed=False,
            message=f"Cannot write to {output_dir}: {exc}",
        )


def _check_codex_exec_smoke(config: CodexConfig, output_dir: Path) -> PreflightCheck:
    """Verify that ``codex exec`` accepts the configured schema + reasoning effort."""
    schema = {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "message": {"type": "string"},
        },
        "required": ["ok", "message"],
        "additionalProperties": False,
    }
    smoke_prompt = (
        "Return a JSON object that matches the schema exactly. "
        'Use {"ok": true, "message": "smoke"} as the response.'
    )

    smoke_config = CodexConfig(
        codex_command=config.codex_command,
        reasoning_effort=config.reasoning_effort,
        model=config.model,
        sandbox=config.sandbox,
        skip_git_repo_check=config.skip_git_repo_check,
        timeout_seconds=min(config.timeout_seconds, 120),
    )

    with tempfile.TemporaryDirectory(prefix="preflight_", dir=output_dir) as temp_dir:
        artifact_dir = Path(temp_dir) / "codex_exec_smoke"
        result = run_codex_exec(
            prompt=smoke_prompt,
            schema=schema,
            artifact_dir=artifact_dir,
            config=smoke_config,
            max_retries=1,
        )

    if not result.success or not result.parsed:
        return PreflightCheck(
            name="codex-exec-smoke",
            passed=False,
            message=result.error or "codex exec smoke test failed",
        )

    if result.parsed.get("ok") is not True or result.parsed.get("message") != "smoke":
        return PreflightCheck(
            name="codex-exec-smoke",
            passed=False,
            message=f"Unexpected smoke payload: {result.parsed!r}",
        )

    return PreflightCheck(
        name="codex-exec-smoke",
        passed=True,
        message="codex exec accepted schema + reasoning effort override",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_preflight(
    *,
    config: CodexConfig,
    input_dir: Path,
    output_dir: Path,
) -> PreflightResult:
    """Run all preflight checks and return an aggregate result.

    Checks performed:
    1. ``codex`` command is on PATH
    2. ``codex login status`` succeeds
    3. Input directory exists and has .md/.txt files
    4. Output directory is writable
    5. ``codex exec`` schema smoke test succeeds
    """
    result = PreflightResult()

    result.checks.append(_check_codex_exists(config))
    result.checks.append(_check_codex_login(config))
    result.checks.append(_check_input_dir(input_dir))
    result.checks.append(_check_output_dir(output_dir))
    if all(check.passed for check in result.checks):
        result.checks.append(_check_codex_exec_smoke(config, output_dir))

    if result.ok:
        logger.info("Preflight passed: all checks OK")
    else:
        logger.error("Preflight failed:\n%s", result.summary())

    return result
