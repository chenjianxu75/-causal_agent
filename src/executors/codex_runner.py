"""``codex exec`` executor – the single LLM backend for the pipeline.

Responsibilities:
1. Build the argv for ``codex exec``
2. Write all per-call artifacts (prompt.txt, schema.json, command.json,
   stdout.log, stderr.log, raw_output.json, parsed_output.json)
3. Run with retry (1 retry on failure) as specified in PLAN.md
4. Parse & validate JSON output against the stage's Pydantic model
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, IO, Iterator, Type

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

# Status file refresh + heartbeat log cadence (seconds).
STATUS_INTERVAL_SECONDS = 5
HEARTBEAT_INTERVAL_SECONDS = 30


# ---------------------------------------------------------------------------
# Global codex concurrency limiter
# ---------------------------------------------------------------------------
#
# Local stress tests with gpt-5.5/xhigh and 45KB MinimalEdge prompts found
# 140 conservative, 150 aggressive-but-clean in one run, and 158+ near the
# rate-limit / long-tail timeout boundary. A module-level BoundedSemaphore caps
# peak concurrency across every caller thread; CLI / tests configure it once
# with ``configure_codex_limiter``. ``None`` means unlimited.

_codex_limiter: threading.BoundedSemaphore | None = None


def configure_codex_limiter(max_concurrent: int | None) -> None:
    """Install (or clear) the global codex concurrency limiter.

    * ``0`` or ``None`` disables the limiter entirely.
    * A positive integer installs a fresh ``BoundedSemaphore(n)``.

    Tests and CLI call this once before any codex work is submitted.
    """
    global _codex_limiter
    if max_concurrent is None or max_concurrent <= 0:
        _codex_limiter = None
        logger.debug("codex limiter disabled (unlimited)")
        return
    _codex_limiter = threading.BoundedSemaphore(max_concurrent)
    logger.debug("codex limiter installed: max_concurrent=%d", max_concurrent)


@contextlib.contextmanager
def _codex_permit() -> Iterator[None]:
    """Hold a limiter permit for the enclosed block.

    No-op when the limiter is unconfigured. Always releases in ``finally``
    so timeouts / kills / unexpected exceptions cannot leak a permit.
    """
    limiter = _codex_limiter
    if limiter is None:
        yield
        return
    limiter.acquire()
    try:
        yield
    finally:
        limiter.release()


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CodexConfig:
    """Immutable configuration for codex exec calls."""

    codex_command: str = "codex"
    reasoning_effort: str = "xhigh"
    model: str | None = None          # None → use codex default
    sandbox: str = "read-only"
    skip_git_repo_check: bool = True
    timeout_seconds: int = 600        # 10 min per call
    stage: str = ""                   # tag written into status_attemptN.json


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class CodexResult:
    """Holds everything from a single codex exec invocation."""

    success: bool
    parsed: dict[str, Any] | None = None
    validated: BaseModel | None = None
    raw_stdout: str = ""
    raw_stderr: str = ""
    returncode: int = -1
    error: str | None = None
    prompt_hash: str = ""
    schema_hash: str = ""
    attempt: int = 1


# ---------------------------------------------------------------------------
# Artifact persistence
# ---------------------------------------------------------------------------

def _write_artifact(artifact_dir: Path, name: str, content: str) -> Path:
    """Write a text artifact and return its path."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    p = artifact_dir / name
    p.write_text(content, encoding="utf-8")
    return p


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

def _extract_json(raw: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from raw model output.

    Tries in order:
    1. Direct ``json.loads``
    2. Fenced code block (```json ... ```)
    3. First ``{...}`` substring
    """
    import re

    text = raw.strip()

    # 1) direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2) fenced code block
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3) first { ... }
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Process tree management
# ---------------------------------------------------------------------------

def _kill_process_tree(pid: int) -> str | None:
    """Kill ``pid`` and every descendant.

    On Windows ``Popen.kill()`` only signals the direct child. For
    ``codex`` the real work runs in descendants (``cmd.exe → codex.cmd →
    node.exe``) which stay alive as orphans and keep the pipe handles
    open, blocking the post-timeout ``communicate()`` forever. We use
    ``taskkill /T /F`` to walk the tree.
    """
    if sys.platform == "win32":
        try:
            result = subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
            if result.returncode != 0:
                stderr = result.stderr
                stdout = result.stdout
                if isinstance(stderr, bytes):
                    stderr = stderr.decode("utf-8", errors="replace")
                if isinstance(stdout, bytes):
                    stdout = stdout.decode("utf-8", errors="replace")
                stderr = stderr.strip()
                stdout = stdout.strip()
                msg = stderr or stdout or f"taskkill returned rc={result.returncode}"
                logger.warning("taskkill reported failure for pid=%d: %s", pid, msg)
                return msg
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("taskkill failed for pid=%d: %s", pid, exc)
            return str(exc)
    else:
        import signal
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return None
        except OSError as exc:
            logger.warning("kill failed for pid=%d: %s", pid, exc)
            return str(exc)
    return None


# ---------------------------------------------------------------------------
# Status file (atomic)
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    """Local-tz ISO 8601 timestamp, e.g. ``2026-04-24T00:19:24+08:00``."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_status_atomic(
    artifact_dir: Path,
    attempt: int,
    payload: dict[str, Any],
) -> None:
    """Write ``status_attemptN.json`` atomically (tmp + os.replace).

    Readers (e.g. watch_status) never see a half-written file because
    ``os.replace`` is atomic on both POSIX and Windows.
    """
    artifact_dir.mkdir(parents=True, exist_ok=True)
    final_path = artifact_dir / f"status_attempt{attempt}.json"
    # At very high Windows concurrency, a fixed tmp name can briefly collide
    # with antivirus/indexer/file-cache handles. Use a per-thread tmp file and
    # retry the final replace; status files are observability-only, so a final
    # failed refresh should not crash the worker.
    tmp_path = artifact_dir / (
        f".status_attempt{attempt}.{threading.get_ident()}.{time.monotonic_ns()}.tmp"
    )
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for retry in range(5):
        try:
            os.replace(tmp_path, final_path)
            return
        except PermissionError:
            if retry == 4:
                logger.warning(
                    "status write skipped after PermissionError: %s -> %s",
                    tmp_path,
                    final_path,
                )
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return
            time.sleep(0.05 * (retry + 1))


# ---------------------------------------------------------------------------
# Core executor
# ---------------------------------------------------------------------------

def run_codex_exec(
    *,
    prompt: str,
    schema: dict[str, Any],
    artifact_dir: Path,
    config: CodexConfig = CodexConfig(),
    pydantic_model: Type[BaseModel] | None = None,
    max_retries: int = 2,
    status_extras: dict[str, Any] | None = None,
) -> CodexResult:
    """Run ``codex exec`` with the given prompt and JSON schema.

    Parameters
    ----------
    prompt : str
        The full prompt text (sent via stdin).
    schema : dict
        JSON Schema dict to pass via ``--output-schema``.
    artifact_dir : Path
        Directory where all per-call artifacts are written.
    config : CodexConfig
        Executor configuration.
    pydantic_model : Type[BaseModel] | None
        If provided, the parsed JSON is validated against this model.
    max_retries : int
        Total attempts (default 2 = 1 original + 1 retry per PLAN.md).

    Returns
    -------
    CodexResult
        Contains the parsed/validated output or error information.
    """
    prompt_hash = _sha256(prompt)
    schema_str = json.dumps(schema, ensure_ascii=False, indent=2)
    schema_hash = _sha256(schema_str)

    # Write schema to a temp file that codex can read
    schema_path = _write_artifact(artifact_dir, "schema.json", schema_str)
    _write_artifact(artifact_dir, "prompt.txt", prompt)

    # Resolve codex to an absolute executable path up front so we can drop
    # shell=True (which on Windows wraps us in cmd.exe and breaks kill).
    resolved_codex = shutil.which(config.codex_command)
    if resolved_codex is None:
        msg = f"codex command not found on PATH: {config.codex_command!r}"
        logger.error(msg)
        return CodexResult(
            success=False,
            error=msg,
            prompt_hash=prompt_hash,
            schema_hash=schema_hash,
        )

    last_result = CodexResult(
        success=False,
        prompt_hash=prompt_hash,
        schema_hash=schema_hash,
    )

    status_extras = status_extras or {}

    for attempt in range(1, max_retries + 1):
        logger.info(
            "codex exec attempt %d/%d  artifact_dir=%s",
            attempt, max_retries, artifact_dir,
        )

        # Build argv
        argv = [resolved_codex, "exec"]

        if config.model:
            argv.extend(["--model", config.model])

        last_message_path = artifact_dir / f"last_message_attempt{attempt}.txt"

        argv.extend([
            "--output-schema", str(schema_path),
            "--sandbox", config.sandbox,
            "--output-last-message", str(last_message_path),
        ])

        if config.skip_git_repo_check:
            argv.append("--skip-git-repo-check")

        # reasoning effort via config override
        argv.extend(["-c", f"model_reasoning_effort=\"{config.reasoning_effort}\""])

        # prompt via stdin (pass "-" as prompt arg)
        argv.append("-")

        # Persist the command for debugging
        cmd_info = {
            "argv": argv,
            "attempt": attempt,
            "timeout": config.timeout_seconds,
            "prompt_hash": prompt_hash,
            "schema_hash": schema_hash,
        }
        _write_artifact(
            artifact_dir,
            f"command_attempt{attempt}.json",
            json.dumps(cmd_info, indent=2),
        )

        # Run — Popen with live pipe drain + tree-kill on timeout.
        # Sidecar threads handle stdin write, stdout drain to file, stderr
        # drain to file, and a status updater that refreshes
        # status_attemptN.json every STATUS_INTERVAL_SECONDS so external
        # observers can see liveness in flight.
        #
        # The live codex subprocess lifecycle is held inside ``_codex_permit``
        # so a global BoundedSemaphore caps peak concurrent codex calls.
        # The permit is released as soon as wait/timeout/kill cleanup finishes;
        # reader/status thread joins and JSON parsing happen outside the cap.
        # The context manager releases in ``finally`` even if we ``return`` out
        # of the FileNotFoundError branch or raise an unexpected exception.
        with _codex_permit():
            t0 = time.monotonic()
            started_at = _now_iso()

            stdout_path = artifact_dir / f"stdout_attempt{attempt}.log"
            stderr_path = artifact_dir / f"stderr_attempt{attempt}.log"
            stdout_f = stdout_path.open("w", encoding="utf-8", newline="")
            stderr_f = stderr_path.open("w", encoding="utf-8", newline="")

            try:
                running = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,  # line-buffered
                )
            except FileNotFoundError:
                stdout_f.close()
                stderr_f.close()
                msg = f"codex command not runnable: {resolved_codex!r}"
                logger.error(msg)
                return CodexResult(
                    success=False,
                    error=msg,
                    prompt_hash=prompt_hash,
                    schema_hash=schema_hash,
                    attempt=attempt,
                )

            live_lock = threading.Lock()
            live: dict[str, Any] = {
                "stdout_bytes": 0,
                "stderr_bytes": 0,
                "last_output_change_at": None,
                "last_output_change_monotonic": None,
            }

            def _status_payload(
                state: str,
                *,
                returncode: int | None,
                error: str | None,
                timed_out: bool = False,
                kill_tree_invoked: bool = False,
                kill_tree_error: str | None = None,
            ) -> dict[str, Any]:
                with live_lock:
                    snap = dict(live)
                elapsed_now = time.monotonic() - t0
                last_change_mono = snap.get("last_output_change_monotonic")
                seconds_since_change = (
                    None
                    if last_change_mono is None
                    else round(max(0.0, time.monotonic() - last_change_mono), 2)
                )
                return {
                    "state": state,
                    "stage": config.stage,
                    "attempt": attempt,
                    "pid": running.pid,
                    "started_at": started_at,
                    "last_heartbeat_at": _now_iso(),
                    "elapsed_seconds": round(elapsed_now, 2),
                    "timeout_seconds": config.timeout_seconds,
                    "stdout_bytes": snap["stdout_bytes"],
                    "stderr_bytes": snap["stderr_bytes"],
                    "last_output_change_at": snap["last_output_change_at"],
                    "seconds_since_output_change": seconds_since_change,
                    "returncode": returncode,
                    "timed_out": timed_out,
                    "kill_tree_invoked": kill_tree_invoked,
                    "kill_tree_error": kill_tree_error,
                    "error": error,
                    **status_extras,
                }

            def _drain(stream: IO[str], out_file: IO[str], key: str) -> None:
                try:
                    for line in iter(stream.readline, ""):
                        out_file.write(line)
                        out_file.flush()
                        with live_lock:
                            live[key] += len(line)
                            live["last_output_change_at"] = _now_iso()
                            live["last_output_change_monotonic"] = time.monotonic()
                except (ValueError, OSError):
                    pass

            def _stdin_writer() -> None:
                try:
                    running.stdin.write(prompt)
                    running.stdin.close()
                except (BrokenPipeError, OSError):
                    pass

            stop_status = threading.Event()

            def _status_loop() -> None:
                last_hb = time.monotonic()
                while not stop_status.wait(STATUS_INTERVAL_SECONDS):
                    payload = _status_payload(
                        "running",
                        returncode=None,
                        error=None,
                    )
                    _write_status_atomic(artifact_dir, attempt, payload)
                    now = time.monotonic()
                    if now - last_hb >= HEARTBEAT_INTERVAL_SECONDS:
                        seconds_since = payload["seconds_since_output_change"]
                        logger.info(
                            "[%s attempt=%d] running %.1fs / %ds, pid=%d, stdout=%dB, stderr=%dB, no-output-change=%ss",
                            config.stage or "stage",
                            attempt,
                            payload["elapsed_seconds"],
                            config.timeout_seconds,
                            running.pid,
                            payload["stdout_bytes"],
                            payload["stderr_bytes"],
                            "n/a" if seconds_since is None else seconds_since,
                        )
                        last_hb = now

            _write_status_atomic(
                artifact_dir,
                attempt,
                _status_payload("running", returncode=None, error=None),
            )

            t_stdin = threading.Thread(target=_stdin_writer, daemon=True)
            t_stdout = threading.Thread(
                target=_drain,
                args=(running.stdout, stdout_f, "stdout_bytes"),
                daemon=True,
            )
            t_stderr = threading.Thread(
                target=_drain,
                args=(running.stderr, stderr_f, "stderr_bytes"),
                daemon=True,
            )
            t_status = threading.Thread(target=_status_loop, daemon=True)
            for t in (t_stdin, t_stdout, t_stderr, t_status):
                t.start()

            timed_out = False
            kill_tree_invoked = False
            kill_tree_error: str | None = None
            try:
                returncode = running.wait(timeout=config.timeout_seconds)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "codex exec timed out after %ds (attempt %d); killing tree pid=%d",
                    config.timeout_seconds, attempt, running.pid,
                )
                kill_tree_invoked = True
                kill_tree_error = _kill_process_tree(running.pid)
                try:
                    returncode = running.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.error(
                        "proc.wait after kill still blocked; pid=%d", running.pid,
                    )
                    returncode = -1
                timed_out = True

        stop_status.set()
        t_stdout.join(timeout=5)
        t_stderr.join(timeout=5)
        t_status.join(timeout=5)
        t_stdin.join(timeout=1)
        stdout_f.close()
        stderr_f.close()

        elapsed = time.monotonic() - t0

        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        proc = subprocess.CompletedProcess(argv, returncode, stdout, stderr)

        if timed_out:
            final_error = f"Timeout after {config.timeout_seconds}s (process tree killed)"
            _write_status_atomic(
                artifact_dir,
                attempt,
                _status_payload(
                    "timed_out",
                    returncode=returncode,
                    error=final_error,
                    timed_out=True,
                    kill_tree_invoked=kill_tree_invoked,
                    kill_tree_error=kill_tree_error,
                ),
            )
            logger.info(
                "codex exec timed out after %.1fs (attempt %d)", elapsed, attempt,
            )
            last_result = CodexResult(
                success=False,
                raw_stdout=proc.stdout,
                raw_stderr=proc.stderr,
                returncode=-1,
                error=final_error,
                prompt_hash=prompt_hash,
                schema_hash=schema_hash,
                attempt=attempt,
            )
            continue

        logger.info(
            "codex exec returned rc=%d in %.1fs", proc.returncode, elapsed,
        )

        parse_source = proc.stdout
        if last_message_path.exists():
            last_message = last_message_path.read_text(encoding="utf-8").strip()
            if last_message:
                parse_source = last_message

        if proc.returncode != 0:
            logger.warning(
                "codex exec returned non-zero rc=%d on attempt %d; trying to salvage structured output",
                proc.returncode, attempt,
            )

        # Parse JSON
        parsed = _extract_json(parse_source)
        if parsed is None:
            if proc.returncode != 0:
                logger.warning(
                    "codex exec failed (rc=%d, attempt %d): %s",
                    proc.returncode, attempt, proc.stderr[:500],
                )
            logger.warning(
                "Failed to parse JSON from codex output (attempt %d)",
                attempt,
            )
            _write_artifact(
                artifact_dir,
                f"raw_output_attempt{attempt}.json",
                parse_source,
            )
            _write_status_atomic(
                artifact_dir,
                attempt,
                _status_payload(
                    "failed",
                    returncode=proc.returncode,
                    error="JSON parse failure",
                    kill_tree_invoked=kill_tree_invoked,
                    kill_tree_error=kill_tree_error,
                ),
            )
            last_result = CodexResult(
                success=False,
                raw_stdout=proc.stdout,
                raw_stderr=proc.stderr,
                returncode=proc.returncode,
                error="JSON parse failure",
                prompt_hash=prompt_hash,
                schema_hash=schema_hash,
                attempt=attempt,
            )
            continue

        _write_artifact(
            artifact_dir,
            f"raw_output_attempt{attempt}.json",
            json.dumps(parsed, ensure_ascii=False, indent=2),
        )

        # Pydantic validation (optional)
        validated: BaseModel | None = None
        if pydantic_model is not None:
            try:
                validated = pydantic_model.model_validate(parsed)
            except ValidationError as exc:
                logger.warning(
                    "Schema validation failed (attempt %d): %s",
                    attempt, exc.error_count(),
                )
                _write_artifact(
                    artifact_dir,
                    f"validation_errors_attempt{attempt}.json",
                    json.dumps(exc.errors(), indent=2, default=str),
                )
                _write_status_atomic(
                    artifact_dir,
                    attempt,
                    _status_payload(
                        "failed",
                        returncode=proc.returncode,
                        error=f"Pydantic validation failed: {exc.error_count()} errors",
                        kill_tree_invoked=kill_tree_invoked,
                        kill_tree_error=kill_tree_error,
                    ),
                )
                last_result = CodexResult(
                    success=False,
                    parsed=parsed,
                    raw_stdout=proc.stdout,
                    raw_stderr=proc.stderr,
                    returncode=proc.returncode,
                    error=f"Pydantic validation failed: {exc.error_count()} errors",
                    prompt_hash=prompt_hash,
                    schema_hash=schema_hash,
                    attempt=attempt,
                )
                continue

        # Success!
        _write_artifact(
            artifact_dir,
            "parsed_output.json",
            json.dumps(parsed, ensure_ascii=False, indent=2),
        )
        _write_status_atomic(
            artifact_dir,
            attempt,
            _status_payload(
                "succeeded",
                returncode=proc.returncode,
                error=None,
                kill_tree_invoked=kill_tree_invoked,
                kill_tree_error=kill_tree_error,
            ),
        )
        if proc.returncode != 0:
            logger.warning(
                "codex exec attempt %d succeeded despite rc=%d because structured output was valid",
                attempt, proc.returncode,
            )
        return CodexResult(
            success=True,
            parsed=parsed,
            validated=validated,
            raw_stdout=proc.stdout,
            raw_stderr=proc.stderr,
            returncode=proc.returncode,
            prompt_hash=prompt_hash,
            schema_hash=schema_hash,
            attempt=attempt,
        )

    # All attempts exhausted
    logger.error("codex exec failed after %d attempts", max_retries)
    return last_result
