# Debug and Smoke Tests

This directory contains ad hoc tests used while building or debugging the
pipeline. They are intentionally kept out of the default `pytest` test suite.

Default regression tests remain in:

```text
tests/
```

Run the normal suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Contents

```text
stage_6_10_11_12_smoke.py
```

Local smoke script for the early pipeline stages: document logging, Step 0,
Step 1, and Step 1.5 prevalidation. It does not call Codex unless the script is
changed to do so.

```text
stage_13_14_smoke.py
```

Local smoke script for Step 2 extraction helpers and Step 2.5 no-op behavior.
It validates schemas, shell-edge fallback, deterministic overrides, prompt
rendering, and MinimalEdge round trips.

```text
stage_15_16_17_smoke.py
```

Local smoke script for Step 3 review, Step 4 audit, and final schema
enforcement.

```text
codex_runner_smoke.py
```

Manual smoke script for the `codex_runner` executor. This one performs a real
tiny `codex exec` call and also tests Windows process-tree cleanup. Use it only
when you specifically want to verify the Codex CLI integration.

## Quick Commands

Run all local stage smokes:

```powershell
.\debug_smoke_tests\run_local_stage_smokes.ps1
```

Run the Codex executor smoke:

```powershell
.\.venv\Scripts\python.exe .\debug_smoke_tests\codex_runner_smoke.py
```

## Classification

Kept in `tests/`:

- Core unit and regression tests.
- Parallel execution tests.
- Step 1.6 selection tests.
- Step 4B LLM reconstruction tests.
- Cached integration and GT evaluation tests.

Moved here:

- One-off Todo-stage smoke scripts.
- Manual Codex executor smoke scripts.

