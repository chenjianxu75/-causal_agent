$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python venv not found: $Python"
}

Push-Location $ProjectRoot
try {
    & $Python ".\debug_smoke_tests\stage_6_10_11_12_smoke.py"
    & $Python ".\debug_smoke_tests\stage_13_14_smoke.py"
    & $Python ".\debug_smoke_tests\stage_15_16_17_smoke.py"
}
finally {
    Pop-Location
}
