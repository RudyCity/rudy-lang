# Reusable Rudy modern expressions smoke suite; runs in PowerShell 5.1+.
param(
    [string]$RudyPath = "",
    [string]$TestRunnerPath = "",
    [switch]$Full
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $RudyPath) { $RudyPath = Join-Path $repo "build\Release\rudy.exe" }
if (-not $TestRunnerPath) { $TestRunnerPath = Join-Path $repo "build\Release\rudy_test.exe" }
$tests = @(
    "test_generator_expressions.rdy",
    "test_modern_expressions.rdy",
    "test_modern_collection_expressions.rdy",
    "test_modern_builtin_shadowing.rdy",
    "test_modern_iterable_expressions.rdy",
    "test_modern_pipeline_expressions.rdy",
    "test_modern_operators_and_nullish.rdy"
)
Push-Location $repo
try {
    foreach ($test in $tests) {
        Write-Host "TEST $test"
        & $RudyPath (Join-Path "tests" $test)
        if ($LASTEXITCODE -ne 0) { throw "$test failed (exit $LASTEXITCODE)" }
    }
    Write-Host "PASS: $($tests.Count) modern expression fixtures"
    if ($Full) {
        & $TestRunnerPath
        if ($LASTEXITCODE -ne 0) { throw "Full Rudy regression failed (exit $LASTEXITCODE)" }
        Write-Host "PASS: Full Rudy regression"
    }
} finally {
    Pop-Location
}
