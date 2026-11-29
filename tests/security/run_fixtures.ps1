<#
.SYNOPSIS
    Security parser regression gate (REMEDIATION-PLAN.md, Workstream D).

.DESCRIPTION
    Drives the already-built CLI against the hostile containers in
    tests/fixtures/security and asserts, for every one of them:
      * a non-zero exit,
      * a clear rejection diagnostic on stdout/stderr,
      * no crash (negative exit code) and no AddressSanitizer/UBSan report,
      * no partial output file.
    The --dry-run case is the single expected success: exit 0, "Syntax OK"
    printed, and neither the init-script marker nor the script marker present.

    Use tests/security/run_fixtures.sh on Linux CI; this script is the
    Windows/PowerShell equivalent.

.PARAMETER Rudy
    Path to the built rudy executable. Defaults to $env:RUDY_BIN, then
    build\Release\rudy.exe. Relative paths are resolved against the repo root.

.PARAMETER Fixtures
    Fixture directory. Defaults to $env:RUDY_SECURITY_FIXTURES, then
    tests/fixtures/security.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tests\security\run_fixtures.ps1 -Rudy build-sec\Release\rudy.exe

.NOTES
    Exit status: 0 when every check passes, 1 on any failure, 2 on setup errors.
#>
[CmdletBinding()]
param(
    [string]$Rudy,
    [string]$Fixtures
)

$ErrorActionPreference = "Stop"
if (Test-Path Variable:\PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptDir "..\.."))

if (-not $Fixtures) { $Fixtures = $env:RUDY_SECURITY_FIXTURES }
if (-not $Fixtures) { $Fixtures = Join-Path $repoRoot "tests\fixtures\security" }
if (-not [System.IO.Path]::IsPathRooted($Fixtures)) {
    $Fixtures = Join-Path $repoRoot $Fixtures
}
if (-not (Test-Path -LiteralPath $Fixtures -PathType Container)) {
    Write-Host ("error: fixture directory not found: " + $Fixtures) -ForegroundColor Red
    exit 2
}
$Fixtures = (Resolve-Path -LiteralPath $Fixtures).Path

if (-not $Rudy) { $Rudy = $env:RUDY_BIN }
if (-not $Rudy) { $Rudy = Join-Path $repoRoot "build\Release\rudy.exe" }
if (-not [System.IO.Path]::IsPathRooted($Rudy)) {
    $Rudy = Join-Path $repoRoot $Rudy
}
if (-not (Test-Path -LiteralPath $Rudy -PathType Leaf)) {
    Write-Host ("error: rudy binary not found: " + $Rudy) -ForegroundColor Red
    Write-Host "usage: run_fixtures.ps1 -Rudy <path-to-rudy>"
    exit 2
}
$script:RudyPath = (Resolve-Path -LiteralPath $Rudy).Path

$requiredFixtures = @(
    "bad_tensorcount.gguf",
    "bad_blockcount.gguf",
    "t_9dim.safetensors",
    "rpkg_registry\evil\1.0.0\evil-1.0.0.rpkg",
    "dryrun\ok.rdy"
)
foreach ($required in $requiredFixtures) {
    if (-not (Test-Path -LiteralPath (Join-Path $Fixtures $required))) {
        Write-Host ("error: missing fixture " + (Join-Path $Fixtures $required)) -ForegroundColor Red
        Write-Host "regenerate with: python scripts/security/make_fixtures.py"
        exit 2
    }
}

$work = Join-Path ([System.IO.Path]::GetTempPath()) ("rudy-security-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $work | Out-Null

$script:Passes = 0
$script:Fails = 0
function Pass([string]$Message) {
    $script:Passes++
    Write-Host ("  [PASS] " + $Message)
}
function Fail([string]$Message) {
    $script:Fails++
    Write-Host ("  [FAIL] " + $Message) -ForegroundColor Red
}
function Show-Output([string]$Output) {
    Write-Host "         --- last output ---" -ForegroundColor DarkGray
    foreach ($line in ($Output -split "`r?`n" | Select-Object -Last 15)) {
        Write-Host ("         " + $line) -ForegroundColor DarkGray
    }
    Write-Host "         ------------------" -ForegroundColor DarkGray
}

$script:CrashPattern = "AddressSanitizer|LeakSanitizer|UndefinedBehaviorSanitizer|runtime error:|SIGSEGV|SIGABRT|stack-buffer-overflow|heap-buffer-overflow|heap-use-after-free|global-buffer-overflow|deadly signal"
$script:IgnoreCase = [System.Text.RegularExpressions.RegexOptions]::IgnoreCase

function Test-Crash([int]$Code, [string]$Output) {
    if ($Code -lt 0 -or $Code -ge 128) { return $true }
    return [regex]::IsMatch($Output, $script:CrashPattern, $script:IgnoreCase)
}

function Test-AnyMatch([string]$Text, [string[]]$Needles) {
    foreach ($needle in $Needles) {
        if ($Text.IndexOf($needle, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
            return $true
        }
    }
    return $false
}

function Invoke-Rudy {
    param(
        [string[]]$RudyArgs,
        [string]$WorkDir
    )
    $output = ""
    $code = 0
    $pushed = $false
    # Native stderr is surfaced as a PowerShell error record; keep it
    # non-terminating (EAP Stop here would turn every rejection message into an
    # exception instead of capturable output).
    $savedEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    if ($WorkDir) {
        Push-Location -LiteralPath $WorkDir
        $pushed = $true
    }
    try {
        $output = (& $script:RudyPath @RudyArgs 2>&1 | Out-String)
        $code = $LASTEXITCODE
    }
    catch {
        $output = $output + [Environment]::NewLine + $_.Exception.Message
        $code = -1
    }
    finally {
        if ($pushed) { Pop-Location }
        $ErrorActionPreference = $savedEap
    }
    return [pscustomobject]@{ Output = [string]$output; Code = [int]$code }
}

function Assert-Reject([string]$Name, $Result, [string[]]$Needles) {
    if (Test-Crash -Code $Result.Code -Output $Result.Output) {
        Fail ($Name + " :: process crashed (exit " + $Result.Code + "); sanitizer or signal output detected")
        Show-Output $Result.Output
        return
    }
    if ($Result.Code -eq 0) {
        Fail ($Name + " :: hostile input was accepted (exit 0)")
        Show-Output $Result.Output
        return
    }
    if (-not (Test-AnyMatch -Text $Result.Output -Needles $Needles)) {
        Fail ($Name + " :: exit " + $Result.Code + " without a rejection diagnostic (wanted one of: " + ($Needles -join ", ") + ")")
        Show-Output $Result.Output
        return
    }
    Pass ($Name + " (rejected cleanly, exit " + $Result.Code + ")")
}

function Invoke-GgufCase([string]$Name, [string]$Fixture, [string[]]$Needles) {
    $out = Join-Path $work ($Fixture + ".rmdl")
    if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Force }
    $result = Invoke-Rudy -RudyArgs @("gguf-to-rmdl", (Join-Path $Fixtures $Fixture), "-o", $out)
    Assert-Reject -Name $Name -Result $result -Needles $Needles
    if (Test-Path -LiteralPath $out) {
        Fail ($Name + " :: left a partial output file behind: " + $out)
    }
}

try {
    Write-Host "== Security parser fixture gate =="
    Write-Host ("   binary  : " + $script:RudyPath)
    Write-Host ("   fixtures: " + $Fixtures)
    Write-Host ("   work    : " + $work)

    Write-Host ""
    Write-Host "[0] Fixture size budget (each hostile input under 10 KB)"
    foreach ($rel in @(
        "bad_tensorcount.gguf",
        "bad_blockcount.gguf",
        "t_9dim.safetensors",
        "rpkg_registry\evil\1.0.0\evil-1.0.0.rpkg"
    )) {
        $length = (Get-Item -LiteralPath (Join-Path $Fixtures $rel)).Length
        if ($length -lt 10240) {
            Pass ($rel + " is " + $length + " bytes")
        }
        else {
            Fail ($rel + " is " + $length + " bytes, over the 10 KB budget")
        }
    }

    Write-Host ""
    Write-Host "[1] F-01: GGUF tensor_count beyond the file"
    Invoke-GgufCase -Name "F-01 tensor_count=2^63" -Fixture "bad_tensorcount.gguf" `
        -Needles @("implausible GGUF header", "tensor_count")

    Write-Host ""
    Write-Host "[2] F-02: GGUF block_count wraps block_count + 2"
    Invoke-GgufCase -Name "F-02 block_count=0xFFFFFFFF" -Fixture "bad_blockcount.gguf" `
        -Needles @("implausible block_count", "block_count")

    Write-Host ""
    Write-Host "[3] F-04: SafeTensors rank greater than eight"
    $stPath = (Join-Path $Fixtures "t_9dim.safetensors").Replace("\", "/")
    $stExpr = "import safetensors; safetensors.load('" + $stPath + "')"
    $stResult = Invoke-Rudy -RudyArgs @("-c", $stExpr)
    Assert-Reject -Name "F-04 rank-9 SafeTensors" -Result $stResult `
        -Needles @("Refusing malformed SafeTensors", "SafeTensors")

    Write-Host ""
    Write-Host "[4] VAL-01: RDYPKG1 entry declares sz = 2^64-23"
    $pkgProject = Join-Path $work "pkgproj"
    New-Item -ItemType Directory -Path $pkgProject | Out-Null
    $oldRegistry = $env:RUDY_REGISTRY
    $env:RUDY_REGISTRY = (Join-Path $Fixtures "rpkg_registry")
    try {
        $pkgResult = Invoke-Rudy -RudyArgs @("pkg", "add", "evil") -WorkDir $pkgProject
    }
    finally {
        if ($null -eq $oldRegistry) {
            Remove-Item Env:\RUDY_REGISTRY -ErrorAction SilentlyContinue
        }
        else {
            $env:RUDY_REGISTRY = $oldRegistry
        }
    }
    Assert-Reject -Name "VAL-01 wrapped RDYPKG1 size" -Result $pkgResult `
        -Needles @("corrupt or unsafe entry", "RUDY PKG")
    if (Test-Path -LiteralPath (Join-Path $pkgProject "rudy_modules\evil\a")) {
        Fail "VAL-01 wrapped RDYPKG1 size :: the hostile entry was written to disk"
    }
    if (Test-Path -LiteralPath (Join-Path $pkgProject "rudy_modules\evil\mod.rdy")) {
        Fail "VAL-01 wrapped RDYPKG1 size :: an unexpected module file was written"
    }

    Write-Host ""
    Write-Host "[5] FIX-05: --dry-run must not execute rudy.config.rdy"
    $dryResult = Invoke-Rudy -RudyArgs @("--dry-run", "ok.rdy") -WorkDir (Join-Path $Fixtures "dryrun")
    if (Test-Crash -Code $dryResult.Code -Output $dryResult.Output) {
        Fail ("FIX-05 dry-run :: process crashed (exit " + $dryResult.Code + ")")
        Show-Output $dryResult.Output
    }
    elseif ($dryResult.Code -ne 0) {
        Fail ("FIX-05 dry-run :: expected exit 0 for a syntax check, got " + $dryResult.Code)
        Show-Output $dryResult.Output
    }
    else {
        Pass "FIX-05 dry-run exits 0"
        if ($dryResult.Output -match "Syntax OK") {
            Pass "FIX-05 dry-run prints the syntax-check line"
        }
        else {
            Fail "FIX-05 dry-run :: no 'Syntax OK' line in stdout/stderr"
            Show-Output $dryResult.Output
        }
        foreach ($marker in @("RUDY_INIT_SCRIPT_EXECUTED", "RUDY_INIT_OS_EXECUTED", "OK_SCRIPT_EXECUTED")) {
            if ($dryResult.Output.IndexOf($marker) -ge 0) {
                Fail ("FIX-05 dry-run :: marker '" + $marker + "' present: code was executed during --dry-run")
                Show-Output $dryResult.Output
            }
            else {
                Pass ("FIX-05 dry-run does not print '" + $marker + "'")
            }
        }
    }

    Write-Host ""
    Write-Host ("== " + $script:Passes + " check(s) passed, " + $script:Fails + " failed ==")
    if ($script:Fails -ne 0) {
        Write-Host "RESULT: FAIL" -ForegroundColor Red
        exit 1
    }
    Write-Host "RESULT: PASS" -ForegroundColor Green
    exit 0
}
finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
