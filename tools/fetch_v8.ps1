# =============================================================================
# fetch_v8.ps1 — Download prebuilt V8 for Rudy integration (Windows PowerShell)
# =============================================================================
#
# Mirror of fetch_v8.sh for Windows. Downloads Node.js v24 Windows binary
# which bundles V8 shared library, then extracts to third_party/.
#
# Usage:
#   .\tools\fetch_v8.ps1                  # download for Windows
#   .\tools\fetch_v8.ps1 -FromSource      # clone V8 source (slow)
#   .\tools\fetch_v8.ps1 -Clean           # remove downloaded artifacts
# =============================================================================

[CmdletBinding()]
param(
    [switch]$FromSource,
    [switch]$Clean,
    [string]$NodeVersion = "v24.0.0"
)

$ErrorActionPreference = "Stop"
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT_DIR = Resolve-Path (Join-Path $SCRIPT_DIR "..")
$THIRD_PARTY = Join-Path $ROOT_DIR "third_party"
$NODE_DIR = Join-Path $THIRD_PARTY "node-$NodeVersion-win-x64"

function Log($msg)  { Write-Host "[fetch_v8] $msg" -ForegroundColor Blue }
function Warn($msg) { Write-Host "[fetch_v8][WARN] $msg" -ForegroundColor Yellow }
function Err($msg)  { Write-Host "[fetch_v8][ERR ] $msg" -ForegroundColor Red }

# ---- clean ------------------------------------------------------------------
if ($Clean) {
    if (Test-Path $NODE_DIR) {
        Log "Removing $NODE_DIR"
        Remove-Item -Recurse -Force $NODE_DIR
    }
    Log "Done."
    exit 0
}

# ---- source clone -----------------------------------------------------------
if ($FromSource) {
    Log "Cloning V8 source (shallow)..."
    $V8_DIR = Join-Path $THIRD_PARTY "v8"
    if (-not (Test-Path $V8_DIR)) {
        git clone --depth 1 https://chromium.googlesource.com/v8/v8.git $V8_DIR
    }
    Log "V8 source at: $V8_DIR"
    exit 0
}

# ---- prebuilt download ------------------------------------------------------
$url = "https://nodejs.org/dist/$NodeVersion/node-$NodeVersion-win-x64.zip"
$zip = Join-Path $THIRD_PARTY "node-v24.zip"

if (-not (Test-Path (Split-Path $zip))) {
    New-Item -ItemType Directory -Path (Split-Path $zip) -Force | Out-Null
}

if (-not (Test-Path $zip)) {
    Log "Downloading Node.js $NodeVersion Windows binary..."
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    } catch {
        Err "Download failed: $_"
        exit 1
    }
}

if (Test-Path $NODE_DIR) {
    Log "Already extracted at $NODE_DIR"
    exit 0
}

Log "Extracting Node.js bundle..."
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $THIRD_PARTY)

# rename for clarity
$extractedName = "node-$NodeVersion-win-x64"
$extractedPath = Join-Path $THIRD_PARTY $extractedName
if (Test-Path $extractedPath) {
    Log "Node.js bundle extracted to: $extractedPath"
    Log "V8 shared library: $extractedPath\node.dll"
}

Log "Done. Configure Rudy with: cmake -B build -DRUDY_V8_PATH=$THIRD_PARTY"
