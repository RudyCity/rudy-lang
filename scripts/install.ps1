# install.ps1 — install the rudy.exe binary to a Windows PATH-friendly location.
#
# Usage:
#   .\scripts\install.ps1                    # install to %LOCALAPPDATA%\Programs\rudy
#   .\scripts\install.ps1 -Target 'C:\Tools'  # install to a custom directory
#
# Tested on Windows 10 / 11 with PowerShell 5.1 and 7.x.
# No external modules required.

[CmdletBinding()]
param(
    [string]$Target = ""
)

$ErrorActionPreference = "Stop"

# --- Step 1: find the binary ---

$RootDir = (Resolve-Path -Path "$PSScriptRoot/..").Path
$Binary = $null
$Candidates = @(
    Join-Path $RootDir "build\Release\rudy.exe"
    Join-Path $RootDir "build\Debug\rudy.exe"
    Join-Path $RootDir "build\rudy.exe"
    Join-Path $RootDir "rudy.exe"
)

foreach ($Cand in $Candidates) {
    if (Test-Path -Path $Cand -PathType Leaf) {
        $Binary = $Cand
        break
    }
}

if ($null -eq $Binary) {
    Write-Error "FATAL: could not find rudy.exe. Looked in: build\Release\, build\Debug\, build\, $RootDir. Please build first: cmake -B build ; cmake --build build --config Release"
    exit 1
}

# --- Step 2: determine target directory ---

if ([string]::IsNullOrEmpty($Target)) {
    # Windows convention: %LOCALAPPDATA%\Programs\rudy\.
    # This is the per-user, no-admin-required install location
    # recommended by Microsoft for command-line tools.
    $Target = Join-Path $env:LOCALAPPDATA "Programs\rudy"
}

if (-not (Test-Path -Path $Target -PathType Container)) {
    New-Item -ItemType Directory -Path $Target -Force | Out-Null
}

# --- Step 3: copy ---

$TargetExe = Join-Path $Target "rudy.exe"
Write-Host "==> Installing rudy"
Write-Host "       from: $Binary"
Write-Host "         to: $TargetExe"
Get-Process -Name rudy -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $TargetExe } | Stop-Process -Force -ErrorAction SilentlyContinue
$copied = $false
for ($attempt = 1; $attempt -le 5; $attempt++) {
    try {
        Copy-Item -Path $Binary -Destination $TargetExe -Force
        $copied = $true
        break
    } catch {
        Start-Sleep -Milliseconds 400
    }
}
if (-not $copied) {
    Copy-Item -Path $Binary -Destination $TargetExe -Force
}

# Copy .agents skills tree if present
$SkillsSrc = Join-Path $RootDir ".agents"
if (Test-Path -Path $SkillsSrc -PathType Container) {
    $SkillsDest = Join-Path $Target ".agents"
    Write-Host "       skills: $SkillsDest"
    Copy-Item -Path $SkillsSrc -Destination $Target -Recurse -Force
}

# Copy rudy-examples tree if present (single canonical template folder)
$ExamplesSrc = Join-Path $RootDir "examples"
if (-not (Test-Path -Path $ExamplesSrc -PathType Container)) {
    $ExamplesSrc = Join-Path $RootDir "rudy-examples"
}
if (Test-Path -Path $ExamplesSrc -PathType Container) {
    $LegacyExamplesDest = Join-Path $Target "examples"
    if (Test-Path -Path $LegacyExamplesDest -PathType Container) {
        Remove-Item -Path $LegacyExamplesDest -Recurse -Force -ErrorAction SilentlyContinue
    }

    $RudyExamplesDest = Join-Path $Target "rudy-examples"
    if (Test-Path -Path $RudyExamplesDest -PathType Container) {
        Remove-Item -Path $RudyExamplesDest -Recurse -Force -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Path $RudyExamplesDest -Force | Out-Null
    Write-Host "       rudy-examples: $RudyExamplesDest"
    Copy-Item -Path "$ExamplesSrc\*" -Destination $RudyExamplesDest -Recurse -Force -Exclude "node_modules"
}

# Copy third_party\python runtime tree if present and not already installed
$PythonSrc = Join-Path $RootDir "third_party\python"
$PythonDest = Join-Path $Target "third_party\python"
if ((Test-Path -Path $PythonSrc -PathType Container) -and (-not (Test-Path -Path $PythonDest -PathType Container))) {
    $PythonDestParent = Join-Path $Target "third_party"
    if (-not (Test-Path -Path $PythonDestParent -PathType Container)) {
        New-Item -ItemType Directory -Path $PythonDestParent -Force | Out-Null
    }
    Write-Host "       python runtime: $PythonDest"
    Copy-Item -Path $PythonSrc -Destination $PythonDestParent -Recurse -Force
}

# Also update common user bin paths if they exist
$CommonBins = @(
    (Join-Path $env:USERPROFILE ".local\bin"),
    (Join-Path $env:USERPROFILE "bin")
)
foreach ($BinDir in $CommonBins) {
    if (Test-Path -Path $BinDir -PathType Container) {
        $Dest = Join-Path $BinDir "rudy.exe"
        Get-Process -Name rudy -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Dest } | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 200
        Write-Host "       also: $Dest"
        Copy-Item -Path $Binary -Destination $Dest -Force
    }
}

# --- Step 4: PATH check ---

# Get the user's PATH (not the system PATH; system PATH changes
# need admin). Split on ';' (Windows separator).
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathDirs = if ($UserPath) { $UserPath -split ';' } else { @() }

$OnPath = $false
foreach ($Dir in $PathDirs) {
    if ($Dir -eq $Target) {
        $OnPath = $true
        break
    }
}

if ($OnPath) {
    Write-Host "==> Done. Run 'rudy --version' to verify."
} else {
    Write-Host "==> Installed, but $Target is not on your PATH."
    Write-Host "    Adding it now (no admin required)..."

    # Prepend so user-local takes precedence over system installs.
    $NewPath = "$Target;$UserPath"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")

    # Also update the current session's PATH so the user
    # doesn't have to restart the terminal.
    $env:Path = "$Target;$env:Path"

    Write-Host "    Done. Run 'rudy --version' to verify (you may need to open a new terminal window for the PATH change to take effect everywhere)."
}
