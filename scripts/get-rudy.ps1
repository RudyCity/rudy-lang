<#
.SYNOPSIS
    1-Liner Quick Installer for RudyLang on Windows (Prebuilt Binary)

.DESCRIPTION
    Downloads the precompiled standalone rudy.exe from GitHub Releases,
    installs it to $HOME\.rudy\bin, and configures user PATH.

.EXAMPLE
    irm https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.ps1 | iex
#>

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = "RudyCity/rudy-lang"
$InstallDir = Join-Path $HOME ".rudy\bin"
$Version = if ($env:RUDY_VERSION) { $env:RUDY_VERSION } else { "latest" }

Write-Host "==> Checking RudyLang release ($Version)..." -ForegroundColor Cyan

$AssetName = "rudy-windows-x86_64.zip"
if ($Version -eq "latest") {
    $DownloadUrl = "https://github.com/$Repo/releases/latest/download/$AssetName"
} else {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    $DownloadUrl = "https://github.com/$Repo/releases/download/$Tag/$AssetName"
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rudy-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
$ZipPath = Join-Path $TempDir $AssetName

try {
    Write-Host "==> Downloading $AssetName..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $DownloadUrl -OutFile $ZipPath -UseBasicParsing

    Write-Host "==> Extracting to $InstallDir..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Expand-Archive -Path $ZipPath -DestinationPath $TempDir -Force

    $SourceExe = Join-Path $TempDir "rudy.exe"
    if (-not (Test-Path $SourceExe)) {
        # Check subfolders if zip structure has one
        $Found = Get-ChildItem -Path $TempDir -Filter "rudy.exe" -Recurse | Select-Object -First 1
        if ($Found) { $SourceExe = $Found.FullName }
    }

    if (-not (Test-Path $SourceExe)) {
        throw "Could not find rudy.exe in downloaded archive."
    }

    $DestExe = Join-Path $InstallDir "rudy.exe"
    Copy-Item -Path $SourceExe -Destination $DestExe -Force

    # Configure User PATH
    $UserPath = [Environment]::GetEnvironmentVariable("Path", [EnvironmentVariableTarget]::User)
    $PathParts = $UserPath -split ';' | Where-Object { $_ -ne '' }
    if ($PathParts -notcontains $InstallDir) {
        $NewPath = ($PathParts + $InstallDir) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $NewPath, [EnvironmentVariableTarget]::User)
        Write-Host "==> Added $InstallDir to User PATH." -ForegroundColor Green
    }

    # Refresh current session PATH
    if ($env:Path -split ';' -notcontains $InstallDir) {
        $env:Path = "$InstallDir;$env:Path"
    }

    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host " ✓ RudyLang installed successfully!" -ForegroundColor Green
    Write-Host "   Binary: $DestExe"
    & "$DestExe" --version
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "Try running: rudy --help"
}
finally {
    if (Test-Path $TempDir) {
        Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
