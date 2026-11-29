# Fetch the optional wgpu-native runtime used by `import webgpu`.
#
#   pwsh scripts/fetch_webgpu_native.ps1            # current platform
#   pwsh scripts/fetch_webgpu_native.ps1 -Platform windows-x86_64
#
# The release archive is extracted into third_party/webgpu/ (header + DLL/SO).
param(
    [string]$Version = "v29.0.1.1",
    [string]$Platform = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (-not $Platform) {
    $isWin = $IsWindows -or ($env:OS -eq "Windows_NT")
    $arch = if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq "Arm64") { "aarch64" } else { "x86_64" }
    if ($isWin) {
        $Platform = "windows-$arch-msvc"
    } elseif ($IsMacOS) {
        $Platform = "macos-$arch"
    } else {
        $Platform = "linux-$arch"
    }
}

$asset = "wgpu-$Platform-release.zip"
$url = "https://github.com/gfx-rs/wgpu-native/releases/download/$Version/$asset"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "wgpu-native-$Version.zip"
$out = Join-Path $root "third_party/webgpu"

Write-Host "Downloading $url"
Invoke-WebRequest -Uri $url -OutFile $tmp
if (Test-Path (Join-Path $out "tmp")) { Remove-Item (Join-Path $out "tmp") -Recurse -Force }
Expand-Archive -Path $tmp -DestinationPath (Join-Path $out "tmp") -Force

New-Item -ItemType Directory -Force (Join-Path $out "include"), (Join-Path $out "lib") | Out-Null
Copy-Item (Join-Path $out "tmp/include/webgpu/webgpu.h") (Join-Path $out "include/webgpu.h") -Force
Copy-Item (Join-Path $out "tmp/include/webgpu/wgpu.h") (Join-Path $out "include/wgpu.h") -Force

$dll = Get-ChildItem (Join-Path $out "tmp/lib") -Include "wgpu_native.dll", "libwgpu_native.so", "libwgpu_native.dylib" -Recurse | Select-Object -First 1
if ($dll) { Copy-Item $dll.FullName (Join-Path $out "lib") -Force }
Remove-Item (Join-Path $out "tmp") -Recurse -Force
Remove-Item $tmp -Force
Write-Host "wgpu-native $Version ($Platform) installed under third_party/webgpu/"
