# ==============================================================================
# Start RudyLang Fullstack Platform (Backend + Frontend)
# ==============================================================================

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "    Starting RudyLang Fullstack Platform (React + Vite + Rudy)   " -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Cyan

$RootPath = (Get-Item $PSScriptRoot).Parent.Parent.FullName
$BackendScript = Join-Path $PSScriptRoot "backend\server.rdy"
$FrontendDir = Join-Path $PSScriptRoot "frontend"
$RudyExe = Join-Path $RootPath "build\Release\rudy.exe"

if (-not (Test-Path $RudyExe)) {
    Write-Host "[!] Building Rudy executable..." -ForegroundColor Yellow
    Push-Location $RootPath
    cmake -B build ; cmake --build build --config Release
    Pop-Location
}

# Install frontend dependencies if not already installed
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "[*] Installing frontend dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm install
    Pop-Location
}

Write-Host "[1] Launching Rudy C11 REST API Server on http://127.0.0.1:8080 ..." -ForegroundColor Cyan
Start-Process -FilePath $RudyExe -ArgumentList $BackendScript

Write-Host "[2] Launching React Vite Dev Server on http://localhost:5173 ..." -ForegroundColor Green
Push-Location $FrontendDir
npm run dev
Pop-Location
