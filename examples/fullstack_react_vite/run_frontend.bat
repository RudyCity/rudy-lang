@echo off
title React Vite Frontend Dev Server
cd "%~dp0frontend"
if not exist "node_modules" (
    echo Installing frontend dependencies...
    call npm install
)
echo Starting React Vite Dev Server on http://localhost:5173 ...
call npm run dev
pause
