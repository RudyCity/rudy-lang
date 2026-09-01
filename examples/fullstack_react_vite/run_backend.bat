@echo off
title Rudy REST API Backend Server
echo Starting Rudy C11 Backend Server on http://127.0.0.1:8080 ...
"%~dp0..\..\build\Release\rudy.exe" "%~dp0backend\server.rdy"
pause
