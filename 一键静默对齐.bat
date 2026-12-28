@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Chunithm Quick Align
".venv\Scripts\python.exe" -m app.cli
echo.
pause
