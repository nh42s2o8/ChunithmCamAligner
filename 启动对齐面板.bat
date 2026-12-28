@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Chunithm Cam Aligner
".venv\Scripts\python.exe" -m app.server
pause
