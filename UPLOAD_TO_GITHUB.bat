@echo off
title Upload ke GitHub - Sleep Quality Predictor
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo.
echo ==================================================
echo   SLEEP QUALITY PREDICTOR - UPLOAD KE GITHUB
echo ==================================================
echo.
echo Script akan otomatis:
echo   1. Install GitHub CLI (kalau belum ada)
echo   2. Login GitHub via browser (sekali saja)
echo   3. Buat repo GitHub
echo   4. Upload semua file project
echo.
echo Repo akan dibuat sebagai PUBLIC.
echo.
pause

powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0scripts\upload_to_github.ps1"

echo.
echo ==================================================
echo Tekan tombol apa saja untuk tutup jendela ini...
pause >nul
