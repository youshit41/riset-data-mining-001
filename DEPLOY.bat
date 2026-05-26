@echo off
title Deploy ke HuggingFace - Sleep Quality Predictor
chcp 65001 >nul 2>&1
cd /d "%~dp0"

echo.
echo ==================================================
echo   SLEEP QUALITY PREDICTOR - DEPLOY KE HUGGINGFACE
echo ==================================================
echo.
echo Script akan otomatis:
echo   1. Login HuggingFace (paste token saat diminta)
echo   2. Buat HF Space (kalau belum ada)
echo   3. Upload semua file
echo.
echo Jangan tutup jendela ini sampai muncul "SELESAI"
echo.
pause

powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0scripts\deploy_to_hf_easy.ps1"

echo.
echo ==================================================
echo Tekan tombol apa saja untuk tutup jendela ini...
pause >nul
