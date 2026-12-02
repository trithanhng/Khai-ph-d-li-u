@echo off
title Du Bao Nang Suat Cay Trong - Streamlit Web UI
cd /d "%~dp0"
echo ========================================================
echo   KHOI DONG STREAMLIT WEB APP - DE TAI 7 (NHOM 3)
echo ========================================================
echo.
echo Dang khoi dong Web UI tai http://localhost:8501 ...
echo Nhan Ctrl + C de dung ung dung.
echo.
.\.venv\Scripts\streamlit.exe run app.py
pause
