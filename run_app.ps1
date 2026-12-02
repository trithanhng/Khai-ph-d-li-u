# Script khởi chạy Streamlit Web UI
Set-Location -Path $PSScriptRoot
Write-Host "========================================================" -ForegroundColor Green
Write-Host "  KHỞI ĐỘNG STREAMLIT WEB APP - ĐỀ TÀI 7 (NHÓM 3)" -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Đang khởi động Web UI tại http://localhost:8501 ..." -ForegroundColor Cyan
Write-Host "Nhấn Ctrl + C để dừng ứng dụng." -ForegroundColor Yellow
Write-Host ""
& ".\.venv\Scripts\streamlit.exe" run app.py
