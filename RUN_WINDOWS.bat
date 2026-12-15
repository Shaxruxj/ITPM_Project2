@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================================================
echo   Uzbekistan Tourism Analytics - Mini Project 2 (One-Click Runner)
echo ====================================================================
where py >nul 2>nul
if %errorlevel%==0 (
    py src\uzbekistan_tourism_analytics.py
) else (
    python src\uzbekistan_tourism_analytics.py
)
if exist "results\dashboard.html" (
    echo.
    echo Opening interactive dashboard in your browser...
    start "" "results\dashboard.html"
)
echo.
pause
