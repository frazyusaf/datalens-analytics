@echo off
title DataLens Analytics — Launcher
color 0A

echo.
echo  ============================================
echo   DataLens Analytics Platform
echo   AIN-375L Data Visualization Lab
echo  ============================================
echo.

:: Check Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found. Please install Python 3.10+ from python.org
    pause
    exit /b 1
)

:: Create virtual environment if it doesn't exist
if not exist ".venv" (
    echo  [1/3] Creating virtual environment...
    python -m venv .venv
    echo  Done.
    echo.
)

:: Activate virtual environment
call .venv\Scripts\activate.bat

:: Install / upgrade all dependencies
echo  [2/3] Installing dependencies (first run may take 2-3 minutes)...
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo  Done.
echo.

:: Clear pycache to avoid stale bytecode errors
echo  [3/3] Clearing cache...
if exist "modules\__pycache__" rmdir /s /q "modules\__pycache__"
if exist "__pycache__" rmdir /s /q "__pycache__"
echo  Done.
echo.

:: Launch the app
echo  Launching DataLens Analytics...
echo  Opening browser at http://localhost:8501
echo.
echo  Press Ctrl+C to stop the server.
echo.
start "" http://localhost:8501
streamlit run app.py --server.headless false --browser.gatherUsageStats false

pause
