@echo off
REM Type Writer AI - Windows Setup Script
echo.
echo ========================================
echo Type Writer AI - Automatic Setup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python from https://www.python.org
    pause
    exit /b 1
)

echo [1/5] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

echo [2/5] Upgrading pip...
python -m pip install --upgrade pip -q

echo [3/5] Installing dependencies...
pip install -r requirements.txt -q

echo [4/5] Setting up environment...
if not exist .env (
    copy .env.example .env
    echo Created .env file - please edit and add TAVILY_API_KEY
)

echo [5/5] Creating necessary directories...
if not exist model\checkpoints mkdir model\checkpoints
if not exist data\raw mkdir data\raw
if not exist data\processed mkdir data\processed
if not exist logs mkdir logs

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo To start Type Writer AI, run:
echo   python main.py cli
echo.
echo For API server, run:
echo   python main.py server
echo.
pause
