#!/bin/bash

# Type Writer AI - Unix Setup Script

echo ""
echo "======================================="
echo "Type Writer AI - Automatic Setup"
echo "======================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 is not installed"
    echo "Please install Python3 from https://www.python.org"
    exit 1
fi

echo "[1/5] Creating virtual environment..."
python3 -m venv venv

echo "[2/5] Activating virtual environment..."
source venv/bin/activate

echo "[3/5] Upgrading pip..."
python -m pip install --upgrade pip -q

echo "[4/5] Installing dependencies..."
pip install -r requirements.txt -q

echo "[5/5] Setting up environment..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env file - please edit and add TAVILY_API_KEY"
fi

mkdir -p model/checkpoints
mkdir -p data/raw
mkdir -p data/processed
mkdir -p logs

echo ""
echo "======================================="
echo "Setup Complete!"
echo "======================================="
echo ""
echo "To start Type Writer AI, run:"
echo "  source venv/bin/activate"
echo "  python main.py cli"
echo ""
echo "For API server, run:"
echo "  python main.py server"
echo ""
