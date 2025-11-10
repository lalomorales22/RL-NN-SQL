#!/bin/bash

# Run script for RL Maze Navigator

echo "🎮 RL Maze Navigator - Starting..."
echo ""

# Navigate to project directory
cd "$(dirname "$0")"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "   Creating virtual environment..."
    python3 -m venv venv

    echo "   Installing dependencies..."
    ./venv/bin/pip install --upgrade pip
    ./venv/bin/pip install pygame numpy matplotlib
    ./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    echo ""
fi

# Use virtual environment Python
PYTHON="./venv/bin/python3"

# Check if dependencies are installed
echo "Checking dependencies..."

if ! $PYTHON -c "import pygame" 2>/dev/null; then
    echo "❌ pygame not found in venv"
    echo "   Run: ./venv/bin/pip install pygame"
    exit 1
fi

if ! $PYTHON -c "import torch" 2>/dev/null; then
    echo "❌ torch not found in venv"
    echo "   Run: ./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu"
    exit 1
fi

if ! $PYTHON -c "import numpy" 2>/dev/null; then
    echo "❌ numpy not found in venv"
    exit 1
fi

if ! $PYTHON -c "import matplotlib" 2>/dev/null; then
    echo "❌ matplotlib not found in venv"
    exit 1
fi

echo "✅ All dependencies found"
echo ""

# Run the application
echo "🚀 Launching application..."
$PYTHON src/main.py

echo ""
echo "👋 Thanks for using RL Maze Navigator!"
