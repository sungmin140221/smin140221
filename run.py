#!/usr/bin/env python3
"""Simple runner script - auto-setup and run Type Writer AI"""

import os
import sys
import subprocess
from pathlib import Path

def check_python():
    """Check Python version"""
    if sys.version_info < (3, 8):
        print("ERROR: Python 3.8+ required")
        sys.exit(1)
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor} detected")

def install_dependencies():
    """Install dependencies if needed"""
    try:
        import torch
        print("✓ Dependencies already installed")
    except ImportError:
        print("Installing dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])
        print("✓ Dependencies installed")

def setup_env():
    """Setup environment file"""
    if not Path(".env").exists():
        if Path(".env.example").exists():
            with open(".env.example") as f:
                content = f.read()
            with open(".env", "w") as f:
                f.write(content)
            print("✓ .env file created")
            print("  Please edit .env and add TAVILY_API_KEY")

def create_directories():
    """Create necessary directories"""
    for d in ["model/checkpoints", "data/raw", "data/processed", "logs"]:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")

def main():
    print("\n" + "="*50)
    print("  Type Writer AI - Automatic Setup")
    print("="*50 + "\n")
    
    # Setup
    check_python()
    install_dependencies()
    setup_env()
    create_directories()
    
    print("\n" + "="*50)
    print("  Setup Complete!")
    print("="*50 + "\n")
    
    print("Starting Type Writer AI...\n")
    
    # Run
    try:
        subprocess.run([sys.executable, "main.py", "cli"], check=True)
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
