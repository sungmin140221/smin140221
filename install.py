#!/usr/bin/env python3
"""Interactive installer for Type Writer AI"""

import subprocess
import sys
import os
from pathlib import Path

def print_header():
    print("\n" + "="*60)
    print("  Type Writer AI - Interactive Installer")
    print("="*60 + "\n")

def check_requirements():
    """Check system requirements"""
    print("Checking system requirements...\n")
    
    # Python version
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f"✓ Python {version}")
    
    if sys.version_info < (3, 8):
        print("✗ Python 3.8+ required")
        return False
    
    # Git
    result = subprocess.run(["git", "--version"], capture_output=True)
    if result.returncode == 0:
        print(f"✓ {result.stdout.decode().strip()}")
    else:
        print("⚠ Git not found (optional)")
    
    # Pip
    result = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True)
    if result.returncode == 0:
        print(f"✓ {result.stdout.decode().strip()}")
    else:
        print("✗ Pip not found")
        return False
    
    print()
    return True

def setup_venv():
    """Setup virtual environment"""
    print("Creating virtual environment...")
    if sys.platform == "win32":
        venv_cmd = "venv\\Scripts\\activate"
    else:
        venv_cmd = "source venv/bin/activate"
    
    subprocess.check_call([sys.executable, "-m", "venv", "venv"])
    print(f"✓ Virtual environment created")
    print(f"  Activate with: {venv_cmd}\n")

def install_deps():
    """Install dependencies"""
    print("Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    print("✓ Dependencies installed\n")

def setup_config():
    """Setup configuration"""
    print("Setting up configuration...")
    
    if not Path(".env").exists():
        if Path(".env.example").exists():
            Path(".env").write_text(Path(".env.example").read_text())
    
    # Create directories
    for d in ["model/checkpoints", "data/raw", "data/processed", "logs"]:
        Path(d).mkdir(parents=True, exist_ok=True)
    
    print("✓ Configuration setup\n")

def prompt_api_key():
    """Prompt for Tavily API key"""
    print("Web search functionality (optional):")
    print("Get your free Tavily API key: https://tavily.com")
    
    response = input("\nDo you have a Tavily API key? (y/n): ").strip().lower()
    if response == 'y':
        api_key = input("Enter your API key: ").strip()
        if api_key:
            with open(".env", "r") as f:
                content = f.read()
            content = content.replace("TAVILY_API_KEY=your_tavily_api_key_here", f"TAVILY_API_KEY={api_key}")
            with open(".env", "w") as f:
                f.write(content)
            print("✓ API key saved\n")
    else:
        print("Skipped (you can add it later in .env file)\n")

def main():
    print_header()
    
    if not check_requirements():
        print("✗ Requirements not met")
        sys.exit(1)
    
    try:
        setup_venv()
        install_deps()
        setup_config()
        prompt_api_key()
        
        print("="*60)
        print("✓ Installation Complete!")
        print("="*60 + "\n")
        
        print("Next steps:")
        print("1. Activate virtual environment:")
        if sys.platform == "win32":
            print("   venv\\Scripts\\activate")
        else:
            print("   source venv/bin/activate")
        print("\n2. Start Type Writer AI:")
        print("   python main.py cli")
        print("\n3. Or run with one command:")
        print("   python run.py")
        print()
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
