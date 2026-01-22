#!/usr/bin/env python3
"""
OCR Service Setup Script

Automated setup and installation script for the OCR service.
"""

import subprocess
import sys
import os
import platform

def run_command(command, description, check=True):
    """Run a shell command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=check, capture_output=True, text=True)
        if result.stdout:
            print(f"   Output: {result.stdout.strip()}")
        if result.stderr:
            print(f"   Warning: {result.stderr.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Error: {e.stderr.strip()}")
        return False

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"🐍 Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        return False

    print("✅ Python version is compatible")
    return True

def install_system_dependencies():
    """Install system-level dependencies"""
    print("\n📦 Installing system dependencies...")

    if platform.system() == "Linux":
        # Try different package managers
        commands = [
            ("sudo apt update && sudo apt install -y python3-pip python3-venv libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1", "Using apt"),
            ("sudo yum install -y python3-pip python3-venv mesa-libGL glib2 libSM libXext libXrender libgomp", "Using yum"),
        ]

        for cmd, desc in commands:
            if run_command(cmd, desc, check=False):
                break
    else:
        print("⚠️  Manual system dependency installation may be required")

def create_virtual_environment():
    """Create Python virtual environment"""
    print("\n🐍 Creating virtual environment...")

    venv_path = "venv"

    if os.path.exists(venv_path):
        print("   Virtual environment already exists")
        return True

    success = run_command(f"python3 -m venv {venv_path}", "Creating virtual environment")

    if success:
        print(f"   Virtual environment created at: {venv_path}")
        print("   Activate with: source venv/bin/activate")
        return True

    return False

def install_python_dependencies():
    """Install Python dependencies"""
    print("\n📦 Installing Python dependencies...")

    # Determine pip command
    pip_cmd = "pip"
    if os.path.exists("venv"):
        if platform.system() == "Windows":
            pip_cmd = "venv/Scripts/pip"
        else:
            pip_cmd = "venv/bin/pip"

    # Install requirements
    success = run_command(f"{pip_cmd} install --upgrade pip", "Upgrading pip")

    if success:
        success = run_command(f"{pip_cmd} install -r requirements.txt", "Installing OCR dependencies")

    return success

def test_paddleocr():
    """Test PaddleOCR installation"""
    print("\n🧪 Testing PaddleOCR...")

    # Create a simple test script
    test_script = '''
import sys
try:
    import paddleocr
    print("✅ PaddleOCR imported successfully")

    # Test GPU availability
    try:
        import paddle
        if paddle.is_compiled_with_cuda():
            print("✅ PaddlePaddle compiled with CUDA")
            if paddle.device.is_available():
                print("✅ GPU device available")
            else:
                print("⚠️  GPU detected but not available")
        else:
            print("⚠️  PaddlePaddle not compiled with CUDA (CPU-only mode)")

        sys.exit(0)
    except Exception as e:
        print(f"⚠️  PaddlePaddle GPU test failed: {e}")
        print("   (This is normal for CPU-only installations)")
        sys.exit(0)

except ImportError as e:
    print(f"❌ PaddleOCR import failed: {e}")
    sys.exit(1)
'''

    with open("test_paddle.py", "w") as f:
        f.write(test_script)

    # Run test
    pip_cmd = "pip"
    if os.path.exists("venv"):
        if platform.system() == "Windows":
            pip_cmd = "venv/Scripts/pip"
        else:
            pip_cmd = "venv/bin/pip"

    python_cmd = "python3"
    if os.path.exists("venv"):
        if platform.system() == "Windows":
            python_cmd = "venv/Scripts/python"
        else:
            python_cmd = "venv/bin/python"

    success = run_command(f"{python_cmd} test_paddle.py", "Testing PaddleOCR installation")

    # Clean up
    try:
        os.remove("test_paddle.py")
    except:
        pass

    return success

def create_env_file():
    """Create .env file from template"""
    print("\n⚙️  Setting up environment configuration...")

    if os.path.exists(".env"):
        print("   .env file already exists")
        return True

    if os.path.exists(".env.example"):
        with open(".env.example", "r") as f:
            content = f.read()

        with open(".env", "w") as f:
            f.write(content)

        print("   ✅ .env file created from .env.example")
        print("   Review and modify .env file as needed")
        return True
    else:
        print("   ⚠️  .env.example not found")
        return False

def main():
    """Main setup function"""
    print("🚀 OCR Service Setup")
    print("=" * 50)

    # Check requirements
    if not check_python_version():
        return False

    # Install dependencies
    install_system_dependencies()

    # Create virtual environment
    if not create_virtual_environment():
        print("❌ Failed to create virtual environment")
        return False

    # Install Python dependencies
    if not install_python_dependencies():
        print("❌ Failed to install Python dependencies")
        return False

    # Test PaddleOCR
    if not test_paddleocr():
        print("❌ PaddleOCR test failed")
        return False

    # Create environment file
    create_env_file()

    print("\n" + "=" * 50)
    print("✅ Setup completed successfully!")
    print("\n📋 Next Steps:")
    print("1. Activate virtual environment:")
    print("   source venv/bin/activate")
    print("\n2. Start the OCR service:")
    print("   python app/main.py")
    print("   or:")
    print("   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000")
    print("\n3. Test the service:")
    print("   python test_ocr.py")
    print("\n4. For production deployment:")
    print("   docker-compose up -d")
    print("\n🌐 API Documentation: http://localhost:8000/docs")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)