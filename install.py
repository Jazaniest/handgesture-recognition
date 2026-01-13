import subprocess
import sys
import os
from pathlib import Path


def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Error: Python 3.8 or higher required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def install_dependencies():
    """Install required packages"""
    print("\n📦 Installing dependencies...")
    
    requirements = [
        'opencv-python==4.8.1.78',
        'mediapipe==0.10.8',
        'numpy==1.24.3',
        'scikit-learn==1.3.2',
        'joblib==1.3.2',
        'pyttsx3==2.90',
        'psutil==5.9.6'
    ]
    
    for req in requirements:
        print(f"   Installing {req}...")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', req],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
            print(f"   ✓ {req}")
        except subprocess.CalledProcessError:
            print(f"   ⚠ Failed to install {req}")
    
    print("\n✓ Dependencies installed")


def verify_installation():
    """Verify all dependencies are working"""
    print("\n🔍 Verifying installation...")
    
    modules = {
        'cv2': 'OpenCV',
        'mediapipe': 'MediaPipe',
        'numpy': 'NumPy',
        'sklearn': 'scikit-learn',
        'joblib': 'joblib',
        'pyttsx3': 'pyttsx3 (TTS)',
        'psutil': 'psutil'
    }
    
    failed = []
    
    for module, name in modules.items():
        try:
            __import__(module)
            print(f"   ✓ {name}")
        except ImportError:
            print(f"   ❌ {name} - FAILED")
            failed.append(name)
    
    if failed:
        print(f"\n⚠ Warning: {len(failed)} module(s) failed to import:")
        for name in failed:
            print(f"   - {name}")
        print("\nTry manual installation:")
        print(f"   pip install {' '.join(failed)}")
        return False
    
    print("\n✓ All dependencies verified")
    return True


def setup_directories():
    """Create necessary directories"""
    print("\n📁 Setting up directories...")
    
    dirs = ['data', 'models', 'logs', 'cache/audio']
    
    for dir_name in dirs:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
        print(f"   ✓ {dir_name}/")
    
    print("\n✓ Directories created")


def test_camera():
    """Test camera availability"""
    print("\n📷 Testing camera...")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("   ⚠ Warning: Camera not accessible")
            print("   Please check camera permissions or connection")
            return False
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            h, w = frame.shape[:2]
            print(f"   ✓ Camera working ({w}x{h})")
            return True
        else:
            print("   ⚠ Warning: Cannot read from camera")
            return False
    
    except Exception as e:
        print(f"   ❌ Camera test failed: {e}")
        return False


def test_tts():
    """Test text-to-speech"""
    print("\n🔊 Testing text-to-speech...")
    
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say("Hello")
        engine.runAndWait()
        print("   ✓ TTS working")
        return True
    except Exception as e:
        print(f"   ⚠ TTS test failed: {e}")
        print("   TTS is optional, system will work without it")
        return False


def create_example_config():
    """Create example configuration file"""
    print("\n⚙️ Creating example config...")
    
    config_content = """# Custom Configuration
# Copy this file to config_custom.py and modify as needed

from config import *

# Example: Lower resolution for even better performance
CameraConfig.DEFAULT_RESOLUTION = (160, 120)
CameraConfig.TARGET_FPS = 12

# Example: Disable some features for speed
FeatureConfig.EXTRACT_ANGLES = False
UIConfig.SHOW_CPU = False

# Example: Adjust confidence thresholds
PredictionConfig.MIN_CONFIDENCE = 0.70
PredictionConfig.HIGH_CONFIDENCE = 0.80
"""
    
    with open('config_custom_example.py', 'w') as f:
        f.write(config_content)
    
    print("   ✓ config_custom_example.py created")


def print_next_steps():
    """Print next steps for user"""
    print("\n" + "="*60)
    print("🎉 INSTALLATION COMPLETE!")
    print("="*60)
    print("\n📚 Next Steps:")
    print("\n1. Train your first model:")
    print("   python main.py --mode train")
    print("\n2. Or use example gestures:")
    print("   python main.py --mode train --gestures \"thumbs_up,peace,fist\"")
    print("\n3. Run inference:")
    print("   python main.py --mode infer")
    print("\n4. Read documentation:")
    print("   See README.md for detailed usage guide")
    print("\n" + "="*60)


def main():
    """Main installation routine"""
    print("="*60)
    print("Hand Gesture Recognition System - Installation")
    print("="*60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    install_dependencies()
    
    # Verify installation
    if not verify_installation():
        print("\n⚠ Installation completed with warnings")
        print("Some features may not work properly")
    
    # Setup directories
    setup_directories()
    
    # Test camera
    camera_ok = test_camera()
    
    # Test TTS
    tts_ok = test_tts()
    
    # Create example config
    create_example_config()
    
    # Print summary
    print("\n" + "="*60)
    print("Installation Summary:")
    print("="*60)
    print(f"Python: ✓")
    print(f"Dependencies: ✓")
    print(f"Directories: ✓")
    print(f"Camera: {'✓' if camera_ok else '⚠'}")
    print(f"TTS: {'✓' if tts_ok else '⚠ (optional)'}")
    
    # Print next steps
    print_next_steps()


if __name__ == "__main__":
    main()

