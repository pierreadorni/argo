#!/usr/bin/env python3
"""
Setup script for AR Go Scorer

This script helps set up the environment for the AR Go Scorer.
"""

import subprocess
import sys
import os


def install_requirements():
    """Install required packages"""
    print("Installing required packages...")

    try:
        # Install opencv-python
        subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python"])
        print("✓ OpenCV installed successfully")

        # Install numpy
        subprocess.check_call([sys.executable, "-m", "pip", "install", "numpy"])
        print("✓ NumPy installed successfully")

        # Install goscorer in editable mode
        goscorer_path = os.path.join(os.path.dirname(__file__), "goscorer")
        if os.path.exists(goscorer_path):
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-e", goscorer_path]
            )
            print("✓ GoScorer installed successfully")
        else:
            print("⚠ GoScorer directory not found, skipping...")

    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing packages: {e}")
        return False

    return True


def test_imports():
    """Test if all imports work correctly"""
    print("\nTesting imports...")

    try:
        import cv2

        print(f"✓ OpenCV version: {cv2.__version__}")

        import numpy as np

        print(f"✓ NumPy version: {np.__version__}")

        import goscorer

        print(f"✓ GoScorer version: {goscorer.__version__}")

        return True

    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def main():
    """Main setup function"""
    print("AR Go Scorer Setup")
    print("=" * 50)

    # Install requirements
    if not install_requirements():
        print("\nSetup failed during package installation.")
        return False

    # Test imports
    if not test_imports():
        print("\nSetup failed during import testing.")
        return False

    print("\n" + "=" * 50)
    print("Setup completed successfully!")
    print("\nNext steps:")
    print("1. Create test images: python create_test_images.py")
    print("2. Run AR scorer: python ar_scorer.py test_images/go_board_19x19.jpg")
    print("3. Or use your own Go board image")

    return True


if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
