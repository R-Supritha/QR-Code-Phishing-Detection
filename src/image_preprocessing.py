"""
preprocessing.py
Loads an image, converts to grayscale, and resizes to a fixed resolution.
"""

import numpy as np
from PIL import Image

TARGET_SIZE = (64, 64)


def preprocess_image(image_path: str, size: tuple = TARGET_SIZE) -> np.ndarray:
    """
    Load and preprocess an image for feature extraction.

    Steps:
      1. Open image using Pillow
      2. Convert to grayscale ('L' mode)
      3. Resize to `size` using LANCZOS for quality
      4. Normalize pixel values to [0, 1]

    Args:
        image_path: Path to the input image file.
        size: Target (width, height) tuple. Default 128x128.

    Returns:
        Numpy array of shape (H, W) with float32 values in [0, 1].
    """
    img = Image.open(image_path).convert('L')          # grayscale
    img = img.resize(size, Image.LANCZOS)               # resize
    arr = np.array(img, dtype=np.float32) / 255.0      # normalize
    return arr