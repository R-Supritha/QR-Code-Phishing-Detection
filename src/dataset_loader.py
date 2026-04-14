"""
dataset_loader.py
─────────────────
Loads QR code images, decodes embedded URLs, extracts fused
(FFT + URL) feature vectors, and returns train/test splits.

Dataset layout expected:
    dataset/
      train/
        benign/      ← label 0
        malicious/   ← label 1
      test/
        benign/
        malicious/

Both folders are combined then re-split via stratified shuffle.
"""

import os
import numpy as np
from typing import Tuple
from sklearn.model_selection import train_test_split

from image_preprocessing  import preprocess_image
from qr_decoder     import decode_qr
from feature_fusion import fuse_features

LABEL_MAP  = {'benign': 0, 'malicious': 1}
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp'}


# ── Single-split loader ────────────────────────────────────────────────────────

def load_split(split_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load all images from one split directory (train/ or test/).

    For each image:
      1. Preprocess to grayscale 128×128
      2. Decode QR → extract URL (None if no URL)
      3. Build fused feature vector (FFT + URL)

    Args:
        split_dir: Directory containing 'benign/' and 'malicious/' sub-dirs.

    Returns:
        X: float32 array (N, TOTAL_FEATURE_DIM)
        y: int32 array  (N,)
    """
    X_list, y_list = [], []

    for class_name, label in LABEL_MAP.items():
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"  [WARN] Directory not found: {class_dir}")
            continue

        files = [
            f for f in os.listdir(class_dir)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ]
        print(f"  Loading {len(files):4d} '{class_name}' images from {class_dir}")

        url_found = 0
        for fname in files:
            fpath = os.path.join(class_dir, fname)
            try:
                # Step 1 — preprocess image
                img = preprocess_image(fpath)

                # Step 2 — decode QR to get URL (graceful if pyzbar absent)
                url, _ = decode_qr(fpath)
                if url:
                    url_found += 1

                # Step 3 — fuse FFT + URL features
                features = fuse_features(img, url)

                X_list.append(features)
                y_list.append(label)

            except Exception as e:
                print(f"    [SKIP] {fname}: {e}")

        print(f"    → URLs decoded: {url_found}/{len(files)}")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y


# ── Full dataset loader ────────────────────────────────────────────────────────

def load_dataset(
    dataset_root: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Combine train/ and test/ directories, then re-split with stratification.

    Args:
        dataset_root: Root directory containing 'train/' and 'test/'.
        test_size:    Fraction held out for evaluation (default 20 %).
        random_state: Seed for reproducibility.

    Returns:
        X_train, y_train, X_test, y_test
    """
    all_X, all_y = [], []

    for split_name in ('train', 'test'):
        split_dir = os.path.join(dataset_root, split_name)
        if not os.path.isdir(split_dir):
            print(f"[WARN] Split folder not found, skipping: {split_dir}")
            continue

        print(f"\n[INFO] Loading '{split_name}/' folder…")
        X, y = load_split(split_dir)

        if X.shape[0] > 0:
            all_X.append(X)
            all_y.append(y)

    if not all_X:
        raise RuntimeError(
            "No images found in dataset. "
            "Check that dataset/train/ and dataset/test/ exist and contain images."
        )

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)

    print(
        f"\n[INFO] Combined pool: {X_all.shape[0]} samples | "
        f"feature dim: {X_all.shape[1]} | "
        f"benign: {int((y_all == 0).sum())} | "
        f"malicious: {int((y_all == 1).sum())}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all,
        test_size=test_size,
        stratify=y_all,
        random_state=random_state,
    )

    print(
        f"[INFO] Split → Train: {X_train.shape[0]} | "
        f"Test: {X_test.shape[0]} ({int(test_size * 100)}% held out, stratified)"
    )

    return X_train, y_train, X_test, y_test