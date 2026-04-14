"""
evaluate.py
Loads the trained model and evaluates it on the test set.
Generates a confusion matrix and FFT visualization saved to outputs/.
"""

import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

sys.path.insert(0, os.path.dirname(__file__))
from dataset_loader import load_dataset
from preprocessing  import preprocess_image
from fft_features   import extract_fft_features

ROOT        = os.path.join(os.path.dirname(__file__), '..')
MODEL_PATH  = os.path.join(ROOT, 'model', 'qr_model.pkl')
DATASET_DIR = os.path.join(ROOT, 'dataset')
OUTPUTS_DIR = os.path.join(ROOT, 'outputs')


def evaluate():
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Load model
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("[INFO] Model loaded.")

    # Load test data
    _, _, X_test, y_test = load_dataset(DATASET_DIR)

    if X_test.shape[0] == 0:
        print("[WARNING] No test samples found.")
        return

    # Predictions
    y_pred = model.predict(X_test)

    # Classification report
    print("\n" + "=" * 50)
    print("Classification Report")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=['benign', 'malicious']))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=['Benign', 'Malicious'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title('Confusion Matrix — QR Phishing Detector')
    plt.tight_layout()
    cm_path = os.path.join(OUTPUTS_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved → {cm_path}")

    # FFT visualization — pick first benign and malicious test images
    _save_fft_visualization()


def _save_fft_visualization():
    """Find one benign + one malicious image and plot their FFT spectra."""
    test_dir    = os.path.join(DATASET_DIR, 'test')
    categories  = [('benign', 0), ('malicious', 1)]
    images      = {}

    for cat, _ in categories:
        cat_dir = os.path.join(test_dir, cat)
        if not os.path.isdir(cat_dir):
            continue
        files = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp'))]
        if files:
            images[cat] = os.path.join(cat_dir, files[0])

    if not images:
        print("[WARNING] No images found for FFT visualization.")
        return

    n = len(images)
    fig, axes = plt.subplots(n, 2, figsize=(9, 4 * n))
    if n == 1:
        axes = [axes]

    for i, (cat, path) in enumerate(images.items()):
        img     = preprocess_image(path)
        fft     = np.fft.fftshift(np.fft.fft2(img))
        log_mag = np.log1p(np.abs(fft))

        axes[i][0].imshow(img, cmap='gray')
        axes[i][0].set_title(f'{cat.capitalize()} — Original (grayscale)')
        axes[i][0].axis('off')

        axes[i][1].imshow(log_mag, cmap='inferno')
        axes[i][1].set_title(f'{cat.capitalize()} — FFT Magnitude (log scale)')
        axes[i][1].axis('off')

    plt.suptitle('FFT Spectrum Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    fft_path = os.path.join(OUTPUTS_DIR, 'fft_visualization.png')
    plt.savefig(fft_path, dpi=150)
    plt.close()
    print(f"[INFO] FFT visualization saved → {fft_path}")


if __name__ == '__main__':
    evaluate()