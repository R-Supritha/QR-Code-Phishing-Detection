"""
feature_fusion.py
─────────────────
Combines FFT image features with URL features into a single
fixed-length vector for the ML model.

Layout of the fused vector:
  [0  : 136]  FFT features  (from fft_features.py)
  [136: 156]  URL features  (from url_features.py, URL_FEATURE_DIM = 20)
  Total: 156 features

IMPORTANT: This layout is written to model/feature_config.json at train time
and read at inference time.  Never change the order or sizes without
retraining.
"""

import os
import json
import numpy as np

from src.fft_features import extract_fft_features
from src.url_features import extract_url_features, URL_FEATURE_DIM

# ── Dimension constants (single source of truth) ──────────────────────────────
FFT_FEATURE_DIM   = 136               # from fft_features.py
TOTAL_FEATURE_DIM = FFT_FEATURE_DIM + URL_FEATURE_DIM   # 156

# Config file saved alongside the model so inference can verify dimensions
FEATURE_CONFIG = {
    'fft_dim':   FFT_FEATURE_DIM,
    'url_dim':   URL_FEATURE_DIM,
    'total_dim': TOTAL_FEATURE_DIM,
    'layout':    'fft_features | url_features',
}


def fuse_features(
    image: np.ndarray,
    url: str | None,
) -> np.ndarray:
    """
    Build the full fused feature vector from a preprocessed image and URL.

    Args:
        image: Grayscale float32 numpy array (128×128), output of preprocess_image().
        url:   Decoded URL string, or None if no URL was found.

    Returns:
        float32 numpy array of shape (TOTAL_FEATURE_DIM,).
    """
    fft_feats = extract_fft_features(image)          # (136,)
    url_feats = extract_url_features(url)            # (20,)

    fused = np.concatenate([fft_feats, url_feats])   # (156,)

    assert fused.shape[0] == TOTAL_FEATURE_DIM, (
        f"Fusion dim mismatch: got {fused.shape[0]}, expected {TOTAL_FEATURE_DIM}"
    )
    return fused.astype(np.float32)


def save_feature_config(model_dir: str) -> None:
    """Write feature dimension config to model_dir/feature_config.json."""
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, 'feature_config.json')
    with open(path, 'w') as f:
        json.dump(FEATURE_CONFIG, f, indent=2)
    print(f"[INFO] Feature config saved → {path}")


def load_and_verify_config(model_dir: str) -> bool:
    """
    Load feature_config.json and verify dimensions match this code.
    Returns True if OK, False if mismatch (caller should retrain).
    """
    path = os.path.join(model_dir, 'feature_config.json')
    if not os.path.exists(path):
        print(f"[WARN] feature_config.json not found at {path}. Skipping check.")
        return True

    with open(path) as f:
        saved = json.load(f)

    ok = (
        saved.get('fft_dim')   == FFT_FEATURE_DIM and
        saved.get('url_dim')   == URL_FEATURE_DIM and
        saved.get('total_dim') == TOTAL_FEATURE_DIM
    )
    if not ok:
        print(
            f"[ERROR] Feature config mismatch!\n"
            f"  Saved:   fft={saved.get('fft_dim')}, url={saved.get('url_dim')}, "
            f"total={saved.get('total_dim')}\n"
            f"  Current: fft={FFT_FEATURE_DIM}, url={URL_FEATURE_DIM}, "
            f"total={TOTAL_FEATURE_DIM}\n"
            f"  → Retrain the model."
        )
    return ok