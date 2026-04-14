"""
fft_features.py
Extracts frequency-domain features from a preprocessed grayscale image
using the 2D Fast Fourier Transform (FFT).
"""

import numpy as np


def extract_fft_features(image: np.ndarray) -> np.ndarray:
    """
    Apply 2D FFT to a grayscale image and extract a compact feature vector.

    Pipeline:
      1. Compute 2D FFT → shift zero-frequency to centre
      2. Take log-scaled magnitude spectrum
      3. Extract radial power profile (concentric rings)
      4. Extract statistical moments from the spectrum
      5. Concatenate into a single 1-D feature vector

    Args:
        image: 2D float numpy array (H x W), values in [0, 1].

    Returns:
        1-D float32 numpy array of features.
    """
    # 1. FFT magnitude spectrum (log-scaled for dynamic range)
    fft      = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    log_mag   = np.log1p(magnitude)            # log(1 + |F|)

    H, W = log_mag.shape
    cy, cx = H // 2, W // 2                   # centre coordinates

    # 2. Radial power profile — divide spectrum into N rings
    N_RINGS = 32
    y_idx, x_idx = np.mgrid[0:H, 0:W]
    radius = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    max_r  = min(cy, cx)

    ring_means = []
    ring_stds  = []
    for i in range(N_RINGS):
        r_inner = (i / N_RINGS) * max_r
        r_outer = ((i + 1) / N_RINGS) * max_r
        mask    = (radius >= r_inner) & (radius < r_outer)
        vals    = log_mag[mask]
        ring_means.append(vals.mean() if vals.size else 0.0)
        ring_stds.append(vals.std()   if vals.size else 0.0)

    # 3. Global statistical moments of the full log-magnitude spectrum
    flat = log_mag.flatten()
    stats = np.array([
        flat.mean(),
        flat.std(),
        float(np.percentile(flat, 25)),
        float(np.percentile(flat, 50)),
        float(np.percentile(flat, 75)),
        float(np.percentile(flat, 90)),
        float(np.max(flat)),
        float(np.min(flat)),
    ], dtype=np.float32)

    # 4. Horizontal & vertical projections (collapsed spectrum)
    h_proj = log_mag.mean(axis=0)   # shape (W,)
    v_proj = log_mag.mean(axis=1)   # shape (H,)

    # Downsample projections to fixed length
    PROJ_LEN = 32
    h_proj_ds = _downsample_1d(h_proj, PROJ_LEN)
    v_proj_ds = _downsample_1d(v_proj, PROJ_LEN)

    # 5. Concatenate all sub-features
    features = np.concatenate([
        np.array(ring_means, dtype=np.float32),   # 32
        np.array(ring_stds,  dtype=np.float32),   # 32
        stats,                                     #  8
        h_proj_ds.astype(np.float32),             # 32
        v_proj_ds.astype(np.float32),             # 32
    ])                                             # = 136 total

    return features


def _downsample_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Average-pool a 1-D array to a fixed target length."""
    n = len(arr)
    if n == target_len:
        return arr
    indices = np.array_split(np.arange(n), target_len)
    return np.array([arr[idx].mean() for idx in indices], dtype=np.float32)