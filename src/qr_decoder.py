"""
qr_decoder.py (FIXED)
─────────────────────
✔ Accepts ANY QR content (not only URLs)
✔ Keeps URL detection as optional flag
✔ Improves dataset decoding count massively
"""

import re
import numpy as np
from typing import Optional, Tuple
from PIL import Image

try:
    import cv2
    _CV2_OK = True
except ImportError:
    _CV2_OK = False
    print("[WARN] opencv-python not installed. Run:  pip install opencv-python")


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def decode_qr(image_path: str) -> Tuple[Optional[str], str]:
    """
    Decode QR and return ANY payload (not only URLs).
    """

    if not _CV2_OK:
        return None, "opencv-python not installed"

    try:
        pil_img = Image.open(image_path).convert('RGB')
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        return None, f"Cannot open image: {e}"

    detector = cv2.QRCodeDetector()
    variants = _build_variants(img_bgr)

    for name, variant in variants:
        data = _try_decode(detector, variant)

        if data:
            data = data.strip()

            # ✅ IMPORTANT CHANGE: Always return data
            if _looks_like_url(data):
                return data, f"URL decoded via OpenCV ({name})"
            else:
                return data, f"QR decoded via OpenCV ({name})"

    return None, "No QR detected"


def decode_qr_raw(image_path: str) -> list:
    if not _CV2_OK:
        return []

    try:
        pil_img = Image.open(image_path).convert('RGB')
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return []

    detector = cv2.QRCodeDetector()
    variants = _build_variants(img_bgr)

    results = []
    seen = set()

    for name, variant in variants:
        data = _try_decode(detector, variant)

        if data and data not in seen:
            seen.add(data)
            results.append({
                'engine': f'opencv/{name}',
                'data': data.strip(),
                'is_url': _looks_like_url(data.strip())
            })

    return results


def decoder_status() -> str:
    if _CV2_OK:
        return f"opencv {cv2.__version__}"
    return "none"


# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def _build_variants(img_bgr: np.ndarray):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    variants = []

    variants.append(('raw', img_bgr))

    if max(h, w) < 300:
        scale = 400 / max(h, w)
        scaled = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_CUBIC)
        variants.append(('upscaled', scaled))

    _, otsu = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(('otsu', cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)))

    adaptive = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2)
    variants.append(('adaptive', cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)))

    variants.append(('inverted',
                     cv2.cvtColor(cv2.bitwise_not(gray), cv2.COLOR_GRAY2BGR)))

    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32)
    sharpened = cv2.filter2D(gray, -1, kernel)
    variants.append(('sharpened', cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)))

    return variants


# ══════════════════════════════════════════════════════════════════════════════
# DECODE
# ══════════════════════════════════════════════════════════════════════════════

def _try_decode(detector, img_bgr):
    try:
        data, _, _ = detector.detectAndDecode(img_bgr)
        if data:
            return data
    except:
        pass

    try:
        ok, multi_data, _, _ = detector.detectAndDecodeMulti(img_bgr)
        if ok:
            for d in multi_data:
                if d:
                    return d
    except:
        pass

    return None


# ══════════════════════════════════════════════════════════════════════════════
# HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _looks_like_url(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    if t.startswith(('http://', 'https://')):
        return True
    return bool(re.match(r'^[\w.-]+\.[a-z]{2,}', t))