"""
app.py
──────
Flask web application for QR phishing detection.
Combines FFT image analysis with URL-based feature extraction.
"""

import os
import sys
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# ── Base dir: always the app/ folder regardless of launch directory ────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static'),
    static_url_path='/static',
)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0   # no caching in dev

# ── Paths ──────────────────────────────────────────────────────────────────────
UPLOAD_FOLDER      = os.path.join(BASE_DIR, 'static', 'uploads')
MODEL_DIR          = os.path.join(BASE_DIR, 'model')
MODEL_PATH         = os.path.join(MODEL_DIR, 'qr_model.joblib')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

app.config['UPLOAD_FOLDER']      = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── src/ imports ───────────────────────────────────────────────────────────────
SRC_DIR = os.path.join(BASE_DIR, '..', 'src')
sys.path.insert(0, SRC_DIR)

from src.image_preprocessing   import preprocess_image
from src.qr_decoder      import decode_qr
from src.feature_fusion  import fuse_features, load_and_verify_config
from src.url_features    import url_risk_flags

# ── Load model ─────────────────────────────────────────────────────────────────
try:
    model = joblib.load(MODEL_PATH)
    load_and_verify_config(MODEL_DIR)   # warn if feature dims changed
    print(f"[INFO]  Model loaded ← {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"[WARN]  Model not loaded: {e}")
    print("[WARN]  Run  python main.py train  then restart the app.")


# ── Helpers ────────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def run_pipeline(image_path: str) -> dict:
    """
    Full detection pipeline for one uploaded image.

    Steps:
      1. Preprocess image (grayscale, resize)
      2. Decode QR → extract URL
      3. Fuse FFT + URL features
      4. Predict with trained model
      5. Collect URL risk flags for UI

    Returns a result dict with all fields the templates need.
    """
    result = {
        'label':        None,
        'confidence':   None,
        'url':          None,
        'url_status':   None,
        'risk_flags':   {},
        'error':        None,
    }

    if model is None:
        result['error'] = (
            "Model not found. Train it first:\n"
            "  python main.py train\n"
            "Then restart the Flask app."
        )
        return result

    # Step 1 — Preprocess
    try:
        img = preprocess_image(image_path)
    except Exception as e:
        result['error'] = f"Image preprocessing failed: {e}"
        return result

    # Step 2 — QR decode
    url, url_status = decode_qr(image_path)
    result['url']        = url
    result['url_status'] = url_status

    # Step 3 — Feature fusion
    try:
        features = fuse_features(img, url)
    except Exception as e:
        result['error'] = f"Feature extraction failed: {e}"
        return result

    # Step 4 — Prediction
    try:
        features_2d = features.reshape(1, -1)
        prediction  = model.predict(features_2d)[0]
        confidence  = (
            float(max(model.predict_proba(features_2d)[0])) * 100
            if hasattr(model, 'predict_proba') else 100.0
        )
        result['label']      = 'malicious' if prediction == 1 else 'benign'
        result['confidence'] = round(confidence, 2)
    except Exception as e:
        result['error'] = f"Model prediction failed: {e}"
        return result

    # Step 5 — URL risk flags (for UI warnings)
    result['risk_flags'] = url_risk_flags(url)

    return result


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def upload_and_predict():
    # Validate upload
    if 'file' not in request.files:
        return render_template('index.html', error="No file part in request.")

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error="No file selected.")
    if not allowed_file(file.filename):
        return render_template('index.html',
                               error="Invalid file type. Upload PNG, JPG, BMP, GIF, or WEBP.")

    # Save upload
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Run pipeline
    res = run_pipeline(filepath)

    if res['error']:
        return render_template('index.html', error=res['error'])

    return render_template(
        'result.html',
        label       = res['label'],
        confidence  = res['confidence'],
        image_url   = f'/static/uploads/{filename}',
        filename    = filename,
        url         = res['url'],
        url_status  = res['url_status'],
        risk_flags  = res['risk_flags'],
    )


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON endpoint for programmatic / headless access."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    res = run_pipeline(filepath)

    if res['error']:
        return jsonify({'error': res['error']}), 500

    return jsonify({
        'prediction':  res['label'],
        'confidence':  res['confidence'],
        'url':         res['url'],
        'url_status':  res['url_status'],
        'risk_flags':  res['risk_flags'],
        'filename':    filename,
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)