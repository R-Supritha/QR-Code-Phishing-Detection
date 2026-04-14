# QR Shield — QR Phishing Detector

A Flask web application that detects malicious QR codes using FFT-based feature extraction and a trained ML classifier.

---

## Project Structure

```
QR/
├── model/            ← Trained model (qr_model.pkl)
├── dataset/
│   ├── train/benign/ & malicious/
│   └── test/benign/  & malicious/
├── src/
│   ├── preprocessing.py   ← Grayscale + resize
│   ├── fft_features.py    ← FFT feature extraction
│   ├── dataset_loader.py  ← Loads images + labels
│   ├── train_model.py     ← Train + save model
│   └── evaluate.py        ← Metrics + visualizations
├── app/
│   ├── app.py             ← Flask backend
│   ├── templates/
│   │   ├── index.html     ← Upload page
│   │   └── result.html    ← Result page
│   └── static/css/js/uploads/
├── outputs/               ← Saved plots
├── main.py
└── requirements.txt
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your QR images to dataset/train/ and dataset/test/
#    (benign/ and malicious/ subdirectories)

# 3. Train the model
python main.py train

# 4. (Optional) Evaluate and generate plots
python main.py evaluate

# 5. Launch the web app
python main.py app
# or directly:
cd app && python app.py
```

Then open **http://localhost:5000** in your browser.

---

## ML Pipeline

| Step | Detail |
|------|--------|
| Preprocessing | Convert to grayscale, resize to 128×128, normalize to [0,1] |
| FFT Features | 2D FFT → log-magnitude spectrum → 32 radial ring means + stds + 8 global stats + 2×32 projections = **136 features** |
| Classifier | Random Forest (300 trees, balanced class weights) wrapped in a StandardScaler pipeline |
| Output | `benign` (0) or `malicious` (1) with confidence % |

---

## API

`POST /api/predict` — JSON endpoint for programmatic access.

```bash
curl -X POST http://localhost:5000/api/predict \
     -F "file=@my_qr.png"
# → {"prediction": "benign", "confidence": 97.4, "filename": "my_qr.png"}
```