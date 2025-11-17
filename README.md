# Emotion Detection Project

A text emotion detection system with a FastAPI backend and a lightweight static frontend. The UI shows the final ensemble prediction and per‑model (LR, NB, SVM) predictions with charts.

## Prerequisites

- Python 3.10+ (works on Windows)
- Recommended: virtual environment

## Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install fastapi uvicorn scikit-learn pydantic joblib
```

## Project Structure

- `emotion-detection/backend/app.py` — FastAPI app exposing `/predict` and `/predict_all`
- `emotion-detection/backend/emotions.csv` — original dataset
- `emotion-detection/backend/emotions_clean.csv` — cleaned dataset (generated)
- `emotion-detection/backend/clean_dataset.py` — dataset cleaning script
- `emotion-detection/backend/train.py` — training script for LR, NB, SVM
- `emotion-detection/backend/vectorizer.pkl` — TF‑IDF vectorizer
- `emotion-detection/backend/label_binarizer.pkl` — label mapping
- `emotion-detection/backend/best_model.pkl` — Logistic Regression model
- `emotion-detection/backend/nb_model.pkl` — Naive Bayes model
- `emotion-detection/backend/svm_model.pkl` — Linear SVM model
- `emotion-detection/backend/metrics.json` — model evaluation metrics
- `emotion-detection/frontend/` — static UI (`index.html`, `styles.css`, `app.js`)

## Run The Project

1) Start backend (FastAPI):
```powershell
cd "d:\final mini project\emotion-detection"
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
- Backend will be available at `http://localhost:8000`

2) Start frontend (static server):
```powershell
cd "d:\final mini project\emotion-detection"
python -m http.server 5173 --directory frontend
```
- Frontend will be available at `http://localhost:5173/`

### Quick Start (Verified)

```powershell
# Terminal 1 (backend)
cd "d:\final mini project\emotion-detection"
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000

# Terminal 2 (frontend)
cd "d:\final mini project\emotion-detection"
python -m http.server 5173 --directory frontend

# Optional: verify API is up
Invoke-WebRequest -UseBasicParsing http://localhost:8000/metrics
```

## How To Use

- Open `http://localhost:5173/`
- Enter text and click Analyze
- View:
  - Final predicted label and chart
  - Per‑model labels (LR, NB, SVM)
  - Per‑model charts and a grouped comparison chart

## API Reference

- `POST /predict`
  - Body: `{ "text": "your text" }`
  - Response: `{ "predicted_label": "Joy", "probabilities": { "Joy": 0.51, ... } }`

- `POST /predict_all`
  - Body: `{ "text": "your text" }`
  - Response:
    ```json
    {
      "models": {
        "LR": { "available": true, "predicted_label": "Joy", "probabilities": { ... } },
        "NB": { "available": true, "predicted_label": "Sadness", "probabilities": { ... } },
        "SVM": { "available": true, "predicted_label": "Fear", "probabilities": { ... } }
      },
      "final": { "predicted_label": "Joy", "probabilities": { ... } }
    }
    ```

## Retrain Models (Optional)

1) Clean the dataset (deduplicate, remove noisy entries):
```powershell
python emotion-detection\backend\clean_dataset.py
```

2) Train LR, NB, SVM with TF‑IDF and class balancing:
```powershell
python emotion-detection\backend\train.py
```
- Artifacts updated under `emotion-detection/backend/`
- `metrics.json` is regenerated

3) Restart backend to load new models:
```powershell
python -m uvicorn emotion-detection.backend.app:app --port 8000 --reload
```

## Troubleshooting

- Connection refused to `http://localhost:8000/predict`: ensure backend is running and port 8000 is free.
- CORS issues: backend enables CORS for `http://localhost:5173`.
- NB/SVM show "Not available": make sure `nb_model.pkl` and `svm_model.pkl` exist (training step creates them).
- Dataset size: consider further cleaning out extremely short, URL‑heavy, or non‑English texts to improve accuracy.

## Notes

- Frontend uses Chart.js via CDN and serves plain static files (no bundler required).
- The backend applies heuristic rules to reduce false positives on negated happiness (e.g., "Nothing seems to make me happy anymore.") and to boost `Sadness`/`Disgust` when signals exist.