"""FastAPI service for SvaraAI reply classifier (Baseline TF-IDF + LogisticRegression)

Run (locally):
    pip install -r requirements.txt
    uvicorn app:app --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "svaraai_pipeline.joblib")

# Load model at import
try:
    pipeline = joblib.load(MODEL_PATH)
except Exception as e:
    pipeline = None
    _load_error = str(e)

app = FastAPI(title="SvaraAI Reply Classifier")

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str
    confidence: float

@app.get("/health")
def health():
    return {"status":"ok", "model_loaded": pipeline is not None}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    global pipeline
    if pipeline is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded: unknown")
    text = req.text or ""
    # Basic cleaning similar to training preprocessing
    import re
    def clean_text_local(s):
        s = str(s)
        s = re.sub(r'http\S+|www\.\S+', ' ', s)
        s = re.sub(r'\S+@\S+', ' ', s)
        s = s.lower()
        s = re.sub(r'[^a-z0-9\s]', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s
    clean = clean_text_local(text)
    pred = pipeline.predict([clean])[0]
    confidence = 0.0
    try:
        probs = pipeline.predict_proba([clean])[0]
        confidence = float(max(probs))
    except Exception:
        confidence = 1.0
    return { "label": str(pred), "confidence": round(confidence, 4) }
