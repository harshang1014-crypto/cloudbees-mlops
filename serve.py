# cloudbees-mlops/serve.py
import json, joblib
from pathlib import Path
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "model.pkl"
META_PATH = APP_DIR / "models" / "model_meta.json"

app = FastAPI(title="CloudBees MLOps Demo", version="0.1.0")

# Prometheus metrics
REQUESTS = Counter("inference_requests_total", "Total inference requests")
FAILURES = Counter("inference_failures_total", "Total inference failures")
LATENCY = Histogram("inference_latency_seconds", "Inference latency")
MODEL_VERSION = Gauge("model_version_info", "Model version numeric hash", ["version", "git_sha"])

class PredictRequest(BaseModel):
    # Expect iris: sepal_length, sepal_width, petal_length, petal_width
    rows: List[List[float]]

class PredictResponse(BaseModel):
    version: str
    predictions: List[int]

def load_model_and_meta():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    # encode version as a stable gauge label
    MODEL_VERSION.labels(version=meta["version"], git_sha=meta["git_sha"]).set(1.0)
    return model, meta

MODEL, META = load_model_and_meta()

@app.get("/healthz")
def healthz():
    return {"ok": True, "version": META["version"]}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    REQUESTS.inc()
    with LATENCY.time():
        try:
            preds = MODEL.predict(req.rows).tolist()
            return {"version": META["version"], "predictions": preds}
        except Exception:
            FAILURES.inc()
            raise

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
