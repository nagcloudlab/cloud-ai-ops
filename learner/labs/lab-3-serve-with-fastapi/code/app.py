"""Lab 3: the fraud model as a web API. Any app on the network can now ask for a score."""
import os, time
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

# 1. Settings come from environment variables, not code
MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_v2.onnx")
THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", "0.5"))

# 2. Metrics: counted on every request, read at /metrics
PREDICTIONS = Counter("fraud_predictions_total", "Payments scored", ["decision"])
LATENCY = Histogram("fraud_predict_seconds", "Time to score one payment",
                    buckets=(0.00001, 0.000025, 0.00005, 0.0001, 0.001, 0.01))

# 3. Load the model once, when the server starts, not on every request
model = {}

@asynccontextmanager
async def lifespan(app):
    model["session"] = ort.InferenceSession(MODEL_PATH)
    meta = model["session"].get_modelmeta().custom_metadata_map
    model["version"] = meta.get("model_version", "unknown")      # stamped in by train.py
    print(f"loaded {MODEL_PATH} (version {model['version']}), threshold {THRESHOLD}")
    yield

app = FastAPI(title="NBank fraud API", lifespan=lifespan)

# 4. The request contract: names, types and allowed ranges
class Payment(BaseModel):
    amount: float = Field(gt=0, description="rupees")
    account_age_days: int = Field(ge=0)
    new_location: int = Field(ge=0, le=1)
    hour: int = Field(ge=0, le=23)
    txns_last_hour: int = Field(ge=0)
    new_payee: int = Field(ge=0, le=1)

# 5. The endpoints
@app.post("/predict")
def predict(p: Payment):
    start = time.perf_counter()
    x = np.array([[np.log10(p.amount), p.account_age_days, p.new_location,
                   p.hour, p.txns_last_hour, p.new_payee]], dtype=np.float32)   # same preparation as training
    score = float(model["session"].run(None, {"features": x})[0][0][0])
    decision = "REVIEW" if score >= THRESHOLD else "approve"
    LATENCY.observe(time.perf_counter() - start)
    PREDICTIONS.labels(decision).inc()
    return {"score": round(score, 3), "decision": decision,
            "model_version": model["version"], "threshold": THRESHOLD}

@app.get("/health")
def health():
    return {"status": "ok", "model_version": model["version"]}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
