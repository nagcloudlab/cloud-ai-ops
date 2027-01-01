"""Lab 1: quantize the model: store each weight in 1 byte (INT8) instead of 4 (float32), then compare."""
import logging, os, warnings
import numpy as np, pandas as pd
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
src, dst = "models/fraud_v2.onnx", "models/fraud_v2_int8.onnx"
quantize_dynamic(src, dst, weight_type=QuantType.QInt8)

FEATURES = ["amount", "account_age_days", "new_location", "hour", "txns_last_hour", "new_payee"]
test = pd.read_csv("data/test.csv")
x = test[FEATURES].astype("float32").copy()
x["amount"] = np.log10(x["amount"].clip(lower=1))
y = test["is_fraud"].values == 1

print(f"{'model':<20}{'file bytes':>11}{'caught':>8}{'false alarms':>14}")
scores = {}
for name, path in [("float32 (original)", src), ("int8 (quantized)", dst)]:
    s = ort.InferenceSession(path).run(None, {"features": x.values})[0].ravel()
    scores[name] = s
    flag = s >= 0.5
    print(f"{name:<20}{os.path.getsize(path):>11,}{int((flag & y).sum()):>8}{int((flag & ~y).sum()):>14}")

diff = np.abs(scores["float32 (original)"] - scores["int8 (quantized)"])
print(f"\nbiggest score change: {diff.max():.3f}   average: {diff.mean():.4f}")
