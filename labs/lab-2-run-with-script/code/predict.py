"""Lab 2: use the saved model file. No PyTorch needed: only ONNX Runtime."""
import sys
import numpy as np
import onnxruntime as ort

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v2"
session = ort.InferenceSession(f"models/fraud_{VERSION}.onnx")

#          amount  account_age_days  new_location  hour  txns_last_hour  new_payee
payments = {
    "Priya buys groceries":      [1250.0, 2100, 0, 18, 1, 0],
    "Card used at 2 a.m. abroad": [48000.0, 2100, 1,  2, 3, 0],
}
for name, p in payments.items():
    x = np.array([p], dtype=np.float32)
    x[:, 0] = np.log10(np.clip(x[:, 0], 1, None))     # same preparation as training
    score = session.run(None, {"features": x})[0][0][0]
    print(f"{name:<28} score {score:.2f}   {'REVIEW' if score >= 0.5 else 'approve'}")
