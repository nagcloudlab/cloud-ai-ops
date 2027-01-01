"""Lab 2: the threshold is a business decision. See what each choice means."""
import sys
import numpy as np, pandas as pd
import onnxruntime as ort

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v2"
session = ort.InferenceSession(f"models/fraud_{VERSION}.onnx")
test = pd.read_csv("data/test.csv")
x = test.drop(columns="is_fraud").to_numpy(dtype=np.float32)
x[:, 0] = np.log10(np.clip(x[:, 0], 1, None))
scores = session.run(None, {"features": x})[0][:, 0]
fraud = test.is_fraud.to_numpy() == 1

print("threshold   caught   missed   false alarms")
for t in [0.2, 0.5, 0.8]:
    flag = scores >= t
    caught, missed = (flag & fraud).sum(), (~flag & fraud).sum()
    false_alarms = (flag & ~fraud).sum()
    print(f"   {t:.1f}      {caught:4d}     {missed:4d}       {false_alarms:4d}")
