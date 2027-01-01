"""Lab 2: score a whole file of payments with the model, like a nightly batch job."""
import sys, time
import numpy as np, pandas as pd
import onnxruntime as ort

FEATURES = ["amount", "account_age_days", "new_location", "hour", "txns_last_hour", "new_payee"]
THRESHOLD = 0.5
src = sys.argv[1] if len(sys.argv) > 1 else "data/test.csv"

start = time.perf_counter()
session = ort.InferenceSession("models/fraud_v2.onnx")            # 1. load the model once
loaded = time.perf_counter()

payments = pd.read_csv(src)                                        # 2. read the payments
x = payments[FEATURES].astype("float32").copy()
x["amount"] = np.log10(x["amount"].clip(lower=1))                  #    same preparation as training
scores = session.run(None, {"features": x.values})[0].ravel()      # 3. score them all in one call
done = time.perf_counter()

payments["score"] = scores.round(3)                                # 4. write the results
payments["decision"] = np.where(scores >= THRESHOLD, "REVIEW", "approve")
payments.drop(columns=["is_fraud"], errors="ignore").to_csv("data/scored.csv", index=False)

print(f"payments scored:  {len(payments):,}")
print(f"sent to REVIEW:   {(payments.decision == 'REVIEW').sum():,}")
print(f"model load time:  {(loaded - start) * 1000:.1f} ms")
print(f"scoring time:     {(done - loaded) * 1000:.1f} ms for all rows")
print("saved data/scored.csv")
