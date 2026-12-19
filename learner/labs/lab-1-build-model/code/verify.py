"""Lab 1: smoke test. Checks the data, the model file and its card before anyone uses the model."""
import hashlib, json, sys
import numpy as np, pandas as pd
import onnx, onnxruntime as ort

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v2"
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
card = json.load(open(f"models/fraud_{VERSION}.json"))
path = f"models/fraud_{VERSION}.onnx"
results = []

def check(name, ok):
    results.append(ok)
    print(f"  {'✓' if ok else '✗'}  {name}")

print(f"verifying fraud_{VERSION}")
sums = dict(line.split()[::-1] for line in open("data/SHA256SUMS"))
check("train.csv matches SHA256SUMS", sha("data/train.csv") == sums["data/train.csv"])
check("test.csv matches SHA256SUMS", sha("data/test.csv") == sums["data/test.csv"])
check("card trained_on hash = train.csv", card["trained_on"]["sha256"] == sha("data/train.csv"))
check("model file hash = card", card["model_sha256"] == sha(path))
props = {p.key: p.value for p in onnx.load(path).metadata_props}
check("version inside file = card", props.get("model_version") == card["version"])

session = ort.InferenceSession(path)                   # loads in ONNX Runtime?
test = pd.read_csv("data/test.csv")
x = test[card["inputs"]].astype("float32").copy()
x["amount"] = np.log10(x["amount"].clip(lower=1))
scores = session.run(None, {"features": x.values})[0].ravel()
fraud = test.is_fraud.values == 1
recall = ((scores >= card["threshold"]) & fraud).sum() / fraud.sum()
check(f"loads in ONNX Runtime, recall {recall:.0%} (needs 70%+)", recall >= 0.70)

print("READY" if all(results) else "NOT READY: fix the ✗ lines")
sys.exit(0 if all(results) else 1)
