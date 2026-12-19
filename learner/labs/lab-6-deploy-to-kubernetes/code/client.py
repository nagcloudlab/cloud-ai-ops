"""Lab 5: score payments through the gateway, with an API key."""
import json, os, sys, urllib.error, urllib.request
import numpy as np

GATEWAY = "http://localhost:8000/fraud/infer"
KEY = os.environ.get(sys.argv[1] if len(sys.argv) > 1 else "CHECKOUT_KEY", "")

#          amount  account_age_days  new_location  hour  txns_last_hour  new_payee
payments = {
    "Priya buys groceries":       [1250.0, 2100, 0, 18, 1, 0],
    "Card used at 2 a.m. abroad": [48000.0, 2100, 1,  2, 3, 0],
}
x = np.array(list(payments.values()), dtype=np.float32)
x[:, 0] = np.log10(np.clip(x[:, 0], 1, None))                  # same preparation as training
request = {"inputs": [{"name": "features", "shape": list(x.shape), "datatype": "FP32", "data": x.ravel().tolist()}]}

req = urllib.request.Request(GATEWAY, json.dumps(request).encode(),
                             {"Content-Type": "application/json", "apikey": KEY})
try:
    reply = json.load(urllib.request.urlopen(req))
except urllib.error.HTTPError as e:
    sys.exit(f"HTTP {e.code}: {e.read().decode()}")

print(f"model version {reply['model_version']}")
for name, score in zip(payments, reply["outputs"][0]["data"]):
    print(f"  {name:<28} score {score:.2f}   {'REVIEW' if score >= 0.5 else 'approve'}")
