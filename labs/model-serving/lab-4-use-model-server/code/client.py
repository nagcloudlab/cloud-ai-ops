"""Lab 4: score payments with the model server. Preparing the input is now the caller's job."""
import json, sys, urllib.request
import numpy as np

SERVER = "http://localhost:8080"
VERSION = sys.argv[1] if len(sys.argv) > 1 else None          # None = the server's latest version

#          amount  account_age_days  new_location  hour  txns_last_hour  new_payee
payments = {
    "Priya buys groceries":       [1250.0, 2100, 0, 18, 1, 0],
    "Card used at 2 a.m. abroad": [48000.0, 2100, 1,  2, 3, 0],
}

# 1. Prepare: the same step as training (log of the amount). The server does not know about it.
x = np.array(list(payments.values()), dtype=np.float32)
x[:, 0] = np.log10(np.clip(x[:, 0], 1, None))

# 2. Build a standard inference request (the KServe v2 protocol): name, shape, type, numbers
request = {"inputs": [{"name": "features", "shape": list(x.shape), "datatype": "FP32",
                       "data": x.ravel().tolist()}]}

# 3. Send both payments in one call
path = f"/v2/models/fraud/versions/{VERSION}/infer" if VERSION else "/v2/models/fraud/infer"
req = urllib.request.Request(SERVER + path, json.dumps(request).encode(), {"Content-Type": "application/json"})
reply = json.load(urllib.request.urlopen(req))

print(f"model fraud, version {reply['model_version']}")
for name, score in zip(payments, reply["outputs"][0]["data"]):
    print(f"  {name:<28} score {score:.2f}   {'REVIEW' if score >= 0.5 else 'approve'}")
