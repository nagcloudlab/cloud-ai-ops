"""Lab 5: send 200 payments through the gateway and count which model version answered."""
import collections, http.client, json, os

body = json.dumps({"inputs": [{"name": "features", "shape": [1, 6], "datatype": "FP32",
                               "data": [4.681, 2100, 1, 2, 3, 0]}]})
headers = {"Content-Type": "application/json", "apikey": os.environ["CHECKOUT_KEY"]}
conn = http.client.HTTPConnection("localhost", 8000)

answered = collections.Counter()
for _ in range(200):
    conn.request("POST", "/fraud/infer", body, headers)
    r = conn.getresponse()
    answered[json.loads(r.read())["model_version"] if r.status == 200 else f"HTTP {r.status}"] += 1

print("200 payments through the gateway:")
for version, n in sorted(answered.items()):
    print(f"  model version {version}: {n:>4}  ({n / 2:.0f}%)")
