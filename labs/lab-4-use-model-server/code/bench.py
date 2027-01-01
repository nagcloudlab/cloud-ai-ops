"""Lab 4: time one prediction through the model server. Compare with Lab 3's FastAPI app."""
import http.client, json, time
import numpy as np

body = json.dumps({"inputs": [{"name": "features", "shape": [1, 6], "datatype": "FP32",
                               "data": [4.681, 2100, 1, 2, 3, 0]}]})     # the 2 a.m. payment, prepared
headers = {"Content-Type": "application/json"}
conn = http.client.HTTPConnection("localhost", 8080)                     # one connection, kept open

def call():
    conn.request("POST", "/v2/models/fraud/infer", body, headers)
    r = conn.getresponse()
    r.read()
    return r.status

for _ in range(100):                                                     # warm up
    call()

times, errors = [], 0
for _ in range(2_000):
    t = time.perf_counter()
    errors += call() != 200
    times.append((time.perf_counter() - t) * 1000)                        # milliseconds

times = np.array(times)
print("one prediction through the model server, 2,000 times:")
print(f"  {'p50 (typical)':<18}{np.percentile(times, 50):8.2f} ms")
print(f"  {'p99 (slowest 1%)':<18}{np.percentile(times, 99):8.2f} ms")
print(f"  {'per second':<18}{1000 / times.mean():8,.0f} requests, one at a time")
print(f"  {'errors':<18}{errors:8d}")
