"""Lab 3: how long does one prediction take over HTTP? Compare with Lab 2's script."""
import http.client, json, sys, time
import numpy as np

URL_HOST, PORT = "localhost", int(sys.argv[1]) if len(sys.argv) > 1 else 8000
body = json.dumps({"amount": 48000, "account_age_days": 2100, "new_location": 1,
                   "hour": 2, "txns_last_hour": 3, "new_payee": 0})       # the 2 a.m. payment
headers = {"Content-Type": "application/json"}
conn = http.client.HTTPConnection(URL_HOST, PORT)                       # one connection, kept open

def call():
    conn.request("POST", "/predict", body, headers)
    r = conn.getresponse()
    r.read()
    return r.status

for _ in range(100):                                                    # warm up
    call()

times, errors = [], 0
for _ in range(2_000):
    t = time.perf_counter()
    errors += call() != 200
    times.append((time.perf_counter() - t) * 1000)                       # milliseconds

times = np.array(times)
print("one prediction over HTTP, 2,000 times:")
print(f"  {'p50 (typical)':<18}{np.percentile(times, 50):8.2f} ms")
print(f"  {'p99 (slowest 1%)':<18}{np.percentile(times, 99):8.2f} ms")
print(f"  {'per second':<18}{1000 / times.mean():8,.0f} requests, one at a time")
print(f"  {'errors':<18}{errors:8d}")
