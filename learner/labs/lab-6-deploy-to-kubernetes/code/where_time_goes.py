"""Lab 6: 1,000 calls; for the slow ones (over 20 ms), was the time spent in the gateway or in the model server?"""
import http.client, json, os, time

body = json.dumps({"inputs": [{"name": "features", "shape": [1, 6], "datatype": "FP32",
                               "data": [4.681, 2100, 1, 2, 3, 0]}]})
headers = {"Content-Type": "application/json", "apikey": os.environ["CHECKOUT_KEY"]}
conn = http.client.HTTPConnection("localhost", 8000)

slow = []
for _ in range(1_000):
    t = time.perf_counter()
    conn.request("POST", "/fraud/infer", body, headers)
    r = conn.getresponse()
    r.read()
    total = (time.perf_counter() - t) * 1000
    if total > 20:                                   # Kong reports both parts, in ms, on every reply
        slow.append((total, int(r.getheader("X-Kong-Proxy-Latency")), int(r.getheader("X-Kong-Upstream-Latency"))))

print(f"slow calls (over 20 ms): {len(slow)} of 1,000")
if slow:
    n = len(slow)
    print(f"  average total            {sum(s[0] for s in slow) / n:6.1f} ms")
    print(f"  of which in the gateway  {sum(s[1] for s in slow) / n:6.1f} ms")
    print(f"  of which in model server {sum(s[2] for s in slow) / n:6.1f} ms")
