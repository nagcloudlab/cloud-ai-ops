"""Lab 6: during a rolling update, call the gateway for 40 s and show, second by second, which model version answered."""
import collections, http.client, json, os, time

body = json.dumps({"inputs": [{"name": "features", "shape": [1, 6], "datatype": "FP32",
                               "data": [4.681, 2100, 1, 2, 3, 0]}]})
headers = {"Content-Type": "application/json", "apikey": os.environ["CHECKOUT_KEY"]}

def ask():
    try:
        conn = http.client.HTTPConnection("localhost", 8000, timeout=2)
        conn.request("POST", "/fraud/infer", body, headers)
        r = conn.getresponse()
        return "v" + json.loads(r.read())["model_version"] if r.status == 200 else f"HTTP {r.status}"
    except OSError:
        return "failed"

start, failed = time.time(), 0
for second in range(40):
    seen = collections.Counter()
    while time.time() - start < second + 1:          # about 10 calls per second
        seen[ask()] += 1
        time.sleep(0.1)
    failed += sum(n for k, n in seen.items() if not k.startswith("v"))
    print(f"{second:3d} s   " + "   ".join(f"{k}: {n:2d}" for k, n in sorted(seen.items())))
print(f"failed calls in 40 s: {failed}")
