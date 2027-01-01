"""Lab 2: how fast is one prediction? This is the baseline every later lab adds to."""
import time
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("models/fraud_v2.onnx")
payment = np.array([[np.log10(48000.0), 2100, 1, 2, 3, 0]], dtype=np.float32)   # the 2 a.m. payment

for _ in range(100):                                    # warm up: the first calls are slower
    session.run(None, {"features": payment})

times = []
for _ in range(10_000):                                 # time 10,000 single predictions
    t = time.perf_counter()
    session.run(None, {"features": payment})
    times.append((time.perf_counter() - t) * 1_000_000)  # microseconds

times = np.array(times)
print("one prediction, 10,000 times:")
print(f"  {'p50 (typical)':<18}{np.percentile(times, 50):8.1f} µs")
print(f"  {'p99 (slowest 1%)':<18}{np.percentile(times, 99):8.1f} µs")
print(f"  {'per second':<18}{1_000_000 / times.mean():8,.0f} predictions on one CPU core")
