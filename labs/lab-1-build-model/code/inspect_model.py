"""Lab 1: look inside a model file: every layer, its parameters, their number type and size."""
import os, sys
import onnx
from onnx import numpy_helper

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v2"
path = f"models/fraud_{VERSION}.onnx"
model = onnx.load(path)

print(f"{'tensor':<28}{'shape':<12}{'type':<9}{'count':>6}{'bytes':>8}")
total, total_bytes = 0, 0
for t in model.graph.initializer:                       # the stored numbers
    a = numpy_helper.to_array(t)
    print(f"{t.name:<28}{str(list(a.shape)):<12}{str(a.dtype):<9}{a.size:>6}{a.nbytes:>8}")
    if t.name in ("mean", "std") or "scale" in t.name or "zero_point" in t.name:
        continue                                       # helper values, not learned weights
    total, total_bytes = total + a.size, total_bytes + a.nbytes

print(f"\nlearned parameters: {total}   (stored in {total_bytes:,} bytes)")
print(f"file size:          {os.path.getsize(path):,} bytes")
ops = [n.op_type for n in model.graph.node]           # the steps run on every request
print(f"{f'operations ({len(ops)}):':<20}" + (" → ".join(ops) if len(ops) <= 8 else ", ".join(sorted(set(ops)))))
