import numpy as np

data = np.fromfile("weights.bin", dtype=np.float32)
print(f"Total: {len(data):,} float32 = {len(data)*4/1024:.0f}KB")
print(f"First 20: {data[:20]}")
print(f"Last 5:  {data[-5:]}")
print(f"Min/Max: {data.min():.3f} {data.max():.3f}")
print(f"Std:     {data.std():.3f}")

print("\n=== SHAPE DETECTION ===")
# Common dims
dims = [16, 32, 64, 128, 256, 512, 768]
for d in dims:
    if len(data) % d == 0:
        n = len(data) // d
        print(f"✓ {n} x {d} = {len(data)}")

print("\n=== S4/Mamba typical layout check ===")
# Look for S4 params (log_delta, A_real typically small)
s4_sizes = [8, 16, 32]
for s4_n in s4_sizes:
    if len(data) % s4_n == 0:
        print(f"S4 state size {s4_n}: plausible")

print("\n=== Weight ranges ===")
# proj_w: large positive/negative
# bias: small 
# log_A: negative (log of |A|<1)
# C,D: mixed
chunks = [1000, 5000, 10000, 15000]
for i, start in enumerate(chunks):
    chunk = data[start:start+100]
    if len(chunk) > 0:
        print(f"Chunk {i} [{start}:{start+100}]: min={chunk.min():.3f} max={chunk.max():.3f}")