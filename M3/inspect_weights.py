import numpy as np

data = np.fromfile("weights.bin", dtype=np.float32)
print(f"Total: {len(data):,} float32 = {len(data)*4/1024:.0f}KB")
print(f"First 20: {data[:20]}")
print(f"Last 5:  {data[-5:]}")
print(f"Min/Max: {data.min():.3f} {data.max():.3f}")
print(f"Std:     {data.std():.3f}")

# Common S4 shapes
for n, shape in [
    (len(data), "full"),
    (len(data)//768, "N x 768"),
    (len(data)//16,  "N x 16"),
]:
    if n * 768 == len(data):
        print(f"→ Matches {n} x 768")
    if n * 16 == len(data):
        print(f"→ Matches {n} x 16")