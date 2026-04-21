import numpy as np

ref = np.fromfile('test_hilbert_ref.bin', dtype=np.float32)
out_raw = np.fromfile('build/hilbert_out.bin', dtype=np.float32)
out = out_raw[8192:8192+4096]

mse = np.mean((ref - out) ** 2)
mae = np.mean(np.abs(ref - out))

print(f'Hilbert Scan Results:')
print(f'  MSE: {mse:.8f}')
print(f'  MAE: {mae:.8f}')
print(f'  ref[0:5]: {ref[:5]}')
print(f'  out[0:5]: {out[:5]}')
