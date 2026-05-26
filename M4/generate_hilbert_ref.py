#!/usr/bin/env python3
"""
generate_hilbert_ref.py
Creates reference output using NumPy indexing.
"""
import numpy as np

# Loading input image
img = np.fromfile('test_input.bin', dtype=np.float32)
print(f"Loaded input: {len(img)} floats")

#reference output
hilbert_idx = np.fromfile('hilbert_idx.bin', dtype=np.int32)
ref_out = img[hilbert_idx]

# Save reference
ref_out.tofile('test_hilbert_ref.bin')
print(f"Generated reference: {len(ref_out)} floats")
print(f"  First 5: {ref_out[:5]}")