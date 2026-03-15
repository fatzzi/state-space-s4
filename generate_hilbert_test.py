import torch
import numpy as np
from model.hilbert import HilbertScan

# Create random test image
x = torch.randn(1, 3, 64, 64)

hilbert = HilbertScan()
out = hilbert(x)

# Save image (float32 raw binary)
x.numpy().astype("float32").tofile("milestone2_c/test_image.bin")

# Save reference output (float32 raw binary)
out.numpy().astype("float32").tofile("milestone2_c/hilbert_ref.bin")

# Save Hilbert indices (int32 raw binary)
hilbert.indices.numpy().astype("int32").tofile("milestone2_c/hilbert_indices.bin")

print("✅ All test files generated successfully.")
