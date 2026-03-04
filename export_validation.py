import torch
import numpy as np
from model.gclassifier import GalaxyClassifierS4D
from model.hilbert import HilbertScan

# -----------------------------
# Load trained model
# -----------------------------
model = GalaxyClassifierS4D(num_classes=4, colored=False, d_model=64, s4_state=64)
model.load_state_dict(torch.load("model_params/galaxys4-31620.pth", map_location="cpu"))
model.eval()
print("Model loaded.")

# -----------------------------
# Create test image
# -----------------------------
x = torch.rand(1, 1, 64, 64)  
x.numpy().astype(np.float32).tofile("milestone2_c/sample_0.bin")

# -----------------------------
# Forward pass step-by-step
# -----------------------------
with torch.no_grad():
    seq = model.hilbert_scan(x)
    proj = model.uproject(seq)
    s4d1 = model.s4_1(proj)
    gelu1 = model.act1(s4d1)
    s4d2 = model.s4_2(gelu1)
    gelu2 = model.act2(s4d2)
    pool = model.take_last(gelu2)
    logits = model.fc(pool)
    probs = torch.softmax(logits, dim=-1)

# -----------------------------
# Generate 64x64 Hilbert indices and save everything
# -----------------------------
hilbert = HilbertScan()
hilbert_indices = hilbert.indices.numpy().astype(np.int32) 

# Check indices are within 0..4095
assert hilbert_indices.min() >= 0 and hilbert_indices.max() < 64*64
hilbert_indices.tofile("milestone2_c/hilbert_indices.bin")

with open("milestone2_c/validation.bin", "wb") as f:
    seq.squeeze(0).numpy().astype(np.float32).tofile(f)
    proj.squeeze(0).numpy().astype(np.float32).tofile(f)
    s4d1.squeeze(0).numpy().astype(np.float32).tofile(f)
    gelu1.squeeze(0).numpy().astype(np.float32).tofile(f)
    s4d2.squeeze(0).numpy().astype(np.float32).tofile(f)
    pool.squeeze(0).numpy().astype(np.float32).tofile(f)
    logits.squeeze(0).numpy().astype(np.float32).tofile(f)
    probs.squeeze(0).numpy().astype(np.float32).tofile(f)
    
print("✅ validation.bin created with 64x64 Hilbert indices")
print("✅ sample_0.bin created")

#data=np.fromfile("milestone2_c/hilbert_indices.bin",dtype=np.int64)
#print(data[:100])
data=np.fromfile("milestone2_c/validation.bin",dtype=np.float64)
print(data[:100])