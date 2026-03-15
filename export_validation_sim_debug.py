import torch

# 1️⃣ Load your model and weights
from model.gclassifier import GalaxyClassifierS4D
 # your actual model
model = GalaxyClassifierS4D(num_classes=4, colored=False, d_model=64, s4_state=64)
model.load_state_dict(torch.load("model_params/galaxys4-31620.pth", map_location="cpu"))
model.eval()
# 2️⃣ Print model parameters shapes to verify they loaded correctly
print("=== Model Parameter Shapes ===")
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}, NaN? {torch.isnan(param).any()}, Inf? {torch.isinf(param).any()}")

# 3️⃣ Load your input tensors (replace with your actual validation tensors)
# Example:
val_inputs = torch.load("model_params/galaxys4-31620.pth")
val_targets = torch.load("milestone2_c/validation.bin")
print("=== Input Tensor Check ===")
print(f"val_inputs: NaN? {torch.isnan(val_inputs).any()}, Inf? {torch.isinf(val_inputs).any()}")
print(f"val_targets: NaN? {torch.isnan(val_targets).any()}, Inf? {torch.isinf(val_targets).any()}")

# 4️⃣ Do a single forward pass
model.eval()
with torch.no_grad():
    try:
        outputs = model(val_inputs)
        print("Forward pass successful")
        print(f"Outputs: NaN? {torch.isnan(outputs).any()}, Inf? {torch.isinf(outputs).any()}")
    except Exception as e:
        print("Error during forward pass:", e)

# 5️⃣ Compute MSE
try:
    mse = torch.mean((outputs - val_targets)**2)
    print(f"MSE: {mse.item()}")
except Exception as e:
    print("Error computing MSE:", e)