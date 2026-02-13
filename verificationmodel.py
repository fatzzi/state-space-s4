"""
Verification script for GalaxyClassifierS4D
Tests the model and verifies parameter counts

from s4_recurrent import SRecurrent
from s4_conv import S4Convolutional
from gclassifier import GalaxyClassifierS4D
from hilbert import HilbertScan
from tlts import TakeLastTimestep  
"""
import torch
import torch.nn as nn


from model import GalaxyClassifierS4D

# For demonstration, I'll show what the verification would look like

def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def count_parameters_by_component(model):
    """Count parameters for each component"""
    param_dict = {}
    
    for name, module in model.named_children():
        module_params = sum(p.numel() for p in module.parameters())
        param_dict[name] = module_params
    
    return param_dict

def verify_forward_pass(model, device='cpu'):
    """Test forward pass with dummy input"""
    model.eval()
    
    # RGB input
    dummy_rgb = torch.randn(2, 3, 64, 64).to(device)
    
    # Grayscale input
    dummy_gray = torch.randn(2, 1, 64, 64).to(device)
    
    print("=" * 80)
    print("FORWARD PASS VERIFICATION")
    print("=" * 80)
    
    with torch.no_grad():
        try:
            # Test with RGB
            output_rgb = model(dummy_rgb, return_logits=True)
            print(f"✓ RGB Forward Pass Successful")
            print(f"  Input shape:  {dummy_rgb.shape}")
            print(f"  Output shape: {output_rgb.shape}")
            print(f"  Expected:     (2, 4)")
            
            # Test with probabilities
            output_probs = model(dummy_rgb, return_logits=False)
            print(f"\n✓ Probability Output")
            print(f"  Shape: {output_probs.shape}")
            print(f"  Sum per sample: {output_probs.sum(dim=1)}")
            print(f"  Expected sum: [1.0, 1.0]")
            
        except Exception as e:
            print(f"✗ Forward pass failed: {e}")
            import traceback
            traceback.print_exc()
    
    print("=" * 80)

def detailed_parameter_analysis(model, colored=True):
    """Detailed breakdown of parameters"""
    print("\n" + "=" * 80)
    print("DETAILED PARAMETER ANALYSIS")
    print("=" * 80)
    
    # Manual calculation
    C = 3 if colored else 1
    d_model = 64
    d_state = 64
    num_classes = 4
    
    print(f"\nModel Configuration:")
    print(f"  Input channels (C): {C}")
    print(f"  d_model: {d_model}")
    print(f"  d_state: {d_state}")
    print(f"  num_classes: {num_classes}")
    
    print(f"\nExpected Parameters:")
    print(f"  HilbertScan: 0")
    
    uproject_params = C * d_model + d_model
    print(f"  Input Projection: {uproject_params}")
    print(f"    - Weight: {C} × {d_model} = {C * d_model}")
    print(f"    - Bias: {d_model}")
    
    s4d_params = (
        d_model +                    # log_dt
        d_model * (d_state // 2) +   # log_A_real
        d_model * (d_state // 2) +   # A_imag
        d_model * (d_state // 2) * 2 + # C (complex, stored as 2 reals)
        d_model                      # D
    )
    print(f"  S4D Layer 1: {s4d_params}")
    print(f"    - log_dt: {d_model}")
    print(f"    - log_A_real: {d_model} × {d_state//2} = {d_model * (d_state//2)}")
    print(f"    - A_imag: {d_model} × {d_state//2} = {d_model * (d_state//2)}")
    print(f"    - C: {d_model} × {d_state//2} × 2 = {d_model * (d_state//2) * 2}")
    print(f"    - D: {d_model}")
    
    print(f"  GELU 1: 0")
    print(f"  S4D Layer 2: {s4d_params}")
    print(f"  GELU 2: 0")
    print(f"  TakeLastTimestep: 0")
    
    fc_params = d_model * num_classes + num_classes
    print(f"  Classification Head: {fc_params}")
    print(f"    - Weight: {d_model} × {num_classes} = {d_model * num_classes}")
    print(f"    - Bias: {num_classes}")
    
    print(f"  Softmax: 0")
    
    total_expected = uproject_params + 2 * s4d_params + fc_params
    print(f"\n  TOTAL EXPECTED: {total_expected:,}")
    
    # Actual count from model
    if model is not None:
        total_actual, trainable_actual = count_parameters(model)
        print(f"  TOTAL ACTUAL:   {total_actual:,}")
        
        if total_actual == total_expected:
            print(f"\n  ✓ Parameter count matches!")
        else:
            print(f"\n  ✗ Parameter count mismatch!")
            print(f"    Difference: {abs(total_actual - total_expected)}")
    
    print("=" * 80)

def trace_shapes(model, device='cpu'):
    """Trace tensor shapes through the network"""
    print("\n" + "=" * 80)
    print("SHAPE TRACE - Forward Pass")
    print("=" * 80)
    
    model.eval()
    x = torch.randn(1, 3, 64, 64).to(device)
    
    print(f"\nInput:                 {tuple(x.shape)}")
    
    with torch.no_grad():
        # Hilbert scan
        x = model.hilbert_scan(x)
        print(f"After HilbertScan:     {tuple(x.shape)}")
        
        # Projection
        x = model.uproject(x)
        print(f"After Input Proj:      {tuple(x.shape)}")
        
        # S4D 1
        x, _ = model.s4_1(x)
        print(f"After S4D Layer 1:     {tuple(x.shape)}")
        
        # GELU 1
        x = model.act1(x)
        print(f"After GELU 1:          {tuple(x.shape)}")
        
        # S4D 2
        x, _ = model.s4_2(x)
        print(f"After S4D Layer 2:     {tuple(x.shape)}")
        
        # GELU 2
        x = model.act2(x)
        print(f"After GELU 2:          {tuple(x.shape)}")
        
        # Take last
        x = model.take_last(x)
        print(f"After TakeLastStep:    {tuple(x.shape)}")
        
        # Classifier
        logits = model.fc(x)
        print(f"After Classifier:      {tuple(logits.shape)}")
        
        # Softmax
        probs = model.softmax(logits)
        print(f"After Softmax:         {tuple(probs.shape)}")
    
    print("=" * 80)

if __name__ == "__main__":
    print("GalaxyClassifierS4D Verification Script")
    print("=" * 80)
    print("\nTo run this script:")
    print("1. Make sure your model is properly imported")
    print("2. Uncomment the import line at the top")
    print("3. Uncomment the code below")
    print("\nExample usage:")
    
    
    
    # Create model
    model = GalaxyClassifierS4D(num_classes=4, colored=True, d_model=64, s4_state=64)
    
    # Run verifications
    detailed_parameter_analysis(model, colored=True)
    verify_forward_pass(model)
    trace_shapes(model)
    
    # Component-wise breakdown
    components = count_parameters_by_component(model)
    print("\\nComponent-wise parameters:")
    for name, count in components.items():
        print(f"  {name}: {count:,}")
    
    
    print("\n" + "=" * 80)
    print("Expected Results (RGB model):")
    print("  Total parameters: 17,156")
    print("  - Input Projection: 256")
    print("  - S4D Layer 1: 8,320")
    print("  - S4D Layer 2: 8,320")
    print("  - Classification Head: 260")
    print("=" * 80)