from s4_recurrent import SRecurrent
from s4_conv import S4Convolutional   


import torch
import torch.nn as nn
import time


# In testscript.py, modify test_numerical_equivalence:

def test_numerical_equivalence(recurrent_model, conv_model):
    """Test that recurrent and convolutional implementations are equivalent"""
    print("=" * 80)
    print("NUMERICAL EQUIVALENCE TEST")
    print("=" * 80)
    
    torch.manual_seed(42)
    
    B, L, H = 2, 10, 16  
    u = torch.randn(B, L, H)
    
    print(f"\nInput shape: {u.shape}")
    
    conv_model.load_state_dict(recurrent_model.state_dict())
    
    recurrent_model.eval()
    conv_model.eval()
    
    # Check that parameters are actually identical
    print("\nChecking parameter identity:")
    print(f"A matrices equal: {torch.allclose(recurrent_model.A, conv_model.A)}")
    print(f"B matrices equal: {torch.allclose(recurrent_model.B, conv_model.B)}")
    print(f"C matrices equal: {torch.allclose(recurrent_model.C, conv_model.C)}")
    print(f"D vectors equal: {torch.allclose(recurrent_model.D, conv_model.D)}")
    print(f"log_dt equal: {torch.allclose(recurrent_model.log_dt, conv_model.log_dt)}")
    
    # Check discretization
    dt_rec = torch.exp(recurrent_model.log_dt)
    dt_conv = torch.exp(conv_model.log_dt)
    A_bar_rec, B_bar_rec = recurrent_model.discretize_zero_order_hold(dt_rec)
    A_bar_conv, B_bar_conv = conv_model.discretize_zero_order_hold(dt_conv)
    
    print(f"\nA_bar equal: {torch.allclose(A_bar_rec, A_bar_conv, atol=1e-6)}")
    print(f"B_bar equal: {torch.allclose(B_bar_rec, B_bar_conv, atol=1e-6)}")
    print(f"A_bar max diff: {(A_bar_rec - A_bar_conv).abs().max():.2e}")
    print(f"B_bar max diff: {(B_bar_rec - B_bar_conv).abs().max():.2e}")
    
    with torch.no_grad():
        y_recurrent = recurrent_model(u)
        y_conv = conv_model(u)
    
    print(f"\nRecurrent output shape: {y_recurrent.shape}")
    print(f"Convolutional output shape: {y_conv.shape}")
    
    # Print first few values
    print(f"\nRecurrent output [0,0,:]: {y_recurrent[0,0,:]}")
    print(f"Conv output [0,0,:]:      {y_conv[0,0,:]}")
    
    abs_diff = torch.abs(y_recurrent - y_conv)
    max_diff = abs_diff.max().item()
    mean_diff = abs_diff.mean().item()
    
    print(f"\n{'Metric':<30} {'Value':<20}")
    print("-" * 50)
    print(f"{'Maximum absolute difference:':<30} {max_diff:.2e}")
    print(f"{'Mean absolute difference:':<30} {mean_diff:.2e}")
    
    return max_diff < 1e-5


def benchmark_models(recurrent_class, conv_class, use_cuda=False):
    """Benchmark both implementations across different sequence lengths"""
    print("\n" + "=" * 80)
    print("PERFORMANCE BENCHMARK")
    print("=" * 80)
    
    device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    torch.manual_seed(42)
    
    B, H = 2, 16
    d_state = 32
    sequence_lengths = [64, 256, 1024, 4096]
    n_warmup = 3
    n_trials = 10
    
    results = []
    
    for L in sequence_lengths:
        print(f"\n{'─' * 80}")
        print(f"Sequence Length: {L}")
        print(f"{'─' * 80}")
        
        # Create input
        u = torch.randn(B, L, H, device=device)
        
        # Initialize models
        recurrent_model = recurrent_class(d_model=H, d_state=d_state).to(device)
        conv_model = conv_class(d_model=H, d_state=d_state).to(device)
        conv_model.load_state_dict(recurrent_model.state_dict())
        
        recurrent_model.eval()
        conv_model.eval()
        
        # Warmup
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = recurrent_model(u)
                _ = conv_model(u)
        
        if use_cuda:
            torch.cuda.synchronize()
        
        # Benchmark recurrent
        recurrent_times = []
        with torch.no_grad():
            for _ in range(n_trials):
                if use_cuda:
                    torch.cuda.synchronize()
                start = time.time()
                _ = recurrent_model(u)
                if use_cuda:
                    torch.cuda.synchronize()
                end = time.time()
                recurrent_times.append(end - start)
        
        recurrent_mean = sum(recurrent_times) / len(recurrent_times)
        recurrent_std = (sum((t - recurrent_mean) ** 2 for t in recurrent_times) / len(recurrent_times)) ** 0.5
        
        # Benchmark convolutional
        conv_times = []
        with torch.no_grad():
            for _ in range(n_trials):
                if use_cuda:
                    torch.cuda.synchronize()
                start = time.time()
                _ = conv_model(u)
                if use_cuda:
                    torch.cuda.synchronize()
                end = time.time()
                conv_times.append(end - start)
        
        conv_mean = sum(conv_times) / len(conv_times)
        conv_std = (sum((t - conv_mean) ** 2 for t in conv_times) / len(conv_times)) ** 0.5
        
        speedup = recurrent_mean / conv_mean
        
        results.append({
            'L': L,
            'recurrent_mean': recurrent_mean * 1000,  # Convert to ms
            'recurrent_std': recurrent_std * 1000,
            'conv_mean': conv_mean * 1000,
            'conv_std': conv_std * 1000,
            'speedup': speedup
        })
        
        print(f"Recurrent:     {recurrent_mean*1000:>8.2f} ± {recurrent_std*1000:<6.2f} ms")
        print(f"Convolutional: {conv_mean*1000:>8.2f} ± {conv_std*1000:<6.2f} ms")
        print(f"Speedup:       {speedup:>8.2f}x {'(Conv faster)' if speedup > 1 else '(Recurrent faster)'}")
    
    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"\n{'Seq Len':<10} {'Recurrent (ms)':<20} {'Convolutional (ms)':<20} {'Speedup':<10}")
    print("-" * 80)
    for r in results:
        print(f"{r['L']:<10} {r['recurrent_mean']:>8.2f} ± {r['recurrent_std']:<8.2f} "
              f"{r['conv_mean']:>8.2f} ± {r['conv_std']:<8.2f} {r['speedup']:>8.2f}x")
    
    return results


def print_discussion():
    """Print discussion on when to use each formulation"""
    print("\n" + "=" * 80)
    print("DISCUSSION: WHEN TO USE EACH FORMULATION")
    print("=" * 80)
    
    discussion = """
┌─────────────────────────────────────────────────────────────────────────────┐
│ RECURRENT FORMULATION (State-Space)                                         │
└─────────────────────────────────────────────────────────────────────────────┘

✓ Best for: Autoregressive generation, streaming inference
✓ Memory: O(d_state) - constant memory per timestep
✓ Complexity: O(L × d_state²) - linear in sequence length

Use Cases:
  • Language model generation (token-by-token)
  • Real-time audio/video processing
  • Online learning / continual learning
  • When you need hidden states for next predictions
  
Advantages:
  ✓ Can maintain state across sequences
  ✓ Efficient for very long sequences in inference
  ✓ Natural for sequential generation
  ✓ Memory efficient (constant per timestep)
  
Disadvantages:
  ✗ Sequential computation (can't parallelize over time)
  ✗ Slower for training on batches
  ✗ Not optimized for parallel GPUs


┌─────────────────────────────────────────────────────────────────────────────┐
│ CONVOLUTIONAL FORMULATION (Kernel)                                          │
└─────────────────────────────────────────────────────────────────────────────┘

✓ Best for: Parallel training, batch processing
✓ Memory: O(L) - stores full kernel
✓ Complexity: O(L² × d_state) naive, O(L log L × d_state) with FFT

Use Cases:
  • Training on fixed-length sequences
  • Batch processing of audio/video/text
  • Parallel feature extraction
  • When full sequence is available upfront

Advantages:
  ✓ Fully parallelizable over sequence length
  ✓ GPU-optimized (especially with FFT)
  ✓ Much faster for training
  ✓ Can use optimized convolution libraries
  
Disadvantages:
  ✗ Needs full sequence upfront (no streaming)
  ✗ Memory scales with sequence length
  ✗ Can't maintain state between batches


┌─────────────────────────────────────────────────────────────────────────────┐
│ TYPICAL WORKFLOW                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

1. TRAINING → Use Convolutional Formulation
   • Parallelize across sequence for faster training
   • Leverage GPU optimizations and batch processing
   • Example: Training on 1000-token documents
   
2. INFERENCE (Autoregressive) → Use Recurrent Formulation
   • Generate one token at a time
   • Maintain hidden state efficiently
   • Example: GPT-style text generation
   
3. INFERENCE (Parallel) → Use Convolutional Formulation
   • Process entire sequence at once
   • Faster for classification/embedding tasks
   • Example: Sentiment analysis on complete reviews


┌─────────────────────────────────────────────────────────────────────────────┐
│ PERFORMANCE TRENDS                                                           │
└─────────────────────────────────────────────────────────────────────────────┘

Sequence Length          Recommended Formulation        Why
─────────────────────────────────────────────────────────────────────────────
L < 256                  Either (similar speed)         Overhead dominates
256 ≤ L < 1024          Convolutional                  Parallelism wins
L ≥ 1024                Convolutional (with FFT)       Massive speedup
Autoregressive          Always Recurrent               No choice (sequential)


┌─────────────────────────────────────────────────────────────────────────────┐
│ IMPLEMENTATION NOTES                                                         │
└─────────────────────────────────────────────────────────────────────────────┘

Current Implementation:
  • Naive O(L²) convolution using torch.nn.functional.conv1d
  • Good for understanding and moderate sequence lengths

Production Optimization:
  • For L > 512: Implement FFT-based convolution
  • Complexity: O(L²) → O(L log L)
  • Expected speedup: 10-100x for very long sequences
  • Libraries: torch.fft or scipy.signal.fftconvolve

Example FFT speedup for L=4096:
  • Naive: O(4096²) ≈ 16.7M operations
  • FFT: O(4096 × log 4096) ≈ 49K operations
  • Theoretical speedup: ~340x
"""
    
    #print(discussion)


def run_full_test(recurrent_class, conv_class, use_cuda=False):
    """Run complete test suite"""
    
    # Initialize models for equivalence test
    torch.manual_seed(42)
    d_model = 16
    d_state = 32
    
    recurrent_model = recurrent_class(d_model=d_model, d_state=d_state)
    conv_model = conv_class(d_model=d_model, d_state=d_state)
    
    # Test numerical equivalence
    equivalence_passed = test_numerical_equivalence(recurrent_model, conv_model)
    
    # Run benchmarks
    benchmark_results = benchmark_models(recurrent_class, conv_class, use_cuda=use_cuda)
    
    # Print discussion
    print_discussion()
    
    # Final summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"\nNumerical Equivalence: {'✓ PASSED' if equivalence_passed else '✗ FAILED'}")
    print(f"Benchmarks completed: {len(benchmark_results)} sequence lengths tested")
    print(f"Device used: {'GPU' if use_cuda and torch.cuda.is_available() else 'CPU'}")
    print("\n" + "─" * 80)
    print("CONCLUSION")
    print("─" * 80)
    
    
    print("=" * 80)
    
    return equivalence_passed, benchmark_results


# Usage example:
if __name__ == "__main__":
    run_full_test(SRecurrent, S4Convolutional, use_cuda=False)
    # You would import your S4Recurrent and S4Convolutional classes here
    # from your_module import S4Recurrent, S4Convolutional
    
    # Then run:
    # run_full_test(S4Recurrent, S4Convolutional, use_cuda=True)
    
    print("Test script ready. Import your S4 models and call:")
    print("run_full_test(S4Recurrent, S4Convolutional, use_cuda=True)")