import time
import torch

from s4_recurrent import SRecurrent
from s4_conv import S4Convolutional


def _sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def numerical_equivalence_test(recurrent_class, conv_class, device, atol=1e-5):
    print("=" * 80)
    print("NUMERICAL EQUIVALENCE TEST (float64)")
    print("=" * 80)

    torch.manual_seed(42)

    B, L, H = 2, 100, 16
    d_state = 32

    rec  = recurrent_class(d_model=H, d_state=d_state).to(device)
    conv = conv_class(d_model=H, d_state=d_state).to(device)
    conv.load_state_dict(rec.state_dict())

    rec  = rec.double()
    conv = conv.double()
    rec.eval()
    conv.eval()

    u      = torch.randn(B, L, H, device=device, dtype=torch.float64)
    y_rec  = rec(u)
    y_conv = conv(u)

    diff     = (y_rec - y_conv).abs()
    max_diff  = diff.max().item()
    mean_diff = diff.mean().item()

    print(f"Input shape:   {u.shape}")
    print(f"Output shape:  {y_rec.shape}")
    print(f"Max abs diff:  {max_diff:.6e}")
    print(f"Mean abs diff: {mean_diff:.6e}")

    assert max_diff < atol, f"FAIL: max_diff {max_diff} >= {atol}"
    print(f"✓ PASS: max_diff < {atol}\n")
    return max_diff


@torch.no_grad()
def benchmark(recurrent_class, conv_class, device,
              dtype=torch.float32, n_warmup=3, n_trials=10):
    print("=" * 80)
    print(f"PERFORMANCE BENCHMARK ({dtype})")
    print("=" * 80)

    torch.manual_seed(42)
    B, H    = 2, 16
    d_state = 32
    lengths = [64, 256, 1024, 4096]
    results = []

    for L in lengths:
        u    = torch.randn(B, L, H, device=device, dtype=dtype)
        rec  = recurrent_class(d_model=H, d_state=d_state).to(device).to(dtype).eval()
        conv = conv_class(d_model=H, d_state=d_state).to(device).to(dtype).eval()
        conv.load_state_dict(rec.state_dict())

        for _ in range(n_warmup):
            _ = rec(u);  _ = conv(u)
        _sync_if_cuda(device)

        t_rec = []
        for _ in range(n_trials):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            _ = rec(u)
            _sync_if_cuda(device)
            t_rec.append(time.perf_counter() - t0)

        t_conv = []
        for _ in range(n_trials):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            _ = conv(u)
            _sync_if_cuda(device)
            t_conv.append(time.perf_counter() - t0)

        rm = sum(t_rec)  / len(t_rec)  * 1000
        cm = sum(t_conv) / len(t_conv) * 1000
        rs = (sum((x*1000 - rm)**2 for x in t_rec)  / len(t_rec))**0.5
        cs = (sum((x*1000 - cm)**2 for x in t_conv) / len(t_conv))**0.5

        results.append((L, rm, rs, cm, cs, rm / cm))
        print(f"\nL={L}")
        print(f"  Recurrent:     {rm:8.2f} ± {rs:6.2f} ms")
        print(f"  Convolutional: {cm:8.2f} ± {cs:6.2f} ms")
        print(f"  Speedup (rec/conv): {rm/cm:6.2f}x")

    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Seq Len':<8} {'Recurrent (ms)':<22} {'Conv (ms)':<22} {'Speedup(rec/conv)':<18}")
    print("-" * 80)
    for L, rm, rs, cm, cs, sp in results:
        print(f"{L:<8} {rm:8.2f} ± {rs:<10.2f} {cm:8.2f} ± {cs:<10.2f} {sp:<18.2f}")

    return results


def discussion():
    print("\n" + "=" * 80)
    print("DISCUSSION: WHEN TO USE EACH FORMULATION")
    print("=" * 80)
    print(
        "Recurrent formulation:\n"
        "  Best for autoregressive generation / streaming inference.\n"
        "  Maintains a fixed-size hidden state (N-dim per feature), so each new\n"
        "  token costs O(N²) regardless of context length — constant-time per step.\n"
        "  Essential when you cannot materialise the full sequence in advance\n"
        "  (e.g., real-time audio, online RL, token-by-token LLM decoding).\n\n"
        "Convolutional formulation:\n"
        "  Best for parallel training when the full sequence is available.\n"
        "  The SSM kernel K ∈ R^(H×L) is computed once, then the entire sequence\n"
        "  is processed in a single conv1d call — all time steps in parallel.\n"
        "  In production S4 implementations the convolution is further accelerated\n"
        "  with FFT, reducing cost from O(L²) to O(L log L).\n"
        "  Not suitable for streaming because computing y[t] requires the full kernel.\n"
    )


def main():
    use_cuda = False
    device   = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    numerical_equivalence_test(SRecurrent, S4Convolutional, device=device, atol=1e-5)
    benchmark(SRecurrent, S4Convolutional, device=device, dtype=torch.float32)
    discussion()


if __name__ == "__main__":
    main()