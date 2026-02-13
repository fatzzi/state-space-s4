"""
 S4D Implementation and Analysis
• S4D core layer with both FFT and direct conv1d convolution paths
• S4DBlock: residual wrapper (norm → SSM → GELU → linear mix)
• S4DClassifier: full sequence classifier
• Architecture walkthrough with annotated forward pass shapes
• FFT vs conv1d benchmark
• Parameter count comparison
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
<<<<<<< HEAD
from einops import repeat
=======
>>>>>>> 19486eca9fb7d45a100ed39c8d336f85b307073e


# ══════════════════════════════════════════════════════════════════
#  S4D Core Layer
#  The mathematical engine: turns a sequence into another sequence
#  by convolving it with a learned SSM kernel.
# ══════════════════════════════════════════════════════════════════

class S4D(nn.Module):
    """
    Diagonal Structured State Space (S4D) layer.

    Learnable parameters
    --------------------
    log_dt     : (H,)       – log of the discretisation timestep per channel
    log_A_real : (H, N//2)  – log of the (negated) real part of diagonal A
    A_imag     : (H, N//2)  – imaginary part of diagonal A
    C          : (H, N//2)  – complex output projection (stored as real view)
    D          : (H,)       – skip-connection scalar per channel

    Parameters
    ----------
    d_model   : number of independent SSM channels (H)
    d_state   : latent state size N (must be even)
    dt_min/max: range for random timestep initialisation
    transposed: True  → input shape (B, H, L)
                False → input shape (B, L, H)
    lr        : custom LR for SSM params; 0.0 freezes them as buffers
    conv_mode : "fft"    – frequency-domain conv, O(L log L)   ← default
                "direct" – time-domain conv1d,    O(L · N)
    """

    def __init__(self, d_model, d_state=64, dt_min=0.001, dt_max=0.1,
                 transposed=True, lr=None, conv_mode="fft"):
        super().__init__()

        self.h          = d_model
        self.n          = d_state
        self.transposed = transposed

        # Validate conv_mode up front so errors are clear
        assert conv_mode in ("fft", "direct"), \
            f"conv_mode must be 'fft' or 'direct', got {conv_mode!r}"
        self.conv_mode = conv_mode

        # ── Initialise SSM parameters ────────────────────────────────────
        # log_dt: uniformly sampled in log-space so dt ∈ [dt_min, dt_max]
        log_dt = (torch.rand(self.h)
                  * (math.log(dt_max) - math.log(dt_min))
                  + math.log(dt_min))

        # log_A_real: initialised so exp(log_A_real) = 0.5 for all entries.
        # Stored in log-space to guarantee the real part stays positive,
        # which keeps A strictly stable (negative real part after negation).
        log_A_real = torch.log(0.5 * torch.ones(self.h, self.n // 2))

        # A_imag: evenly spaced multiples of π — gives the SSM a wide
        # spread of oscillation frequencies at initialisation.
        # Using expand() instead of einops.repeat — same result, no extra dep.
        A_imag = math.pi * (torch.arange(self.n // 2)
                            .unsqueeze(0)        # (1, N//2)
                            .expand(self.h, -1)  # (H, N//2)
                            .float())

        # C: complex output projection, random normal initialisation
        C_init = torch.randn(self.h, self.n // 2, dtype=torch.cfloat)

        # Register SSM core params with custom LR / weight-decay metadata
        self.register("log_dt",     log_dt,     lr)
        self.register("log_A_real", log_A_real, lr)
        self.register("A_imag",     A_imag,     lr)

        # C cannot be stored directly as a complex nn.Parameter,
        # so we use view_as_real → shape (H, N//2, 2)  [last dim = re, im]
        self.C = nn.Parameter(torch.view_as_real(C_init))

        # D: skip-connection weight, one scalar per channel
        self.D = nn.Parameter(torch.randn(self.h))

    # ── Parameter registration helper ───────────────────────────────────
    def register(self, name, tensor, lr=None):
        """
        Register tensor as a buffer (lr=0, frozen) or as an nn.Parameter
        tagged with custom optimisation settings (weight_decay=0, custom lr).
        The _optim tag is later read by get_optimizer_groups().
        """
        if lr == 0.0:
            # Frozen: treated as a constant during training
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))
            # Attach optimisation hints — SSM params should NOT be decayed
            optim = {"weight_decay": 0.0}
            if lr is not None:
                optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)

    # ── Forward pass ─────────────────────────────────────────────────────
    def forward(self, u):
        """
        u : (B, H, L)  if transposed=True
            (B, L, H)  if transposed=False

        Returns: (y, None)  — None is a placeholder for recurrent state
        """
        # Normalise to (B, H, L) internally
        if not self.transposed:
            u = u.transpose(-1, -2)
        L = u.size(-1)

        # ── Step 1: Materialise parameters from log-space ────────────────
        dt = torch.exp(self.log_dt)                           # (H,)   all positive
        C  = torch.view_as_complex(self.C)                    # (H, N//2) complex
        # Negative real part → stable; imaginary part → oscillatory
        A  = -torch.exp(self.log_A_real) + 1j * self.A_imag  # (H, N//2) complex

        # ── Step 2: Build the SSM convolution kernel ─────────────────────
        # dtA[h,n] = A[h,n] * dt[h]  — scaled state-transition per channel
        dtA = A * dt.unsqueeze(-1)                            # (H, N//2)

        # K_exp[h,n,t] = exp(dtA[h,n] * t)  for t = 0, 1, …, L-1
        # This is the decaying/oscillating basis function for each state.
        t     = torch.arange(L, device=u.device)             # (L,)
        K_exp = torch.exp(dtA.unsqueeze(-1) * t)             # (H, N//2, L)

        # C_tilde is the ZOH discretisation correction:
        #   C̃ = C · (exp(dtA) - 1) / A
        C_tilde = C * (torch.exp(dtA) - 1.) / A              # (H, N//2)

        # Sum over state dim N//2, keep real part:
        # k[h,l] = 2 · Re( Σ_n  C̃[h,n] · exp(dtA[h,n] · l) )
        k = 2 * torch.einsum('hn, hnl -> hl', C_tilde, K_exp).real   # (H, L)

        # ── Step 3a: FFT convolution  O(L log L) ─────────────────────────
        if self.conv_mode == "fft":
            # Pad to 2L: turns circular convolution into linear convolution.
            # Without padding, the tail of the kernel wraps around to t=0,
            # corrupting the output (circular aliasing).
            k_f = torch.fft.rfft(k, n=2 * L)                # (H, L+1)    complex
            u_f = torch.fft.rfft(u, n=2 * L)                # (B, H, L+1) complex
            # Pointwise multiply in freq domain = convolution in time domain
            y   = torch.fft.irfft(u_f * k_f, n=2 * L)[..., :L]    # (B, H, L)

        # ── Step 3b: Direct conv1d  O(L · kernel_length) ─────────────────
        else:
            # F.conv1d expects:
            #   input  : (B, C_in, L)
            #   weight : (C_out, C_in/groups, kernel_len)
            #
            # groups=H makes this a depthwise convolution:
            # channel h of the input convolves only with kernel h.
            # That's exactly what we need — SSM channels are independent.
            k_w = k.unsqueeze(1)                             # (H, 1, L)

            # Left-pad input by (L-1) zeros so output length stays L.
            # This is a causal "same" convolution: position t can only
            # see inputs at positions ≤ t (no future information leakage).
            u_pad = F.pad(u, (L - 1, 0))                    # (B, H, 2L-1)
            y     = F.conv1d(u_pad, k_w, groups=self.h)     # (B, H, L)

        # ── Step 4: Skip connection ──────────────────────────────────────
        # Adds D * u directly, letting each channel bypass the SSM if useful
        y = y + u * self.D.unsqueeze(-1)

        # Restore original layout if needed
        if not self.transposed:
            y = y.transpose(-1, -2)
        return y, None   # None = no recurrent state


# ══════════════════════════════════════════════════════════════════
#  S4D Block
#  Wraps S4D in a standard deep-learning residual block pattern.
# ══════════════════════════════════════════════════════════════════

class S4DBlock(nn.Module):
    """
    Residual block:

        input x (B, L, d_model)
             │
        LayerNorm          ← pre-norm stabilises gradients at depth
             │
           S4D             ← temporal mixing across the full sequence
             │
           GELU            ← non-linearity
             │
        Linear(d→d)        ← channel mixing at each timestep independently
             │
         Dropout
             │
        ──── + ────────────  residual add (preserves gradient flow)
             │
        output (B, L, d_model)
    """

    def __init__(self, d_model, d_state=64, dropout=0.0,
                 s4d_lr=None, conv_mode="fft"):
        super().__init__()
        # Pre-norm: normalise BEFORE the SSM (more stable than post-norm)
        self.norm = nn.LayerNorm(d_model)
        # transposed=False: block works in (B, L, H) layout throughout
        self.s4d  = S4D(d_model, d_state=d_state, transposed=False,
                        lr=s4d_lr, conv_mode=conv_mode)
        self.act  = nn.GELU()
        # Channel mixer: mixes across features at each timestep
        self.mix  = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        residual = x                  # save for residual add at the end
        x = self.norm(x)              # (B, L, d_model)
        x, _ = self.s4d(x)           # (B, L, d_model) — sequence mixing
        x = self.act(x)              # element-wise non-linearity
        x = self.mix(x)              # (B, L, d_model) — channel mixing
        x = self.drop(x)
        return x + residual           # residual connection


# ══════════════════════════════════════════════════════════════════
#  S4D Sequence Classifier
#  Full model: embedding → 2 × S4DBlock → mean pool → linear head
# ══════════════════════════════════════════════════════════════════

class S4DClassifier(nn.Module):
    """
    Sequence classifier using two stacked S4D blocks.

    Forward pass shapes (example: d_input=1, d_model=128, n_classes=10)
    --------------------------------------------------------------------
    Input          (B, L,   1)
    embed          (B, L, 128)   Linear(1 → 128)
    S4DBlock 1     (B, L, 128)   S4D + residual
    S4DBlock 2     (B, L, 128)   S4D + residual
    mean(dim=1)    (B,    128)   collapse time axis
    norm_out       (B,    128)   LayerNorm
    head           (B,     10)   Linear(128 → 10)

    Parameters
    ----------
    d_input   : feature size of each input timestep
    d_model   : internal model width
    d_state   : S4D latent state size per block
    n_classes : number of output classes
    dropout   : dropout inside each S4DBlock
    s4d_lr    : optional custom LR for SSM parameters
    conv_mode : "fft" or "direct" — passed through to both S4DBlocks
    """

    def __init__(self, d_input, d_model=128, d_state=64,
                 n_classes=10, dropout=0.0, s4d_lr=None, conv_mode="fft"):
        super().__init__()

        # Project raw input features up to model width
        self.embed = nn.Linear(d_input, d_model)

        # Two residual S4D blocks — Sequential works because no recurrent state
        self.blocks = nn.Sequential(
            S4DBlock(d_model, d_state=d_state, dropout=dropout,
                     s4d_lr=s4d_lr, conv_mode=conv_mode),
            S4DBlock(d_model, d_state=d_state, dropout=dropout,
                     s4d_lr=s4d_lr, conv_mode=conv_mode),
        )

        # Normalise pooled representation, then classify
        self.norm_out = nn.LayerNorm(d_model)
        self.head     = nn.Linear(d_model, n_classes)

    def forward(self, x):
        """
<<<<<<< HEAD
        Parameters
        ----------
        x : Tensor  shape (B, L, d_input)
            B  batch size
            L sequence length
            d_input  input features per step

        Returns
        -------
        logits : Tensor  shape (B, n_classes)
=======
        x       : (B, L, d_input)
        returns : (B, n_classes)  — raw logits (apply softmax externally)
>>>>>>> 19486eca9fb7d45a100ed39c8d336f85b307073e
        """
        x = self.embed(x)        # (B, L, d_model)
        x = self.blocks(x)       # (B, L, d_model)
        x = x.mean(dim=1)        # (B, d_model)   — mean pool over time
        x = self.norm_out(x)     # (B, d_model)
        return self.head(x)      # (B, n_classes)

    def get_optimizer_groups(self, base_lr, weight_decay=0.01):
        """
        Returns two param groups for AdamW:
          group 0 — standard params  (weight_decay applies)
          group 1 — SSM core params  (weight_decay=0, optional custom lr)

        SSM params must NOT be weight-decayed: decaying log_dt or A_imag
        toward zero would collapse the kernel's frequency content.

        Usage:
            opt = torch.optim.AdamW(model.get_optimizer_groups(1e-3))
        """
        ssm_params, base_params = [], []
        for _, param in self.named_parameters():
            if hasattr(param, "_optim"):
                ssm_params.append(param)
            else:
                base_params.append(param)

        groups = [
            {"params": base_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": ssm_params,  "lr": base_lr, "weight_decay": 0.0},
        ]
        # Apply per-param lr override if any SSM param carries one
        for param in ssm_params:
            if "lr" in param._optim:
                groups[1]["lr"] = param._optim["lr"]
                break
        return groups


# ══════════════════════════════════════════════════════════════════
#  Part D Analysis
#  Run with:  python s4d_classifier.py
# ══════════════════════════════════════════════════════════════════

def count_params(model):
    """Total trainable parameter count."""
    return sum(p.numel() for p in model.parameters())


def benchmark_forward(conv_mode, L, B=8, H=64, d_state=64, repeats=30):
    """
    Time one S4D forward pass, averaged over `repeats` runs.
    Returns milliseconds per call.
    """
    layer = S4D(H, d_state=d_state, transposed=True,
                conv_mode=conv_mode).eval()
    x = torch.randn(B, H, L)

    # 3-pass warm-up to exclude any lazy-init / caching overhead
    with torch.no_grad():
        for _ in range(3):
            layer(x)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(repeats):
            layer(x)
    return (time.perf_counter() - t0) / repeats * 1000   # ms


if __name__ == "__main__":
    torch.manual_seed(42)
    SEP = "─" * 60

    # ──────────────────────────────────────────────────────────────
    # 1. Architecture walkthrough + forward pass shape trace
    # ──────────────────────────────────────────────────────────────
    print(SEP)
    print("  Architecture walkthrough — forward pass shape trace")
    print(SEP)

    B_t, L_t, d_in = 4, 784, 1   # sequential MNIST: 784 steps, 1 pixel each

    model = S4DClassifier(d_input=d_in, d_model=128, d_state=64,
                          n_classes=10, dropout=0.1, conv_mode="fft")

    x = torch.randn(B_t, L_t, d_in)
    print(f"  Input                 {tuple(x.shape)}")

    x_emb = model.embed(x)
    print(f"  → embed               {tuple(x_emb.shape)}  Linear({d_in}→128)")

    x_b1 = model.blocks[0](x_emb)
    print(f"  → S4DBlock 1          {tuple(x_b1.shape)}  norm→S4D→GELU→linear + residual")

    x_b2 = model.blocks[1](x_b1)
    print(f"  → S4DBlock 2          {tuple(x_b2.shape)}  (same structure)")

    x_pool = x_b2.mean(dim=1)
    print(f"  → mean pool (dim=1)   {tuple(x_pool.shape)}  collapse sequence axis")

    x_norm = model.norm_out(x_pool)
    print(f"  → norm_out            {tuple(x_norm.shape)}")

    logits = model.head(x_norm)
    print(f"  → head (logits)       {tuple(logits.shape)}  Linear(128→10)")

    # ──────────────────────────────────────────────────────────────
    # 2. Parameter count comparison
    # ──────────────────────────────────────────────────────────────
    print()
    print(SEP)
    print("  Parameter count comparison")
    print(SEP)

    fft_model    = S4DClassifier(d_input=1, d_model=128, d_state=64,
                                 n_classes=10, conv_mode="fft")
    direct_model = S4DClassifier(d_input=1, d_model=128, d_state=64,
                                 n_classes=10, conv_mode="direct")

    n_fft    = count_params(fft_model)
    n_direct = count_params(direct_model)

    print(f"  FFT model         {n_fft:,} parameters")
    print(f"  Direct model      {n_direct:,} parameters")
    print(f"  Difference        {abs(n_fft - n_direct)}")
    print()
    print("  conv_mode only changes the forward computation, not __init__.")
    print("  Both models register the same log_dt, log_A_real, A_imag,")
    print("  C, and D — so parameter counts are always identical.")

    # ──────────────────────────────────────────────────────────────
    # 3. FFT vs direct conv1d speed benchmark
    # ──────────────────────────────────────────────────────────────
    print()
    print(SEP)
    print("  Speed benchmark  (B=8, H=64, d_state=64, CPU)")
    print("  ms per forward pass, averaged over 30 runs")
    print(SEP)
    print(f"  {'L':>6}  {'FFT (ms)':>10}  {'Direct (ms)':>12}  {'ratio D/F':>10}  winner")
    print(f"  {'─'*6}  {'─'*10}  {'─'*12}  {'─'*10}  {'─'*8}")

    for L_b in [64, 256, 512, 1024, 2048, 4096]:
        t_fft    = benchmark_forward("fft",    L_b)
        t_direct = benchmark_forward("direct", L_b)
        ratio    = t_direct / t_fft
        winner   = "FFT   ✓" if ratio > 1 else "Direct✓"
        print(f"  {L_b:>6}  {t_fft:>10.3f}  {t_direct:>12.3f}  "
              f"{ratio:>10.2f}x  {winner}")

    print()
    print("  Complexity:")
    print("    FFT    — O(L log L) : grows slowly; dominates at long L")
    print("    Direct — O(L · N)   : N ≈ L here; effectively quadratic")
    print("    Crossover typically around L = 256–512 on CPU.")

