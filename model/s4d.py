import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat


# ─────────────────────────────────────────────
#  S4D Core Layer (from your implementation)
# ─────────────────────────────────────────────

class S4D(nn.Module):
    """
    Diagonal Structured State Space (S4D) layer.

    Parameters
    ----------
    d_model : int
        Input/output feature dimension.
    d_state : int
        Latent state dimension (must be even). Default 64.
    dt_min : float
        Minimum discretization timestep. Default 0.001.
    dt_max : float
        Maximum discretization timestep. Default 0.1.
    transposed : bool
        If True expects (B, H, L); if False expects (B, L, H). Default True.
    lr : float | None
        Custom LR for SSM parameters. 0.0 → frozen buffer, None → optimizer default.
    """

    def __init__(self, d_model, d_state=64, dt_min=0.001, dt_max=0.1,
                 transposed=True, lr=None):
        super().__init__()
        self.h = d_model
        self.n = d_state
        self.transposed = transposed

        log_dt    = torch.rand(self.h) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        log_A_real = torch.log(0.5 * torch.ones(self.h, self.n // 2))
        A_imag    = math.pi * repeat(torch.arange(self.n // 2), 'n -> h n', h=self.h)
        C_init    = torch.randn(self.h, self.n // 2, dtype=torch.cfloat)

        self.register("log_dt",     log_dt,     lr)
        self.register("log_A_real", log_A_real, lr)
        self.register("A_imag",     A_imag,     lr)

        self.C = nn.Parameter(torch.view_as_real(C_init))
        self.D = nn.Parameter(torch.randn(self.h))

    def register(self, name, tensor, lr=None):
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))
            optim = {"weight_decay": 0.0}
            if lr is not None:
                optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)

    def forward(self, u):
        if not self.transposed:
            u = u.transpose(-1, -2)
        L = u.size(-1)

        dt    = torch.exp(self.log_dt)
        C     = torch.view_as_complex(self.C)
        A     = -torch.exp(self.log_A_real) + 1j * self.A_imag

        dtA     = A * dt.unsqueeze(-1)
        K_exp   = torch.exp(dtA.unsqueeze(-1) * torch.arange(L, device=u.device))
        C_tilde = C * (torch.exp(dtA) - 1.) / A
        k       = 2 * torch.einsum('hn, hnl -> hl', C_tilde, K_exp).real

        # 3. Convolve kernel k with input u
        if self.conv_mode == "fft":
            # ── FFT path: O(L log L
            # Pad to 2L to avoid circular (wrap-around) aliasing, then crop.
            k_f = torch.fft.rfft(k, n=2 * L)           # (H, L+1) complex
            u_f = torch.fft.rfft(u, n=2 * L)           # (B, H, L+1) complex
            y   = torch.fft.irfft(u_f * k_f, n=2 * L)[..., :L]  # (B, H, L)

        else:
            # ── Direct conv1d path: O(L · kernel_len)
            # F.conv1d expects:
            #   input   : (B, C_in,  L)
            #   weight  : (C_out, C_in/groups, kernel_len)
            # We want each of the H channels to convolve with its own kernel,
            # so we use groups=H (depthwise convolution).
            #
            # k shape: (H, L)  → weight shape: (H, 1, L)
            k_w = k.unsqueeze(1)                        # (H, 1, L)
            # Pad the left of u by (L-1) so the output length stays L
            # (causal "same" convolution — no future leakage).
            u_pad = F.pad(u, (L - 1, 0))               # (B, H, 2L-1)
            y = F.conv1d(u_pad, k_w, groups=self.h)    # (B, H, L)


        y = y + u * self.D.unsqueeze(-1)

        if not self.transposed:
            y = y.transpose(-1, -2)
        return y, None


# ─────────────────────────────────────────────
#  S4D Block  (S4D → Norm → GELU → linear mix)
# ─────────────────────────────────────────────

class S4DBlock(nn.Module):
    """
    One residual S4D block:

        x  ──► S4D ──► LayerNorm ──► GELU ──► Linear(d→d) ──► + x
                                                                  │
                                                               output

    The pointwise linear after GELU acts as a channel mixer (like the
    position-wise FFN in a Transformer block), keeping mixing local in time.

    Parameters
    ----------
    d_model : int
        Feature dimension.
    d_state : int
        S4D latent state size. Default 64.
    dropout : float
        Dropout probability applied after the channel mixer. Default 0.0.
    s4d_lr : float | None
        Custom LR forwarded to S4D SSM parameters.
    """

    def __init__(self, d_model, d_state=64, dropout=0.0, s4d_lr=None):
        super().__init__()

        self.norm   = nn.LayerNorm(d_model)
        self.s4d    = S4D(d_model, d_state=d_state, transposed=False, lr=s4d_lr)
        self.act    = nn.GELU()
        self.mix    = nn.Linear(d_model, d_model)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor  (B, L, d_model)

        Returns
        -------
        Tensor  (B, L, d_model)
        """
        residual = x
        x = self.norm(x)          # pre-norm
        x, _ = self.s4d(x)        # (B, L, d_model)
        x = self.act(x)
        x = self.mix(x)           # pointwise channel mix
        x = self.drop(x)
        return x + residual       # residual connection


# ─────────────────────────────────────────────
#  S4D Sequence Classifier
# ─────────────────────────────────────────────

class S4DClassifier(nn.Module):
    """
    Sequence classifier built on two stacked S4D blocks.

    Architecture
    ------------
    Input (B, L, d_input)
        │
        ▼
    Linear embedding  →  (B, L, d_model)
        │
        ▼
    S4DBlock 1  (S4D → LayerNorm → GELU → Linear + residual)
        │
        ▼
    S4DBlock 2  (same)
        │
        ▼
    Mean pool over L  →  (B, d_model)
        │
        ▼
    LayerNorm
        │
        ▼
    Linear head  →  (B, n_classes)

    Parameters
    ----------
    d_input : int
        Raw input feature size per timestep (e.g. 1 for scalar series, 28 for
        flattened MNIST rows).
    d_model : int
        Internal model width. Default 128.
    d_state : int
        S4D latent state size per block. Default 64.
    n_classes : int
        Number of output classes. Default 10.
    dropout : float
        Dropout inside each S4DBlock. Default 0.0.
    s4d_lr : float | None
        Custom learning rate for S4D SSM parameters. Useful to set lower than
        the rest of the model (e.g. 0.001) to stabilise training.

    Examples
    --------
    >>> model = S4DClassifier(d_input=1, d_model=128, n_classes=10)
    >>> x = torch.randn(32, 784, 1)   # batch of 784-step sequences
    >>> logits = model(x)             # (32, 10)
    """

    def __init__(
        self,
        d_input: int,
        d_model: int = 128,
        d_state: int = 64,
        n_classes: int = 10,
        dropout: float = 0.0,
        s4d_lr: float | None = None,
    ):
        super().__init__()

        # ── Input projection ──────────────────────────────────────────────
        self.embed = nn.Linear(d_input, d_model)

         # ── Two stacked S4D blocks ────────────────────────────────────────
        self.blocks = nn.Sequential(
            S4DBlock(d_model, d_state=d_state, dropout=dropout, s4d_lr=s4d_lr, conv_mode=conv_mode),
            S4DBlock(d_model, d_state=d_state, dropout=dropout, s4d_lr=s4d_lr, conv_mode=conv_mode),
        )
        # ── Classification head ───────────────────────────────────────────
        self.norm_out = nn.LayerNorm(d_model)
        self.head     = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  shape (B, L, d_input)
            B  batch size
            L sequence length
            d_input  input features per step

        Returns
        -------
        logits : Tensor  shape (B, n_classes)
        """
        # Embed input features to model dimension
        x = self.embed(x)                   # (B, L, d_model)

        # Pass through S4D blocks (sequential works because no extra state)
        x = self.blocks(x)                  # (B, L, d_model)

        # Mean pool over the time axis
        x = x.mean(dim=1)                   # (B, d_model)

        # Normalise then project to class logits
        x = self.norm_out(x)
        logits = self.head(x)               # (B, n_classes)
        return logits

    # ── Optimizer helper ──────────────────────────────────────────────────

    def get_optimizer_groups(self, base_lr: float, weight_decay: float = 0.01):
        """
        Split parameters into three groups so the SSM core parameters can use
        their own learning rate and always have weight_decay=0.

        Returns a list of dicts suitable for passing directly to any PyTorch
        optimizer, e.g. ``AdamW(model.get_optimizer_groups(lr=1e-3))``.

        Parameters
        ----------
        base_lr : float
            Learning rate for standard (non-SSM) parameters.
        weight_decay : float
            Weight decay for standard parameters. Default 0.01.

        Returns
        -------
        list[dict]
        """
        ssm_params, base_params = [], []

        for name, param in self.named_parameters():
            if hasattr(param, "_optim"):
                ssm_params.append(param)
            else:
                base_params.append(param)

        groups = [
            {"params": base_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": ssm_params,  "lr": base_lr, "weight_decay": 0.0},
        ]

        # If any SSM param has its own lr override, peel it into its own group
        for param in ssm_params:
            if "lr" in param._optim:
                groups[-1]["lr"] = param._optim["lr"]   # last group = SSM group
                break

        return groups


# ─────────────────────────────────────────────
#  Quick smoke-test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)

    B, L, d_input = 4, 784, 1   # e.g. sequential MNIST (28*28 = 784 steps)
    model = S4DClassifier(
        d_input=d_input,
        d_model=128,
        d_state=64,
        n_classes=10,
        dropout=0.1,
        s4d_lr=0.001,
    )

    x      = torch.randn(B, L, d_input)
    logits = model(x)

    total  = sum(p.numel() for p in model.parameters())
    print(f"Input  : {tuple(x.shape)}")
    print(f"Output : {tuple(logits.shape)}")
    print(f"Params : {total:,}")

    # Verify optimizer groups separate SSM params correctly
    groups = model.get_optimizer_groups(base_lr=1e-3)
    for i, g in enumerate(groups):
        print(f"Group {i}: {len(g['params'])} tensors | lr={g['lr']} | wd={g['weight_decay']}")


