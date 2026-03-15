import math
import torch
import torch.nn as nn
from einops import repeat


class S4D(nn.Module):
    """
    Diagonal Structured State Space (S4D) layer.
    
    Implements the S4D variant of Structured State Spaces using diagonal state matrices
    for computational efficiency. This layer processes sequences through a continuous-time
    state space model discretized using the bilinear method, enabling modeling of long-range
    dependencies with linear complexity.
    
    The S4D model parameterizes the state space with:
    - Diagonal complex-valued state transition matrix A
    - Complex-valued output projection matrix C  
    - Skip connection parameter D
    - Learnable discretization timestep dt
    
    Convolution is performed efficiently in the frequency domain using FFT.
    
    DIAGONALIZATION:
    ----------------
    The key innovation of S4D is using a DIAGONAL state matrix A, which allows:
    1. Independent evolution of each state dimension (parallelizable)
    2. Closed-form computation of matrix exponentials: exp(A·t) = diag(e^(λ₁·t), ..., e^(λₙ·t))
    3. Efficient convolution kernel generation: K[k] = Σᵢ cᵢ·λ̄ᵢᵏ where λ̄ᵢ = exp(λᵢ·Δt)
    4. O(L log L) complexity via FFT instead of O(L²) dense convolution
    
    Parameters
    ----------
    d_model : int
        Input and output feature dimension (number of independent SSM copies).
    d_state : int, optional
        Latent state dimension (must be even for complex representation). 
        Default is 64.
    dt_min : float, optional
        Minimum discretization timestep. Default is 0.001.
    dt_max : float, optional
        Maximum discretization timestep. Default is 0.1.
    transposed : bool, optional
        If True, expects input shape (B, H, L). If False, expects (B, L, H).
        Default is True.
    lr : float, optional
        Custom learning rate for SSM parameters. If None, uses optimizer default.
        If 0.0, parameters become fixed buffers.
    
    Attributes
    ----------
    h : int
        Number of independent SSM copies (equals d_model).
    n : int
        State dimension.
    log_dt : nn.Parameter or buffer
        Log-space discretization timestep (shape: h).
    log_A_real : nn.Parameter or buffer
        Log-space real part of diagonal state matrix (shape: h, n//2).
    A_imag : nn.Parameter or buffer
        Imaginary part of diagonal state matrix (shape: h, n//2).
    C : nn.Parameter
        Complex output projection matrix (shape: h, n//2, 2 for real view).
    D : nn.Parameter  
        Skip connection weights (shape: h).
    
    Input
    -----
    u : torch.Tensor
        Input sequence of shape (B, H, L) if transposed=True, or (B, L, H) otherwise.
        B : batch size
        H : d_model (feature dimension)
        L : sequence length
    
    Returns
    -------
    y : torch.Tensor
        Output sequence of same shape as input.
    None
        Placeholder for compatibility with stateful interfaces.
    
    References
    ----------
    Gu, A., Goel, K., & Ré, C. (2022). Efficiently Modeling Long Sequences with 
    Structured State Spaces. In ICLR 2022.
    
    Gu, A., Gupta, A., Goel, K., & Ré, C. (2022). On the Parameterization and 
    Initialization of Diagonal State Space Models. In NeurIPS 2022.
    """
    def __init__(self, d_model, d_state=64, dt_min=0.001, dt_max=0.1, transposed=True, lr=None):
        super().__init__()
        self.h = d_model
        self.n = d_state
        self.transposed = transposed

        # ═══════════════════════════════════════════════════════════════════════
        # Initial Parameter Tensors for DIAGONAL SSM
        # ═══════════════════════════════════════════════════════════════════════
        
        # Discretization timestep Δt (sampled uniformly in log-space)
        log_dt = torch.rand(self.h) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        
        # DIAGONAL state matrix A = -exp(log_A_real) + i·A_imag
        # Real part: initialized to -0.5 (ensures stability: Re(λ) < 0)
        log_A_real = torch.log(0.5 * torch.ones(self.h, self.n // 2))
        
        # Imaginary part: frequency spacing for capturing different timescales
        # A_imag = π·[0, 1, 2, ..., N/2-1] repeated H times
        A_imag = math.pi * repeat(torch.arange(self.n // 2), 'n -> h n', h=self.h)
        
        # Output projection C (complex-valued, random initialization)
        C_init = torch.randn(self.h, self.n // 2, dtype=torch.cfloat)

        # ═══════════════════════════════════════════════════════════════════════
        # Parameter Registration with Custom Optimization Settings
        # ═══════════════════════════════════════════════════════════════════════
        # SSM parameters are registered with weight_decay=0 (L2 regularization
        # would break the spectral structure of A)
        
        self.register("log_dt", log_dt, lr)
        self.register("log_A_real", log_A_real, lr)
        self.register("A_imag", A_imag, lr)
        
        # C and D use standard parameter registration
        self.C = nn.Parameter(torch.view_as_real(C_init))  # Store as (h, n//2, 2) reals
        self.D = nn.Parameter(torch.randn(self.h))         # Skip connection

    def register(self, name, tensor, lr=None):
        """
        Register a parameter or buffer with custom optimization settings.
        
        Parameters
        ----------
        name : str
            Name for the parameter/buffer.
        tensor : torch.Tensor
            Tensor to register.
        lr : float, optional
            Custom learning rate. If 0.0, registers as buffer (non-trainable).
            If None, uses optimizer default. Otherwise, attaches custom lr metadata.
        """
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))
            # Tag the parameter with optimization constraints
            optim = {"weight_decay": 0.0}
            if lr is not None: 
                optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)

    def forward(self, u):
        """
        Forward pass through the S4D layer with diagonalization.
        
        The S4D model uses a DIAGONAL state space representation:
            x'(t) = A x(t) + B u(t)     where A is DIAGONAL
            y(t)  = C x(t) + D u(t)     where C, D are vectors
        
        Diagonalization allows us to:
        1. Compute each state dimension independently (parallelizable)
        2. Use closed-form convolution kernels
        3. Apply FFT for O(L log L) complexity instead of O(L²)
        
        The diagonal structure means:
        - A = diag(λ₁, λ₂, ..., λₙ) where λᵢ are complex eigenvalues
        - Each state evolves independently: xᵢ'(t) = λᵢ xᵢ(t) + bᵢ u(t)
        - Discrete convolution kernel: K(k) = Σᵢ cᵢ (λ̄ᵢ)^k where λ̄ᵢ = e^(λᵢ Δt)
        
        Parameters
        ----------
        u : torch.Tensor
            Input sequence of shape (B, H, L) if transposed=True, else (B, L, H).
            B : batch size
            H : d_model (feature dimension)
            L : sequence length
        
        Returns
        -------
        y : torch.Tensor
            Output sequence of same shape as input.
        None
            Placeholder for state (included for interface compatibility).
        """
        if not self.transposed: 
            u = u.transpose(-1, -2)
        L = u.size(-1)

        # ═══════════════════════════════════════════════════════════════════════
        # STEP 1: Materialize Diagonal SSM Parameters
        # ═══════════════════════════════════════════════════════════════════════
        # Discretization timestep (one per feature dimension)
        dt = torch.exp(self.log_dt)  # shape: (H,)
        
        # Reconstruct DIAGONAL state matrix A (complex-valued)
        # A has structure: -exp(log_A_real) + i·A_imag
        # The negative real part ensures stability (eigenvalues in left half-plane)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag  # shape: (H, N//2)
        
        # Output projection C (complex-valued)
        C = torch.view_as_complex(self.C)  # shape: (H, N//2)

        # ═══════════════════════════════════════════════════════════════════════
        # STEP 2: Discretize the Continuous-Time SSM (Bilinear Transform)
        # ═══════════════════════════════════════════════════════════════════════
        # Discrete-time eigenvalues: Ā = exp(A·Δt)
        # For diagonal A, this is element-wise: Ā[i,j] = exp(A[i,j] · dt[i])
        dtA = A * dt.unsqueeze(-1)  # shape: (H, N//2)
        A_bar = torch.exp(dtA)      # Discrete state transition: x[k+1] = Ā·x[k] + B̄·u[k]
        
        # Modified output matrix for discrete system
        # C̄ = C · (exp(A·Δt) - 1) / A  (uses L'Hôpital's rule near A=0)
        C_bar = C * (torch.exp(dtA) - 1.) / A  # shape: (H, N//2)

        # ═══════════════════════════════════════════════════════════════════════
        # STEP 3: Generate Convolution Kernel via Diagonal Formula
        # ═══════════════════════════════════════════════════════════════════════
        # For diagonal SSMs, the convolution kernel has closed form:
        # K[k] = C̄ · Ā^k = Σᵢ C̄ᵢ · (Āᵢ)^k
        # 
        # We generate K for all timesteps k=0,1,...,L-1 simultaneously:
        # K_exp[i,j,k] = (Ā[i,j])^k = exp(A[i,j]·Δt·k)
        
        # Generate powers: Ā^0, Ā^1, Ā^2, ..., Ā^(L-1)
        k_indices = torch.arange(L, device=u.device)  # [0, 1, 2, ..., L-1]
        K_exp = torch.exp(dtA.unsqueeze(-1) * k_indices)  # shape: (H, N//2, L)
        
        # Contract over state dimension: k[h,l] = Σₙ C̄[h,n] · K_exp[h,n,l]
        # This sums contributions from all N/2 diagonal elements
        k = torch.einsum('hn, hnl -> hl', C_bar, K_exp)  # shape: (H, L), complex
        
        # Take real part (imaginary cancels due to conjugate symmetry in initialization)
        k = 2 * k.real  # Factor of 2 accounts for negative frequency components

        # ═══════════════════════════════════════════════════════════════════════
        # STEP 4: Efficient Convolution via FFT (Convolution Theorem)
        # ═══════════════════════════════════════════════════════════════════════
        # Convolution theorem: conv(k, u) = IFFT(FFT(k) ⊙ FFT(u))
        # Pad to 2L to avoid circular convolution artifacts
        
        k_f = torch.fft.rfft(k, n=2*L)  # shape: (H, L+1), FFT of kernel
        u_f = torch.fft.rfft(u, n=2*L)  # shape: (B, H, L+1), FFT of input
        
        # Element-wise multiply in frequency domain = convolution in time domain
        y_f = u_f * k_f.unsqueeze(0)  # Broadcasting: (B,H,L+1) * (1,H,L+1)
        
        # Inverse FFT and truncate to original length
        y = torch.fft.irfft(y_f, n=2*L)[..., :L]  # shape: (B, H, L)

        # ═══════════════════════════════════════════════════════════════════════
        # STEP 5: Skip Connection (Enables Gradient Flow)
        # ═══════════════════════════════════════════════════════════════════════
        # Direct path from input to output: ŷ = y + D·u
        y = y + u * self.D.unsqueeze(-1)

        if not self.transposed: 
            y = y.transpose(-1, -2)
<<<<<<< HEAD
        return y
=======
        return y
>>>>>>> 26ce867ab390e23f72e5967bb8173e9ea51f1867
