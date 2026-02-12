import torch
import torch.nn as nn
import math

class SRecurrent(nn.Module):
    def __init__(self, d_model, d_state=64, dt_min=0.001, dt_max=0.1):
        # Initialize parameters A, B, C, D
        super(SRecurrent, self).__init__()
        
        self.d_model = d_model
        self.d_state = d_state
        self.dt_min = dt_min
        self.dt_max = dt_max
        
    # Use HiPPO initialization for A or reasonable alternative
        A = self.initial_hippo(self.d_state) # (N, N)
        self.A = nn.Parameter(A, requires_grad=True) #this makes it a learnable parameter 
        B = torch.randn(d_state, d_model)/math.sqrt(d_model) # (N, d_model)
        self.B = nn.Parameter(B, requires_grad=True)
        C = torch.randn(d_model, d_state)/math.sqrt(d_state) # (d_model, N)
        self.C = nn.Parameter(C, requires_grad=True)
        D = torch.ones(d_model) # (d_model)
        self.D = nn.Parameter(D, requires_grad=True)
        # Parameterize step size Delta in log - space for positivity
        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min) # (d_model)
        self.log_dt = nn.Parameter(log_dt, requires_grad=True)
        pass
    
    def initial_hippo(self, N):
        
        A = torch.zeros(N, N)
        for n in range(N):
            for k in range(N):
                if n > k:
                    A[n, k] = (2 * n + 1) ** 0.5 * (2 * k + 1) ** 0.5
                elif n == k:
                    A[n, k] = n + 1
                else:
                    A[n, k] = 0
        A = -A  # Make it negative for stability
        return A
    def discretize_zero_order_hold(self, dt):
        N = self.d_state
        device = self.A.device
        
        # Force a scalar dt for matrix compatibility
        dt_scalar = dt.mean() if dt.dim() > 0 else dt

        # Switch to float64 for the discretization math
        A64 = self.A.get_full_mat() if hasattr(self.A, 'get_full_mat') else self.A.double()
        B64 = self.B.double()
        I64 = torch.eye(N, device=device, dtype=torch.float64)
        dt64 = dt_scalar.double()

        # A_bar = exp(A * dt)
        A_bar64 = torch.linalg.matrix_exp(A64 * dt64)

        # B_bar = A^-1 (A_bar - I) B
        # We solve A * B_bar = (A_bar - I) * B for better stability
        rhs = (A_bar64 - I64) @ B64
        B_bar64 = torch.linalg.solve(A64, rhs)

        return A_bar64.to(self.A.dtype), B_bar64.to(self.A.dtype)

    
    def discretize_bilinear(self, dt):
        # get dimensions
        N = self.d_state
        device = self.A.device
        I = torch.eye(N, device=device) # Identity matrix
        dt_scalar = dt if dt.dim() > 0 else dt #scalar for stability
        
        half_dt_A = (dt_scalar * self.A) / 2 #(Δ/2)·A
        #Ā = (I - (Δ/2)·A)⁻¹·(I + (Δ/2)·A)
        #we solve the linear system (I - Δ/2·A)·Ā = (I + Δ/2·A) instead of directly computing the inverse
        A_bar = torch.linalg.solve(I - half_dt_A, I + half_dt_A)
        
        dt_B = dt_scalar * self.B #Δ·B
        #B̄ = (I - (Δ/2)·A)⁻¹·Δ·B
        B_bar = torch.linalg.solve(I - half_dt_A, dt_B) # (I - Δ/2·A)·B̄ = Δ·B
        return A_bar, B_bar
    
    def forward ( self , u):
        '''
    # Input : (B, L, H) - batch , sequence length , features
        batch_size, seq_len, _ = u.shape
        assert H == self.d_model, f"Expected {self.d_model} features, got {H}"

        device = u.device
        dtype = u.dtype # Capture the input dtype (e.g., float64)
        dt = torch.exp(self.log_dt) # (d_model)
        A_bar, B_bar = self.discretize_zero_order_hold(dt)
    # Process using recurrent formulation :
    # Initialize x_0 = 0 hidden state
        x = torch.zeros(batch_size, H, device=device, dtype=dtype)
        outputs = []
    # for k in range (L):
        for k in range(seq_len):
            # Get input at time k
            u_k = u[:, k, :]  # (B, d_model)            
    # x_k = A_bar @ x_{k -1} + B_bar @ u_k
    # y_k = C @ x_k + D @ u_k
    # Return : (B, L, H)
            x = (x @ A_bar.T) + (u_k @ B_bar.T)
            y_k = (x @ self.C.T) + self.D * u_k
            outputs.append(y_k)
        #stack outputs along the sequence dimension into the tensor of shape (B, L, d_model)
        return torch.stack(outputs, dim=1)
         '''
        B_batch, L, H = u.shape
        assert H == self.d_model, f"Expected {self.d_model} features, got {H}"

        device = u.device
        dtype  = u.dtype

        dt    = torch.exp(self.log_dt)                       # (d_model,)
        A_bar, B_bar = self.discretize_zero_order_hold(dt)   # (N,N), (N, d_model)
        x = torch.zeros(B_batch, H, self.d_state, device=device, dtype=dtype)

        outputs = []
        for k in range(L):
            u_k = u[:, k, :]
            x = (x @ A_bar.T) + u_k.unsqueeze(-1) * B_bar.T.unsqueeze(0)
            y_k = (x * self.C.unsqueeze(0)).sum(-1) + self.D.unsqueeze(0) * u_k
            #      (B,H,N)*(1,H,N) -> sum N -> (B,H)
            outputs.append(y_k)

        return torch.stack(outputs, dim=1)
