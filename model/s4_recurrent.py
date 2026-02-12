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
        """Zero-Order Hold discretization"""
        N = self.d_state
        device = self.A.device
        I = torch.eye(N, device=device)
        
        dt_scalar = dt.mean() if dt.dim() > 0 else dt
        
        # Compute A_bar = exp(dt * A)
        A_times_dt = self.A * dt_scalar
        A_bar = torch.linalg.matrix_exp(A_times_dt)
        
        # Compute B_bar = A^(-1) * (A_bar - I) * B
        # This is equivalent to: A * B_bar = (A_bar - I) * B
        # So we solve: A_times_dt * B_bar = (A_bar - I) * B
        rhs = (A_bar - I) @ self.B
        B_bar = torch.linalg.solve(A_times_dt, rhs)
        
        return A_bar, B_bar
    
    def discretize_bilinear(self, dt):
        # get dimensions
        N = self.d_state
        device = self.A.device
        I = torch.eye(N, device=device) # Identity matrix
        dt_scalar = dt.mean() if dt.dim() > 0 else dt #scalar for stability
        
        half_dt_A = (dt_scalar * self.A) / 2 #(Δ/2)·A
        #Ā = (I - (Δ/2)·A)⁻¹·(I + (Δ/2)·A)
        #we solve the linear system (I - Δ/2·A)·Ā = (I + Δ/2·A) instead of directly computing the inverse
        A_bar = torch.linalg.solve(I - half_dt_A, I + half_dt_A)
        
        dt_B = dt_scalar * self.B #Δ·B
        #B̄ = (I - (Δ/2)·A)⁻¹·Δ·B
        B_bar = torch.linalg.solve(I - half_dt_A, dt_B) # (I - Δ/2·A)·B̄ = Δ·B
        return A_bar, B_bar
    
    def forward ( self , u):
    # Input : (B, L, H) - batch , sequence length , features
        batch_size, seq_len, _ = u.shape
        device = u.device
        dt = torch.exp(self.log_dt) # (d_model)
        A_bar, B_bar = self.discretize_zero_order_hold(dt)
    # Process using recurrent formulation :
    # Initialize x_0 = 0 hidden state
        x = torch.zeros(batch_size, self.d_state, device=device)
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
         