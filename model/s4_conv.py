import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class S4Convolutional ( nn . Module ):
    def __init__ ( self , d_model , d_state =64 , dt_min =0.001 , dt_max =0.1) :
        super(S4Convolutional, self).__init__()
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
        """
        HiPPO initialization for matrix A.
        Creates a matrix that approximates history with Legendre polynomials.
        """
        # Simplified HiPPO-LegS initialization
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
        # get dimensions
        N = self.d_state
        device = self.A.device
        I = torch.eye(N, device=device) # Identity matrix
        
        dt_scalar = dt.mean() if dt.dim() > 0 else dt #scalar for stability
        #multiply A by dt and compute matrix exponential for A_bar
        # A*delta scales the matrix by the time step, and the matrix exponential gives us the discretized state transition matrix A_bar
        A_times_dt = self.A * dt_scalar
        A_bar = torch.linalg.matrix_exp(A_times_dt) 
         # A · B_bar = (A_bar - I) · B
        # So: B_bar = A^(-1) · (A_bar - I) · B
        rhs = (A_bar - I) @ self.B
        B_bar = torch.linalg.solve(A_times_dt, rhs) #solve linear system for B_bar
        B_bar = B_bar * dt_scalar #scale by dt
        return A_bar, B_bar
    
    def compute_kernel ( self , L ):
# Compute convolution kernel of length L:
# K = [C @ A_bar ^0 @ B_bar , C @ A_bar ^1 @ B_bar , ... , C @ A_bar ^(L -1) @ B_bar ]
        dt = torch.exp(self.log_dt)
        A_bar, B_bar = self.discretize_zero_order_hold(dt) 
        kernel = []
        # Compute powers of A_bar and apply to B_bar
        # K[l] = C @ (A_bar^l) @ B_bar
        A_power = torch.eye(self.d_state, device=self.A.device, dtype=self.A.dtype) # A_bar ^0
        for l in range(L):
            # K[l] = C @ A_power @ B_bar
            K_l = self.C @ A_power @ B_bar  # (d_model, d_model)
            kernel.append(K_l.diag())  # Take diagonal for each feature (d_model,)
            A_power = A_power @ A_bar  # Update A^l to A^(l+1)
        
        kernel = torch.stack(kernel, dim=1)  # (d_model, L)
        
        return kernel
        pass
    def forward ( self , u):
# Input : (B, L, H) - batch , sequence length , features
# Compute kernel of length L
# Perform convolution using torch .nn. functional . conv1d
# Add skip connection D @ u
# Return : (B, L, H)
        B, L, H = u.shape
        assert H == self.d_model, f"Expected {self.d_model} features, got {H}" #The assert keyword checks if a condition is true, and if it's false, it raises an AssertionError and stops the program.
        
        # Compute SSM kernel
        K = self.compute_kernel(L)  # (d_model, L)
        
        # Reshape for conv1d: (B, H, L)
        u_transposed = u.transpose(1, 2)  # (B, H, L)
        
        # Apply convolution for each feature independently
        y = torch.zeros_like(u_transposed) #torch.zeros_like() creates a new tensor filled with zeros that has the same shape and dtype as the input tensor.
        
        for h in range(H):
            # Convolve feature h with kernel h
            kernel_h = K[h:h+1, :].unsqueeze(0)  # (1, 1, L)
            
            # F.conv1d expects weight as (out_channels, in_channels, kernel_size)
            y[:, h:h+1, :] = F.conv1d( #conv1d performs 1D convolution sliding a kernel across a 1-dimensional sequence and computing dot products.
                u_transposed[:, h:h+1, :],
                kernel_h.flip(-1),  # Flip kernel for true convolution Mathematical convolution requires: y[n] = Σ x[k] h[n-k] which needs kernel reversal
                padding=L - 1
            )[:, :, :L]  # Trim to original length
        
        # Add skip connection
        y = y + self.D.view(1, -1, 1) * u_transposed #Original D shape: (H,) -> After .view(1, -1, 1): (1, H, 1) -> Broadcastable to (B, H, L)
        
        # Transpose back to (B, L, H)
        y = y.transpose(1, 2)
        
        return y
        pass
