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
        for i in range(N):
            for j in range(i + 1):
                if i > j: #off diagonal eelements
                    A[i, j] = -math.sqrt(2 * (i + 1)) * math.sqrt(2 * (j + 1))
                elif i == j: #diagonal elements
                    A[i, j] = -2 * (i + 1) #test with -2 * (i + 1) instead of -0.5 + 1j * np.pi * np.arange(N/2)
                    #upper triangular elements are zero
        return A
    
    def discretize(self, dt):
        # get dimensions
        N = self.d_state
        device = self.A.device
        I = torch.eye(N, device=device)
        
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
    
    def forward ( self , u):
    # Input : (B, L, H) - batch , sequence length , features
    # Process using recurrent formulation :
    # Initialize x_0 = 0
    # for k in range (L):
    # x_k = A_bar @ x_{k -1} + B_bar @ u_k
    # y_k = C @ x_k + D @ u_k
    # Return : (B, L, H)
        pass
