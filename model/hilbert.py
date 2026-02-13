import torch   
import torch.nn as nn


class HilbertScan(nn.Module):
    """
    Reorders pixels according to a Hilbert Curve for multi-channel images.
    
    The Hilbert curve is a space-filling curve that preserves spatial locality
    when mapping 2D coordinates to 1D sequences. This module applies the same
    Hilbert curve pattern to each channel independently, then reorganizes the
    output so the sequence dimension comes first.
    
    Supports grayscale (C=1) or RGB (C=3) images.
    
    Attributes
    ----------
    indices : torch.LongTensor
        Precomputed Hilbert curve indices for a 64×64 grid, stored as a
        non-trainable buffer.
    
    Input
    -----
    x : torch.Tensor
        Input tensor of shape (B, C, H, W), where
        B : batch size
        C : number of channels (1 for grayscale, 3 for RGB)
        H : height (64)
        W : width (64)
    
    Returns
    -------
    out : torch.Tensor
        Reordered tensor of shape (B, seq_len, C) where seq_len = H*W = 4096.
        Pixels are arranged according to the Hilbert curve traversal order.
    """
    def __init__(self):
        """Initialize HilbertScan with precomputed indices for 64x64 images."""
        super().__init__()
        indices = self.get_hilbert_indices(64)
        self.register_buffer('indices', indices)

    def _d2xy(self, n, d):
        """
        Convert 1D Hilbert curve distance to 2D coordinates.
        
        This implements the Hilbert curve mapping algorithm that converts
        a linear distance along the curve to (x, y) coordinates.
        
        Parameters
        ----------
        n : int
            Size of the grid (must be a power of 2).
        d : int
            Distance along the Hilbert curve (0 to n²-1).
        
        Returns
        -------
        tuple of int
            (x, y) coordinates in the grid.
        STEP 1 — Identify quadrant:
                subquad_size = (n/2)^2            # points per quadrant
                q      = d // subquad_size         in {0, 1, 2, 3}
                d'     = d  %  subquad_size        # position inside quadrant

          STEP 2 — Recurse:
                (x', y') = H_{k-1}(d')            # in [0, n/2) x [0, n/2)

          STEP 3 — Rotate/reflect + translate into parent coordinates:

             Q0  bottom-left,  no offset
                 Rotate 90 deg CW (swap axes):  (x', y') -> (y', x')
                 Ensures entry/exit on the y-axis, connecting to Q1 above.

             Q1  top-left,  y offset by half
                 No rotation:  (x', y') -> (x', y' + half)

             Q2  top-right,  x and y both offset by half
                 No rotation:  (x', y') -> (x' + half, y' + half)

             Q3  bottom-right,  x offset by half
                 Rotate 90 deg CCW + reflect through sub-square centre:
                 (x', y') -> (half-1 - y' + half,  half-1 - x')
                 Mirrors Q0 rotation so the path exits at (n-1, 0).

        Base case
        ---------
        n == 1   the only coordinate is (0, 0).
        """
        if n == 1:
            return (0, 0)
        half = n // 2
        subquad_size = half * half      # (n/2)^2 points per quadrant

        q       = d // subquad_size     # quadrant index in {0, 1, 2, 3}
        d_prime = d  %  subquad_size    # distance within this quadrant

        #  Step 2: recurse into [0, half) x [0, half) 
        x_prime, y_prime = self._d2xy(half, d_prime)
        # Step 3: rotate / reflect / translate
        if q == 0:
            # Bottom-left — rotate 90 deg CW (swap x and y), no offset.
            # The U-shape now enters at (0,0) and exits at (0, half-1),
            # connecting smoothly to Q1 which begins at (0, half).
            x = y_prime
            y = x_prime

        elif q == 1:
            # Top-left — no rotation, shift y up by half.
            x = x_prime
            y = y_prime + half

        elif q == 2:
            # Top-right — no rotation, shift both axes by half.
            x = x_prime + half
            y = y_prime + half

        else:  # q == 3
            # Bottom-right — rotate 90 deg CCW + reflect through centre,
            # then shift x by half.  The curve exits at (n-1, 0), which is
            # the correct entry point for the next higher-level Q0.
            x = half - 1 - y_prime + half
            y = half - 1 - x_prime

        return (x, y)
            
       

        
        

    def get_hilbert_indices(self, n):
        """
        Generate Hilbert curve indices for an n x n grid.
        
        Creates a lookup table that maps Hilbert curve positions to
        flattened array indices for a 2D grid.
        
        Parameters
        ----------
        n : int
            Grid size (must be a power of 2).
        
        Returns
        -------
        torch.LongTensor
            Tensor of shape (n²,) containing flattened indices following
            the Hilbert curve traversal order.
        """
        indices = []
        for d in range(n * n):
            x, y = self._d2xy(n, d)
            # GalaxyMNIST is 64x64, power of 2
            if x < 64 and y < 64:
                indices.append(y * 64 + x)
        return torch.LongTensor(indices)

    def forward(self, x):
        """
        Apply Hilbert curve reordering to input images.
        
        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).
        
        Returns
        -------
        torch.Tensor
            Reordered tensor of shape (B, seq_len, C) where seq_len = H*W,
            with pixels arranged in Hilbert curve order.
        """
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x = x.view(B, C, -1)           # Flatten each channel: (B, C, H*W)
        x = x[:, :, self.indices]      # Reorder according to Hilbert: (B, C, H*W)
        x = x.permute(0, 2, 1)         # (B, seq_len, C) so sequence dimension is 1D
        return x
"""

Explain conceptually why better spatial locality helps sequence models. The S4 model’s state captures information
from previous positions in the sequence. If spatially nearby pixels are also sequentially nearby, the state can
propagate local spatial patterns more effectively.

 Hilbert curve's recursive construction guarantees that any two pixels within a 2^k × 2^k block are within 4^k sequence positions of each other.
 every single consecutive step moves exactly 1 pixel.
 


"""