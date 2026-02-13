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
            
        We iterate over log₂(n) levels, starting from the smallest (1x1) cell
        and working outward.  At each level with sub-square size `s`:

        1.  Extract two bits of d:
              rx = bit 1 of (d >> 0)    which x-half (0 = left, 1 = right)
              ry = bit 0 of (d >> 0) XOR rx  which y-half (with parity flip)

        2.  Apply rotation so all four quadrant-curves share the same
            orientation when composited:
            If rx == 0 and ry == 1: reflect (x,y) through the centre
                of the current sub-square  ->  x = s-1-x,  y = s-1-y
            If rx == 0 (regardless of ry after the reflection above):
                swap x and y  ->  (x,y) = (y,x)

        3.  Add the quadrant offset to (x, y):
              x += s * rx
              y += s * ry

        4.  Consume the 2 bits we just used    d >>= 2
            Double the sub-square size      s <<= 1
        
        """
        while s < n:
            x = 0
            y = 0
            s = 1 
            rx = 1 if (d & 2) else 0
            ry = 1 if (d & 1) ^ rx else 0
            if rx == 0:
                if ry == 1:
                    # Reflect through the centre of the s×s sub-square.
                    # This handles quadrant 0 (bottom-left), which is entered
                    # and exited on the y-axis rather than the x-axis.
                    x = s - 1 - x
                    y = s - 1 - y
                # Swap x and y — rotates the sub-curve 90°.
                # Needed for both ry==0 and ry==1 when rx==0.
                x, y = y, x
            x += s * rx   # shift right  if rx == 1
            y += s * ry   # shift up     if ry == 1
            d >>= 2   # consume the 2 bits we just used
            s <<= 1   # the parent sub-square is twice as large

        return x, y

        
        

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
