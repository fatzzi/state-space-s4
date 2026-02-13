import torch.nn as nn

class TakeLastTimestep(nn.Module):
    """
    Module that extracts the last timestep from a sequence.

    This layer is used to summarize sequence outputs from recurrent 
    or sequence models by taking only the final timestep as a feature vector.

    Parameters
    ----------
    None

    Input
    -----
    x : torch.Tensor
        Input tensor of shape (B, L, D), where
        B : batch size,
        L : sequence length,
        D : feature dimension.

    Returns
    -------
    out : torch.Tensor
        Output tensor of shape (B, D), corresponding to the last timestep
        of each sequence in the batch.
    """
    def forward(self, x):
        return x[:, -1, :]
    """
    x[:, -1, :]` selects the slice at the last position in the sequence for every image in the batch, giving shape `(B, D)` 
    —> one 64-dimensional vector per image
    The final hidden state x_L is literally a weighted sum of every input in the sequence. 
    Input u_0 (the very first pixel) contributes through A_bar^(L-1) · B_bar · u_0. 
    Input u_{L-1} (the last pixel) contributes directly through B_bar · u_{L-1}. 
    Every position is represented —>  earlier positions are weighted by higher powers of A_bar, 
    which progressively reduces them (since A_bar is designed to be stable, its powers shrink).
    
    
    Why not take the average or the maximum instead?
    taking the last timestep has a specific advantage for S4: the recurrent dynamics are already doing the summarisation for us.
    The state at position L is a structured summary where the A matrix controls what gets remembered and what gets forgotten based on learned dynamics.
    Averaging would throw away that structure and treat all positions equally, which discards the temporal weighting that A_bar encodes.
    
    """