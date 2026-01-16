"""FFT wrappers matching Fortran fft.f90.

The Fortran FFT uses the FFT99 algorithm with specific normalization:
- Forward FFT (fft_many): physical -> spectral, has 1/n normalization
- Inverse FFT (ifft_many): spectral -> physical, no normalization

We use torch.fft.rfft/irfft with appropriate normalization to match.
"""

import torch
from .constants import DTYPE, CDTYPE


def fft_many(g: torch.Tensor) -> torch.Tensor:
    """Forward FFT: physical space -> spectral space.

    Matches Fortran fft.f90:fft_many exactly.

    Args:
        g: Real tensor of shape (n_theta, n_phi)

    Returns:
        Complex tensor of shape (n_theta, n_phi//2 + 1)

    Notes:
        Fortran uses 1/n normalization in forward FFT.
        torch.fft.rfft with norm="forward" gives 1/n normalization.
    """
    # Fortran FFT has 1/n normalization in forward direction
    return torch.fft.rfft(g, dim=-1, norm="forward")


def ifft_many(f: torch.Tensor, n_phi: int) -> torch.Tensor:
    """Inverse FFT: spectral space -> physical space.

    Matches Fortran fft.f90:ifft_many exactly.

    Args:
        f: Complex tensor of shape (n_theta, n_phi//2 + 1)
        n_phi: Number of phi points in output (needed for irfft)

    Returns:
        Real tensor of shape (n_theta, n_phi)

    Notes:
        Fortran uses no normalization in inverse FFT.
        torch.fft.irfft with norm="forward" gives no normalization in inverse.
        (The "forward" norm puts all scaling in the forward transform.)
    """
    # Fortran IFFT has no normalization - all scaling is in forward FFT
    # torch norm="forward" means forward has 1/n, backward has 1 (no scaling)
    return torch.fft.irfft(f, n=n_phi, dim=-1, norm="forward")
