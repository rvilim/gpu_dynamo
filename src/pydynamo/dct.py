"""Discrete Cosine Transform (Type-I) matching Fortran cosine_transform_odd.f90.

The Fortran DCT uses a Type-I DCT with specific normalization. The same
routine is used for both forward (grid -> Chebyshev) and inverse (Chebyshev
-> grid) transforms since DCT-I is its own inverse up to normalization.

Implementation uses PyTorch's FFT with symmetric extension to compute DCT-I.
"""

import math
import torch
from .constants import DTYPE, CDTYPE


def dct1(x: torch.Tensor) -> torch.Tensor:
    """Type-I DCT matching Fortran costf1 normalization.

    Computes the Type-I Discrete Cosine Transform with the same normalization
    as Fortran's cosine_transform_odd.f90:costf1.

    Args:
        x: Input tensor of shape (n,) where n = n_r_max (Chebyshev grid points)

    Returns:
        DCT-I coefficients with the same shape as input

    Notes:
        The Fortran normalization factor is 1/sqrt(8*N) where N = n-1.
        After post-processing, the effective factor is 2/sqrt(8*N) = 1/sqrt(2*N).

        This transform is self-inverse (same normalization in both directions).
    """
    n = x.shape[-1]
    N = n - 1  # Number of intervals

    if N == 0:
        return x.clone()

    # Fortran normalization factor
    fac_norm = 1.0 / math.sqrt(8.0 * N)

    # Build symmetric extension for FFT-based DCT-I computation
    # For n points x[0], ..., x[n-1], create 2*N points:
    # y = [x[0], x[1], ..., x[n-2], x[n-1], x[n-2], ..., x[1]]
    # This has length 2*N = 2*(n-1)

    # Handle batched inputs
    if x.dim() == 1:
        # Build symmetric extension: [x[0], x[1], ..., x[N-1], x[N], x[N-1], ..., x[1]]
        # The mirrored part is x[N-1], x[N-2], ..., x[1] (indices 1 to N-1 reversed)
        mirrored = torch.flip(x[1:-1], dims=[0])
        y = torch.cat([x, mirrored])  # length 2*N
        # Compute FFT (result is real due to symmetry)
        Y = torch.fft.fft(y)
        # Take first n points and extract real part
        result = Y[:n].real

        # Apply Fortran-style normalization
        # The factor 2*fac_norm accounts for the pre/post processing in Fortran
        result = result * (2 * fac_norm)
    else:
        # Batched: assume last dimension is the transform dimension
        # y has shape (..., 2*N)
        mirrored = torch.flip(x[..., 1:-1], dims=[-1])
        y = torch.cat([x, mirrored], dim=-1)
        Y = torch.fft.fft(y, dim=-1)
        result = Y[..., :n].real * (2 * fac_norm)

    return result


def dct1_complex(x: torch.Tensor) -> torch.Tensor:
    """Type-I DCT for complex input, matching Fortran costf1_complex.

    Applies DCT-I separately to real and imaginary parts.

    Args:
        x: Complex input tensor

    Returns:
        Complex DCT-I coefficients
    """
    # DCT is applied separately to real and imaginary parts
    real_part = dct1(x.real)
    imag_part = dct1(x.imag)
    return torch.complex(real_part, imag_part)
