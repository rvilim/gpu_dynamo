"""Radial derivatives using Chebyshev spectral method.

Matches Fortran radial_derivatives.f90 for type_cheb_odd.

The algorithm:
1. Transform to Chebyshev space using DCT-I
2. Apply Chebyshev derivative recurrence
3. Transform back to physical space using DCT-I (self-inverse)
4. Apply coordinate mapping factor drx

For linear mapping (Boussinesq shell): drx = 2/(r_cmb - r_icb)
"""

import torch
from .constants import DTYPE, CDTYPE
from .dct import dct1, dct1_complex


def get_dcheb(f: torch.Tensor, n_cheb_max: int) -> torch.Tensor:
    """Chebyshev derivative recurrence for coefficients.

    Given Chebyshev coefficients f, computes derivative coefficients df.

    Fortran recurrence (1-indexed):
        df[n_cheb] = df[n_cheb+2] + 2*n_cheb * f[n_cheb+1]

    Args:
        f: Chebyshev coefficients, shape (..., n_r_max)
        n_cheb_max: Number of Chebyshev modes (typically = n_r_max)

    Returns:
        Derivative coefficients df, same shape as f
    """
    n_r_max = f.shape[-1]
    df = torch.zeros_like(f)

    # When n_r_max == n_cheb_max:
    #   First coefficient: df[n_cheb_max-2] = (n_cheb_max-1) * f[n_cheb_max-1]
    # Otherwise:
    #   First coefficient: df[n_cheb_max-2] = 2*(n_cheb_max-1) * f[n_cheb_max-1]

    # Fortran: n_cheb = n_cheb_max - 1 (1-indexed) -> Python: index = n_cheb_max - 2
    n_cheb_f = n_cheb_max - 1  # Fortran n_cheb value
    if n_r_max == n_cheb_max:
        fac = float(n_cheb_f)  # = n_cheb_max - 1
    else:
        fac = 2.0 * n_cheb_f

    # df[n_cheb_max-2] = fac * f[n_cheb_max-1]
    df[..., n_cheb_max - 2] = fac * f[..., n_cheb_max - 1]

    # Recursion: from n_cheb = n_cheb_max-2 down to 1 (Fortran 1-indexed)
    # Python: from index = n_cheb_max-3 down to 0
    for n in range(n_cheb_max - 3, -1, -1):
        # Fortran n_cheb = n + 1 (converting from 0-indexed to 1-indexed)
        fac_cheb = 2.0 * (n + 1)
        # df[n] = df[n+2] + fac_cheb * f[n+1]
        df[..., n] = df[..., n + 2] + fac_cheb * f[..., n + 1]

    return df


def get_ddcheb(f: torch.Tensor, n_cheb_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Chebyshev 1st and 2nd derivative recurrence.

    Args:
        f: Chebyshev coefficients, shape (..., n_r_max)
        n_cheb_max: Number of Chebyshev modes

    Returns:
        Tuple (df, ddf) - first and second derivative coefficients
    """
    df = get_dcheb(f, n_cheb_max)
    ddf = get_dcheb(df, n_cheb_max)
    return df, ddf


def get_dddcheb(f: torch.Tensor, n_cheb_max: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chebyshev 1st, 2nd, and 3rd derivative recurrence.

    Args:
        f: Chebyshev coefficients, shape (..., n_r_max)
        n_cheb_max: Number of Chebyshev modes

    Returns:
        Tuple (df, ddf, dddf) - first, second, and third derivative coefficients
    """
    df = get_dcheb(f, n_cheb_max)
    ddf = get_dcheb(df, n_cheb_max)
    dddf = get_dcheb(ddf, n_cheb_max)
    return df, ddf, dddf


def get_dr(
    f: torch.Tensor,
    drx: torch.Tensor,
    n_cheb_max: int | None = None
) -> torch.Tensor:
    """First radial derivative of complex field.

    Args:
        f: Input field, shape (n_f, n_r_max) - complex
        drx: Mapping factor, shape (n_r_max,) or scalar
        n_cheb_max: Number of Chebyshev modes (default: n_r_max)

    Returns:
        First derivative df, same shape as f
    """
    n_r_max = f.shape[-1]
    if n_cheb_max is None:
        n_cheb_max = n_r_max

    # 1. Transform to Chebyshev space
    f_cheb = dct1_complex(f)

    # 2. Get Chebyshev derivative
    df_cheb = get_dcheb(f_cheb, n_cheb_max)

    # 3. Transform back to physical space
    df = dct1_complex(df_cheb)

    # 4. Apply mapping factor
    df = drx * df

    return df


def get_ddr(
    f: torch.Tensor,
    drx: torch.Tensor,
    ddrx: torch.Tensor,
    n_cheb_max: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """First and second radial derivatives of complex field.

    Args:
        f: Input field, shape (n_f, n_r_max) - complex
        drx: First mapping factor, shape (n_r_max,) or scalar
        ddrx: Second mapping factor, shape (n_r_max,) or scalar
        n_cheb_max: Number of Chebyshev modes (default: n_r_max)

    Returns:
        Tuple (df, ddf) - first and second derivatives
    """
    n_r_max = f.shape[-1]
    if n_cheb_max is None:
        n_cheb_max = n_r_max

    # 1. Transform to Chebyshev space
    f_cheb = dct1_complex(f)

    # 2. Get Chebyshev derivatives
    df_cheb, ddf_cheb = get_ddcheb(f_cheb, n_cheb_max)

    # 3. Transform back to physical space
    df = dct1_complex(df_cheb)
    ddf = dct1_complex(ddf_cheb)

    # 4. Apply mapping (order matters - ddf uses unmapped df)
    # ddf = ddrx * df + drx^2 * ddf
    # df = drx * df
    ddf_out = ddrx * df + drx * drx * ddf
    df_out = drx * df

    return df_out, ddf_out


def get_dddr(
    f: torch.Tensor,
    drx: torch.Tensor,
    ddrx: torch.Tensor,
    dddrx: torch.Tensor,
    n_cheb_max: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """First, second, and third radial derivatives of complex field.

    Args:
        f: Input field, shape (n_f, n_r_max) - complex
        drx: First mapping factor, shape (n_r_max,) or scalar
        ddrx: Second mapping factor, shape (n_r_max,) or scalar
        dddrx: Third mapping factor, shape (n_r_max,) or scalar
        n_cheb_max: Number of Chebyshev modes (default: n_r_max)

    Returns:
        Tuple (df, ddf, dddf) - first, second, and third derivatives
    """
    n_r_max = f.shape[-1]
    if n_cheb_max is None:
        n_cheb_max = n_r_max

    # 1. Transform to Chebyshev space
    f_cheb = dct1_complex(f)

    # 2. Get Chebyshev derivatives
    df_cheb, ddf_cheb, dddf_cheb = get_dddcheb(f_cheb, n_cheb_max)

    # 3. Transform back to physical space
    df = dct1_complex(df_cheb)
    ddf = dct1_complex(ddf_cheb)
    dddf = dct1_complex(dddf_cheb)

    # 4. Apply mapping (order matters - higher derivatives use lower unmapped ones)
    # Fortran mapping formulas:
    #   dddf = dddrx * df + 3 * ddrx * drx * ddf + drx^3 * dddf
    #   ddf = ddrx * df + drx^2 * ddf
    #   df = drx * df
    dddf_out = dddrx * df + 3.0 * ddrx * drx * ddf + drx * drx * drx * dddf
    ddf_out = ddrx * df + drx * drx * ddf
    df_out = drx * df

    return df_out, ddf_out, dddf_out
