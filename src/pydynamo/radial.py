"""Radial grid and Chebyshev functions matching Fortran radial.f90 and chebyshev.f90."""

import torch
import math
from .constants import pi, one, two, four, half, DTYPE
from .config import Config


def cheb_grid(a: float, b: float, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Chebyshev-Gauss-Lobatto grid points.

    Given interval [a,b], returns n+1 points that are the extrema of the
    Chebyshev polynomial of degree n.

    Matches Fortran chebyshev_polynoms.f90:cheb_grid (without mapping).

    Args:
        a: Inner boundary (r_icb)
        b: Outer boundary (r_cmb)
        n: Degree of Chebyshev polynomial (n_r_max - 1)

    Returns:
        x: Grid points in [a,b], shape (n+1,), ordered from b to a
        y: Grid points in [-1,1], shape (n+1,), ordered from 1 to -1

    Note: x[0]=b (outer), x[n]=a (inner)
          y[0]=1, y[n]=-1
    """
    # Chebyshev points in [-1, 1]: y_k = cos(pi * k / n) for k = 0, ..., n
    k = torch.arange(n + 1, dtype=DTYPE)
    y = torch.cos(pi * k / n)

    # Linear mapping to [a, b]: x = (b-a)/2 * y + (a+b)/2
    bma = half * (b - a)
    bpa = half * (a + b)
    x = bma * y + bpa

    # Handle boundary exactly (matching Fortran: if a == 0, x(n+1) = 0)
    if a == 0.0:
        x[-1] = 0.0

    return x, y


def get_radial_grid(cfg: Config) -> dict:
    """
    Set up the radial grid for outer core.

    Matches Fortran radial.f90:radial() for Boussinesq case (no mapping).

    Args:
        cfg: Configuration object

    Returns:
        Dictionary with radial arrays:
        - r: radial grid points, shape (n_r_max,)
        - r_icb: inner core boundary radius
        - r_cmb: core-mantle boundary radius
        - or1, or2, or3, or4: 1/r, 1/r^2, 1/r^3, 1/r^4
        - x_cheb: Chebyshev points in [-1,1]
        - drx: dr/dx mapping factor (constant 2/(rcmb-ricb) for linear map)
    """
    n_r_max = cfg.grid.n_r_max
    radratio = cfg.physics.radratio

    # Compute radii: radratio = r_icb / r_cmb
    # Scaling: r_cmb - r_icb = 1 (shell thickness is unity)
    r_cmb = one / (one - radratio)
    r_icb = r_cmb - one

    # Get Chebyshev grid (no mapping for default case)
    r, x_cheb = cheb_grid(r_icb, r_cmb, n_r_max - 1)

    # Compute inverse radii arrays (Boussinesq, not full sphere)
    or1 = one / r  # 1/r
    or2 = or1 * or1  # 1/r^2
    or3 = or1 * or2  # 1/r^3
    or4 = or2 * or2  # 1/r^4

    # Mapping derivative (linear map: dx/dy = (b-a)/2, so dy/dx = 2/(b-a))
    drx = torch.full((n_r_max,), two / (r_cmb - r_icb), dtype=DTYPE)

    return {
        'r': r,
        'r_icb': r_icb,
        'r_cmb': r_cmb,
        'or1': or1,
        'or2': or2,
        'or3': or3,
        'or4': or4,
        'x_cheb': x_cheb,
        'drx': drx,
    }


def get_cheb_derivative_matrices(n_r_max: int, x_cheb: torch.Tensor,
                                  drx: torch.Tensor) -> dict:
    """
    Construct Chebyshev polynomial derivative matrices.

    Matches Fortran chebyshev.f90:get_der_mat().

    Args:
        n_r_max: Number of radial grid points
        x_cheb: Chebyshev points in [-1,1]
        drx: Mapping derivative dy/dx

    Returns:
        Dictionary with:
        - rMat: Chebyshev polynomials T_n(x) at grid points, shape (n_r_max, n_r_max)
        - drMat: First derivative dT_n/dr
        - d2rMat: Second derivative d²T_n/dr²
        - d3rMat: Third derivative d³T_n/dr³
    """
    # For linear mapping: ddrx = 0, dddrx = 0
    ddrx = torch.zeros(n_r_max, dtype=DTYPE)
    dddrx = torch.zeros(n_r_max, dtype=DTYPE)

    # Initialize matrices
    rMat = torch.zeros(n_r_max, n_r_max, dtype=DTYPE)
    drMat = torch.zeros(n_r_max, n_r_max, dtype=DTYPE)
    d2rMat = torch.zeros(n_r_max, n_r_max, dtype=DTYPE)
    d3rMat = torch.zeros(n_r_max, n_r_max, dtype=DTYPE)

    # First two Chebyshev polynomials: T_0 = 1, T_1 = x
    rMat[:, 0] = one
    rMat[:, 1] = x_cheb
    drMat[:, 0] = 0.0
    drMat[:, 1] = drx
    d2rMat[:, 0] = 0.0
    d2rMat[:, 1] = ddrx
    d3rMat[:, 0] = 0.0
    d3rMat[:, 1] = dddrx

    # Recursion for higher order polynomials:
    # T_n(x) = 2*x*T_{n-1}(x) - T_{n-2}(x)
    for n in range(2, n_r_max):
        rMat[:, n] = two * x_cheb * rMat[:, n-1] - rMat[:, n-2]
        drMat[:, n] = (two * drx * rMat[:, n-1] +
                       two * x_cheb * drMat[:, n-1] -
                       drMat[:, n-2])
        d2rMat[:, n] = (two * ddrx * rMat[:, n-1] +
                        four * drx * drMat[:, n-1] +
                        two * x_cheb * d2rMat[:, n-1] -
                        d2rMat[:, n-2])
        d3rMat[:, n] = (two * dddrx * rMat[:, n-1] +
                        6.0 * ddrx * drMat[:, n-1] +
                        6.0 * drx * d2rMat[:, n-1] +
                        two * x_cheb * d3rMat[:, n-1] -
                        d3rMat[:, n-2])

    return {
        'rMat': rMat,
        'drMat': drMat,
        'd2rMat': d2rMat,
        'd3rMat': d3rMat,
    }


def get_cheb_integration_factors(n_r_max: int) -> torch.Tensor:
    """
    Compute Chebyshev integration factors.

    Matches Fortran radial.f90 cheb_int computation.

    Args:
        n_r_max: Number of radial grid points

    Returns:
        cheb_int: Integration factors, shape (n_r_max,)
    """
    cheb_int = torch.zeros(n_r_max, dtype=DTYPE)
    cheb_int[0] = one  # Integration constant

    # cheb_int[n] = -1 / (n * (n-2)) for odd n >= 3, 0 for even n
    for n in range(2, n_r_max, 2):  # n = 2, 4, 6, ... (0-indexed: n_cheb = 3, 5, 7, ...)
        n_cheb = n + 1  # Fortran 1-indexed
        cheb_int[n] = -one / (n_cheb * (n_cheb - 2))
        if n + 1 < n_r_max:
            cheb_int[n + 1] = 0.0

    return cheb_int
