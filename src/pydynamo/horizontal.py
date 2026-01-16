"""Horizontal grid (theta, phi) matching Fortran horizontal.f90."""

import torch
import math
from .constants import pi, one, two, half, DTYPE
from .config import Config


def gauleg(sin_th_min: float, sin_th_max: float, n_th_max: int
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Gauss-Legendre quadrature points and weights.

    Calculates n_th_max zeros of Legendre polynomial P(l=n_th_max) in the
    interval [sin_th_min, sin_th_max]. Returns colatitudes (in radians).

    Matches Fortran horizontal.f90:gauleg exactly.

    Args:
        sin_th_min: Lower bound (typically -1)
        sin_th_max: Upper bound (typically 1)
        n_th_max: Number of quadrature points

    Returns:
        theta_ord: Colatitude values in radians, shape (n_th_max,)
        gauss: Gauss-Legendre weights, shape (n_th_max,)
    """
    eps = 10.0 * torch.finfo(DTYPE).eps

    theta_ord = torch.zeros(n_th_max, dtype=DTYPE)
    gauss = torch.zeros(n_th_max, dtype=DTYPE)

    # Use symmetry - only compute half the points
    m = (n_th_max + 1) // 2

    # Map to symmetric interval
    sin_th_mean = half * (sin_th_max + sin_th_min)
    sin_th_diff = half * (sin_th_max - sin_th_min)

    for i in range(1, m + 1):
        # Initial guess for zeros
        z = math.cos(pi * (float(i) - 0.25) / (float(n_th_max) + half))
        z1 = z + 10.0 * eps

        # Newton iteration to refine zero
        while abs(z - z1) > eps:
            # Use recurrence to calculate P(l=n_th_max, z=cos(theta))
            p1 = one
            p2 = 0.0
            for j in range(1, n_th_max + 1):
                p3 = p2
                p2 = p1
                p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j

            # Newton method: pp is derivative of P_n
            pp = n_th_max * (z * p1 - p2) / (z * z - one)
            z1 = z
            z = z1 - p1 / pp

        # Store zeros and weights (symmetric)
        theta_ord[i - 1] = math.acos(sin_th_mean + sin_th_diff * z)
        theta_ord[n_th_max - i] = math.acos(sin_th_mean - sin_th_diff * z)
        gauss[i - 1] = two * sin_th_diff / ((one - z * z) * pp * pp)
        gauss[n_th_max - i] = gauss[i - 1]

    return theta_ord, gauss


def get_horizontal_grid(cfg: Config) -> dict:
    """
    Set up the horizontal (theta, phi) grid.

    Matches Fortran horizontal.f90:horizontal().

    Args:
        cfg: Configuration object

    Returns:
        Dictionary with horizontal arrays:
        - theta: Colatitude in radians, shape (n_theta_max,)
        - gauss: Gauss-Legendre weights, shape (n_theta_max,)
        - phi: Longitude in radians, shape (n_phi_max,)
        - sinTheta, cosTheta: sin/cos of theta
        - O_sin_theta: 1/sin(theta)
        - O_sin_theta_E2: 1/sin²(theta)
        - sinTheta_E2: sin²(theta)
        - cosn_theta_E2: cos(theta)/sin²(theta)
    """
    n_theta_max = cfg.grid.n_theta_max
    n_phi_max = cfg.grid.n_phi_max
    minc = cfg.grid.minc

    # Gauss-Legendre points for theta
    theta_ord, gauss_weights = gauleg(-one, one, n_theta_max)

    # Phi grid: uniform spacing
    fac = two * pi / (n_phi_max * minc)
    phi = torch.tensor([(n - 1) * fac for n in range(1, n_phi_max + 1)], dtype=DTYPE)

    # Helper arrays for theta (computed from northern hemisphere, extended by symmetry)
    sinTheta = torch.zeros(n_theta_max, dtype=DTYPE)
    cosTheta = torch.zeros(n_theta_max, dtype=DTYPE)
    O_sin_theta = torch.zeros(n_theta_max, dtype=DTYPE)
    O_sin_theta_E2 = torch.zeros(n_theta_max, dtype=DTYPE)
    sinTheta_E2 = torch.zeros(n_theta_max, dtype=DTYPE)
    cosn_theta_E2 = torch.zeros(n_theta_max, dtype=DTYPE)
    gauss = torch.zeros(n_theta_max, dtype=DTYPE)

    # With theta scrambling (l_scramble_theta = true, used with native SHT)
    # Northern and southern hemisphere points are interleaved:
    # - odd indices (0,2,4,...) = northern hemisphere
    # - even indices (1,3,5,...) = southern hemisphere
    for n_theta in range(n_theta_max // 2):
        # n_theta is 0-based; in Fortran it's 1-based, so Fortran n=n_theta+1
        # Fortran indices: 2*n-1, 2*n -> Python 0-based: 2*n_theta, 2*n_theta+1
        colat = theta_ord[n_theta].item()
        sin_colat = math.sin(colat)
        cos_colat = math.cos(colat)

        # Northern hemisphere (index 2*n_theta)
        idx_north = 2 * n_theta
        O_sin_theta[idx_north] = one / sin_colat
        O_sin_theta_E2[idx_north] = one / (sin_colat * sin_colat)
        sinTheta[idx_north] = sin_colat
        sinTheta_E2[idx_north] = sin_colat ** 2
        cosTheta[idx_north] = cos_colat
        cosn_theta_E2[idx_north] = cos_colat / sin_colat / sin_colat

        # Southern hemisphere (index 2*n_theta+1)
        idx_south = 2 * n_theta + 1
        O_sin_theta[idx_south] = one / sin_colat
        O_sin_theta_E2[idx_south] = one / (sin_colat * sin_colat)
        sinTheta[idx_south] = sin_colat
        sinTheta_E2[idx_south] = sin_colat ** 2
        cosTheta[idx_south] = -cos_colat  # cos changes sign in SH
        cosn_theta_E2[idx_south] = -cos_colat / sin_colat / sin_colat

        # Gauss weights in scrambled order
        # gauss(2*n-1) = tmp_gauss(n), gauss(2*n) = tmp_gauss(n_theta_max-n+1)
        # In 0-based: gauss[2*n_theta] = gauss_weights[n_theta]
        #             gauss[2*n_theta+1] = gauss_weights[n_theta_max-n_theta-1]
        gauss[idx_north] = gauss_weights[n_theta]
        gauss[idx_south] = gauss_weights[n_theta_max - n_theta - 1]

    return {
        'theta': theta_ord,
        'gauss': gauss,  # Scrambled order
        'phi': phi,
        'sinTheta': sinTheta,
        'cosTheta': cosTheta,
        'O_sin_theta': O_sin_theta,
        'O_sin_theta_E2': O_sin_theta_E2,
        'sinTheta_E2': sinTheta_E2,
        'cosn_theta_E2': cosn_theta_E2,
    }
