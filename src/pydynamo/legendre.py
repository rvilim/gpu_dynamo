"""Legendre polynomial computation matching Fortran plms.f90.

Implements fully normalized (norm=2) associated Legendre polynomials P_l^m
and their theta derivatives, following the exact algorithm from MagIC.
"""

import math
import torch
from .constants import DTYPE, pi, one, two


def plm_theta(
    theta: float,
    l_max: int,
    m_min: int,
    m_max: int,
    minc: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute associated Legendre polynomials at a single theta value.

    Matches Fortran plms_theta.f90:plm_theta with norm=2 (fully normalized).

    Args:
        theta: Colatitude angle in radians
        l_max: Maximum spherical harmonic degree
        m_min: Minimum order (usually 0)
        m_max: Maximum order
        minc: Order increment (basic wave number)

    Returns:
        plma: P_l^m values for all (l,m) pairs, shape (lm_max,)
        dtheta_plma: sin(theta) * d/dtheta P_l^m values, shape (lm_max,)

    Notes:
        Storage is with m first: for each m in [m_min, m_max, minc],
        store l values from m to l_max.

        Normalization (norm=2): includes factor 1/sqrt(4*pi) so that
        the surface integral of any Y_l^m squared equals 1.
    """
    # Normalization factor for norm=2
    osq4pi = 1.0 / math.sqrt(4.0 * math.pi)
    dnorm = osq4pi
    sq2 = math.sqrt(2.0)

    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)

    # Count total number of (l,m) pairs
    lm_max = 0
    for m in range(int(m_min), int(m_max) + 1, int(minc)):
        lm_max += int(l_max) - m + 1

    plma = torch.zeros(lm_max, dtype=DTYPE)
    dtheta_plma = torch.zeros(lm_max, dtype=DTYPE)

    # Calculate plms with recurrence relation
    pos = 0
    for m in range(int(m_min), int(m_max) + 1, int(minc)):
        # Starting value for P_m^m
        # fac = (2m-1)!! / (2m)!! = 1 * 3 * 5 * ... * (2m-1) / (2 * 4 * ... * 2m)
        fac = 1.0
        for j in range(3, 2*m + 2, 2):
            fac = fac * float(j) / float(j - 1)

        plm = math.sqrt(fac)
        if sin_theta != 0.0:
            plm = plm * (sin_theta ** m)
        elif m != 0:
            plm = 0.0

        # Store P_m^m (l=m)
        l = m
        # norm=2: dnorm is constant osq4pi
        plma[pos] = dnorm * plm

        plm1 = 0.0

        # P_l^m for l > m using recurrence
        for l in range(m + 1, int(l_max) + 1):
            plm2 = plm1
            plm1 = plm
            plm = (cos_theta * math.sqrt(float((2*l-1)*(2*l+1)) / float((l-m)*(l+m))) * plm1 -
                   math.sqrt(float((2*l+1)*(l+m-1)*(l-m-1)) / float((2*l-3)*(l-m)*(l+m))) * plm2)

            pos += 1
            plma[pos] = dnorm * plm

        # Additional P_{l_max+1}^m for theta derivative calculation
        # Store temporarily in dtheta_plma[pos]
        l = int(l_max) + 1
        plm2 = plm1
        plm1 = plm
        plm = (cos_theta * math.sqrt(float((2*l-1)*(2*l+1)) / float((l-m)*(l+m))) * plm1 -
               math.sqrt(float((2*l+1)*(l+m-1)*(l-m-1)) / float((2*l-3)*(l-m)*(l+m))) * plm2)
        dtheta_plma[pos] = dnorm * plm

        pos += 1

    # Now compute sin(theta) * theta derivative using recurrence
    # Uses P_{l+1}^m and P_{l-1}^m
    pos = 0
    for m in range(int(m_min), int(m_max) + 1, int(minc)):
        # l=m contribution
        l = m
        if m < int(l_max):
            # Use plma[pos+1] = P_{m+1}^m
            dtheta_plma[pos] = l / math.sqrt(float(2*l+3)) * plma[pos + 1]
        else:
            # Use stored P_{l_max+1}^m in dtheta_plma[pos]
            dtheta_plma[pos] = l / math.sqrt(float(2*l+3)) * dtheta_plma[pos]

        # l > m, l < l_max contribution
        for l in range(m + 1, int(l_max)):
            pos += 1
            # norm=2 formula
            dtheta_plma[pos] = (
                l * math.sqrt(float((l+m+1)*(l-m+1)) / float((2*l+1)*(2*l+3))) * plma[pos + 1] -
                (l + 1) * math.sqrt(float((l+m)*(l-m)) / float((2*l-1)*(2*l+1))) * plma[pos - 1]
            )

        # l=l_max contribution (if m < l_max)
        if m < int(l_max):
            l = int(l_max)
            pos += 1
            # Use dtheta_plma[pos] which has P_{l_max+1}^m stored
            dtheta_plma[pos] = (
                l * math.sqrt(float((l+m+1)*(l-m+1)) / float((2*l+1)*(2*l+3))) * dtheta_plma[pos] -
                (l + 1) * math.sqrt(float((l+m)*(l-m)) / float((2*l-1)*(2*l+1))) * plma[pos - 1]
            )

        pos += 1

    return plma, dtheta_plma


def compute_plm_arrays(
    theta_ord: torch.Tensor,
    gauss: torch.Tensor,
    l_max: int,
    m_min: int,
    m_max: int,
    minc: int,
    lm_max: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute full Plm arrays for all northern hemisphere theta points.

    Matches Fortran shtransforms.f90:initialize_transforms.

    Args:
        theta_ord: Colatitude values in radians from gauleg, shape (n_theta_max,)
                   First half are northern hemisphere (near pole 0), second half southern.
        gauss: Gauss-Legendre weights from gauleg (non-scrambled), shape (n_theta_max,)
        l_max: Maximum spherical harmonic degree
        m_min: Minimum order
        m_max: Maximum order
        minc: Order increment
        lm_max: Total number of (l,m) pairs

    Returns:
        Plm: Legendre polynomials, shape (lm_max, n_theta_max/2)
        dPlm: Theta derivatives, shape (lm_max, n_theta_max/2)
        wPlm: Weighted Plm for inverse transform, shape (lm_max, n_theta_max/2)
        wdPlm: Weighted dPlm, shape (lm_max, n_theta_max/2)

    Notes:
        Fortran uses the raw gauleg output (non-scrambled) for Plm computation.
        The first n_theta_max/2 theta values from gauleg are the northern hemisphere.
    """
    n_theta_max = theta_ord.shape[0]
    n_theta_half = n_theta_max // 2

    Plm = torch.zeros((lm_max, n_theta_half), dtype=DTYPE)
    dPlm = torch.zeros((lm_max, n_theta_half), dtype=DTYPE)
    wPlm = torch.zeros((lm_max, n_theta_half), dtype=DTYPE)
    wdPlm = torch.zeros((lm_max, n_theta_half), dtype=DTYPE)

    for n_theta in range(n_theta_half):
        # Use the raw theta values from gauleg (before scrambling)
        # In Fortran, the loop is over n_theta=1,n_theta_max/2 with colat=theta_ord(n_theta)
        colat = theta_ord[n_theta].item()

        plma, dtheta_plma = plm_theta(colat, l_max, m_min, m_max, minc)

        Plm[:, n_theta] = plma
        dPlm[:, n_theta] = dtheta_plma
        wPlm[:, n_theta] = two * math.pi * gauss[n_theta] * plma
        wdPlm[:, n_theta] = two * math.pi * gauss[n_theta] * dtheta_plma

    return Plm, dPlm, wPlm, wdPlm
