"""Coriolis force routines.

Implements Coriolis terms for the momentum equation in a rotating spherical shell.

The Coriolis force in spectral space involves coupling between different (l,m) modes
via the dTheta operators. These arise from the theta-derivatives of spherical harmonics.

Key functions:
- compute_clm: Coupling coefficient sqrt((l+m)(l-m)/((2l-1)(2l+1)))
- compute_dtheta_operators: Precompute dTheta2S/A, dTheta3S/A, dTheta4S/A
- compute_pol_coriolis: Poloidal Coriolis term
- compute_tor_coriolis: Toroidal Coriolis term
"""

import torch
import math
from .constants import DTYPE, CDTYPE


def compute_clm(l_max: int) -> torch.Tensor:
    """Compute coupling coefficient clm(l,m).

    clm(l,m) = sqrt( (l+m)*(l-m) / ((2*l-1)*(2*l+1)) )

    This coefficient appears in the recurrence relations for associated
    Legendre polynomials and their derivatives.

    Args:
        l_max: Maximum spherical harmonic degree

    Returns:
        clm: Coupling coefficients, shape (l_max+2, l_max+2), real
    """
    clm = torch.zeros((l_max + 2, l_max + 2), dtype=DTYPE)

    for m in range(l_max + 2):
        for l in range(m, l_max + 2):
            if l > 0:  # Avoid division by zero when l=0
                numerator = (l + m) * (l - m)
                denominator = (2*l - 1) * (2*l + 1)
                if denominator > 0:
                    clm[l, m] = math.sqrt(numerator / denominator)

    return clm


def compute_dtheta_operators(
    lm2l: torch.Tensor,
    lm2m: torch.Tensor,
    l_max: int,
) -> dict:
    """Compute dTheta operators for Coriolis coupling.

    From horizontal.f90:217-228:
        dTheta2S[lm] = (l-1) * clm(l,m)
        dTheta2A[lm] = (l+2) * clm(l+1,m)
        dTheta3S[lm] = (l-1)*(l+1) * clm(l,m)
        dTheta3A[lm] = l*(l+2) * clm(l+1,m)
        dTheta4S[lm] = (l+1)*clm(l,m) * (l-1)*l
        dTheta4A[lm] = l*clm(l+1,m) * (l+1)*(l+2)

    The S (symmetric) operators couple to mode (l-1, m).
    The A (antisymmetric) operators couple to mode (l+1, m).

    Args:
        lm2l: Mapping from lm index to l degree, shape (lm_max,)
        lm2m: Mapping from lm index to m order, shape (lm_max,)
        l_max: Maximum spherical harmonic degree

    Returns:
        dict with keys: dTheta2S, dTheta2A, dTheta3S, dTheta3A, dTheta4S, dTheta4A
        Each tensor has shape (lm_max,), real
    """
    lm_max = len(lm2l)
    clm = compute_clm(l_max)

    dTheta2S = torch.zeros(lm_max, dtype=DTYPE)
    dTheta2A = torch.zeros(lm_max, dtype=DTYPE)
    dTheta3S = torch.zeros(lm_max, dtype=DTYPE)
    dTheta3A = torch.zeros(lm_max, dtype=DTYPE)
    dTheta4S = torch.zeros(lm_max, dtype=DTYPE)
    dTheta4A = torch.zeros(lm_max, dtype=DTYPE)

    for lm in range(lm_max):
        l = lm2l[lm].item()
        m = lm2m[lm].item()

        # clm(l,m) and clm(l+1,m)
        clm_l = clm[l, m]
        clm_l1 = clm[l + 1, m] if l + 1 < l_max + 2 else 0.0

        dTheta2S[lm] = (l - 1) * clm_l
        dTheta2A[lm] = (l + 2) * clm_l1
        dTheta3S[lm] = (l - 1) * (l + 1) * clm_l
        dTheta3A[lm] = l * (l + 2) * clm_l1
        dTheta4S[lm] = (l + 1) * clm_l * (l - 1) * l
        dTheta4A[lm] = l * clm_l1 * (l + 1) * (l + 2)

    return {
        'dTheta2S': dTheta2S,
        'dTheta2A': dTheta2A,
        'dTheta3S': dTheta3S,
        'dTheta3A': dTheta3A,
        'dTheta4S': dTheta4S,
        'dTheta4A': dTheta4A,
    }


def compute_pol_coriolis(
    dWlm: torch.Tensor,
    Zlm: torch.Tensor,
    dPhi: torch.Tensor,
    dTheta2S: torch.Tensor,
    dTheta2A: torch.Tensor,
    lm2lmS: torch.Tensor,
    lm2lmA: torch.Tensor,
    or1: float,
    CorFac: float,
) -> torch.Tensor:
    """Compute poloidal Coriolis term.

    CorPol = 2*CorFac*or1 * (dPhi*dw + dTheta2A*z(lmA) - dTheta2S*z(lmS))

    This is the Coriolis contribution to the poloidal (radial/theta) velocity.

    Args:
        dWlm: Radial derivative of poloidal velocity, shape (lm_max,), complex
        Zlm: Toroidal velocity potential, shape (lm_max,), complex
        dPhi: Azimuthal derivative operator (i*m), shape (lm_max,), complex
        dTheta2S: Symmetric coupling operator, shape (lm_max,), real
        dTheta2A: Antisymmetric coupling operator, shape (lm_max,), real
        lm2lmS: Index mapping to (l-1,m) mode, shape (lm_max,), int (1-indexed!)
        lm2lmA: Index mapping to (l+1,m) mode, shape (lm_max,), int (1-indexed!)
        or1: Inverse radius 1/r, scalar
        CorFac: Coriolis factor = 1/Ek (Ekman number), scalar

    Returns:
        CorPol: Poloidal Coriolis term, shape (lm_max,), complex
    """
    lm_max = len(dWlm)
    CorPol = torch.zeros(lm_max, dtype=CDTYPE)

    # l=0 mode (lm=0 in Python, lm=1 in Fortran)
    # Note: Python 0-indexed, Fortran 1-indexed
    lm = 0
    lmA = lm2lmA[lm].item() - 1  # Convert to 0-indexed
    if lmA >= 0:
        CorPol[lm] = 2.0 * CorFac * or1 * dTheta2A[lm] * Zlm[lmA]

    # General case lm >= 1
    for lm in range(1, lm_max):
        lmS = lm2lmS[lm].item() - 1  # Convert to 0-indexed
        lmA = lm2lmA[lm].item() - 1  # Convert to 0-indexed

        if lmA >= 0:
            # l < l_max: has both S and A terms
            CorPol[lm] = 2.0 * CorFac * or1 * (
                dPhi[lm] * dWlm[lm] +
                dTheta2A[lm] * Zlm[lmA] -
                dTheta2S[lm] * Zlm[lmS]
            )
        else:
            # l = l_max: only S term
            CorPol[lm] = 2.0 * CorFac * or1 * (
                dPhi[lm] * dWlm[lm] -
                dTheta2S[lm] * Zlm[lmS]
            )

    return CorPol


def compute_tor_coriolis(
    Wlm: torch.Tensor,
    dWlm: torch.Tensor,
    Zlm: torch.Tensor,
    dPhi: torch.Tensor,
    dTheta3S: torch.Tensor,
    dTheta3A: torch.Tensor,
    dTheta4S: torch.Tensor,
    dTheta4A: torch.Tensor,
    lm2lmS: torch.Tensor,
    lm2lmA: torch.Tensor,
    or1: float,
    or2: float,
    CorFac: float,
) -> torch.Tensor:
    """Compute toroidal Coriolis term.

    CorTor = 2*CorFac*or2 * (
        dPhi*z + dTheta3A*dw(lmA) + or1*dTheta4A*w(lmA) +
        dTheta3S*dw(lmS) - or1*dTheta4S*w(lmS)
    )

    This is the Coriolis contribution to the toroidal (azimuthal) velocity.

    Args:
        Wlm: Poloidal velocity potential, shape (lm_max,), complex
        dWlm: Radial derivative of poloidal velocity, shape (lm_max,), complex
        Zlm: Toroidal velocity potential, shape (lm_max,), complex
        dPhi: Azimuthal derivative operator (i*m), shape (lm_max,), complex
        dTheta3S: Symmetric coupling operator, shape (lm_max,), real
        dTheta3A: Antisymmetric coupling operator, shape (lm_max,), real
        dTheta4S: Symmetric coupling operator, shape (lm_max,), real
        dTheta4A: Antisymmetric coupling operator, shape (lm_max,), real
        lm2lmS: Index mapping to (l-1,m) mode, shape (lm_max,), int (1-indexed!)
        lm2lmA: Index mapping to (l+1,m) mode, shape (lm_max,), int (1-indexed!)
        or1: Inverse radius 1/r, scalar
        or2: Inverse radius squared 1/r², scalar
        CorFac: Coriolis factor = 1/Ek, scalar

    Returns:
        CorTor: Toroidal Coriolis term, shape (lm_max,), complex
    """
    lm_max = len(Zlm)
    CorTor = torch.zeros(lm_max, dtype=CDTYPE)

    # l=0 mode (lm=0 in Python)
    lm = 0
    lmA = lm2lmA[lm].item() - 1  # Convert to 0-indexed
    if lmA >= 0:
        CorTor[lm] = 2.0 * CorFac * or2 * (
            dTheta3A[lm] * dWlm[lmA] +
            or1 * dTheta4A[lm] * Wlm[lmA]
        )

    # General case lm >= 1
    for lm in range(1, lm_max):
        lmS = lm2lmS[lm].item() - 1  # Convert to 0-indexed
        lmA = lm2lmA[lm].item() - 1  # Convert to 0-indexed

        if lmA >= 0:
            # l < l_max: has both S and A terms
            CorTor[lm] = 2.0 * CorFac * or2 * (
                dPhi[lm] * Zlm[lm] +
                dTheta3A[lm] * dWlm[lmA] +
                or1 * dTheta4A[lm] * Wlm[lmA] +
                dTheta3S[lm] * dWlm[lmS] -
                or1 * dTheta4S[lm] * Wlm[lmS]
            )
        else:
            # l = l_max: only S terms
            CorTor[lm] = 2.0 * CorFac * or2 * (
                dPhi[lm] * Zlm[lm] +
                dTheta3S[lm] * dWlm[lmS] -
                or1 * dTheta4S[lm] * Wlm[lmS]
            )

    return CorTor


def compute_pressure_coriolis(
    Wlm: torch.Tensor,
    dWlm: torch.Tensor,
    Zlm: torch.Tensor,
    dPhi: torch.Tensor,
    dLh: torch.Tensor,
    dTheta3S: torch.Tensor,
    dTheta3A: torch.Tensor,
    lm2lmS: torch.Tensor,
    lm2lmA: torch.Tensor,
    or1: float,
    or2: float,
    CorFac: float,
) -> torch.Tensor:
    """Compute pressure Coriolis term.

    From get_td.f90:get_dpdt Coriolis contribution:
        CorPol_loc = 2*CorFac*or2 * (
            -dPhi * (dw + or1*dLh*w)
            + dTheta3A * z(lmA)
            + dTheta3S * z(lmS)
        )

    This is the Coriolis contribution to the pressure equation.

    Args:
        Wlm: Poloidal velocity potential, shape (lm_max,), complex
        dWlm: Radial derivative of poloidal velocity, shape (lm_max,), complex
        Zlm: Toroidal velocity potential, shape (lm_max,), complex
        dPhi: Azimuthal derivative operator (i*m), shape (lm_max,), complex
        dLh: Horizontal Laplacian l*(l+1), shape (lm_max,), real
        dTheta3S: Symmetric coupling operator, shape (lm_max,), real
        dTheta3A: Antisymmetric coupling operator, shape (lm_max,), real
        lm2lmS: Index mapping to (l-1,m) mode, shape (lm_max,), int (1-indexed!)
        lm2lmA: Index mapping to (l+1,m) mode, shape (lm_max,), int (1-indexed!)
        or1: Inverse radius 1/r, scalar
        or2: Inverse radius squared 1/r², scalar
        CorFac: Coriolis factor = 1/Ek, scalar

    Returns:
        CorPressure: Pressure Coriolis term, shape (lm_max,), complex
    """
    lm_max = len(Wlm)
    CorPressure = torch.zeros(lm_max, dtype=CDTYPE)

    # l=0 mode (lm=0 in Python)
    lm = 0
    lmA = lm2lmA[lm].item() - 1  # Convert to 0-indexed
    if lmA >= 0:
        # For l=0, dPhi=0, dLh=0, so only theta terms contribute
        CorPressure[lm] = 2.0 * CorFac * or2 * (
            dTheta3A[lm] * Zlm[lmA]
        )

    # General case lm >= 1
    for lm in range(1, lm_max):
        lmS = lm2lmS[lm].item() - 1  # Convert to 0-indexed
        lmA = lm2lmA[lm].item() - 1  # Convert to 0-indexed

        # Common term: -dPhi * (dw + or1*dLh*w)
        phi_term = -dPhi[lm] * (dWlm[lm] + or1 * dLh[lm] * Wlm[lm])

        if lmA >= 0:
            # l < l_max: has both S and A terms
            CorPressure[lm] = 2.0 * CorFac * or2 * (
                phi_term +
                dTheta3A[lm] * Zlm[lmA] +
                dTheta3S[lm] * Zlm[lmS]
            )
        else:
            # l = l_max: only S term
            CorPressure[lm] = 2.0 * CorFac * or2 * (
                phi_term +
                dTheta3S[lm] * Zlm[lmS]
            )

    return CorPressure
