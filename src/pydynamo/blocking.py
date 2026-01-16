"""LM indexing and blocking matching Fortran blocking.f90."""

import torch
from .constants import DTYPE
from .config import Config


def get_standard_lm_blocking(l_max: int, m_min: int, m_max: int, minc: int
                              ) -> dict:
    """
    Create standard (l,m) -> lm mapping.

    Standard ordering loops over m first, then l within each m:
    (0,0), (1,0), (2,0), ..., (l_max,0), (1,1), (2,1), ..., (l_max,1), ...

    Matches Fortran blocking.f90:get_standard_lm_blocking.

    Args:
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        m_min: Minimum spherical harmonic order (typically 0)
        minc: Basic azimuthal wavenumber

    Returns:
        Dictionary with:
        - lm2: (l,m) -> lm index, shape (l_max+1, m_max+1), -1 for invalid
        - lm2l: lm -> l, shape (lm_max,)
        - lm2m: lm -> m, shape (lm_max,)
        - lm2lmS: lm -> lm index for (l-1, m), shape (lm_max,)
        - lm2lmA: lm -> lm index for (l+1, m), shape (lm_max,)
        - lm_max: Total number of (l,m) combinations
    """
    # Initialize lm2 with -1 (invalid)
    lm2 = torch.full((l_max + 2, m_max + 2), -1, dtype=torch.int64)

    # Count total lm combinations
    lm_max = sum(l_max - m + 1 for m in range(m_min, m_max + 1, minc))

    lm2l = torch.zeros(lm_max, dtype=torch.int64)
    lm2m = torch.zeros(lm_max, dtype=torch.int64)
    lm2lmS = torch.zeros(lm_max, dtype=torch.int64)
    lm2lmA = torch.zeros(lm_max, dtype=torch.int64)

    # Build mapping: loop over m, then l
    lm = 0
    for m in range(m_min, m_max + 1, minc):
        for l in range(m, l_max + 1):
            lm2l[lm] = l
            lm2m[lm] = m
            lm2[l, m] = lm
            lm += 1

    assert lm == lm_max, f"lm count mismatch: {lm} != {lm_max}"

    # Build lm2lmS (l-1, m) and lm2lmA (l+1, m)
    for lm in range(lm_max):
        l = lm2l[lm].item()
        m = lm2m[lm].item()

        # lm2lmS: index for (l-1, m)
        if l > 0 and l > m:
            lm2lmS[lm] = lm2[l - 1, m]
        else:
            lm2lmS[lm] = lm  # Dummy (will be multiplied by zero)

        # lm2lmA: index for (l+1, m)
        if l < l_max:
            lm2lmA[lm] = lm2[l + 1, m]
        else:
            lm2lmA[lm] = -1  # Invalid

    return {
        'lm2': lm2,
        'lm2l': lm2l,
        'lm2m': lm2m,
        'lm2lmS': lm2lmS,
        'lm2lmA': lm2lmA,
        'lm_max': lm_max,
    }


def get_lm_blocking(cfg: Config) -> dict:
    """
    Get LM blocking for single-process (no MPI) case.

    For single-process, we use standard ordering.

    Args:
        cfg: Configuration object

    Returns:
        LM blocking dictionary (see get_standard_lm_blocking)
    """
    return get_standard_lm_blocking(
        l_max=cfg.grid.l_max,
        m_min=0,  # Default m_min
        m_max=cfg.grid.m_max,
        minc=cfg.grid.minc,
    )


def get_dLh(l_max: int, lm2l: torch.Tensor) -> torch.Tensor:
    """
    Compute horizontal Laplacian factors: dLh[lm] = l*(l+1).

    Matches Fortran horizontal.f90 dLh computation.

    Args:
        l_max: Maximum spherical harmonic degree
        lm2l: lm -> l mapping

    Returns:
        dLh: Horizontal Laplacian factors, shape (lm_max,)
    """
    lm_max = lm2l.shape[0]
    dLh = torch.zeros(lm_max, dtype=DTYPE)
    for lm in range(lm_max):
        l = lm2l[lm].item()
        dLh[lm] = l * (l + 1)
    return dLh


def get_dPhi(lm2m: torch.Tensor) -> torch.Tensor:
    """
    Compute phi derivative factor: dPhi[lm] = i*m.

    Matches Fortran horizontal.f90 dPhi computation.

    Args:
        lm2m: lm -> m mapping

    Returns:
        dPhi: Phi derivative factors (complex), shape (lm_max,)
    """
    lm_max = lm2m.shape[0]
    dPhi = torch.zeros(lm_max, dtype=torch.complex128)
    for lm in range(lm_max):
        m = lm2m[lm].item()
        dPhi[lm] = complex(0.0, float(m))
    return dPhi
