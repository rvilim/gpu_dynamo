"""Entropy equation routines.

Matches Fortran updateS.f90 for Boussinesq case.

The entropy implicit RHS is the diffusion term treated implicitly in IMEX:
    dsdt_impl = opr * hdif_S(l) * kappa(n_r) * (
        d²s/dr² + (beta + dLtemp0 + 2/r + dLkappa) * ds/dr - l(l+1)/r² * s
    )

The entropy explicit RHS is the advection term treated explicitly:
    dsdt_exp = orho1 * (dLh*VStLM - or2*d(VSrLM)/dr - dL*or2*dentropy0*w)
"""

import torch
from .constants import CDTYPE


def get_entropy_rhs_imp(
    s: torch.Tensor,
    ds: torch.Tensor,
    dds: torch.Tensor,
    lm2l: torch.Tensor,
    opr: float,
    hdif_S: torch.Tensor,
    kappa: torch.Tensor,
    beta: torch.Tensor,
    dLtemp0: torch.Tensor,
    dLkappa: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
) -> torch.Tensor:
    """Compute entropy implicit RHS (diffusion term).

    Matches Fortran updateS.f90:get_entropy_rhs_imp for Boussinesq case
    (not l_anelastic_liquid).

    The formula:
        dsdt_impl = opr * hdif_S(l) * kappa(n_r) * (
            dds + (beta + dLtemp0 + 2*or1 + dLkappa) * ds - l(l+1)*or2 * s
        )

    Args:
        s: Entropy field, shape (lm_max, n_r_max), complex
        ds: First radial derivative of s, shape (lm_max, n_r_max), complex
        dds: Second radial derivative of s, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        opr: 1/Pr (inverse Prandtl number), scalar
        hdif_S: Hyperdiffusion factor, shape (l_max+1,), indexed by l
        kappa: Thermal diffusivity, shape (n_r_max,)
        beta: d(ln rho)/dr, shape (n_r_max,) - zero for Boussinesq
        dLtemp0: d(ln T0)/dr, shape (n_r_max,)
        dLkappa: d(ln kappa)/dr, shape (n_r_max,) - zero for constant kappa
        or1: 1/r, shape (n_r_max,)
        or2: 1/r², shape (n_r_max,)

    Returns:
        dsdt_impl: Implicit RHS, shape (lm_max, n_r_max), complex
    """
    lm_max, n_r_max = s.shape

    # Compute coefficient: beta + dLtemp0 + 2/r + dLkappa
    # Shape: (n_r_max,)
    coeff = beta + dLtemp0 + 2.0 * or1 + dLkappa

    # Compute l*(l+1) for each lm mode
    # Shape: (lm_max,)
    l = lm2l.float()
    dL = l * (l + 1)

    # Compute dsdt_impl using broadcasting:
    # - dds has shape (lm_max, n_r_max)
    # - coeff has shape (n_r_max,) -> broadcasts to (1, n_r_max)
    # - ds has shape (lm_max, n_r_max)
    # - dL has shape (lm_max,) -> needs unsqueeze to (lm_max, 1)
    # - or2 has shape (n_r_max,) -> broadcasts to (1, n_r_max)
    # - s has shape (lm_max, n_r_max)

    # hdif_S is indexed by l, so we need hdif_S[l] for each lm
    # Shape: (lm_max,)
    hdif_S_lm = hdif_S[lm2l]

    # Compute the Laplacian term: dds + coeff * ds - dL * or2 * s
    # All terms should broadcast to (lm_max, n_r_max)
    laplacian = (
        dds
        + coeff.unsqueeze(0) * ds
        - dL.unsqueeze(1) * or2.unsqueeze(0) * s
    )

    # Apply prefactors: opr * hdif_S(l) * kappa(n_r)
    # hdif_S_lm has shape (lm_max,) -> (lm_max, 1)
    # kappa has shape (n_r_max,) -> (1, n_r_max)
    dsdt_impl = (
        opr
        * hdif_S_lm.unsqueeze(1)
        * kappa.unsqueeze(0)
        * laplacian
    )

    return dsdt_impl


def get_entropy_rhs_exp(
    VStLM: torch.Tensor,
    dVSrLM_dr: torch.Tensor,
    w: torch.Tensor,
    lm2l: torch.Tensor,
    dLh: torch.Tensor,
    orho1: torch.Tensor,
    or2: torch.Tensor,
    dentropy0: torch.Tensor,
) -> torch.Tensor:
    """Compute entropy explicit RHS (advection term).

    Matches Fortran finish_exp_entropy in updateS.f90 for Boussinesq case.

    The formula:
        dsdt_exp = orho1 * (dLh*VStLM - or2*d(VSrLM)/dr - dL*or2*dentropy0*w)

    Args:
        VStLM: Theta advection term in spectral space, shape (lm_max, n_r_max), complex
        dVSrLM_dr: Radial derivative of VSrLM, shape (lm_max, n_r_max), complex
        w: Poloidal velocity potential, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        dLh: Horizontal Laplacian factor l*(l+1), shape (lm_max,)
        orho1: 1/rho, shape (n_r_max,) - equals 1 for Boussinesq
        or2: 1/r², shape (n_r_max,)
        dentropy0: Background entropy gradient, shape (n_r_max,)

    Returns:
        dsdt_exp: Explicit RHS, shape (lm_max, n_r_max), complex
    """
    # Compute l*(l+1) for each lm mode
    # Shape: (lm_max,)
    l = lm2l.float()
    dL = l * (l + 1)

    # Compute each term with proper broadcasting:
    # - dLh has shape (lm_max,) -> needs unsqueeze to (lm_max, 1)
    # - VStLM has shape (lm_max, n_r_max)
    # - or2 has shape (n_r_max,) -> broadcasts to (1, n_r_max)
    # - dVSrLM_dr has shape (lm_max, n_r_max)
    # - dL has shape (lm_max,) -> needs unsqueeze to (lm_max, 1)
    # - dentropy0 has shape (n_r_max,) -> broadcasts to (1, n_r_max)
    # - w has shape (lm_max, n_r_max)
    # - orho1 has shape (n_r_max,) -> broadcasts to (1, n_r_max)

    # Term 1: dLh * VStLM (horizontal divergence)
    term1 = dLh.unsqueeze(1) * VStLM

    # Term 2: -or2 * d(VSrLM)/dr
    term2 = -or2.unsqueeze(0) * dVSrLM_dr

    # Term 3: -dL * or2 * dentropy0 * w (background entropy advection)
    term3 = -dL.unsqueeze(1) * or2.unsqueeze(0) * dentropy0.unsqueeze(0) * w

    # Combine and apply orho1 prefactor
    dsdt_exp = orho1.unsqueeze(0) * (term1 + term2 + term3)

    return dsdt_exp
