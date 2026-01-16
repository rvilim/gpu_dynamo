"""Induction equation RHS terms for magnetic field evolution.

Implicit (diffusion) from updateB.f90:1633-1637:
    dbdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddb - dL*or2*b)
    djdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddj + dLlambda*dj - dL*or2*aj)

For Boussinesq (lambda=1, dLlambda=0, hdif_B=1):
    dbdt_impl = opm * dL * or2 * (ddb - dL*or2*b)
    djdt_impl = opm * dL * or2 * (ddj - dL*or2*aj)

Explicit (induction) from get_td.f90:583-585:
    dbdt_exp = dLh * VxBpLM
    djdt_exp = dLh * or4 * VxBrLM
"""

import torch
from .constants import CDTYPE


def get_db_rhs_imp(
    blm: torch.Tensor,
    ddblm: torch.Tensor,
    opm: float,
    lambda_val: float,
    hdif_B_lm: torch.Tensor,
    dL: torch.Tensor,
    or2: float,
) -> torch.Tensor:
    """Compute poloidal magnetic field implicit RHS (diffusion).

    dbdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddb - dL*or2*b)

    Args:
        blm: Poloidal magnetic field coefficients, shape (lm_max,), complex
        ddblm: Second radial derivative of b, shape (lm_max,), complex
        opm: 1/Pm (inverse magnetic Prandtl number)
        lambda_val: Diffusivity profile (1.0 for Boussinesq)
        hdif_B_lm: Hyperdiffusion factor indexed by lm, shape (lm_max,)
        dL: l*(l+1) for each lm mode, shape (lm_max,)
        or2: 1/r^2 at this radial point

    Returns:
        dbdt_impl: Poloidal magnetic diffusion RHS, shape (lm_max,), complex
    """
    return opm * lambda_val * hdif_B_lm * dL * or2 * (ddblm - dL * or2 * blm)


def get_dj_rhs_imp(
    ajlm: torch.Tensor,
    dajlm: torch.Tensor,
    ddajlm: torch.Tensor,
    opm: float,
    lambda_val: float,
    dLlambda: float,
    hdif_B_lm: torch.Tensor,
    dL: torch.Tensor,
    or2: float,
) -> torch.Tensor:
    """Compute toroidal magnetic field implicit RHS (diffusion).

    djdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddj + dLlambda*dj - dL*or2*aj)

    For Boussinesq, dLlambda=0 so this simplifies to:
    djdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddj - dL*or2*aj)

    Args:
        ajlm: Toroidal magnetic field coefficients, shape (lm_max,), complex
        dajlm: First radial derivative of j, shape (lm_max,), complex
        ddajlm: Second radial derivative of j, shape (lm_max,), complex
        opm: 1/Pm (inverse magnetic Prandtl number)
        lambda_val: Diffusivity profile (1.0 for Boussinesq)
        dLlambda: Derivative of log(lambda) (0.0 for Boussinesq)
        hdif_B_lm: Hyperdiffusion factor indexed by lm, shape (lm_max,)
        dL: l*(l+1) for each lm mode, shape (lm_max,)
        or2: 1/r^2 at this radial point

    Returns:
        djdt_impl: Toroidal magnetic diffusion RHS, shape (lm_max,), complex
    """
    return opm * lambda_val * hdif_B_lm * dL * or2 * (
        ddajlm + dLlambda * dajlm - dL * or2 * ajlm
    )


def get_db_rhs_exp(
    VxBpLM: torch.Tensor,
    dLh: torch.Tensor,
) -> torch.Tensor:
    """Compute poloidal magnetic field explicit RHS (induction).

    dbdt_exp = dLh * VxBpLM

    Args:
        VxBpLM: Horizontal component of V×B in spectral space, shape (lm_max,), complex
        dLh: Horizontal Laplacian factor l*(l+1), shape (lm_max,)

    Returns:
        dbdt_exp: Poloidal induction RHS, shape (lm_max,), complex
    """
    return dLh.to(CDTYPE) * VxBpLM


def get_dj_rhs_exp(
    VxBrLM: torch.Tensor,
    dLh: torch.Tensor,
    or4: float,
) -> torch.Tensor:
    """Compute toroidal magnetic field explicit RHS (induction).

    djdt_exp = dLh * or4 * VxBrLM

    Args:
        VxBrLM: Radial component of V×B in spectral space, shape (lm_max,), complex
        dLh: Horizontal Laplacian factor l*(l+1), shape (lm_max,)
        or4: 1/r^4 at this radial point

    Returns:
        djdt_exp: Toroidal induction RHS, shape (lm_max,), complex
    """
    return dLh.to(CDTYPE) * or4 * VxBrLM
