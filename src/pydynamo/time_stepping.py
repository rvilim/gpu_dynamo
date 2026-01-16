"""Time stepping routines.

Implements IMEX (Implicit-Explicit) time stepping for the MagIC dynamo code.

For CNAB2 (Crank-Nicolson Adams-Bashforth 2nd order):
    rhs = wimp(1)*old + wimp_lin(2)*impl + wexp(1)*expl1 + wexp(2)*expl2

where:
- old: previous timestep solution
- impl: previous implicit RHS (diffusion terms)
- expl1: current explicit RHS (advection, Coriolis, etc.)
- expl2: previous explicit RHS
- wimp(1): weight for old solution (=1 for multistep)
- wimp_lin(2): weight for implicit term (=dt*(1-alpha))
- wexp(1): weight for current explicit (=dt*(1+alpha/2))
- wexp(2): weight for previous explicit (=-dt*alpha/2)
"""

import torch
from .constants import CDTYPE


def set_imex_rhs(
    old: torch.Tensor,
    impl: torch.Tensor,
    expl1: torch.Tensor,
    expl2: torch.Tensor,
    wimp1: float,
    wimp_lin2: float,
    wexp1: float,
    wexp2: float,
) -> torch.Tensor:
    """Assemble RHS for IMEX time stepping.

    Matches Fortran set_imex_rhs in time_schemes.f90.

    Args:
        old: Previous timestep solution, shape (lm_max, n_r_max), complex
        impl: Previous implicit RHS, shape (lm_max, n_r_max), complex
        expl1: Current explicit RHS, shape (lm_max, n_r_max), complex
        expl2: Previous explicit RHS, shape (lm_max, n_r_max), complex
        wimp1: Weight for old solution (=1 for multistep)
        wimp_lin2: Weight for implicit term
        wexp1: Weight for current explicit
        wexp2: Weight for previous explicit

    Returns:
        rhs: Assembled RHS, shape (lm_max, n_r_max), complex
    """
    return wimp1 * old + wimp_lin2 * impl + wexp1 * expl1 + wexp2 * expl2
