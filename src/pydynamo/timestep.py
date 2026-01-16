"""Full time step integration for MagIC dynamo simulation.

This module provides the high-level time stepping logic that orchestrates
a complete time step in SINGLEMAT mode. The time step consists of:

1. Toroidal velocity (Z) update
2. WPS coupled update (W, P, S together)
3. Magnetic field (B, AJ) update

Each update follows the IMEX (Implicit-Explicit) pattern:
1. Assemble RHS from old/impl/expl using CNAB2 weights
2. Apply boundary conditions
3. Solve implicit system
4. Compute implicit RHS for next timestep
"""

import torch
from typing import NamedTuple

from .constants import CDTYPE, DTYPE
from .time_stepping import set_imex_rhs
from .solve import (
    solve_toroidal,
    solve_wps,
    solve_magnetic,
    apply_wps_boundary_conditions,
    apply_ps0_boundary_conditions,
    apply_magnetic_boundary_conditions,
)


class TimeSchemeWeights(NamedTuple):
    """CNAB2 time scheme weights."""
    wimp1: float       # Weight for old solution (=1)
    wimp_lin1: float   # Weight for implicit operator in matrix (alpha*dt)
    wimp_lin2: float   # Weight for previous implicit RHS ((1-alpha)*dt)
    wexp1: float       # Weight for current explicit (1.5*dt for constant dt)
    wexp2: float       # Weight for previous explicit (-0.5*dt for constant dt)


class FieldState(NamedTuple):
    """State arrays for a single field."""
    current: torch.Tensor  # Current field values, shape (lm_max, n_r_max)
    impl: torch.Tensor     # Previous implicit RHS
    expl: torch.Tensor     # Current explicit RHS
    expl_old: torch.Tensor # Previous explicit RHS


def compute_cnab2_weights(alpha: float, dt: float) -> TimeSchemeWeights:
    """Compute CNAB2 time scheme weights.

    For constant timestep dt with implicit weight alpha:
    - wimp1 = 1 (old solution)
    - wimp_lin1 = alpha * dt (implicit operator weight)
    - wimp_lin2 = (1-alpha) * dt (previous implicit RHS)
    - wexp1 = (1 + alpha/2) * dt = 1.5*dt for alpha=0.5
    - wexp2 = -alpha/2 * dt = -0.5*dt for alpha=0.5

    Args:
        alpha: Implicit weight parameter (0.5 for CN, 0.6 for MagIC default)
        dt: Time step size

    Returns:
        TimeSchemeWeights with all CNAB2 weights
    """
    # Note: These formulas match MagIC's multistep_schemes.f90
    # For constant dt, the AB2 extrapolation gives:
    #   wexp1 = (1 + 0.5*dt/dt_old) * dt = 1.5*dt
    #   wexp2 = -0.5*dt^2/dt_old = -0.5*dt
    return TimeSchemeWeights(
        wimp1=1.0,
        wimp_lin1=alpha * dt,
        wimp_lin2=(1.0 - alpha) * dt,
        wexp1=1.5 * dt,  # For constant dt
        wexp2=-0.5 * dt,  # For constant dt
    )


def update_toroidal(
    z: torch.Tensor,
    z_impl: torch.Tensor,
    z_expl: torch.Tensor,
    z_expl_old: torch.Tensor,
    zMat: torch.Tensor,
    weights: TimeSchemeWeights,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update toroidal velocity field.

    Args:
        z: Current toroidal velocity, shape (lm_max, n_r_max)
        z_impl: Previous implicit RHS (diffusion)
        z_expl: Current explicit RHS (advection + Coriolis)
        z_expl_old: Previous explicit RHS
        zMat: Toroidal matrices for each l, shape (n_l, n_r_max, n_r_max)
        weights: CNAB2 time scheme weights
        lm2l: Mapping from lm index to l degree
        l_values: l values for which matrices are provided

    Returns:
        z_new: Updated toroidal velocity
        rhs: Assembled RHS (for debugging)
    """
    # 1. Assemble RHS
    rhs = set_imex_rhs(
        z, z_impl, z_expl, z_expl_old,
        weights.wimp1, weights.wimp_lin2, weights.wexp1, weights.wexp2
    )

    # 2. Apply boundary conditions (z=0 at boundaries)
    n_r_max = z.shape[1]
    rhs[:, 0] = 0.0
    rhs[:, n_r_max - 1] = 0.0

    # 3. Solve
    z_new = solve_toroidal(zMat, rhs, lm2l, l_values)

    return z_new, rhs


def update_wps(
    w: torch.Tensor,
    p: torch.Tensor,
    s: torch.Tensor,
    w_impl: torch.Tensor,
    p_impl: torch.Tensor,
    s_impl: torch.Tensor,
    w_expl: torch.Tensor,
    p_expl: torch.Tensor,
    s_expl: torch.Tensor,
    w_expl_old: torch.Tensor,
    p_expl_old: torch.Tensor,
    s_expl_old: torch.Tensor,
    wpsMat: torch.Tensor,
    ps0Mat: torch.Tensor,
    weights: TimeSchemeWeights,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
    tops: torch.Tensor = None,
    bots: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Update coupled WPS (poloidal-pressure-entropy) system.

    Args:
        w, p, s: Current field values, shape (lm_max, n_r_max)
        *_impl: Previous implicit RHS for each field
        *_expl: Current explicit RHS for each field
        *_expl_old: Previous explicit RHS for each field
        wpsMat: WPS matrices for each l, shape (n_l, 3*n_r_max, 3*n_r_max)
        ps0Mat: PS matrix for l=0, shape (2*n_r_max, 2*n_r_max)
        weights: CNAB2 time scheme weights
        lm2l: Mapping from lm index to l degree
        l_values: l values for which matrices are provided
        tops: Entropy BC at CMB (default zeros)
        bots: Entropy BC at ICB (default zeros)

    Returns:
        w_new, p_new, s_new: Updated field values
    """
    # 1. Assemble RHS for each field
    rhs_w = set_imex_rhs(
        w, w_impl, w_expl, w_expl_old,
        weights.wimp1, weights.wimp_lin2, weights.wexp1, weights.wexp2
    )
    rhs_p = set_imex_rhs(
        p, p_impl, p_expl, p_expl_old,
        weights.wimp1, weights.wimp_lin2, weights.wexp1, weights.wexp2
    )
    rhs_s = set_imex_rhs(
        s, s_impl, s_expl, s_expl_old,
        weights.wimp1, weights.wimp_lin2, weights.wexp1, weights.wexp2
    )

    # 2. Apply boundary conditions
    rhs_w, rhs_p, rhs_s = apply_wps_boundary_conditions(
        rhs_w, rhs_p, rhs_s, tops, bots
    )

    # 3. Solve
    w_new, p_new, s_new = solve_wps(
        wpsMat, rhs_w, rhs_p, rhs_s, lm2l, l_values, ps0Mat
    )

    return w_new, p_new, s_new


def update_magnetic(
    b: torch.Tensor,
    aj: torch.Tensor,
    b_impl: torch.Tensor,
    aj_impl: torch.Tensor,
    b_expl: torch.Tensor,
    aj_expl: torch.Tensor,
    b_expl_old: torch.Tensor,
    aj_expl_old: torch.Tensor,
    bMat: torch.Tensor,
    jMat: torch.Tensor,
    weights: TimeSchemeWeights,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update magnetic field.

    Args:
        b, aj: Current magnetic field values, shape (lm_max, n_r_max)
        *_impl: Previous implicit RHS
        *_expl: Current explicit RHS (induction)
        *_expl_old: Previous explicit RHS
        bMat: Poloidal magnetic matrices, shape (n_l, n_r_max, n_r_max)
        jMat: Toroidal magnetic matrices, shape (n_l, n_r_max, n_r_max)
        weights: CNAB2 time scheme weights
        lm2l: Mapping from lm index to l degree
        l_values: l values for which matrices are provided

    Returns:
        b_new, aj_new: Updated magnetic field values
    """
    # 1. Assemble RHS
    rhs_b = set_imex_rhs(
        b, b_impl, b_expl, b_expl_old,
        weights.wimp1, weights.wimp_lin2, weights.wexp1, weights.wexp2
    )
    rhs_aj = set_imex_rhs(
        aj, aj_impl, aj_expl, aj_expl_old,
        weights.wimp1, weights.wimp_lin2, weights.wexp1, weights.wexp2
    )

    # 2. Apply boundary conditions (insulating: aj=0, b potential field)
    rhs_b, rhs_aj = apply_magnetic_boundary_conditions(rhs_b, rhs_aj)

    # 3. Solve
    b_new, aj_new = solve_magnetic(bMat, jMat, rhs_b, rhs_aj, lm2l, l_values)

    return b_new, aj_new


def do_single_timestep(
    # Current fields
    z: torch.Tensor,
    w: torch.Tensor,
    p: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    aj: torch.Tensor,
    # Implicit RHS from previous step
    z_impl: torch.Tensor,
    w_impl: torch.Tensor,
    p_impl: torch.Tensor,
    s_impl: torch.Tensor,
    b_impl: torch.Tensor,
    aj_impl: torch.Tensor,
    # Explicit RHS (current and previous)
    z_expl: torch.Tensor,
    w_expl: torch.Tensor,
    p_expl: torch.Tensor,
    s_expl: torch.Tensor,
    b_expl: torch.Tensor,
    aj_expl: torch.Tensor,
    z_expl_old: torch.Tensor,
    w_expl_old: torch.Tensor,
    p_expl_old: torch.Tensor,
    s_expl_old: torch.Tensor,
    b_expl_old: torch.Tensor,
    aj_expl_old: torch.Tensor,
    # Matrices
    zMat: torch.Tensor,
    wpsMat: torch.Tensor,
    ps0Mat: torch.Tensor,
    bMat: torch.Tensor,
    jMat: torch.Tensor,
    # Indexing
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
    # Time scheme
    weights: TimeSchemeWeights,
    # Boundary conditions
    tops: torch.Tensor = None,
    bots: torch.Tensor = None,
) -> dict:
    """Execute a single time step in SINGLEMAT mode.

    Order of operations (matching Fortran LMLoop):
    1. Update toroidal velocity (Z)
    2. Update WPS coupled system (W, P, S)
    3. Update magnetic field (B, AJ)

    Args:
        z, w, p, s, b, aj: Current field values
        *_impl: Previous implicit RHS
        *_expl: Current explicit RHS
        *_expl_old: Previous explicit RHS
        zMat: Toroidal matrices
        wpsMat: WPS coupled matrices
        ps0Mat: PS matrix for l=0
        bMat, jMat: Magnetic matrices
        lm2l: lm to l mapping
        l_values: l values for matrices
        weights: CNAB2 weights
        tops, bots: Entropy boundary conditions

    Returns:
        Dictionary with updated fields:
        {
            'z', 'w', 'p', 's', 'b', 'aj': Updated field values
        }
    """
    # 1. Update toroidal velocity
    z_new, _ = update_toroidal(
        z, z_impl, z_expl, z_expl_old,
        zMat, weights, lm2l, l_values
    )

    # 2. Update WPS coupled system
    w_new, p_new, s_new = update_wps(
        w, p, s,
        w_impl, p_impl, s_impl,
        w_expl, p_expl, s_expl,
        w_expl_old, p_expl_old, s_expl_old,
        wpsMat, ps0Mat, weights,
        lm2l, l_values, tops, bots
    )

    # 3. Update magnetic field
    b_new, aj_new = update_magnetic(
        b, aj, b_impl, aj_impl,
        b_expl, aj_expl, b_expl_old, aj_expl_old,
        bMat, jMat, weights, lm2l, l_values
    )

    return {
        'z': z_new,
        'w': w_new,
        'p': p_new,
        's': s_new,
        'b': b_new,
        'aj': aj_new,
    }
