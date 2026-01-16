"""Momentum equation routines.

Matches Fortran updateZ.f90 and updateWP.f90 for Boussinesq case.

Toroidal Implicit RHS (updateZ.f90):
    Dif_Z = hdif_V(l) * dL * or2 * visc * (
        ddz + (dLvisc - beta) * dz
        - (dLvisc*beta + 2*dLvisc*or1 + dL*or2 + dbeta + 2*beta*or1) * z
    )

Poloidal Implicit RHS (updateWP.f90):
    Diffusion:
        Dif = hdif_V(l) * dL * or2 * visc * (
            ddw + (2*dLvisc - beta/3) * dw
            - (dL*or2 + 4/3*(dbeta + dLvisc*beta + (3*dLvisc + beta)*or1)) * w
        )
    Pressure:
        Pre = -dp + beta * p
    Buoyancy:
        Buo = BuoFac * rho0 * rgrav * s
    Combined:
        dwdt_impl = Pre + Dif + Buo

Explicit RHS (get_td.f90):
    Poloidal: dwdt_exp = or2 * AdvrLM
    Toroidal: dzdt_exp = dLh * AdvpLM

For Boussinesq (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1):
    Dif_Z = dL * or2 * (ddz - dL*or2 * z)
    Dif_W = dL * or2 * (ddw - dL*or2 * w)
    Pre = -dp
    dwdt_impl = -dp + dL*or2*(ddw - dL*or2*w) + BuoFac*rho0*rgrav*s
"""

import torch
from .constants import CDTYPE


def get_tor_rhs_imp(
    z: torch.Tensor,
    dz: torch.Tensor,
    ddz: torch.Tensor,
    lm2l: torch.Tensor,
    hdif_V: torch.Tensor,
    visc: torch.Tensor,
    dLvisc: torch.Tensor,
    beta: torch.Tensor,
    dbeta: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
) -> torch.Tensor:
    """Compute toroidal implicit RHS (diffusion term).

    Matches Fortran updateZ.f90:get_tor_rhs_imp for general case.

    The formula:
        Dif_Z = hdif_V(l) * dL * or2 * visc * (
            ddz + (dLvisc - beta) * dz
            - (dLvisc*beta + 2*dLvisc*or1 + dL*or2 + dbeta + 2*beta*or1) * z
        )

    Args:
        z: Toroidal potential, shape (lm_max, n_r_max), complex
        dz: First radial derivative of z, shape (lm_max, n_r_max), complex
        ddz: Second radial derivative of z, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        hdif_V: Hyperdiffusion factor for velocity, shape (l_max+1,), indexed by l
        visc: Kinematic viscosity, shape (n_r_max,)
        dLvisc: d(ln visc)/dr, shape (n_r_max,) - zero for constant viscosity
        beta: d(ln rho)/dr, shape (n_r_max,) - zero for Boussinesq
        dbeta: d(beta)/dr, shape (n_r_max,) - zero for Boussinesq
        or1: 1/r, shape (n_r_max,)
        or2: 1/r², shape (n_r_max,)

    Returns:
        dzdt_impl: Implicit RHS (diffusion), shape (lm_max, n_r_max), complex
    """
    lm_max, n_r_max = z.shape

    # Compute l*(l+1) for each lm mode
    # Shape: (lm_max,)
    l = lm2l.float()
    dL = l * (l + 1)

    # hdif_V is indexed by l, so we need hdif_V[l] for each lm
    # Shape: (lm_max,)
    hdif_V_lm = hdif_V[lm2l]

    # Coefficient for dz term: (dLvisc - beta)
    # Shape: (n_r_max,)
    coeff_dz = dLvisc - beta

    # Coefficient for z term: -(dLvisc*beta + 2*dLvisc*or1 + dL*or2 + dbeta + 2*beta*or1)
    # Note: dL*or2 depends on both l and r, so we need to expand it properly
    # First compute the l-independent part: -(dLvisc*beta + 2*dLvisc*or1 + dbeta + 2*beta*or1)
    # Shape: (n_r_max,)
    coeff_z_radial = -(dLvisc * beta + 2.0 * dLvisc * or1 + dbeta + 2.0 * beta * or1)

    # The full coefficient includes -dL*or2 which depends on l
    # We'll compute the Laplacian term with proper broadcasting

    # Compute the diffusion term with broadcasting:
    # - ddz has shape (lm_max, n_r_max)
    # - coeff_dz has shape (n_r_max,) -> broadcasts to (1, n_r_max)
    # - dz has shape (lm_max, n_r_max)
    # - coeff_z_radial has shape (n_r_max,) -> broadcasts to (1, n_r_max)
    # - dL has shape (lm_max,) -> needs unsqueeze to (lm_max, 1)
    # - or2 has shape (n_r_max,) -> broadcasts to (1, n_r_max)
    # - z has shape (lm_max, n_r_max)

    # The diffusion operator:
    # ddz + coeff_dz * dz + (coeff_z_radial - dL*or2) * z
    diffusion_op = (
        ddz
        + coeff_dz.unsqueeze(0) * dz
        + (coeff_z_radial.unsqueeze(0) - dL.unsqueeze(1) * or2.unsqueeze(0)) * z
    )

    # Apply prefactors: hdif_V(l) * dL * or2 * visc
    # hdif_V_lm has shape (lm_max,) -> (lm_max, 1)
    # dL has shape (lm_max,) -> (lm_max, 1)
    # or2 has shape (n_r_max,) -> (1, n_r_max)
    # visc has shape (n_r_max,) -> (1, n_r_max)
    dzdt_impl = (
        hdif_V_lm.unsqueeze(1)
        * dL.unsqueeze(1)
        * or2.unsqueeze(0)
        * visc.unsqueeze(0)
        * diffusion_op
    )

    return dzdt_impl


def get_pol_diffusion(
    w: torch.Tensor,
    dw: torch.Tensor,
    ddw: torch.Tensor,
    lm2l: torch.Tensor,
    hdif_V: torch.Tensor,
    visc: torch.Tensor,
    dLvisc: torch.Tensor,
    beta: torch.Tensor,
    dbeta: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
) -> torch.Tensor:
    """Compute poloidal diffusion term.

    Matches Fortran updateWP.f90 diffusion formula:
        Dif = hdif_V(l) * dL * or2 * visc * (
            ddw + (2*dLvisc - beta/3) * dw
            - (dL*or2 + 4/3*(dbeta + dLvisc*beta + (3*dLvisc + beta)*or1)) * w
        )

    Args:
        w: Poloidal potential, shape (lm_max, n_r_max), complex
        dw: First radial derivative of w, shape (lm_max, n_r_max), complex
        ddw: Second radial derivative of w, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        hdif_V: Hyperdiffusion factor for velocity, shape (l_max+1,), indexed by l
        visc: Kinematic viscosity, shape (n_r_max,)
        dLvisc: d(ln visc)/dr, shape (n_r_max,) - zero for constant viscosity
        beta: d(ln rho)/dr, shape (n_r_max,) - zero for Boussinesq
        dbeta: d(beta)/dr, shape (n_r_max,) - zero for Boussinesq
        or1: 1/r, shape (n_r_max,)
        or2: 1/r², shape (n_r_max,)

    Returns:
        Dif: Diffusion term, shape (lm_max, n_r_max), complex
    """
    lm_max, n_r_max = w.shape

    # Compute l*(l+1) for each lm mode
    l = lm2l.float()
    dL = l * (l + 1)

    # hdif_V is indexed by l, so we need hdif_V[l] for each lm
    hdif_V_lm = hdif_V[lm2l]

    # Coefficient for dw term: (2*dLvisc - beta/3)
    third = 1.0 / 3.0
    coeff_dw = 2.0 * dLvisc - third * beta

    # Coefficient for w term (radial part, l-independent):
    # -(4/3*(dbeta + dLvisc*beta + (3*dLvisc + beta)*or1))
    four_third = 4.0 / 3.0
    coeff_w_radial = -four_third * (
        dbeta + dLvisc * beta + (3.0 * dLvisc + beta) * or1
    )

    # The full coefficient includes -dL*or2 which depends on l
    # diffusion_op = ddw + coeff_dw * dw + (coeff_w_radial - dL*or2) * w
    diffusion_op = (
        ddw
        + coeff_dw.unsqueeze(0) * dw
        + (coeff_w_radial.unsqueeze(0) - dL.unsqueeze(1) * or2.unsqueeze(0)) * w
    )

    # Apply prefactors: hdif_V(l) * dL * or2 * visc
    Dif = (
        hdif_V_lm.unsqueeze(1)
        * dL.unsqueeze(1)
        * or2.unsqueeze(0)
        * visc.unsqueeze(0)
        * diffusion_op
    )

    return Dif


def get_pol_pressure(
    p: torch.Tensor,
    dp: torch.Tensor,
    lm2l: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Compute poloidal pressure term.

    Matches Fortran updateWP.f90 pressure formula:
        Pre = -dp + beta * p

    Args:
        p: Pressure, shape (lm_max, n_r_max), complex
        dp: First radial derivative of p, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int (unused, for API compat)
        beta: d(ln rho)/dr, shape (n_r_max,) - zero for Boussinesq

    Returns:
        Pre: Pressure term, shape (lm_max, n_r_max), complex
    """
    # Pre = -dp + beta * p
    Pre = -dp + beta.unsqueeze(0) * p

    return Pre


def get_pol_buoyancy(
    s: torch.Tensor,
    lm2l: torch.Tensor,
    BuoFac: float,
    rho0: torch.Tensor,
    rgrav: torch.Tensor,
) -> torch.Tensor:
    """Compute poloidal buoyancy term.

    Matches Fortran updateWP.f90 buoyancy formula:
        Buo = BuoFac * rho0 * rgrav * s

    Args:
        s: Entropy, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int (unused, for API compat)
        BuoFac: Buoyancy factor (Ra/Pr for Boussinesq)
        rho0: Reference density, shape (n_r_max,)
        rgrav: Radial gravity, shape (n_r_max,)

    Returns:
        Buo: Buoyancy term, shape (lm_max, n_r_max), complex
    """
    # Buo = BuoFac * rho0 * rgrav * s
    Buo = BuoFac * rho0.unsqueeze(0) * rgrav.unsqueeze(0) * s

    return Buo


def get_pol_rhs_imp(
    w: torch.Tensor,
    dw: torch.Tensor,
    ddw: torch.Tensor,
    p: torch.Tensor,
    dp: torch.Tensor,
    s: torch.Tensor,
    lm2l: torch.Tensor,
    hdif_V: torch.Tensor,
    visc: torch.Tensor,
    dLvisc: torch.Tensor,
    beta: torch.Tensor,
    dbeta: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
    BuoFac: float,
    rho0: torch.Tensor,
    rgrav: torch.Tensor,
) -> torch.Tensor:
    """Compute poloidal implicit RHS (diffusion + pressure + buoyancy).

    Matches Fortran updateWP.f90:get_pol_rhs_imp for general case.

    Combined formula:
        dwdt_impl = Pre + Dif + Buo
    where:
        Dif = hdif_V(l) * dL * or2 * visc * (
            ddw + (2*dLvisc - beta/3) * dw
            - (dL*or2 + 4/3*(dbeta + dLvisc*beta + (3*dLvisc + beta)*or1)) * w
        )
        Pre = -dp + beta * p
        Buo = BuoFac * rho0 * rgrav * s

    Args:
        w: Poloidal potential, shape (lm_max, n_r_max), complex
        dw: First radial derivative of w, shape (lm_max, n_r_max), complex
        ddw: Second radial derivative of w, shape (lm_max, n_r_max), complex
        p: Pressure, shape (lm_max, n_r_max), complex
        dp: First radial derivative of p, shape (lm_max, n_r_max), complex
        s: Entropy, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        hdif_V: Hyperdiffusion factor for velocity, shape (l_max+1,), indexed by l
        visc: Kinematic viscosity, shape (n_r_max,)
        dLvisc: d(ln visc)/dr, shape (n_r_max,) - zero for constant viscosity
        beta: d(ln rho)/dr, shape (n_r_max,) - zero for Boussinesq
        dbeta: d(beta)/dr, shape (n_r_max,) - zero for Boussinesq
        or1: 1/r, shape (n_r_max,)
        or2: 1/r², shape (n_r_max,)
        BuoFac: Buoyancy factor (Ra/Pr for Boussinesq)
        rho0: Reference density, shape (n_r_max,)
        rgrav: Radial gravity, shape (n_r_max,)

    Returns:
        dwdt_impl: Implicit RHS, shape (lm_max, n_r_max), complex
    """
    # Compute each component
    Dif = get_pol_diffusion(w, dw, ddw, lm2l, hdif_V, visc, dLvisc, beta, dbeta, or1, or2)
    Pre = get_pol_pressure(p, dp, lm2l, beta)
    Buo = get_pol_buoyancy(s, lm2l, BuoFac, rho0, rgrav)

    # Combined: dwdt_impl = Pre + Dif + Buo
    dwdt_impl = Pre + Dif + Buo

    return dwdt_impl


def get_pressure_rhs_imp(
    w: torch.Tensor,
    dw: torch.Tensor,
    ddw: torch.Tensor,
    dddw: torch.Tensor,
    p: torch.Tensor,
    lm2l: torch.Tensor,
    hdif_V: torch.Tensor,
    visc: torch.Tensor,
    dLvisc: torch.Tensor,
    beta: torch.Tensor,
    dbeta: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
) -> torch.Tensor:
    """Compute pressure implicit RHS.

    Matches Fortran updateWP.f90 pressure implicit formula.

    The formula:
        dpdt_impl = dL*or2*p + hdif_V(l)*visc*dL*or2*(
            -dddw + (beta-dLvisc)*ddw
            + (dL*or2 + dLvisc*beta + dbeta + 2*(dLvisc+beta)*or1) * dw
            - dL*or2*(2*or1 + 2/3*beta + dLvisc) * w
        )

    This consists of:
    1. Pressure Laplacian term: dL*or2*p
    2. Viscous coupling with poloidal potential derivatives

    Args:
        w: Poloidal potential, shape (lm_max, n_r_max), complex
        dw: First radial derivative of w, shape (lm_max, n_r_max), complex
        ddw: Second radial derivative of w, shape (lm_max, n_r_max), complex
        dddw: Third radial derivative of w, shape (lm_max, n_r_max), complex
        p: Pressure, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        hdif_V: Hyperdiffusion factor for velocity, shape (l_max+1,), indexed by l
        visc: Kinematic viscosity, shape (n_r_max,)
        dLvisc: d(ln visc)/dr, shape (n_r_max,) - zero for constant viscosity
        beta: d(ln rho)/dr, shape (n_r_max,) - zero for Boussinesq
        dbeta: d(beta)/dr, shape (n_r_max,) - zero for Boussinesq
        or1: 1/r, shape (n_r_max,)
        or2: 1/r², shape (n_r_max,)

    Returns:
        dpdt_impl: Pressure implicit RHS, shape (lm_max, n_r_max), complex
    """
    lm_max, n_r_max = w.shape

    # Compute l*(l+1) for each lm mode
    l = lm2l.float()
    dL = l * (l + 1)

    # hdif_V is indexed by l, so we need hdif_V[l] for each lm
    hdif_V_lm = hdif_V[lm2l]

    # Coefficient for ddw term: (beta - dLvisc)
    coeff_ddw = beta - dLvisc

    # Coefficient for dw term: (dL*or2 + dLvisc*beta + dbeta + 2*(dLvisc+beta)*or1)
    # The dL*or2 part depends on l, handle separately
    coeff_dw_radial = dLvisc * beta + dbeta + 2.0 * (dLvisc + beta) * or1

    # Coefficient for w term: -dL*or2*(2*or1 + 2/3*beta + dLvisc)
    # The dL*or2 part depends on l, handle separately
    two_third = 2.0 / 3.0
    coeff_w_radial = 2.0 * or1 + two_third * beta + dLvisc

    # Pressure Laplacian term: dL*or2*p
    # Shape: (lm_max, n_r_max)
    pressure_laplacian = dL.unsqueeze(1) * or2.unsqueeze(0) * p

    # Viscous coupling term:
    # hdif_V(l)*visc*dL*or2*(
    #   -dddw + coeff_ddw*ddw + (dL*or2 + coeff_dw_radial)*dw - dL*or2*coeff_w_radial*w
    # )
    visc_coupling_inner = (
        -dddw
        + coeff_ddw.unsqueeze(0) * ddw
        + (dL.unsqueeze(1) * or2.unsqueeze(0) + coeff_dw_radial.unsqueeze(0)) * dw
        - dL.unsqueeze(1) * or2.unsqueeze(0) * coeff_w_radial.unsqueeze(0) * w
    )

    # Apply prefactors: hdif_V(l) * visc * dL * or2
    visc_coupling = (
        hdif_V_lm.unsqueeze(1)
        * visc.unsqueeze(0)
        * dL.unsqueeze(1)
        * or2.unsqueeze(0)
        * visc_coupling_inner
    )

    # Combined
    dpdt_impl = pressure_laplacian + visc_coupling

    return dpdt_impl


def get_pol_rhs_exp(
    AdvrLM: torch.Tensor,
    or2: float,
) -> torch.Tensor:
    """Compute poloidal explicit RHS (advection term).

    Matches Fortran get_td.f90:
        dwdt_exp = or2 * AdvrLM

    Args:
        AdvrLM: Radial component of advection in spectral space, shape (lm_max,), complex
        or2: 1/r^2 at this radial point

    Returns:
        dwdt_exp: Poloidal explicit RHS, shape (lm_max,), complex
    """
    return or2 * AdvrLM


def get_tor_rhs_exp(
    AdvpLM: torch.Tensor,
    dLh: torch.Tensor,
    lm2l: torch.Tensor,
) -> torch.Tensor:
    """Compute toroidal explicit RHS (advection term).

    Matches Fortran get_td.f90:
        dzdt_exp = dLh * AdvpLM

    Note: l=0 modes are zeroed (dLh[0] = 0 naturally handles this,
    but we explicitly zero for safety).

    Args:
        AdvpLM: Horizontal component of advection in spectral space, shape (lm_max,), complex
        dLh: Horizontal Laplacian factor l*(l+1), shape (lm_max,)
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int

    Returns:
        dzdt_exp: Toroidal explicit RHS, shape (lm_max,), complex
    """
    # Compute dzdt_exp = dLh * AdvpLM
    dzdt_exp = dLh.to(CDTYPE) * AdvpLM

    # Explicitly zero l=0 modes
    l0_mask = (lm2l == 0)
    dzdt_exp[l0_mask] = 0.0

    return dzdt_exp


def get_pressure_rhs_exp(
    AdvtLM: torch.Tensor,
    dLh: torch.Tensor,
) -> torch.Tensor:
    """Compute pressure explicit RHS (advection term only).

    Matches Fortran get_td.f90:get_dpdt advection part:
        dpdt_exp = -dLh * AdvtLM

    Note: Coriolis terms are handled separately and will be added
    in a combined function.

    Args:
        AdvtLM: Theta component of advection in spectral space, shape (lm_max,), complex
        dLh: Horizontal Laplacian factor l*(l+1), shape (lm_max,)

    Returns:
        dpdt_exp: Pressure explicit RHS (advection only), shape (lm_max,), complex
    """
    return -dLh.to(CDTYPE) * AdvtLM
