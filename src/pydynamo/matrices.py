"""Implicit matrix construction for time stepping.

Implements the implicit matrices used in IMEX time stepping for:
- Entropy diffusion (sMat)
- Toroidal velocity diffusion (zMat)
- Poloidal-pressure coupled system (wpMat)
- Magnetic field diffusion (bMat, jMat)

All matrices are constructed in Chebyshev space and include boundary conditions.
"""

import torch
from .constants import DTYPE


def compute_entropy_matrix(
    l: int,
    rMat: torch.Tensor,
    drMat: torch.Tensor,
    d2rMat: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
    kappa: torch.Tensor,
    dLkappa: torch.Tensor,
    hdif_S: torch.Tensor,
    opr: float,
    wimp_lin1: float,
    rnorm: float,
    boundary_fac: float,
) -> torch.Tensor:
    """Compute entropy implicit matrix.

    The entropy implicit matrix for time stepping is:
        [I - wimp_lin(1) * opr * hdif_S(l) * kappa * D_diff] s_new = RHS

    where D_diff is the diffusion operator in Chebyshev space:
        D_diff = d²/dr² + (beta + dLtemp0 + 2/r + dLkappa) d/dr - l(l+1)/r²

    For Boussinesq with Pr=1 and constant diffusivity:
        D_diff = d²/dr² + 2/r * d/dr - l(l+1)/r²

    Boundary conditions (ktops=kbots=1 means fixed entropy):
        Row 0: Dirichlet at CMB
        Row n_r_max-1: Dirichlet at ICB

    Args:
        l: Spherical harmonic degree
        rMat: Chebyshev value matrix, shape (n_r_max, n_r_max)
        drMat: Chebyshev first derivative matrix, shape (n_r_max, n_r_max)
        d2rMat: Chebyshev second derivative matrix, shape (n_r_max, n_r_max)
        or1: Inverse radius 1/r, shape (n_r_max,)
        or2: Inverse radius squared 1/r², shape (n_r_max,)
        kappa: Thermal diffusivity, shape (n_r_max,)
        dLkappa: d(log kappa)/dr, shape (n_r_max,)
        hdif_S: Hyperdiffusion for entropy, shape (l_max+1,)
        opr: 1/Pr (Prandtl number factor)
        wimp_lin1: Implicit time weight
        rnorm: Chebyshev normalization factor
        boundary_fac: Boundary column factor

    Returns:
        Entropy matrix, shape (n_r_max, n_r_max)
    """
    n_r_max = rMat.shape[0]
    dLh = l * (l + 1)
    hdif = hdif_S[l].item() if isinstance(hdif_S[l], torch.Tensor) else hdif_S[l]

    # For Boussinesq: beta=0, dLtemp0=0
    beta = torch.zeros(n_r_max, dtype=DTYPE)
    dLtemp0 = torch.zeros(n_r_max, dtype=DTYPE)

    # Initialize matrix
    dat = torch.zeros((n_r_max, n_r_max), dtype=DTYPE)

    # Boundary conditions (ktops=kbots=1 means fixed entropy, Dirichlet)
    # Top boundary (CMB, nR=0)
    dat[0, :] = rnorm * rMat[0, :]

    # Bottom boundary (ICB, nR=n_r_max-1)
    dat[n_r_max-1, :] = rnorm * rMat[n_r_max-1, :]

    # Bulk points
    for nR in range(1, n_r_max-1):
        kappa_nR = kappa[nR].item() if isinstance(kappa[nR], torch.Tensor) else kappa[nR]
        dLkappa_nR = dLkappa[nR].item() if isinstance(dLkappa[nR], torch.Tensor) else dLkappa[nR]
        or1_nR = or1[nR].item() if isinstance(or1[nR], torch.Tensor) else or1[nR]
        or2_nR = or2[nR].item() if isinstance(or2[nR], torch.Tensor) else or2[nR]
        beta_nR = beta[nR].item()
        dLtemp0_nR = dLtemp0[nR].item()

        for nR_out in range(n_r_max):
            # D_diff = d²/dr² + (beta + dLtemp0 + 2/r + dLkappa) d/dr - l(l+1)/r²
            dat[nR, nR_out] = rnorm * (
                rMat[nR, nR_out] - wimp_lin1 * opr * hdif * kappa_nR * (
                    d2rMat[nR, nR_out] +
                    (beta_nR + dLtemp0_nR + 2.0 * or1_nR + dLkappa_nR) * drMat[nR, nR_out] -
                    dLh * or2_nR * rMat[nR, nR_out]
                )
            )

    # Apply boundary_fac to first and last columns
    dat[:, 0] = boundary_fac * dat[:, 0]
    dat[:, n_r_max-1] = boundary_fac * dat[:, n_r_max-1]

    return dat


def compute_toroidal_matrix(
    l: int,
    rMat: torch.Tensor,
    drMat: torch.Tensor,
    d2rMat: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
    visc: torch.Tensor,
    dLvisc: torch.Tensor,
    beta: torch.Tensor,
    dbeta: torch.Tensor,
    hdif_V: torch.Tensor,
    wimp_lin1: float,
    rnorm: float,
    boundary_fac: float,
) -> torch.Tensor:
    """Compute toroidal velocity implicit matrix.

    The toroidal implicit matrix for time stepping is:
        [dLh*or2 - wimp_lin(1) * hdif_V(l) * dLh*or2*visc * D_visc] z_new = RHS

    where D_visc is the viscous diffusion operator:
        D_visc = d²/dr² + (dLvisc - beta)*d/dr
               - (dLvisc*beta + 2*dLvisc*or1 + dLh*or2 + dbeta + 2*beta*or1)

    For Boussinesq (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1):
        D_visc = d²/dr² - dLh*or2

    Boundary conditions (ktopv=kbotv=2 means no-slip):
        Row 0: z=0 at CMB (Dirichlet)
        Row n_r_max-1: z=0 at ICB (Dirichlet)

    Args:
        l: Spherical harmonic degree
        rMat: Chebyshev value matrix, shape (n_r_max, n_r_max)
        drMat: Chebyshev first derivative matrix, shape (n_r_max, n_r_max)
        d2rMat: Chebyshev second derivative matrix, shape (n_r_max, n_r_max)
        or1: Inverse radius 1/r, shape (n_r_max,)
        or2: Inverse radius squared 1/r², shape (n_r_max,)
        visc: Kinematic viscosity, shape (n_r_max,)
        dLvisc: d(log visc)/dr, shape (n_r_max,)
        beta: d(log rho)/dr (density stratification), shape (n_r_max,)
        dbeta: d(beta)/dr, shape (n_r_max,)
        hdif_V: Hyperdiffusion for velocity, shape (l_max+1,)
        wimp_lin1: Implicit time weight
        rnorm: Chebyshev normalization factor
        boundary_fac: Boundary column factor

    Returns:
        Toroidal matrix, shape (n_r_max, n_r_max)
    """
    n_r_max = rMat.shape[0]
    dLh = l * (l + 1)
    hdif_l = hdif_V[l].item() if isinstance(hdif_V[l], torch.Tensor) else hdif_V[l]

    # Initialize matrix
    dat = torch.zeros((n_r_max, n_r_max), dtype=DTYPE)

    # Boundary conditions (ktopv=kbotv=2 means no-slip: z=0)
    # Top boundary (CMB, nR=0)
    dat[0, :] = rnorm * rMat[0, :]

    # Bottom boundary (ICB, nR=n_r_max-1)
    dat[n_r_max-1, :] = rnorm * rMat[n_r_max-1, :]

    # Bulk points
    for nR in range(1, n_r_max-1):
        or1_nR = or1[nR].item() if isinstance(or1[nR], torch.Tensor) else or1[nR]
        or2_nR = or2[nR].item() if isinstance(or2[nR], torch.Tensor) else or2[nR]
        visc_nR = visc[nR].item() if isinstance(visc[nR], torch.Tensor) else visc[nR]
        dLvisc_nR = dLvisc[nR].item() if isinstance(dLvisc[nR], torch.Tensor) else dLvisc[nR]
        beta_nR = beta[nR].item() if isinstance(beta[nR], torch.Tensor) else beta[nR]
        dbeta_nR = dbeta[nR].item() if isinstance(dbeta[nR], torch.Tensor) else dbeta[nR]

        for nR_out in range(n_r_max):
            D_visc_coeff = (dLvisc_nR*beta_nR + 2.0*dLvisc_nR*or1_nR +
                          dLh*or2_nR + dbeta_nR + 2.0*beta_nR*or1_nR)

            dat[nR, nR_out] = rnorm * (
                dLh * or2_nR * rMat[nR, nR_out] -
                wimp_lin1 * hdif_l * dLh * visc_nR * or2_nR * (
                    d2rMat[nR, nR_out] +
                    (dLvisc_nR - beta_nR) * drMat[nR, nR_out] -
                    D_visc_coeff * rMat[nR, nR_out]
                )
            )

    # Apply boundary_fac to first and last columns
    dat[:, 0] = boundary_fac * dat[:, 0]
    dat[:, n_r_max-1] = boundary_fac * dat[:, n_r_max-1]

    return dat


def compute_poloidal_matrix(
    l: int,
    rMat: torch.Tensor,
    drMat: torch.Tensor,
    d2rMat: torch.Tensor,
    d3rMat: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
    visc: torch.Tensor,
    dLvisc: torch.Tensor,
    beta: torch.Tensor,
    dbeta: torch.Tensor,
    hdif_V: torch.Tensor,
    wimp_lin1: float,
    rnorm: float,
    boundary_fac: float,
    ktopv: int = 2,
    kbotv: int = 2,
) -> torch.Tensor:
    """Compute poloidal-pressure coupled implicit matrix.

    The poloidal-pressure system is a 2x2 block matrix:
        [ M_ww   M_wp ] [ w_new ]   [ RHS_w ]
        [ M_pw   M_pp ] [ p_new ] = [ RHS_p ]

    Matrix size: (2*n_r_max) x (2*n_r_max)
    - Rows/cols 0 to n_r_max-1: poloidal velocity w
    - Rows/cols n_r_max to 2*n_r_max-1: pressure p

    Boundary conditions for no-slip (ktopv=kbotv=2):
        Row 0: w = 0 at CMB
        Row n_r_max-1: w = 0 at ICB
        Row n_r_max: dw/dr = 0 at CMB
        Row 2*n_r_max-1: dw/dr = 0 at ICB

    Args:
        l: Spherical harmonic degree
        rMat: Chebyshev value matrix, shape (n_r_max, n_r_max)
        drMat: Chebyshev first derivative matrix, shape (n_r_max, n_r_max)
        d2rMat: Chebyshev second derivative matrix, shape (n_r_max, n_r_max)
        d3rMat: Chebyshev third derivative matrix, shape (n_r_max, n_r_max)
        or1: Inverse radius 1/r, shape (n_r_max,)
        or2: Inverse radius squared 1/r², shape (n_r_max,)
        visc: Kinematic viscosity, shape (n_r_max,)
        dLvisc: d(log visc)/dr, shape (n_r_max,)
        beta: d(log rho)/dr (density stratification), shape (n_r_max,)
        dbeta: d(beta)/dr, shape (n_r_max,)
        hdif_V: Hyperdiffusion for velocity, shape (l_max+1,)
        wimp_lin1: Implicit time weight
        rnorm: Chebyshev normalization factor
        boundary_fac: Boundary column factor
        ktopv: Top velocity BC (1=free-slip, 2=no-slip)
        kbotv: Bottom velocity BC (1=free-slip, 2=no-slip)

    Returns:
        Poloidal-pressure matrix, shape (2*n_r_max, 2*n_r_max)
    """
    n_r_max = rMat.shape[0]
    dLh = float(l * (l + 1))
    hdif_l = hdif_V[l].item() if isinstance(hdif_V[l], torch.Tensor) else hdif_V[l]

    # Initialize matrix: (2*n_r_max) x (2*n_r_max)
    mat_size = 2 * n_r_max
    dat = torch.zeros((mat_size, mat_size), dtype=DTYPE)

    # ----- Boundary conditions -----
    # Row 0: w = 0 at CMB (Dirichlet for w)
    for nR_out in range(n_r_max):
        nR_out_p = nR_out + n_r_max
        dat[0, nR_out] = rnorm * rMat[0, nR_out]
        dat[0, nR_out_p] = 0.0

    # Row n_r_max-1: w = 0 at ICB (Dirichlet for w)
    for nR_out in range(n_r_max):
        nR_out_p = nR_out + n_r_max
        dat[n_r_max-1, nR_out] = rnorm * rMat[n_r_max-1, nR_out]
        dat[n_r_max-1, nR_out_p] = 0.0

    # Row n_r_max: dw/dr = 0 at CMB (for no-slip, ktopv=2)
    or1_0 = or1[0].item() if isinstance(or1[0], torch.Tensor) else or1[0]
    beta_0 = beta[0].item() if isinstance(beta[0], torch.Tensor) else beta[0]
    for nR_out in range(n_r_max):
        nR_out_p = nR_out + n_r_max
        if ktopv == 2:
            dat[n_r_max, nR_out] = rnorm * drMat[0, nR_out]
        else:
            # Free-slip: d2w/dr2 - (2/r + beta)*dw/dr = 0
            dat[n_r_max, nR_out] = rnorm * (
                d2rMat[0, nR_out] - (2.0*or1_0 + beta_0) * drMat[0, nR_out]
            )
        dat[n_r_max, nR_out_p] = 0.0

    # Row 2*n_r_max-1: dw/dr = 0 at ICB (for no-slip, kbotv=2)
    or1_last = or1[n_r_max-1].item() if isinstance(or1[n_r_max-1], torch.Tensor) else or1[n_r_max-1]
    beta_last = beta[n_r_max-1].item() if isinstance(beta[n_r_max-1], torch.Tensor) else beta[n_r_max-1]
    for nR_out in range(n_r_max):
        nR_out_p = nR_out + n_r_max
        if kbotv == 2:
            dat[2*n_r_max-1, nR_out] = rnorm * drMat[n_r_max-1, nR_out]
        else:
            # Free-slip
            dat[2*n_r_max-1, nR_out] = rnorm * (
                d2rMat[n_r_max-1, nR_out] -
                (2.0*or1_last + beta_last) * drMat[n_r_max-1, nR_out]
            )
        dat[2*n_r_max-1, nR_out_p] = 0.0

    # ----- Bulk points -----
    for nR in range(1, n_r_max-1):
        nR_p = nR + n_r_max
        or1_nR = or1[nR].item() if isinstance(or1[nR], torch.Tensor) else or1[nR]
        or2_nR = or2[nR].item() if isinstance(or2[nR], torch.Tensor) else or2[nR]
        visc_nR = visc[nR].item() if isinstance(visc[nR], torch.Tensor) else visc[nR]
        dLvisc_nR = dLvisc[nR].item() if isinstance(dLvisc[nR], torch.Tensor) else dLvisc[nR]
        beta_nR = beta[nR].item() if isinstance(beta[nR], torch.Tensor) else beta[nR]
        dbeta_nR = dbeta[nR].item() if isinstance(dbeta[nR], torch.Tensor) else dbeta[nR]

        for nR_out in range(n_r_max):
            nR_out_p = nR_out + n_r_max

            # Block M_ww: w-w coupling (poloidal diffusion)
            dat[nR, nR_out] = rnorm * (
                dLh * or2_nR * rMat[nR, nR_out] -
                wimp_lin1 * hdif_l * visc_nR * dLh * or2_nR * (
                    d2rMat[nR, nR_out] +
                    (2.0*dLvisc_nR - (1.0/3.0)*beta_nR) * drMat[nR, nR_out] -
                    (dLh*or2_nR + (4.0/3.0)*(dLvisc_nR*beta_nR +
                     (3.0*dLvisc_nR + beta_nR)*or1_nR + dbeta_nR)) * rMat[nR, nR_out]
                )
            )

            # Block M_wp: w-p coupling (pressure gradient)
            dat[nR, nR_out_p] = rnorm * wimp_lin1 * (
                drMat[nR, nR_out] - beta_nR * rMat[nR, nR_out]
            )

            # Block M_pw: p-w coupling
            dat[nR_p, nR_out] = rnorm * (
                -dLh * or2_nR * drMat[nR, nR_out] -
                wimp_lin1 * hdif_l * visc_nR * dLh * or2_nR * (
                    -d3rMat[nR, nR_out] +
                    (beta_nR - dLvisc_nR) * d2rMat[nR, nR_out] +
                    (dLh*or2_nR + dbeta_nR + dLvisc_nR*beta_nR +
                     2.0*(dLvisc_nR + beta_nR)*or1_nR) * drMat[nR, nR_out] -
                    dLh*or2_nR*(2.0*or1_nR + dLvisc_nR + (2.0/3.0)*beta_nR) * rMat[nR, nR_out]
                )
            )

            # Block M_pp: p-p coupling
            dat[nR_p, nR_out_p] = -rnorm * wimp_lin1 * dLh * or2_nR * rMat[nR, nR_out]

    # ----- Apply boundary_fac to first and last columns (both w and p blocks) -----
    for nR in range(mat_size):
        dat[nR, 0] = boundary_fac * dat[nR, 0]
        dat[nR, n_r_max-1] = boundary_fac * dat[nR, n_r_max-1]
        dat[nR, n_r_max] = boundary_fac * dat[nR, n_r_max]
        dat[nR, 2*n_r_max-1] = boundary_fac * dat[nR, 2*n_r_max-1]

    return dat


def compute_magnetic_matrices(
    l: int,
    rMat: torch.Tensor,
    drMat: torch.Tensor,
    d2rMat: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
    opm: float,
    wimp_lin1: float,
    rnorm: float,
    boundary_fac: float,
    ktopb: int = 1,
    kbotb: int = 1,
):
    """Compute magnetic field implicit matrices (bMat, jMat).

    The magnetic field implicit matrices for time stepping are:
        [dLh*or2 - wimp_lin(1)*opm*lambda*hdif_B*dLh*or2*(d2rMat - dLh*or2*rMat)] b_new = RHS
        [dLh*or2 - wimp_lin(1)*opm*lambda*hdif_B*dLh*or2*(d2rMat + dLlambda*drMat - dLh*or2*rMat)] j_new = RHS

    For Boussinesq (lambda=1, dLlambda=0):
        - bMat and jMat have identical bulk formulas
        - Only boundary conditions differ

    Boundary conditions (ktopb=kbotb=1, insulating):
        bMat CMB: drMat + l*or1*rMat (potential field matching)
        bMat ICB: drMat - (l+1)*or1*rMat (potential field matching)
        jMat CMB: rMat (Dirichlet, aj=0)
        jMat ICB: rMat (Dirichlet, aj=0)

    Args:
        l: Spherical harmonic degree
        rMat: Chebyshev value matrix, shape (n_r_max, n_r_max)
        drMat: Chebyshev first derivative matrix, shape (n_r_max, n_r_max)
        d2rMat: Chebyshev second derivative matrix, shape (n_r_max, n_r_max)
        or1: Inverse radius 1/r, shape (n_r_max,)
        or2: Inverse radius squared 1/r², shape (n_r_max,)
        opm: 1/Pm = magnetic diffusivity coefficient
        wimp_lin1: Implicit time weight
        rnorm: Chebyshev normalization factor
        boundary_fac: Boundary column factor
        ktopb: Top magnetic BC (1=insulating)
        kbotb: Bottom magnetic BC (1=insulating)

    Returns:
        Tuple of (bMat, jMat), each shape (n_r_max, n_r_max)
    """
    n_r_max = rMat.shape[0]
    dLh = float(l * (l + 1))

    # For Boussinesq: lambda=1, dLlambda=0, hdif_B=1
    lambda_val = 1.0
    dLlambda = 0.0
    hdif_B = 1.0

    # Initialize matrices
    datBmat = torch.zeros((n_r_max, n_r_max), dtype=DTYPE)
    datJmat = torch.zeros((n_r_max, n_r_max), dtype=DTYPE)

    # ----- Bulk points (nR = 1 to n_r_max-2) -----
    for nR in range(1, n_r_max-1):
        or2_nR = or2[nR].item() if isinstance(or2[nR], torch.Tensor) else or2[nR]

        for nR_out in range(n_r_max):
            # bMat formula
            datBmat[nR, nR_out] = rnorm * (
                dLh * or2_nR * rMat[nR, nR_out] -
                wimp_lin1 * opm * lambda_val * hdif_B * dLh * or2_nR * (
                    d2rMat[nR, nR_out] - dLh * or2_nR * rMat[nR, nR_out]
                )
            )

            # jMat formula (with dLlambda term, which is 0 for Boussinesq)
            datJmat[nR, nR_out] = rnorm * (
                dLh * or2_nR * rMat[nR, nR_out] -
                wimp_lin1 * opm * lambda_val * hdif_B * dLh * or2_nR * (
                    d2rMat[nR, nR_out] +
                    dLlambda * drMat[nR, nR_out] -
                    dLh * or2_nR * rMat[nR, nR_out]
                )
            )

    # ----- Boundary conditions -----
    or1_0 = or1[0].item() if isinstance(or1[0], torch.Tensor) else or1[0]
    or1_last = or1[n_r_max-1].item() if isinstance(or1[n_r_max-1], torch.Tensor) else or1[n_r_max-1]

    # CMB (row 0):
    if ktopb == 1:
        # bMat: potential field condition drMat + l*or1*rMat
        datBmat[0, :] = rnorm * (drMat[0, :] + float(l) * or1_0 * rMat[0, :])
        # jMat: Dirichlet (aj=0)
        datJmat[0, :] = rnorm * rMat[0, :]

    # ICB (row n_r_max-1):
    if kbotb == 1:
        # bMat: potential field condition drMat - (l+1)*or1*rMat
        datBmat[n_r_max-1, :] = rnorm * (drMat[n_r_max-1, :] - float(l+1) * or1_last * rMat[n_r_max-1, :])
        # jMat: Dirichlet (aj=0)
        datJmat[n_r_max-1, :] = rnorm * rMat[n_r_max-1, :]

    # ----- Apply boundary_fac to first and last columns -----
    datBmat[:, 0] = boundary_fac * datBmat[:, 0]
    datBmat[:, n_r_max-1] = boundary_fac * datBmat[:, n_r_max-1]
    datJmat[:, 0] = boundary_fac * datJmat[:, 0]
    datJmat[:, n_r_max-1] = boundary_fac * datJmat[:, n_r_max-1]

    return datBmat, datJmat


def compute_wps_matrix(
    l: int,
    rMat: torch.Tensor,
    drMat: torch.Tensor,
    d2rMat: torch.Tensor,
    d3rMat: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
    visc: torch.Tensor,
    dLvisc: torch.Tensor,
    beta: torch.Tensor,
    dbeta: torch.Tensor,
    kappa: torch.Tensor,
    dLkappa: torch.Tensor,
    rgrav: torch.Tensor,
    rho0: torch.Tensor,
    orho1: torch.Tensor,
    dentropy0: torch.Tensor,
    hdif_V: torch.Tensor,
    hdif_S: torch.Tensor,
    BuoFac: float,
    opr: float,
    wimp_lin1: float,
    rnorm: float,
    boundary_fac: float,
    ktopv: int = 2,
    kbotv: int = 2,
    ktops: int = 1,
    kbots: int = 1,
) -> torch.Tensor:
    """Compute coupled WPS (poloidal-pressure-entropy) implicit matrix.

    The WPS system is a 3x3 block matrix for SINGLEMAT mode:
        [ M_ww   M_wp   M_ws ] [ w_new ]   [ RHS_w ]
        [ M_pw   M_pp   M_ps ] [ p_new ] = [ RHS_p ]
        [ M_sw   M_sp   M_ss ] [ s_new ]   [ RHS_s ]

    Matrix size: (3*n_r_max) x (3*n_r_max)
    - Rows/cols 0 to n_r_max-1: poloidal velocity w
    - Rows/cols n_r_max to 2*n_r_max-1: pressure p
    - Rows/cols 2*n_r_max to 3*n_r_max-1: entropy s

    For Boussinesq:
    - M_ps = 0 (pressure doesn't couple to entropy)
    - M_sp = 0 (entropy diffusion doesn't depend on pressure)

    Coupling terms:
    - M_ws: buoyancy term = -wimp*BuoFac*rgrav*rho0*rMat
    - M_sw: advection of background entropy = wimp*dLh*or2*dentropy0*orho1*rMat

    Args:
        l: Spherical harmonic degree
        rMat: Chebyshev value matrix, shape (n_r_max, n_r_max)
        drMat: Chebyshev first derivative matrix
        d2rMat: Chebyshev second derivative matrix
        d3rMat: Chebyshev third derivative matrix
        or1: Inverse radius 1/r, shape (n_r_max,)
        or2: Inverse radius squared 1/r², shape (n_r_max,)
        visc: Kinematic viscosity, shape (n_r_max,)
        dLvisc: d(log visc)/dr, shape (n_r_max,)
        beta: d(log rho)/dr, shape (n_r_max,)
        dbeta: d(beta)/dr, shape (n_r_max,)
        kappa: Thermal diffusivity, shape (n_r_max,)
        dLkappa: d(log kappa)/dr, shape (n_r_max,)
        rgrav: Radial gravity, shape (n_r_max,)
        rho0: Background density, shape (n_r_max,)
        orho1: 1/rho0, shape (n_r_max,)
        dentropy0: Background entropy gradient, shape (n_r_max,)
        hdif_V: Velocity hyperdiffusion, shape (l_max+1,)
        hdif_S: Entropy hyperdiffusion, shape (l_max+1,)
        BuoFac: Buoyancy factor (Ra/Pr)
        opr: 1/Pr (Prandtl number factor)
        wimp_lin1: Implicit time weight
        rnorm: Chebyshev normalization factor
        boundary_fac: Boundary column factor
        ktopv: Top velocity BC (1=free-slip, 2=no-slip)
        kbotv: Bottom velocity BC
        ktops: Top entropy BC (1=fixed)
        kbots: Bottom entropy BC (1=fixed)

    Returns:
        WPS matrix, shape (3*n_r_max, 3*n_r_max)
    """
    n_r_max = rMat.shape[0]
    mat_size = 3 * n_r_max
    dLh = float(l * (l + 1))

    # Initialize full matrix
    wpsMat = torch.zeros((mat_size, mat_size), dtype=DTYPE)

    # Get the WP block (poloidal-pressure) using existing function
    wp_block = compute_poloidal_matrix(
        l=l, rMat=rMat, drMat=drMat, d2rMat=d2rMat, d3rMat=d3rMat,
        or1=or1, or2=or2, visc=visc, dLvisc=dLvisc, beta=beta, dbeta=dbeta,
        hdif_V=hdif_V, wimp_lin1=wimp_lin1, rnorm=rnorm, boundary_fac=boundary_fac,
        ktopv=ktopv, kbotv=kbotv
    )

    # Get the S block (entropy) using existing function
    s_block = compute_entropy_matrix(
        l=l, rMat=rMat, drMat=drMat, d2rMat=d2rMat, or1=or1, or2=or2,
        kappa=kappa, dLkappa=dLkappa, hdif_S=hdif_S, opr=opr,
        wimp_lin1=wimp_lin1, rnorm=rnorm, boundary_fac=boundary_fac
    )

    # Place WP block (rows 0:2*n_r, cols 0:2*n_r)
    wpsMat[0:2*n_r_max, 0:2*n_r_max] = wp_block

    # Place S block (rows 2*n_r:3*n_r, cols 2*n_r:3*n_r)
    wpsMat[2*n_r_max:3*n_r_max, 2*n_r_max:3*n_r_max] = s_block

    # Compute M_ws (buoyancy coupling: w <- s)
    # Formula: -rnorm * wimp * BuoFac * rgrav(nR) * rho0(nR) * rMat(nR, nR_out)
    # Only bulk rows (boundary rows are zero)
    for nR in range(1, n_r_max-1):
        rgrav_nR = rgrav[nR].item() if isinstance(rgrav[nR], torch.Tensor) else rgrav[nR]
        rho0_nR = rho0[nR].item() if isinstance(rho0[nR], torch.Tensor) else rho0[nR]
        for nR_out in range(n_r_max):
            nR_out_s = nR_out + 2 * n_r_max  # Column in S block
            wpsMat[nR, nR_out_s] = (
                -rnorm * wimp_lin1 * BuoFac * rgrav_nR * rho0_nR * rMat[nR, nR_out]
            )

    # Compute M_sw (advection coupling: s <- w)
    # Formula: rnorm * wimp * dLh * or2(nR) * dentropy0(nR) * orho1(nR) * rMat(nR, nR_out)
    # Only bulk rows (boundary rows are zero)
    for nR in range(1, n_r_max-1):
        or2_nR = or2[nR].item() if isinstance(or2[nR], torch.Tensor) else or2[nR]
        dentropy0_nR = dentropy0[nR].item() if isinstance(dentropy0[nR], torch.Tensor) else dentropy0[nR]
        orho1_nR = orho1[nR].item() if isinstance(orho1[nR], torch.Tensor) else orho1[nR]
        nR_s = nR + 2 * n_r_max  # Row in S block
        for nR_out in range(n_r_max):
            wpsMat[nR_s, nR_out] = (
                rnorm * wimp_lin1 * dLh * or2_nR * dentropy0_nR * orho1_nR * rMat[nR, nR_out]
            )

    # M_ps and M_sp are zero for Boussinesq (already initialized to zero)

    # Apply boundary_fac to coupling term columns (M_ws and M_sw)
    # Note: WP and S blocks already have boundary_fac applied internally
    # M_ws is in rows 0:n_r_max, cols 2*n_r_max:3*n_r_max
    for nR in range(n_r_max):
        wpsMat[nR, 2*n_r_max] = boundary_fac * wpsMat[nR, 2*n_r_max]
        wpsMat[nR, 3*n_r_max-1] = boundary_fac * wpsMat[nR, 3*n_r_max-1]
    # M_sw is in rows 2*n_r_max:3*n_r_max, cols 0:n_r_max
    for nR_s in range(2*n_r_max, 3*n_r_max):
        wpsMat[nR_s, 0] = boundary_fac * wpsMat[nR_s, 0]
        wpsMat[nR_s, n_r_max-1] = boundary_fac * wpsMat[nR_s, n_r_max-1]

    return wpsMat


def compute_ps0_matrix(
    rMat: torch.Tensor,
    drMat: torch.Tensor,
    d2rMat: torch.Tensor,
    or1: torch.Tensor,
    or2: torch.Tensor,
    kappa: torch.Tensor,
    dLkappa: torch.Tensor,
    rgrav: torch.Tensor,
    rho0: torch.Tensor,
    BuoFac: float,
    opr: float,
    wimp_lin1: float,
    rnorm: float,
    boundary_fac: float,
    ktops: int = 1,
    kbots: int = 1,
) -> torch.Tensor:
    """Compute PS matrix for l=0 (entropy-pressure 2x2 block system).

    For l=0, poloidal velocity w=0, so we solve a reduced 2x2 block system:
        [ M_ss   M_sp ] [ s_new ]   [ RHS_s ]
        [ M_ps   M_pp ] [ p_new ] = [ RHS_p ]

    Matrix size: (2*n_r_max) x (2*n_r_max)
    - Rows/cols 0 to n_r_max-1: entropy s
    - Rows/cols n_r_max to 2*n_r_max-1: pressure p

    For Boussinesq entropy diffusion:
    - M_ss: Identity - wimp*opr*kappa*(d2rMat + (2/r + dLkappa)*drMat)
    - M_sp: 0 (entropy doesn't depend on pressure)
    - M_ps: -BuoFac*rho0*rgrav*rMat (hydrostatic equilibrium)
    - M_pp: drMat - beta*rMat (for Boussinesq, beta=0 so just drMat)

    Boundary conditions:
    - Row 0: entropy BC at CMB (ktops=1: s=0, Dirichlet)
    - Row n_r_max-1: entropy BC at ICB (kbots=1: s=0, Dirichlet)
    - Row n_r_max: pressure BC at CMB (p(r_cmb)=0, Dirichlet)

    Args:
        rMat: Chebyshev value matrix, shape (n_r_max, n_r_max)
        drMat: Chebyshev first derivative matrix
        d2rMat: Chebyshev second derivative matrix
        or1: Inverse radius 1/r, shape (n_r_max,)
        or2: Inverse radius squared 1/r², shape (n_r_max,)
        kappa: Thermal diffusivity, shape (n_r_max,)
        dLkappa: d(log kappa)/dr, shape (n_r_max,)
        rgrav: Radial gravity, shape (n_r_max,)
        rho0: Background density, shape (n_r_max,)
        BuoFac: Buoyancy factor (Ra/Pr)
        opr: 1/Pr (Prandtl number factor)
        wimp_lin1: Implicit time weight
        rnorm: Chebyshev normalization factor
        boundary_fac: Boundary column factor
        ktops: Top entropy BC (1=fixed)
        kbots: Bottom entropy BC (1=fixed)

    Returns:
        PS matrix, shape (2*n_r_max, 2*n_r_max)
    """
    n_r_max = rMat.shape[0]
    mat_size = 2 * n_r_max

    # For Boussinesq: beta=0, dLtemp0=0
    beta = torch.zeros(n_r_max, dtype=DTYPE)
    dLtemp0 = torch.zeros(n_r_max, dtype=DTYPE)

    # Initialize full matrix
    psMat = torch.zeros((mat_size, mat_size), dtype=DTYPE)

    # ---- Block M_ss (entropy diffusion) ----
    # Rows 0:n_r_max, Cols 0:n_r_max
    # Formula: rMat - wimp*opr*kappa*(d2rMat + (beta + dLtemp0 + 2*or1 + dLkappa)*drMat)
    for nR in range(n_r_max):
        kappa_nR = kappa[nR].item() if isinstance(kappa[nR], torch.Tensor) else kappa[nR]
        dLkappa_nR = dLkappa[nR].item() if isinstance(dLkappa[nR], torch.Tensor) else dLkappa[nR]
        or1_nR = or1[nR].item() if isinstance(or1[nR], torch.Tensor) else or1[nR]
        beta_nR = beta[nR].item()
        dLtemp0_nR = dLtemp0[nR].item()

        for nR_out in range(n_r_max):
            psMat[nR, nR_out] = rnorm * (
                rMat[nR, nR_out] - wimp_lin1 * opr * kappa_nR * (
                    d2rMat[nR, nR_out] +
                    (beta_nR + dLtemp0_nR + 2.0 * or1_nR + dLkappa_nR) * drMat[nR, nR_out]
                )
            )

    # ---- Block M_sp (entropy-pressure coupling) ----
    # Rows 0:n_r_max, Cols n_r_max:2*n_r_max
    # For entropy diffusion: M_sp = 0 (already initialized to zero)

    # ---- Block M_ps (hydrostatic equilibrium) ----
    # Rows n_r_max:2*n_r_max, Cols 0:n_r_max
    # Formula: -BuoFac * rho0(nR) * rgrav(nR) * rMat
    for nR in range(n_r_max):
        nR_p = nR + n_r_max
        rho0_nR = rho0[nR].item() if isinstance(rho0[nR], torch.Tensor) else rho0[nR]
        rgrav_nR = rgrav[nR].item() if isinstance(rgrav[nR], torch.Tensor) else rgrav[nR]

        for nR_out in range(n_r_max):
            psMat[nR_p, nR_out] = -rnorm * BuoFac * rho0_nR * rgrav_nR * rMat[nR, nR_out]

    # ---- Block M_pp (pressure equation) ----
    # Rows n_r_max:2*n_r_max, Cols n_r_max:2*n_r_max
    # Formula: drMat - beta*rMat (for Boussinesq beta=0)
    for nR in range(n_r_max):
        nR_p = nR + n_r_max
        beta_nR = beta[nR].item()

        for nR_out in range(n_r_max):
            nR_out_p = nR_out + n_r_max
            psMat[nR_p, nR_out_p] = rnorm * (
                drMat[nR, nR_out] - beta_nR * rMat[nR, nR_out]
            )

    # ---- Boundary conditions ----

    # Entropy BC at CMB (row 0)
    if ktops == 1:
        # Fixed entropy: s = 0 (Dirichlet)
        for nR_out in range(n_r_max):
            nR_out_p = nR_out + n_r_max
            psMat[0, nR_out] = rnorm * rMat[0, nR_out]
            psMat[0, nR_out_p] = 0.0

    # Entropy BC at ICB (row n_r_max-1)
    if kbots == 1:
        # Fixed entropy: s = 0 (Dirichlet)
        for nR_out in range(n_r_max):
            nR_out_p = nR_out + n_r_max
            psMat[n_r_max-1, nR_out] = rnorm * rMat[n_r_max-1, nR_out]
            psMat[n_r_max-1, nR_out_p] = 0.0

    # Pressure BC at CMB (row n_r_max)
    # p(r_cmb) = 0 (Dirichlet)
    for nR_out in range(n_r_max):
        nR_out_p = nR_out + n_r_max
        psMat[n_r_max, nR_out] = 0.0
        psMat[n_r_max, nR_out_p] = rnorm * rMat[0, nR_out]

    # ---- Apply boundary_fac to first and last columns ----
    for nR in range(mat_size):
        psMat[nR, 0] = boundary_fac * psMat[nR, 0]
        psMat[nR, n_r_max-1] = boundary_fac * psMat[nR, n_r_max-1]
        psMat[nR, n_r_max] = boundary_fac * psMat[nR, n_r_max]
        psMat[nR, 2*n_r_max-1] = boundary_fac * psMat[nR, 2*n_r_max-1]

    return psMat
