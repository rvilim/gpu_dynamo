"""Linear solver routines for implicit time stepping.

Solves the linear systems arising from implicit treatment of diffusion terms.

For each spherical harmonic mode (l,m), we solve:
    A(l) @ x[lm, :] = rhs[lm, :]

where A(l) is the implicit matrix that depends on degree l but not order m.
"""

import torch
from .constants import CDTYPE


def solve_linear(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> torch.Tensor:
    """Solve linear system for each spherical harmonic mode.

    For each l value, solves A(l) @ x = rhs for all modes with that l.

    Args:
        matrix: Implicit matrices, shape (n_l, n_r_max, n_r_max) or (n_l, n, n)
                where n_l is the number of unique l values and n is the matrix size.
                matrix[i] corresponds to l_values[i].
        rhs: Right-hand side, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        l_values: The l values for which matrices are provided, shape (n_l,), int

    Returns:
        solution: Solution x, shape (lm_max, n_r_max), complex
    """
    lm_max, n_r_max = rhs.shape
    solution = torch.zeros_like(rhs)

    # Create lookup from l to matrix index
    l_to_idx = {l.item(): i for i, l in enumerate(l_values)}

    # Group lm indices by l value for batch solving
    for l_val, mat_idx in l_to_idx.items():
        # Find all lm indices with this l value
        lm_mask = (lm2l == l_val)
        if not lm_mask.any():
            continue

        lm_indices = torch.where(lm_mask)[0]

        # Get the matrix for this l
        A = matrix[mat_idx]  # (n, n) where n may be n_r_max or larger for coupled systems

        # Get RHS for all modes with this l: shape (n_modes, n_r_max)
        rhs_l = rhs[lm_indices, :]  # (n_modes, n_r_max)

        # Solve A @ x = b for each mode
        # torch.linalg.solve expects A (n, n) and B (n, nrhs) -> X (n, nrhs)
        # We have B as (n_modes, n_r_max), need to transpose
        # A @ X = B^T  ->  X = solve(A, B^T)  ->  solution = X^T

        # For complex RHS, we need complex solve
        A_complex = A.to(CDTYPE)
        rhs_l_T = rhs_l.T  # (n_r_max, n_modes)

        # Solve
        x_T = torch.linalg.solve(A_complex, rhs_l_T)  # (n_r_max, n_modes)
        x = x_T.T  # (n_modes, n_r_max)

        # Store solution
        solution[lm_indices, :] = x

    return solution


def solve_entropy(
    entropy_matrix: torch.Tensor,
    rhs: torch.Tensor,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> torch.Tensor:
    """Solve entropy equation for each spherical harmonic mode.

    The entropy implicit matrix is: [I - wimp_lin * D_diff]
    where D_diff is the diffusion operator in Chebyshev space.

    Args:
        entropy_matrix: Entropy matrices for each l, shape (n_l, n_r_max, n_r_max)
        rhs: Assembled RHS, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        l_values: The l values for which matrices are provided, shape (n_l,), int

    Returns:
        s_new: New entropy coefficients, shape (lm_max, n_r_max), complex
    """
    return solve_linear(entropy_matrix, rhs, lm2l, l_values)


def solve_toroidal(
    toroidal_matrix: torch.Tensor,
    rhs: torch.Tensor,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> torch.Tensor:
    """Solve toroidal equation for each spherical harmonic mode.

    Args:
        toroidal_matrix: Toroidal matrices for each l, shape (n_l, n_r_max, n_r_max)
        rhs: Assembled RHS, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        l_values: The l values for which matrices are provided, shape (n_l,), int

    Returns:
        z_new: New toroidal coefficients, shape (lm_max, n_r_max), complex
    """
    return solve_linear(toroidal_matrix, rhs, lm2l, l_values)


def solve_magnetic(
    bMat: torch.Tensor,
    jMat: torch.Tensor,
    rhs_b: torch.Tensor,
    rhs_aj: torch.Tensor,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve magnetic field equations for each spherical harmonic mode.

    The magnetic field equations are:
        bMat @ b_new = rhs_b  (poloidal magnetic field)
        jMat @ aj_new = rhs_aj  (toroidal magnetic field)

    Args:
        bMat: Poloidal magnetic matrices for each l, shape (n_l, n_r_max, n_r_max)
        jMat: Toroidal magnetic matrices for each l, shape (n_l, n_r_max, n_r_max)
        rhs_b: Poloidal magnetic RHS, shape (lm_max, n_r_max), complex
        rhs_aj: Toroidal magnetic RHS, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        l_values: The l values for which matrices are provided, shape (n_l,), int

    Returns:
        b_new: New poloidal magnetic coefficients, shape (lm_max, n_r_max), complex
        aj_new: New toroidal magnetic coefficients, shape (lm_max, n_r_max), complex
    """
    b_new = solve_linear(bMat, rhs_b, lm2l, l_values)
    aj_new = solve_linear(jMat, rhs_aj, lm2l, l_values)
    return b_new, aj_new


def apply_magnetic_boundary_conditions(
    rhs_b: torch.Tensor,
    rhs_aj: torch.Tensor,
    topb: torch.Tensor = None,
    botb: torch.Tensor = None,
    topaj: torch.Tensor = None,
    botaj: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply boundary conditions to magnetic RHS arrays.

    For the magnetic field equations:
    - b: Potential field matching at boundaries (insulating)
    - aj: Dirichlet (aj=0) at boundaries (insulating)

    The matrix rows corresponding to boundary conditions are already set up
    to enforce the BCs. This function sets the RHS values appropriately.

    Args:
        rhs_b: Poloidal magnetic RHS, shape (lm_max, n_r_max), complex
        rhs_aj: Toroidal magnetic RHS, shape (lm_max, n_r_max), complex
        topb: Poloidal BC value at CMB for each (l,m), shape (lm_max,), complex
              If None, uses zero
        botb: Poloidal BC value at ICB for each (l,m), shape (lm_max,), complex
              If None, uses zero
        topaj: Toroidal BC value at CMB for each (l,m), shape (lm_max,), complex
               If None, uses zero (insulating BC)
        botaj: Toroidal BC value at ICB for each (l,m), shape (lm_max,), complex
               If None, uses zero (insulating BC)

    Returns:
        rhs_b, rhs_aj with boundary rows set appropriately
    """
    lm_max, n_r_max = rhs_b.shape

    # Make copies to avoid modifying inputs
    rhs_b_bc = rhs_b.clone()
    rhs_aj_bc = rhs_aj.clone()

    # Poloidal magnetic BCs
    if topb is None:
        topb = torch.zeros(lm_max, dtype=rhs_b.dtype, device=rhs_b.device)
    if botb is None:
        botb = torch.zeros(lm_max, dtype=rhs_b.dtype, device=rhs_b.device)

    rhs_b_bc[:, 0] = topb
    rhs_b_bc[:, n_r_max - 1] = botb

    # Toroidal magnetic BCs (Dirichlet, aj=0 at boundaries for insulating)
    if topaj is None:
        topaj = torch.zeros(lm_max, dtype=rhs_aj.dtype, device=rhs_aj.device)
    if botaj is None:
        botaj = torch.zeros(lm_max, dtype=rhs_aj.dtype, device=rhs_aj.device)

    rhs_aj_bc[:, 0] = topaj
    rhs_aj_bc[:, n_r_max - 1] = botaj

    return rhs_b_bc, rhs_aj_bc


def solve_poloidal(
    poloidal_matrix: torch.Tensor,
    rhs_w: torch.Tensor,
    rhs_p: torch.Tensor,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve coupled poloidal-pressure system for each spherical harmonic mode.

    The poloidal system is a 2x2 block matrix:
        [ M_ww   M_wp ] [ w_new ]   [ rhs_w ]
        [ M_pw   M_pp ] [ p_new ] = [ rhs_p ]

    Matrix size: (2*n_r_max) x (2*n_r_max)

    Args:
        poloidal_matrix: Coupled matrices for each l, shape (n_l, 2*n_r_max, 2*n_r_max)
        rhs_w: Poloidal RHS, shape (lm_max, n_r_max), complex
        rhs_p: Pressure RHS, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        l_values: The l values for which matrices are provided, shape (n_l,), int

    Returns:
        w_new: New poloidal coefficients, shape (lm_max, n_r_max), complex
        p_new: New pressure coefficients, shape (lm_max, n_r_max), complex
    """
    lm_max, n_r_max = rhs_w.shape

    # Stack RHS into coupled form: (lm_max, 2*n_r_max)
    rhs_coupled = torch.cat([rhs_w, rhs_p], dim=1)

    # Solve the coupled system
    solution_coupled = solve_linear(poloidal_matrix, rhs_coupled, lm2l, l_values)

    # Split solution back into w and p
    w_new = solution_coupled[:, :n_r_max]
    p_new = solution_coupled[:, n_r_max:]

    return w_new, p_new


def apply_wps_boundary_conditions(
    rhs_w: torch.Tensor,
    rhs_p: torch.Tensor,
    rhs_s: torch.Tensor,
    tops: torch.Tensor = None,
    bots: torch.Tensor = None,
    rnorm: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply boundary conditions to WPS RHS arrays.

    For the WPS system, boundary conditions are:
    - w = 0 at both boundaries (non-penetration)
    - dw = 0 at both boundaries (for no-slip, ktopv=kbotv=2)
    - s = tops at CMB, s = bots at ICB (for fixed entropy, ktops=kbots=1)

    The matrix rows corresponding to boundary conditions are already set up
    to enforce the BCs. This function sets the RHS values appropriately.

    Args:
        rhs_w: Poloidal RHS, shape (lm_max, n_r_max), complex
        rhs_p: Pressure RHS (used for dw BC rows), shape (lm_max, n_r_max), complex
        rhs_s: Entropy RHS, shape (lm_max, n_r_max), complex
        tops: Entropy BC value at CMB for each (l,m), shape (lm_max,), complex
              If None, uses zero (perturbation boundary condition)
        bots: Entropy BC value at ICB for each (l,m), shape (lm_max,), complex
              If None, uses zero (perturbation boundary condition)
        rnorm: Chebyshev normalization factor for BC rows

    Returns:
        rhs_w, rhs_p, rhs_s with boundary rows set appropriately
    """
    lm_max, n_r_max = rhs_w.shape

    # Make copies to avoid modifying inputs
    rhs_w_bc = rhs_w.clone()
    rhs_p_bc = rhs_p.clone()
    rhs_s_bc = rhs_s.clone()

    # Velocity boundary conditions: w = 0 at both boundaries
    rhs_w_bc[:, 0] = 0.0
    rhs_w_bc[:, n_r_max - 1] = 0.0

    # Pressure/dw boundary conditions: dw = 0 at both boundaries (for no-slip)
    rhs_p_bc[:, 0] = 0.0
    rhs_p_bc[:, n_r_max - 1] = 0.0

    # Entropy boundary conditions
    if tops is None:
        tops = torch.zeros(lm_max, dtype=rhs_s.dtype, device=rhs_s.device)
    if bots is None:
        bots = torch.zeros(lm_max, dtype=rhs_s.dtype, device=rhs_s.device)

    # Note: Fortran multiplies BC values by rnorm (see rhs1 assignment)
    # but the matrix BC rows already include rnorm, so the RHS should too
    rhs_s_bc[:, 0] = tops
    rhs_s_bc[:, n_r_max - 1] = bots

    return rhs_w_bc, rhs_p_bc, rhs_s_bc


def apply_ps0_boundary_conditions(
    rhs_s: torch.Tensor,
    rhs_p: torch.Tensor,
    tops: torch.Tensor = None,
    bots: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply boundary conditions to PS0 RHS arrays (l=0 only).

    For the PS0 system (l=0), the boundary conditions are:
    - s = tops at CMB, s = bots at ICB (for fixed entropy, ktops=kbots=1)
    - p(r_cmb) = 0 (Dirichlet pressure BC)

    Args:
        rhs_s: Entropy RHS, shape (n_l0, n_r_max), complex
        rhs_p: Pressure RHS, shape (n_l0, n_r_max), complex
        tops: Entropy BC value at CMB for each l=0 mode, shape (n_l0,), complex
              If None, uses zero
        bots: Entropy BC value at ICB for each l=0 mode, shape (n_l0,), complex
              If None, uses zero

    Returns:
        rhs_s, rhs_p with boundary rows set appropriately
    """
    n_l0, n_r_max = rhs_s.shape

    # Make copies to avoid modifying inputs
    rhs_s_bc = rhs_s.clone()
    rhs_p_bc = rhs_p.clone()

    # Entropy boundary conditions
    if tops is None:
        tops = torch.zeros(n_l0, dtype=rhs_s.dtype, device=rhs_s.device)
    if bots is None:
        bots = torch.zeros(n_l0, dtype=rhs_s.dtype, device=rhs_s.device)

    rhs_s_bc[:, 0] = tops
    rhs_s_bc[:, n_r_max - 1] = bots

    # Pressure BC at CMB: p(r_cmb) = 0
    rhs_p_bc[:, 0] = 0.0

    return rhs_s_bc, rhs_p_bc


def solve_wps(
    wps_matrix: torch.Tensor,
    rhs_w: torch.Tensor,
    rhs_p: torch.Tensor,
    rhs_s: torch.Tensor,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
    ps0_matrix: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve coupled WPS (poloidal-pressure-entropy) system for each spherical harmonic mode.

    In SINGLEMAT mode, the WPS system is a 3x3 block matrix:
        [ M_ww   M_wp   M_ws ] [ w_new ]   [ rhs_w ]
        [ M_pw   M_pp   M_ps ] [ p_new ] = [ rhs_p ]
        [ M_sw   M_sp   M_ss ] [ s_new ]   [ rhs_s ]

    Matrix size: (3*n_r_max) x (3*n_r_max)

    For l=0, uses a special 2x2 PS matrix (ps0_matrix) since w=0 for l=0.

    Args:
        wps_matrix: Coupled matrices for each l, shape (n_l, 3*n_r_max, 3*n_r_max)
        rhs_w: Poloidal RHS, shape (lm_max, n_r_max), complex
        rhs_p: Pressure RHS, shape (lm_max, n_r_max), complex
        rhs_s: Entropy RHS, shape (lm_max, n_r_max), complex
        lm2l: Mapping from lm index to l degree, shape (lm_max,), int
        l_values: The l values for which matrices are provided, shape (n_l,), int
        ps0_matrix: Optional 2x2 matrix for l=0, shape (2*n_r_max, 2*n_r_max)
                    If not provided, extracts PS block from wps_matrix[0].

    Returns:
        w_new: New poloidal coefficients, shape (lm_max, n_r_max), complex
        p_new: New pressure coefficients, shape (lm_max, n_r_max), complex
        s_new: New entropy coefficients, shape (lm_max, n_r_max), complex
    """
    lm_max, n_r_max = rhs_w.shape

    # Initialize outputs
    w_new = torch.zeros_like(rhs_w)
    p_new = torch.zeros_like(rhs_p)
    s_new = torch.zeros_like(rhs_s)

    # Create lookup from l to matrix index
    l_to_idx = {l.item(): i for i, l in enumerate(l_values)}

    # Handle l=0 specially (w=0, solve 2x2 system for p,s)
    if 0 in l_to_idx:
        lm_l0_mask = (lm2l == 0)
        if lm_l0_mask.any():
            lm_l0_indices = torch.where(lm_l0_mask)[0]

            # Get l=0 RHS
            rhs_p_l0 = rhs_p[lm_l0_indices, :]  # (n_l0, n_r_max)
            rhs_s_l0 = rhs_s[lm_l0_indices, :]  # (n_l0, n_r_max)

            # Stack into 2x form
            rhs_ps_l0 = torch.cat([rhs_s_l0, rhs_p_l0], dim=1)  # (n_l0, 2*n_r_max)

            # Get or extract l=0 PS matrix
            if ps0_matrix is not None:
                A_ps = ps0_matrix.to(CDTYPE)
            else:
                # Extract PS block from WPS matrix
                # WPS layout: [W, P, S] so PS block is indices [n_r:2*n_r, 2*n_r:3*n_r] etc
                mat_idx_0 = l_to_idx[0]
                A_full = wps_matrix[mat_idx_0]
                # Extract [M_ss, M_sp; M_ps, M_pp] block (indices for S and P)
                # S is at 2*n_r_max:3*n_r_max, P is at n_r_max:2*n_r_max
                A_ss = A_full[2*n_r_max:, 2*n_r_max:]  # (n_r_max, n_r_max)
                A_sp = A_full[2*n_r_max:, n_r_max:2*n_r_max]  # (n_r_max, n_r_max)
                A_ps = A_full[n_r_max:2*n_r_max, 2*n_r_max:]  # (n_r_max, n_r_max)
                A_pp = A_full[n_r_max:2*n_r_max, n_r_max:2*n_r_max]  # (n_r_max, n_r_max)

                # Stack into 2x2 block form [S, P] order
                A_top = torch.cat([A_ss, A_sp], dim=1)
                A_bot = torch.cat([A_ps, A_pp], dim=1)
                A_ps = torch.cat([A_top, A_bot], dim=0).to(CDTYPE)

            # Solve
            rhs_ps_T = rhs_ps_l0.T  # (2*n_r_max, n_l0)
            sol_ps_T = torch.linalg.solve(A_ps, rhs_ps_T)
            sol_ps = sol_ps_T.T  # (n_l0, 2*n_r_max)

            # Extract s and p (in [S, P] order)
            s_new[lm_l0_indices, :] = sol_ps[:, :n_r_max]
            p_new[lm_l0_indices, :] = sol_ps[:, n_r_max:]
            # w stays zero for l=0

    # Handle l>0 with full 3x3 matrix
    for l_val, mat_idx in l_to_idx.items():
        if l_val == 0:
            continue  # Already handled above

        lm_mask = (lm2l == l_val)
        if not lm_mask.any():
            continue

        lm_indices = torch.where(lm_mask)[0]

        # Get the WPS matrix for this l
        A = wps_matrix[mat_idx].to(CDTYPE)

        # Get RHS for all modes with this l
        rhs_w_l = rhs_w[lm_indices, :]
        rhs_p_l = rhs_p[lm_indices, :]
        rhs_s_l = rhs_s[lm_indices, :]

        # Stack into coupled form
        rhs_coupled = torch.cat([rhs_w_l, rhs_p_l, rhs_s_l], dim=1)  # (n_modes, 3*n_r_max)

        # Solve
        rhs_T = rhs_coupled.T  # (3*n_r_max, n_modes)
        sol_T = torch.linalg.solve(A, rhs_T)
        sol = sol_T.T  # (n_modes, 3*n_r_max)

        # Extract w, p, s
        w_new[lm_indices, :] = sol[:, :n_r_max]
        p_new[lm_indices, :] = sol[:, n_r_max:2*n_r_max]
        s_new[lm_indices, :] = sol[:, 2*n_r_max:]

    return w_new, p_new, s_new
