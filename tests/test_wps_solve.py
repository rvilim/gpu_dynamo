"""Test WPS solve against Fortran reference data.

Tests the coupled WPS (poloidal-pressure-entropy) linear solve used in SINGLEMAT mode.
"""

import pytest
import numpy as np
import torch
import struct
from pathlib import Path

from pydynamo.solve import solve_wps
from pydynamo.matrices import compute_wps_matrix
from pydynamo.blocking import get_lm_blocking

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for solve comparison
# Solve may have larger errors than matrix construction
RTOL = 1e-10
ATOL = 1e-10


def read_wps_rhs():
    """Read WPS RHS vectors from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'wps_rhs.bin', 'rb') as f:
        data = f.read()

    offset = 0

    # Read header
    llm, ulm = struct.unpack('>2i', data[offset:offset+8])
    offset += 8
    n_r_max = struct.unpack('>i', data[offset:offset+4])[0]
    offset += 4

    n_lm = ulm - llm + 1

    def read_complex_array(n_lm, n_r):
        nonlocal offset
        total_bytes = n_lm * n_r * 16
        raw = np.frombuffer(data[offset:offset+total_bytes], dtype='>f8')
        offset += total_bytes
        # Complex interleaved
        arr = (raw[0::2] + 1j * raw[1::2]).reshape(n_lm, n_r, order='F')
        return arr

    rhs_w = read_complex_array(n_lm, n_r_max)
    rhs_p = read_complex_array(n_lm, n_r_max)
    rhs_s = read_complex_array(n_lm, n_r_max)

    return {
        'llm': llm,
        'ulm': ulm,
        'n_r_max': n_r_max,
        'rhs_w': rhs_w,
        'rhs_p': rhs_p,
        'rhs_s': rhs_s,
    }


def read_linear_solve_solution():
    """Read linear solve solution from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'linear_solve_solution.bin', 'rb') as f:
        data = f.read()

    offset = 0

    llm, ulm = struct.unpack('>2i', data[offset:offset+8])
    offset += 8
    n_r_max = struct.unpack('>i', data[offset:offset+4])[0]
    offset += 4

    n_lm = ulm - llm + 1

    def read_complex_array(n_lm, n_r):
        nonlocal offset
        total_bytes = n_lm * n_r * 16
        raw = np.frombuffer(data[offset:offset+total_bytes], dtype='>f8')
        offset += total_bytes
        # Fortran column-major order
        arr = (raw[0::2] + 1j * raw[1::2]).reshape(n_lm, n_r, order='F')
        return arr

    w = read_complex_array(n_lm, n_r_max)
    p = read_complex_array(n_lm, n_r_max)
    s = read_complex_array(n_lm, n_r_max)

    return {
        'llm': llm,
        'ulm': ulm,
        'n_r_max': n_r_max,
        'w': w,
        'p': p,
        's': s,
    }


def read_wps_solve_consistent():
    """Read WPS RHS (with BCs applied) and solution from consistent dump.

    This file contains RHS and solution from the same solve call,
    ensuring they are from the same time step.

    The RHS has boundary conditions already applied:
    - w: 0 at CMB and ICB (stress-free)
    - p: 0 at CMB and ICB
    - s: tops at CMB, bots at ICB
    """
    with open(FORTRAN_DATA_DIR / 'wps_solve_consistent.bin', 'rb') as f:
        data = f.read()

    offset = 0

    llm, ulm = struct.unpack('>2i', data[offset:offset+8])
    offset += 8
    n_r_max = struct.unpack('>i', data[offset:offset+4])[0]
    offset += 4

    n_lm = ulm - llm + 1

    def read_complex_array(n_lm, n_r):
        nonlocal offset
        total_bytes = n_lm * n_r * 16
        raw = np.frombuffer(data[offset:offset+total_bytes], dtype='>f8')
        offset += total_bytes
        # Fortran column-major order
        arr = (raw[0::2] + 1j * raw[1::2]).reshape(n_lm, n_r, order='F')
        return arr

    # RHS with boundary conditions applied
    rhs_w = read_complex_array(n_lm, n_r_max)
    rhs_p = read_complex_array(n_lm, n_r_max)
    rhs_s = read_complex_array(n_lm, n_r_max)

    # Solution
    w = read_complex_array(n_lm, n_r_max)
    p = read_complex_array(n_lm, n_r_max)
    s = read_complex_array(n_lm, n_r_max)

    return {
        'llm': llm,
        'ulm': ulm,
        'n_r_max': n_r_max,
        'rhs_w': rhs_w,
        'rhs_p': rhs_p,
        'rhs_s': rhs_s,
        'w': w,
        'p': p,
        's': s,
    }


def read_cheb_params():
    """Read Chebyshev parameters from Fortran."""
    with open(FORTRAN_DATA_DIR / 'cheb_params.bin', 'rb') as f:
        data = f.read()
    n_r_max = np.frombuffer(data[:4], dtype='>i4')[0]
    rnorm = np.frombuffer(data[4:12], dtype='>f8')[0]
    boundary_fac = np.frombuffer(data[12:20], dtype='>f8')[0]
    return {'n_r_max': n_r_max, 'rnorm': rnorm, 'boundary_fac': boundary_fac}


def read_cheb_matrix(name):
    """Read a Chebyshev matrix from Fortran (column-major order)."""
    with open(FORTRAN_DATA_DIR / f'cheb_{name}.bin', 'rb') as f:
        data = f.read()
    n_r_max = np.frombuffer(data[:4], dtype='>i4')[0]
    mat_data = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    mat = mat_data.reshape((n_r_max, n_r_max), order='F')
    return mat


def read_radial_arrays():
    """Read radial arrays from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'radial.bin', 'rb') as f:
        data = f.read()
    offset = 16  # Skip r_cmb, r_icb
    n_r_max = 33
    r = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    return {'r': r, 'or1': or1, 'or2': or2}


def read_entropy_coeffs():
    """Read entropy coefficients from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'entropy_coeffs.bin', 'rb') as f:
        data = f.read()
    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    l_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    opr = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    kappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    dLkappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    hdif_S = np.frombuffer(data[offset:offset+8*(l_max+1)], dtype='>f8')
    return {'n_r_max': n_r_max, 'l_max': l_max, 'opr': opr, 'kappa': kappa, 'dLkappa': dLkappa, 'hdif_S': hdif_S}


def read_time_scheme():
    """Read time scheme parameters from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'time_scheme.bin', 'rb') as f:
        data = f.read()
    offset = 12  # Skip nold, nexp, nimp
    alpha = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    dt1 = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8 + 8  # Skip dt2
    wimp_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wimp = np.frombuffer(data[offset:offset+8*wimp_size], dtype='>f8')
    offset += 8 * wimp_size
    wimp_lin_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wimp_lin = np.frombuffer(data[offset:offset+8*wimp_lin_size], dtype='>f8')
    return {'alpha': alpha, 'dt1': dt1, 'wimp_lin': wimp_lin}


def read_buoyancy_params():
    """Read buoyancy parameters for WPS coupling terms."""
    with open(FORTRAN_DATA_DIR / 'buoyancy_params.bin', 'rb') as f:
        data = f.read()
    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    BuoFac = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    rgrav = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    rho0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    orho1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    dentropy0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    return {
        'n_r_max': n_r_max,
        'BuoFac': BuoFac,
        'rgrav': rgrav,
        'rho0': rho0,
        'orho1': orho1,
        'dentropy0': dentropy0,
    }


def read_poloidal_radial_params():
    """Read radial parameters for poloidal equation from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_radial_params.bin', 'rb') as f:
        data = f.read()
    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    visc = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    dLvisc = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    beta = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    dbeta = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    return {
        'n_r_max': n_r_max,
        'visc': visc,
        'dLvisc': dLvisc,
        'beta': beta,
        'dbeta': dbeta,
        'or1': or1,
        'or2': or2,
    }


def read_poloidal_hdif_V():
    """Read hyperdiffusion array for velocity from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_hdif_V.bin', 'rb') as f:
        data = f.read()
    l_max = np.frombuffer(data[:4], dtype='>i4')[0]
    hdif_V = np.frombuffer(data[4:], dtype='>f8')
    return {'l_max': l_max, 'hdif_V': hdif_V}


def read_blocking():
    """Read blocking arrays from Fortran."""
    with open(FORTRAN_DATA_DIR / 'truncation.bin', 'rb') as f:
        data = f.read()
    values = struct.unpack('>8i', data)
    l_max = values[4]
    lm_max = values[7]

    with open(FORTRAN_DATA_DIR / 'blocking.bin', 'rb') as f:
        data = f.read()
    lm2l = np.frombuffer(data[:4*lm_max], dtype='>i4').astype(np.int64)
    return {'lm2l': lm2l, 'lm_max': lm_max, 'l_max': l_max}


class TestWPSSolveRoundtrip:
    """Test WPS solve roundtrip: A @ solve(A, b) = b."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.cheb_params = read_cheb_params()
        self.radial = read_radial_arrays()
        self.pp = read_poloidal_radial_params()
        self.ec = read_entropy_coeffs()
        self.hdif = read_poloidal_hdif_V()
        self.buoy = read_buoyancy_params()
        self.ts = read_time_scheme()
        self.blocking = read_blocking()

    def _build_wps_matrix(self, l: int):
        """Build WPS matrix for a single l value."""
        rMat = torch.from_numpy(read_cheb_matrix('rMat').astype(np.float64))
        drMat = torch.from_numpy(read_cheb_matrix('drMat').astype(np.float64))
        d2rMat = torch.from_numpy(read_cheb_matrix('d2rMat').astype(np.float64))
        d3rMat = torch.from_numpy(read_cheb_matrix('d3rMat').astype(np.float64))
        or1 = torch.from_numpy(self.radial['or1'].astype(np.float64))
        or2 = torch.from_numpy(self.radial['or2'].astype(np.float64))
        visc = torch.from_numpy(self.pp['visc'].astype(np.float64))
        dLvisc = torch.from_numpy(self.pp['dLvisc'].astype(np.float64))
        beta = torch.from_numpy(self.pp['beta'].astype(np.float64))
        dbeta = torch.from_numpy(self.pp['dbeta'].astype(np.float64))
        kappa = torch.from_numpy(self.ec['kappa'].astype(np.float64))
        dLkappa = torch.from_numpy(self.ec['dLkappa'].astype(np.float64))
        rgrav = torch.from_numpy(self.buoy['rgrav'].astype(np.float64))
        rho0 = torch.from_numpy(self.buoy['rho0'].astype(np.float64))
        orho1 = torch.from_numpy(self.buoy['orho1'].astype(np.float64))
        dentropy0 = torch.from_numpy(self.buoy['dentropy0'].astype(np.float64))
        hdif_V = torch.from_numpy(self.hdif['hdif_V'].astype(np.float64))
        hdif_S = torch.from_numpy(self.ec['hdif_S'].astype(np.float64))

        return compute_wps_matrix(
            l=l,
            rMat=rMat,
            drMat=drMat,
            d2rMat=d2rMat,
            d3rMat=d3rMat,
            or1=or1,
            or2=or2,
            visc=visc,
            dLvisc=dLvisc,
            beta=beta,
            dbeta=dbeta,
            kappa=kappa,
            dLkappa=dLkappa,
            rgrav=rgrav,
            rho0=rho0,
            orho1=orho1,
            dentropy0=dentropy0,
            hdif_V=hdif_V,
            hdif_S=hdif_S,
            BuoFac=self.buoy['BuoFac'],
            opr=self.ec['opr'],
            wimp_lin1=self.ts['wimp_lin'][0],
            rnorm=self.cheb_params['rnorm'],
            boundary_fac=self.cheb_params['boundary_fac'],
        )

    def test_roundtrip_l4(self):
        """Test A @ solve(A, b) = b for l=4."""
        n_r_max = self.cheb_params['n_r_max']
        mat = self._build_wps_matrix(4)

        # Random RHS
        torch.manual_seed(42)
        b = torch.randn(3 * n_r_max, dtype=torch.complex128)

        # Solve
        A = mat.to(torch.complex128)
        x = torch.linalg.solve(A, b)

        # Check A @ x = b
        residual = A @ x - b
        rel_error = torch.norm(residual) / torch.norm(b)

        assert rel_error < 1e-10, f"Roundtrip failed: relative error = {rel_error:.2e}"

    def test_roundtrip_l16(self):
        """Test A @ solve(A, b) = b for l=16."""
        n_r_max = self.cheb_params['n_r_max']
        mat = self._build_wps_matrix(16)

        torch.manual_seed(123)
        b = torch.randn(3 * n_r_max, dtype=torch.complex128)

        A = mat.to(torch.complex128)
        x = torch.linalg.solve(A, b)

        residual = A @ x - b
        rel_error = torch.norm(residual) / torch.norm(b)

        assert rel_error < 1e-10, f"Roundtrip failed: relative error = {rel_error:.2e}"

    def test_matrix_condition_numbers(self):
        """Verify matrices are reasonably conditioned for l>=1."""
        for l in [1, 4, 8, 16]:
            mat = self._build_wps_matrix(l)
            cond = torch.linalg.cond(mat).item()
            # High condition numbers are expected, but should be finite
            assert np.isfinite(cond), f"Matrix for l={l} has non-finite condition number"
            assert cond < 1e15, f"Matrix for l={l} is too ill-conditioned: cond={cond:.2e}"


class TestWPSSolve:
    """Test WPS solve against Fortran solution.

    Tests use consistent RHS and solution dump from the same time step.
    The RHS has boundary conditions already applied.
    Note: These tests skip l=0 (requires special ps0Mat).
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        # Use consistent dump with RHS+solution from same time step
        self.consistent = read_wps_solve_consistent()
        self.cheb_params = read_cheb_params()
        self.radial = read_radial_arrays()
        self.pp = read_poloidal_radial_params()
        self.ec = read_entropy_coeffs()
        self.hdif = read_poloidal_hdif_V()
        self.buoy = read_buoyancy_params()
        self.ts = read_time_scheme()
        self.blocking = read_blocking()

    def _build_wps_matrices(self):
        """Build WPS matrices for all l values."""
        l_max = self.ec['l_max']
        n_r_max = self.cheb_params['n_r_max']

        rMat = torch.from_numpy(read_cheb_matrix('rMat').astype(np.float64))
        drMat = torch.from_numpy(read_cheb_matrix('drMat').astype(np.float64))
        d2rMat = torch.from_numpy(read_cheb_matrix('d2rMat').astype(np.float64))
        d3rMat = torch.from_numpy(read_cheb_matrix('d3rMat').astype(np.float64))
        or1 = torch.from_numpy(self.radial['or1'].astype(np.float64))
        or2 = torch.from_numpy(self.radial['or2'].astype(np.float64))
        visc = torch.from_numpy(self.pp['visc'].astype(np.float64))
        dLvisc = torch.from_numpy(self.pp['dLvisc'].astype(np.float64))
        beta = torch.from_numpy(self.pp['beta'].astype(np.float64))
        dbeta = torch.from_numpy(self.pp['dbeta'].astype(np.float64))
        kappa = torch.from_numpy(self.ec['kappa'].astype(np.float64))
        dLkappa = torch.from_numpy(self.ec['dLkappa'].astype(np.float64))
        rgrav = torch.from_numpy(self.buoy['rgrav'].astype(np.float64))
        rho0 = torch.from_numpy(self.buoy['rho0'].astype(np.float64))
        orho1 = torch.from_numpy(self.buoy['orho1'].astype(np.float64))
        dentropy0 = torch.from_numpy(self.buoy['dentropy0'].astype(np.float64))
        hdif_V = torch.from_numpy(self.hdif['hdif_V'].astype(np.float64))
        hdif_S = torch.from_numpy(self.ec['hdif_S'].astype(np.float64))

        matrices = []
        for l in range(l_max + 1):
            mat = compute_wps_matrix(
                l=l,
                rMat=rMat,
                drMat=drMat,
                d2rMat=d2rMat,
                d3rMat=d3rMat,
                or1=or1,
                or2=or2,
                visc=visc,
                dLvisc=dLvisc,
                beta=beta,
                dbeta=dbeta,
                kappa=kappa,
                dLkappa=dLkappa,
                rgrav=rgrav,
                rho0=rho0,
                orho1=orho1,
                dentropy0=dentropy0,
                hdif_V=hdif_V,
                hdif_S=hdif_S,
                BuoFac=self.buoy['BuoFac'],
                opr=self.ec['opr'],
                wimp_lin1=self.ts['wimp_lin'][0],
                rnorm=self.cheb_params['rnorm'],
                boundary_fac=self.cheb_params['boundary_fac'],
            )
            matrices.append(mat)

        return torch.stack(matrices)  # (l_max+1, 3*n_r_max, 3*n_r_max)

    def test_solve_with_fortran_matrix(self):
        """Verify solve using preconditioned Fortran matrix gives machine precision.

        This test derives the RHS from the Fortran solution, then solves
        and verifies we get back the same solution. This confirms the
        linear solve algorithm works correctly with the Fortran matrix.
        """
        # Read preconditioned matrix for l=16
        from pathlib import Path
        FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

        with open(FORTRAN_DATA_DIR / 'wps_matrix_l16.bin', 'rb') as f:
            data = f.read()
        offset = 0
        l_read = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
        offset += 4
        n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
        offset += 4
        mat_size = 3 * n_r_max
        wpsMat = np.frombuffer(data[offset:offset+8*mat_size*mat_size], dtype='>f8')
        offset += 8 * mat_size * mat_size
        wpsMat = wpsMat.reshape((mat_size, mat_size), order='F')
        wpsMat_fac = np.frombuffer(data[offset:offset+8*mat_size*2], dtype='>f8')
        wpsMat_fac = wpsMat_fac.reshape((mat_size, 2), order='F')

        # Get Fortran solution for lm=131 (l=16, m=10)
        lm_idx = 131
        w_f = self.consistent['w'][lm_idx]
        p_f = self.consistent['p'][lm_idx]
        s_f = self.consistent['s'][lm_idx]
        x_f = np.concatenate([w_f, p_f, s_f])

        # Derive RHS from solution: rhs_prec = A @ y, where y = x / fac(:,1)
        A_prec = wpsMat.astype(np.complex128)
        fac = wpsMat_fac
        y_f = x_f / fac[:, 1]
        rhs_prec = A_prec @ y_f

        # Solve using this RHS
        y_py = np.linalg.solve(A_prec, rhs_prec)
        x_py = y_py * fac[:, 1]

        # Verify roundtrip
        rel_error = np.linalg.norm(x_py - x_f) / np.linalg.norm(x_f)
        assert rel_error < 1e-12, \
            f"Solve with Fortran matrix failed: rel_error={rel_error:.2e}"

    def test_solve_wps_entropy(self):
        """Test that solve_wps entropy output matches Fortran for l>=1."""
        wps_matrix = self._build_wps_matrices()
        l_max = self.ec['l_max']

        # Skip l=0 (requires special ps0Mat not yet implemented)
        l_values = torch.arange(1, l_max + 1)  # Start from l=1
        lm2l = torch.from_numpy(self.blocking['lm2l'])

        # Create mask for l>=1 only
        l_ge_1_mask = lm2l >= 1

        # Convert RHS to torch tensors (RHS has BCs already applied)
        rhs_w = torch.from_numpy(self.consistent['rhs_w'].astype(np.complex128))
        rhs_p = torch.from_numpy(self.consistent['rhs_p'].astype(np.complex128))
        rhs_s = torch.from_numpy(self.consistent['rhs_s'].astype(np.complex128))

        # Solve using pydynamo (only l>=1)
        w_py, p_py, s_py = solve_wps(wps_matrix[1:], rhs_w, rhs_p, rhs_s, lm2l, l_values)

        # Compare entropy against Fortran (only for l>=1 modes)
        s_fortran = self.consistent['s']
        s_py_np = s_py.numpy()

        # Only compare l>=1 modes
        s_py_l1plus = s_py_np[l_ge_1_mask.numpy()]
        s_fortran_l1plus = s_fortran[l_ge_1_mask.numpy()]

        diff = np.abs(s_py_l1plus - s_fortran_l1plus)
        max_diff = diff.max()

        # Report relative error for non-zero entries
        s_norm = np.abs(s_fortran_l1plus).max()
        rel_error = max_diff / s_norm if s_norm > 1e-15 else max_diff

        assert rel_error < RTOL, \
            f"Entropy solution mismatch (l>=1): max diff={max_diff:.6e}, rel error={rel_error:.6e}"

    def test_solve_wps_pressure(self):
        """Test that solve_wps pressure output matches Fortran for l>=1."""
        wps_matrix = self._build_wps_matrices()
        l_max = self.ec['l_max']

        # Skip l=0 (requires special ps0Mat not yet implemented)
        l_values = torch.arange(1, l_max + 1)
        lm2l = torch.from_numpy(self.blocking['lm2l'])
        l_ge_1_mask = lm2l >= 1

        # RHS has BCs already applied
        rhs_w = torch.from_numpy(self.consistent['rhs_w'].astype(np.complex128))
        rhs_p = torch.from_numpy(self.consistent['rhs_p'].astype(np.complex128))
        rhs_s = torch.from_numpy(self.consistent['rhs_s'].astype(np.complex128))

        w_py, p_py, s_py = solve_wps(wps_matrix[1:], rhs_w, rhs_p, rhs_s, lm2l, l_values)

        p_fortran = self.consistent['p']
        p_py_np = p_py.numpy()

        # Only compare l>=1 modes
        p_py_l1plus = p_py_np[l_ge_1_mask.numpy()]
        p_fortran_l1plus = p_fortran[l_ge_1_mask.numpy()]

        diff = np.abs(p_py_l1plus - p_fortran_l1plus)
        max_diff = diff.max()

        p_norm = np.abs(p_fortran_l1plus).max()
        rel_error = max_diff / p_norm if p_norm > 1e-15 else max_diff

        assert rel_error < RTOL, \
            f"Pressure solution mismatch (l>=1): max diff={max_diff:.6e}, rel error={rel_error:.6e}"

    def test_solve_wps_poloidal(self):
        """Test that solve_wps poloidal output matches Fortran for l>=1."""
        wps_matrix = self._build_wps_matrices()
        l_max = self.ec['l_max']

        # Skip l=0 (requires special ps0Mat not yet implemented)
        l_values = torch.arange(1, l_max + 1)
        lm2l = torch.from_numpy(self.blocking['lm2l'])
        l_ge_1_mask = lm2l >= 1

        # RHS has BCs already applied
        rhs_w = torch.from_numpy(self.consistent['rhs_w'].astype(np.complex128))
        rhs_p = torch.from_numpy(self.consistent['rhs_p'].astype(np.complex128))
        rhs_s = torch.from_numpy(self.consistent['rhs_s'].astype(np.complex128))

        w_py, p_py, s_py = solve_wps(wps_matrix[1:], rhs_w, rhs_p, rhs_s, lm2l, l_values)

        w_fortran = self.consistent['w']
        w_py_np = w_py.numpy()

        # Only compare l>=1 modes
        w_py_l1plus = w_py_np[l_ge_1_mask.numpy()]
        w_fortran_l1plus = w_fortran[l_ge_1_mask.numpy()]

        diff = np.abs(w_py_l1plus - w_fortran_l1plus)
        max_diff = diff.max()

        w_norm = np.abs(w_fortran_l1plus).max()
        rel_error = max_diff / w_norm if w_norm > 1e-15 else max_diff

        assert rel_error < RTOL, \
            f"Poloidal solution mismatch (l>=1): max diff={max_diff:.6e}, rel error={rel_error:.6e}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
