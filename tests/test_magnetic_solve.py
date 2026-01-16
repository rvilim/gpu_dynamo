"""Tests for magnetic field linear solve.

Tests the solve_magnetic function that solves:
    bMat @ b_new = rhs_b  (poloidal magnetic field)
    jMat @ aj_new = rhs_aj  (toroidal magnetic field)
"""

import pytest
import numpy as np
import torch
from pathlib import Path

from pydynamo.matrices import compute_magnetic_matrices
from pydynamo.solve import solve_magnetic, apply_magnetic_boundary_conditions
from pydynamo.constants import DTYPE, CDTYPE

FORTRAN_DATA_DIR = Path(__file__).parent.parent / "fortran_tests"


def read_cheb_params():
    """Read Chebyshev parameters from Fortran."""
    with open(FORTRAN_DATA_DIR / 'cheb_params.bin', 'rb') as f:
        data = f.read()

    n_r_max = np.frombuffer(data[:4], dtype='>i4')[0]
    rnorm = np.frombuffer(data[4:12], dtype='>f8')[0]
    boundary_fac = np.frombuffer(data[12:20], dtype='>f8')[0]

    return {
        'n_r_max': n_r_max,
        'rnorm': rnorm,
        'boundary_fac': boundary_fac,
    }


def read_cheb_matrix(name):
    """Read a Chebyshev matrix from Fortran (column-major order)."""
    with open(FORTRAN_DATA_DIR / f'cheb_{name}.bin', 'rb') as f:
        data = f.read()

    n_r_max = np.frombuffer(data[:4], dtype='>i4')[0]
    mat_data = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    mat = mat_data.reshape((n_r_max, n_r_max), order='F')
    return mat


def read_chebyshev_matrices():
    """Read all Chebyshev matrices from separate Fortran dump files."""
    params = read_cheb_params()
    return {
        'n_r_max': params['n_r_max'],
        'rMat': read_cheb_matrix('rMat'),
        'drMat': read_cheb_matrix('drMat'),
        'd2rMat': read_cheb_matrix('d2rMat'),
        'rnorm': params['rnorm'],
        'boundary_fac': params['boundary_fac'],
    }


def read_radial_arrays():
    """Read radial arrays from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'radial.bin', 'rb') as f:
        data = f.read()

    offset = 0
    r_cmb = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    r_icb = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8

    n_r_max = 33
    r = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)

    return {
        'r': r,
        'or1': or1,
        'or2': or2,
        'r_cmb': r_cmb,
        'r_icb': r_icb,
    }


def read_time_scheme():
    """Read time scheme parameters from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'time_scheme.bin', 'rb') as f:
        data = f.read()

    offset = 0
    nold = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    nexp = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    nimp = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    alpha = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    dt1 = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    dt2 = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8

    wimp_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wimp = np.frombuffer(data[offset:offset+8*wimp_size], dtype='>f8').astype(np.float64)
    offset += 8 * wimp_size

    wimp_lin_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wimp_lin = np.frombuffer(data[offset:offset+8*wimp_lin_size], dtype='>f8').astype(np.float64)

    return {
        'alpha': alpha,
        'dt1': dt1,
        'wimp_lin': wimp_lin,
    }


class TestMagneticSolveRoundtrip:
    """Test that solve_magnetic gives correct roundtrip: A @ solve(A, b) = b"""

    @classmethod
    def setup_class(cls):
        """Load matrices and parameters."""
        cheb = read_chebyshev_matrices()
        time = read_time_scheme()
        radial = read_radial_arrays()

        cls.n_r_max = cheb['n_r_max']
        cls.rnorm = cheb['rnorm']
        cls.boundary_fac = cheb['boundary_fac']
        cls.rMat = torch.from_numpy(cheb['rMat'].copy())
        cls.drMat = torch.from_numpy(cheb['drMat'].copy())
        cls.d2rMat = torch.from_numpy(cheb['d2rMat'].copy())
        cls.wimp_lin1 = time['wimp_lin'][0]

        # Radial functions from Fortran
        cls.or1 = torch.from_numpy(radial['or1'].copy())
        cls.or2 = torch.from_numpy(radial['or2'].copy())

        # Magnetic parameters for Boussinesq
        cls.opm = 0.2  # 1/Pm = 1/5

    def test_roundtrip_l4(self):
        """Test solve roundtrip for l=4."""
        l = 4
        bMat, jMat = compute_magnetic_matrices(
            l=l,
            rMat=self.rMat,
            drMat=self.drMat,
            d2rMat=self.d2rMat,
            or1=self.or1,
            or2=self.or2,
            opm=self.opm,
            wimp_lin1=self.wimp_lin1,
            rnorm=self.rnorm,
            boundary_fac=self.boundary_fac,
        )

        # Stack for multiple l values (just l=4 here)
        bMat_stack = bMat.unsqueeze(0)  # (1, n_r, n_r)
        jMat_stack = jMat.unsqueeze(0)

        # Create test RHS
        n_modes = 5  # 5 modes with l=4
        lm2l = torch.full((n_modes,), l, dtype=torch.int64)
        l_values = torch.tensor([l])

        # Random complex RHS
        torch.manual_seed(42)
        rhs_b = torch.randn(n_modes, self.n_r_max, dtype=CDTYPE)
        rhs_aj = torch.randn(n_modes, self.n_r_max, dtype=CDTYPE)

        # Solve
        b_new, aj_new = solve_magnetic(bMat_stack, jMat_stack, rhs_b, rhs_aj, lm2l, l_values)

        # Verify roundtrip: A @ x = b
        bMat_complex = bMat.to(CDTYPE)
        jMat_complex = jMat.to(CDTYPE)

        for i in range(n_modes):
            # Poloidal
            rhs_b_recon = bMat_complex @ b_new[i, :]
            rel_err_b = torch.norm(rhs_b_recon - rhs_b[i, :]) / torch.norm(rhs_b[i, :])
            assert rel_err_b < 1e-10, f"Roundtrip b error: {rel_err_b:.2e}"

            # Toroidal
            rhs_aj_recon = jMat_complex @ aj_new[i, :]
            rel_err_aj = torch.norm(rhs_aj_recon - rhs_aj[i, :]) / torch.norm(rhs_aj[i, :])
            assert rel_err_aj < 1e-10, f"Roundtrip aj error: {rel_err_aj:.2e}"

    def test_roundtrip_l16(self):
        """Test solve roundtrip for l=16."""
        l = 16
        bMat, jMat = compute_magnetic_matrices(
            l=l,
            rMat=self.rMat,
            drMat=self.drMat,
            d2rMat=self.d2rMat,
            or1=self.or1,
            or2=self.or2,
            opm=self.opm,
            wimp_lin1=self.wimp_lin1,
            rnorm=self.rnorm,
            boundary_fac=self.boundary_fac,
        )

        # Stack for multiple l values
        bMat_stack = bMat.unsqueeze(0)
        jMat_stack = jMat.unsqueeze(0)

        # Create test RHS
        n_modes = 3
        lm2l = torch.full((n_modes,), l, dtype=torch.int64)
        l_values = torch.tensor([l])

        torch.manual_seed(123)
        rhs_b = torch.randn(n_modes, self.n_r_max, dtype=CDTYPE)
        rhs_aj = torch.randn(n_modes, self.n_r_max, dtype=CDTYPE)

        # Solve
        b_new, aj_new = solve_magnetic(bMat_stack, jMat_stack, rhs_b, rhs_aj, lm2l, l_values)

        # Verify roundtrip
        bMat_complex = bMat.to(CDTYPE)
        jMat_complex = jMat.to(CDTYPE)

        for i in range(n_modes):
            rhs_b_recon = bMat_complex @ b_new[i, :]
            rel_err_b = torch.norm(rhs_b_recon - rhs_b[i, :]) / torch.norm(rhs_b[i, :])
            assert rel_err_b < 1e-10, f"Roundtrip b l=16 error: {rel_err_b:.2e}"

            rhs_aj_recon = jMat_complex @ aj_new[i, :]
            rel_err_aj = torch.norm(rhs_aj_recon - rhs_aj[i, :]) / torch.norm(rhs_aj[i, :])
            assert rel_err_aj < 1e-10, f"Roundtrip aj l=16 error: {rel_err_aj:.2e}"

    def test_matrix_condition_numbers(self):
        """Test that magnetic matrices are well-conditioned for l>=1."""
        for l in [1, 4, 16]:
            bMat, jMat = compute_magnetic_matrices(
                l=l,
                rMat=self.rMat,
                drMat=self.drMat,
                d2rMat=self.d2rMat,
                or1=self.or1,
                or2=self.or2,
                opm=self.opm,
                wimp_lin1=self.wimp_lin1,
                rnorm=self.rnorm,
                boundary_fac=self.boundary_fac,
            )

            cond_b = torch.linalg.cond(bMat.to(CDTYPE))
            cond_j = torch.linalg.cond(jMat.to(CDTYPE))

            # Should be reasonably well-conditioned
            assert cond_b < 1e15, f"bMat l={l} poorly conditioned: {cond_b:.2e}"
            assert cond_j < 1e15, f"jMat l={l} poorly conditioned: {cond_j:.2e}"


class TestMagneticBoundaryConditions:
    """Test magnetic boundary condition application."""

    def test_apply_magnetic_boundary_conditions_zeros(self):
        """Test BC application with default zero values."""
        n_lm = 10
        n_r = 33
        rhs_b = torch.ones(n_lm, n_r, dtype=CDTYPE)
        rhs_aj = torch.ones(n_lm, n_r, dtype=CDTYPE)

        rhs_b_bc, rhs_aj_bc = apply_magnetic_boundary_conditions(rhs_b, rhs_aj)

        # Boundary rows should be zero
        assert torch.allclose(rhs_b_bc[:, 0], torch.zeros(n_lm, dtype=CDTYPE))
        assert torch.allclose(rhs_b_bc[:, -1], torch.zeros(n_lm, dtype=CDTYPE))
        assert torch.allclose(rhs_aj_bc[:, 0], torch.zeros(n_lm, dtype=CDTYPE))
        assert torch.allclose(rhs_aj_bc[:, -1], torch.zeros(n_lm, dtype=CDTYPE))

        # Interior should be unchanged
        assert torch.allclose(rhs_b_bc[:, 1:-1], torch.ones(n_lm, n_r-2, dtype=CDTYPE))
        assert torch.allclose(rhs_aj_bc[:, 1:-1], torch.ones(n_lm, n_r-2, dtype=CDTYPE))

    def test_apply_magnetic_boundary_conditions_custom(self):
        """Test BC application with custom values."""
        n_lm = 5
        n_r = 33
        rhs_b = torch.zeros(n_lm, n_r, dtype=CDTYPE)
        rhs_aj = torch.zeros(n_lm, n_r, dtype=CDTYPE)

        topb = torch.ones(n_lm, dtype=CDTYPE) * 2.0
        botb = torch.ones(n_lm, dtype=CDTYPE) * 3.0
        topaj = torch.ones(n_lm, dtype=CDTYPE) * 4.0
        botaj = torch.ones(n_lm, dtype=CDTYPE) * 5.0

        rhs_b_bc, rhs_aj_bc = apply_magnetic_boundary_conditions(
            rhs_b, rhs_aj, topb, botb, topaj, botaj
        )

        assert torch.allclose(rhs_b_bc[:, 0], topb)
        assert torch.allclose(rhs_b_bc[:, -1], botb)
        assert torch.allclose(rhs_aj_bc[:, 0], topaj)
        assert torch.allclose(rhs_aj_bc[:, -1], botaj)

    def test_inputs_not_modified(self):
        """Test that original arrays are not modified."""
        n_lm = 5
        n_r = 33
        rhs_b = torch.ones(n_lm, n_r, dtype=CDTYPE)
        rhs_aj = torch.ones(n_lm, n_r, dtype=CDTYPE)

        rhs_b_orig = rhs_b.clone()
        rhs_aj_orig = rhs_aj.clone()

        apply_magnetic_boundary_conditions(rhs_b, rhs_aj)

        assert torch.allclose(rhs_b, rhs_b_orig)
        assert torch.allclose(rhs_aj, rhs_aj_orig)
