"""Tests for full time step integration.

Tests the timestep module that orchestrates a complete time step:
1. Toroidal velocity (Z) update
2. WPS coupled update (W, P, S)
3. Magnetic field (B, AJ) update

Uses roundtrip verification since consistent Fortran data is not available.
"""

import pytest
import numpy as np
import torch
from pathlib import Path

from pydynamo.timestep import (
    compute_cnab2_weights,
    update_toroidal,
    update_wps,
    update_magnetic,
    do_single_timestep,
    TimeSchemeWeights,
)
from pydynamo.matrices import (
    compute_toroidal_matrix,
    compute_wps_matrix,
    compute_ps0_matrix,
    compute_magnetic_matrices,
)
from pydynamo.dct import dct1_complex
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
    """Read all Chebyshev matrices."""
    params = read_cheb_params()
    return {
        'n_r_max': params['n_r_max'],
        'rMat': read_cheb_matrix('rMat'),
        'drMat': read_cheb_matrix('drMat'),
        'd2rMat': read_cheb_matrix('d2rMat'),
        'd3rMat': read_cheb_matrix('d3rMat'),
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


class TestTimeSchemeWeights:
    """Test CNAB2 weight computation."""

    def test_weights_alpha_06(self):
        """Test weights with alpha=0.6 (MagIC default)."""
        alpha = 0.6
        dt = 1e-4

        weights = compute_cnab2_weights(alpha, dt)

        assert weights.wimp1 == 1.0
        assert abs(weights.wimp_lin1 - alpha * dt) < 1e-16
        assert abs(weights.wimp_lin2 - (1 - alpha) * dt) < 1e-16
        assert abs(weights.wexp1 - 1.5 * dt) < 1e-16
        assert abs(weights.wexp2 - (-0.5 * dt)) < 1e-16

    def test_weights_alpha_05(self):
        """Test weights with alpha=0.5 (pure Crank-Nicolson)."""
        alpha = 0.5
        dt = 2e-4

        weights = compute_cnab2_weights(alpha, dt)

        assert weights.wimp_lin1 == 0.5 * dt
        assert weights.wimp_lin2 == 0.5 * dt

    def test_weights_sum(self):
        """Test that explicit weights sum correctly."""
        alpha = 0.6
        dt = 1e-4

        weights = compute_cnab2_weights(alpha, dt)

        # For constant dt, wexp1 + wexp2 = dt
        assert abs((weights.wexp1 + weights.wexp2) - dt) < 1e-16


class TestUpdateToroidal:
    """Test toroidal velocity update."""

    @classmethod
    def setup_class(cls):
        """Load matrices and parameters."""
        cheb = read_chebyshev_matrices()
        radial = read_radial_arrays()

        cls.n_r_max = cheb['n_r_max']
        cls.rnorm = cheb['rnorm']
        cls.boundary_fac = cheb['boundary_fac']
        cls.rMat = torch.from_numpy(cheb['rMat'].copy())
        cls.drMat = torch.from_numpy(cheb['drMat'].copy())
        cls.d2rMat = torch.from_numpy(cheb['d2rMat'].copy())

        cls.or1 = torch.from_numpy(radial['or1'].copy())
        cls.or2 = torch.from_numpy(radial['or2'].copy())

        # Build matrices for l=4 and l=8
        cls.l_values = torch.tensor([4, 8])
        cls.lm2l = torch.tensor([4, 4, 4, 8, 8, 8])  # 3 modes at l=4, 3 at l=8

        # Physical parameters (Boussinesq)
        visc = torch.ones(cls.n_r_max, dtype=DTYPE)
        dLvisc = torch.zeros(cls.n_r_max, dtype=DTYPE)
        beta = torch.zeros(cls.n_r_max, dtype=DTYPE)
        dbeta = torch.zeros(cls.n_r_max, dtype=DTYPE)
        hdif_V = torch.ones(17, dtype=DTYPE)

        # Time scheme
        cls.wimp_lin1 = 6e-5

        # Build matrices
        zMat_list = []
        for l in cls.l_values.numpy():
            mat = compute_toroidal_matrix(
                l=int(l),
                rMat=cls.rMat,
                drMat=cls.drMat,
                d2rMat=cls.d2rMat,
                or1=cls.or1,
                or2=cls.or2,
                visc=visc,
                dLvisc=dLvisc,
                beta=beta,
                dbeta=dbeta,
                hdif_V=hdif_V,
                wimp_lin1=cls.wimp_lin1,
                rnorm=cls.rnorm,
                boundary_fac=cls.boundary_fac,
            )
            zMat_list.append(mat)

        cls.zMat = torch.stack(zMat_list)

        cls.weights = compute_cnab2_weights(0.6, 1e-4)

    def test_update_roundtrip(self):
        """Test that update produces consistent results."""
        n_lm = len(self.lm2l)
        torch.manual_seed(42)

        # Random initial state
        z = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        z_impl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        z_expl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        z_expl_old = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)

        # Do update
        z_new, rhs = update_toroidal(
            z, z_impl, z_expl, z_expl_old,
            self.zMat, self.weights, self.lm2l, self.l_values
        )

        # Verify shapes
        assert z_new.shape == z.shape

        # Transform to physical space to check boundary conditions
        # The matrix enforces z(r_boundary) = 0 in physical space, not coefficient space
        z_phys = dct1_complex(z_new)

        # Verify boundary conditions (z=0 at boundaries in physical space)
        assert torch.allclose(z_phys[:, 0], torch.zeros(n_lm, dtype=CDTYPE), atol=1e-10)
        assert torch.allclose(z_phys[:, -1], torch.zeros(n_lm, dtype=CDTYPE), atol=1e-10)

        # Verify not all zeros in interior
        assert torch.abs(z_phys[:, 1:-1]).max() > 0

    def test_deterministic(self):
        """Test that same inputs give same outputs."""
        n_lm = len(self.lm2l)
        torch.manual_seed(123)

        z = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        z_impl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        z_expl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        z_expl_old = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)

        z_new1, _ = update_toroidal(
            z, z_impl, z_expl, z_expl_old,
            self.zMat, self.weights, self.lm2l, self.l_values
        )

        z_new2, _ = update_toroidal(
            z, z_impl, z_expl, z_expl_old,
            self.zMat, self.weights, self.lm2l, self.l_values
        )

        assert torch.allclose(z_new1, z_new2)


class TestUpdateMagnetic:
    """Test magnetic field update."""

    @classmethod
    def setup_class(cls):
        """Load matrices and parameters."""
        cheb = read_chebyshev_matrices()
        radial = read_radial_arrays()

        cls.n_r_max = cheb['n_r_max']
        cls.rnorm = cheb['rnorm']
        cls.boundary_fac = cheb['boundary_fac']
        cls.rMat = torch.from_numpy(cheb['rMat'].copy())
        cls.drMat = torch.from_numpy(cheb['drMat'].copy())
        cls.d2rMat = torch.from_numpy(cheb['d2rMat'].copy())

        cls.or1 = torch.from_numpy(radial['or1'].copy())
        cls.or2 = torch.from_numpy(radial['or2'].copy())

        cls.l_values = torch.tensor([4, 8])
        cls.lm2l = torch.tensor([4, 4, 4, 8, 8, 8])

        # Magnetic parameters
        cls.opm = 0.2
        cls.wimp_lin1 = 6e-5

        # Build matrices
        bMat_list = []
        jMat_list = []
        for l in cls.l_values.numpy():
            bMat, jMat = compute_magnetic_matrices(
                l=int(l),
                rMat=cls.rMat,
                drMat=cls.drMat,
                d2rMat=cls.d2rMat,
                or1=cls.or1,
                or2=cls.or2,
                opm=cls.opm,
                wimp_lin1=cls.wimp_lin1,
                rnorm=cls.rnorm,
                boundary_fac=cls.boundary_fac,
            )
            bMat_list.append(bMat)
            jMat_list.append(jMat)

        cls.bMat = torch.stack(bMat_list)
        cls.jMat = torch.stack(jMat_list)

        cls.weights = compute_cnab2_weights(0.6, 1e-4)

    def test_update_roundtrip(self):
        """Test magnetic update roundtrip."""
        n_lm = len(self.lm2l)
        torch.manual_seed(42)

        b = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        aj = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        b_impl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        aj_impl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        b_expl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        aj_expl = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        b_expl_old = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)
        aj_expl_old = torch.randn(n_lm, self.n_r_max, dtype=CDTYPE)

        b_new, aj_new = update_magnetic(
            b, aj, b_impl, aj_impl,
            b_expl, aj_expl, b_expl_old, aj_expl_old,
            self.bMat, self.jMat, self.weights, self.lm2l, self.l_values
        )

        # Verify shapes
        assert b_new.shape == b.shape
        assert aj_new.shape == aj.shape

        # Transform to physical space to check boundary conditions
        aj_phys = dct1_complex(aj_new)

        # Verify aj boundary conditions (insulating: aj=0 at boundaries in physical space)
        assert torch.allclose(aj_phys[:, 0], torch.zeros(n_lm, dtype=CDTYPE), atol=1e-10)
        assert torch.allclose(aj_phys[:, -1], torch.zeros(n_lm, dtype=CDTYPE), atol=1e-10)


class TestFullTimestep:
    """Test complete time step."""

    @classmethod
    def setup_class(cls):
        """Build all matrices needed for a time step."""
        cheb = read_chebyshev_matrices()
        radial = read_radial_arrays()

        cls.n_r_max = cheb['n_r_max']
        cls.rnorm = cheb['rnorm']
        cls.boundary_fac = cheb['boundary_fac']
        cls.rMat = torch.from_numpy(cheb['rMat'].copy())
        cls.drMat = torch.from_numpy(cheb['drMat'].copy())
        cls.d2rMat = torch.from_numpy(cheb['d2rMat'].copy())
        cls.d3rMat = torch.from_numpy(cheb['d3rMat'].copy())

        cls.or1 = torch.from_numpy(radial['or1'].copy())
        cls.or2 = torch.from_numpy(radial['or2'].copy())

        # Use l=4, 8 for simplicity (l=0 requires special handling)
        # TODO: Add l=0 test when do_single_timestep supports separate l_values
        cls.l_values = torch.tensor([4, 8])
        # 3 modes at l=4, 3 modes at l=8
        cls.lm2l = torch.tensor([4, 4, 4, 8, 8, 8])
        cls.n_lm = len(cls.lm2l)

        # Physical parameters
        cls.wimp_lin1 = 6e-5
        cls.opm = 0.2
        cls.opr = 1.0
        cls.BuoFac = 1.0

        visc = torch.ones(cls.n_r_max, dtype=DTYPE)
        dLvisc = torch.zeros(cls.n_r_max, dtype=DTYPE)
        beta = torch.zeros(cls.n_r_max, dtype=DTYPE)
        dbeta = torch.zeros(cls.n_r_max, dtype=DTYPE)
        kappa = torch.ones(cls.n_r_max, dtype=DTYPE)
        dLkappa = torch.zeros(cls.n_r_max, dtype=DTYPE)  # d(log kappa)/dr = 0 for Boussinesq
        rgrav = torch.ones(cls.n_r_max, dtype=DTYPE)
        rho0 = torch.ones(cls.n_r_max, dtype=DTYPE)
        orho1 = torch.ones(cls.n_r_max, dtype=DTYPE)  # 1/rho_0 = 1 for Boussinesq
        dentropy0 = torch.zeros(cls.n_r_max, dtype=DTYPE)
        hdif_V = torch.ones(17, dtype=DTYPE)
        hdif_S = torch.ones(17, dtype=DTYPE)

        # Build toroidal matrices
        zMat_list = []
        for l in cls.l_values.numpy():
            mat = compute_toroidal_matrix(
                l=int(l),
                rMat=cls.rMat,
                drMat=cls.drMat,
                d2rMat=cls.d2rMat,
                or1=cls.or1,
                or2=cls.or2,
                visc=visc,
                dLvisc=dLvisc,
                beta=beta,
                dbeta=dbeta,
                hdif_V=hdif_V,
                wimp_lin1=cls.wimp_lin1,
                rnorm=cls.rnorm,
                boundary_fac=cls.boundary_fac,
            )
            zMat_list.append(mat)
        cls.zMat = torch.stack(zMat_list)

        # Build WPS matrices
        wpsMat_list = []
        for l in cls.l_values.numpy():
            mat = compute_wps_matrix(
                l=int(l),
                rMat=cls.rMat,
                drMat=cls.drMat,
                d2rMat=cls.d2rMat,
                d3rMat=cls.d3rMat,
                or1=cls.or1,
                or2=cls.or2,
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
                BuoFac=cls.BuoFac,
                opr=cls.opr,
                wimp_lin1=cls.wimp_lin1,
                rnorm=cls.rnorm,
                boundary_fac=cls.boundary_fac,
            )
            wpsMat_list.append(mat)
        cls.wpsMat = torch.stack(wpsMat_list)

        # Build PS0 matrix for l=0
        cls.ps0Mat = compute_ps0_matrix(
            rMat=cls.rMat,
            drMat=cls.drMat,
            d2rMat=cls.d2rMat,
            or1=cls.or1,
            or2=cls.or2,
            kappa=kappa,
            dLkappa=dLkappa,
            rgrav=rgrav,
            rho0=rho0,
            BuoFac=cls.BuoFac,
            opr=cls.opr,
            wimp_lin1=cls.wimp_lin1,
            rnorm=cls.rnorm,
            boundary_fac=cls.boundary_fac,
        )

        # Build magnetic matrices
        bMat_list = []
        jMat_list = []
        for l in cls.l_values.numpy():
            bMat, jMat = compute_magnetic_matrices(
                l=int(l),
                rMat=cls.rMat,
                drMat=cls.drMat,
                d2rMat=cls.d2rMat,
                or1=cls.or1,
                or2=cls.or2,
                opm=cls.opm,
                wimp_lin1=cls.wimp_lin1,
                rnorm=cls.rnorm,
                boundary_fac=cls.boundary_fac,
            )
            bMat_list.append(bMat)
            jMat_list.append(jMat)
        cls.bMat = torch.stack(bMat_list)
        cls.jMat = torch.stack(jMat_list)

        cls.weights = compute_cnab2_weights(0.6, 1e-4)

    def test_full_timestep_runs(self):
        """Test that full timestep completes without error."""
        torch.manual_seed(42)

        # Random initial state
        z = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        w = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        p = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        s = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        b = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        aj = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)

        # Random impl/expl arrays
        z_impl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        w_impl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        p_impl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        s_impl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        b_impl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        aj_impl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)

        z_expl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        w_expl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        p_expl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        s_expl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        b_expl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        aj_expl = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)

        z_expl_old = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        w_expl_old = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        p_expl_old = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        s_expl_old = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        b_expl_old = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)
        aj_expl_old = torch.randn(self.n_lm, self.n_r_max, dtype=CDTYPE)

        # Run timestep
        result = do_single_timestep(
            z=z, w=w, p=p, s=s, b=b, aj=aj,
            z_impl=z_impl, w_impl=w_impl, p_impl=p_impl, s_impl=s_impl,
            b_impl=b_impl, aj_impl=aj_impl,
            z_expl=z_expl, w_expl=w_expl, p_expl=p_expl, s_expl=s_expl,
            b_expl=b_expl, aj_expl=aj_expl,
            z_expl_old=z_expl_old, w_expl_old=w_expl_old,
            p_expl_old=p_expl_old, s_expl_old=s_expl_old,
            b_expl_old=b_expl_old, aj_expl_old=aj_expl_old,
            zMat=self.zMat,
            wpsMat=self.wpsMat,
            ps0Mat=self.ps0Mat,
            bMat=self.bMat,
            jMat=self.jMat,
            lm2l=self.lm2l,
            l_values=self.l_values,
            weights=self.weights,
        )

        # Verify all fields are returned
        assert 'z' in result
        assert 'w' in result
        assert 'p' in result
        assert 's' in result
        assert 'b' in result
        assert 'aj' in result

        # Verify no NaN/Inf
        for name, field in result.items():
            assert torch.isfinite(field).all(), f"{name} contains NaN/Inf"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
