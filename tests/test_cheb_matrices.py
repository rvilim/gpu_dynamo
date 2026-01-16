"""Test Chebyshev derivative matrices against Fortran reference data.

Phase 7.1: These matrices are the foundation for all implicit time stepping.

Matrices:
  rMat[nR, nR_out]   - Chebyshev polynomial T_n(x) values at grid points
  drMat[nR, nR_out]  - First derivative dT_n/dr
  d2rMat[nR, nR_out] - Second derivative d²T_n/dr²
  d3rMat[nR, nR_out] - Third derivative d³T_n/dr³

Scalars:
  rnorm       - Normalization factor sqrt(2/(n_r_max-1))
  boundary_fac - Boundary mode factor (0.5)

Arrays:
  x_cheb[n_r_max] - Chebyshev points in [-1,1]
  drx[n_r_max]    - Mapping derivative dy/dx (constant 2/(r_cmb-r_icb) for linear map)
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

# Import pydynamo modules
from pydynamo.radial import get_radial_grid, get_cheb_derivative_matrices
from pydynamo import get_default_config

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for exact formula tests
# For Chebyshev recursion over 32 iterations, errors accumulate:
# - RTOL: relative tolerance for significant values (~1000 * eps for 32 iterations)
# - ATOL: absolute tolerance for values that should be zero (they come out ~1e-11)
RTOL = 1000 * FLOAT64_EPS  # ~2.2e-13
ATOL = 1e-10  # For essentially-zero values from recursion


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


def read_cheb_grid():
    """Read Chebyshev grid arrays from Fortran."""
    with open(FORTRAN_DATA_DIR / 'cheb_grid.bin', 'rb') as f:
        data = f.read()

    n_r_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    x_cheb = np.frombuffer(data[offset:offset + 8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    drx = np.frombuffer(data[offset:offset + 8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    ddrx = np.frombuffer(data[offset:offset + 8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    dddrx = np.frombuffer(data[offset:offset + 8*n_r_max], dtype='>f8').astype(np.float64)

    return {
        'n_r_max': n_r_max,
        'x_cheb': torch.tensor(x_cheb, dtype=torch.float64),
        'drx': torch.tensor(drx, dtype=torch.float64),
        'ddrx': torch.tensor(ddrx, dtype=torch.float64),
        'dddrx': torch.tensor(dddrx, dtype=torch.float64),
    }


def read_cheb_matrix(name):
    """Read a Chebyshev matrix from Fortran (column-major order)."""
    with open(FORTRAN_DATA_DIR / f'cheb_{name}.bin', 'rb') as f:
        data = f.read()

    n_r_max = np.frombuffer(data[:4], dtype='>i4')[0]
    mat_data = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    # Fortran is column-major, reshape accordingly
    mat = mat_data.reshape((n_r_max, n_r_max), order='F')
    return torch.tensor(mat, dtype=torch.float64)


class TestChebParams:
    """Test Chebyshev normalization parameters."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.params = read_cheb_params()

    def test_n_r_max(self):
        """n_r_max should be 33 for dynamo benchmark."""
        assert self.params['n_r_max'] == 33

    def test_rnorm_value(self):
        """rnorm should be sqrt(2/(n_r_max-1)) = sqrt(2/32) = 0.25."""
        expected = np.sqrt(2.0 / (self.params['n_r_max'] - 1))
        assert np.isclose(self.params['rnorm'], expected, rtol=1e-14)

    def test_boundary_fac_value(self):
        """boundary_fac should be 0.5."""
        assert np.isclose(self.params['boundary_fac'], 0.5, rtol=1e-14)


class TestChebGrid:
    """Test Chebyshev grid points and mapping derivatives."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data and compute Python values."""
        self.fortran = read_cheb_grid()
        cfg = get_default_config()
        self.radial = get_radial_grid(cfg)

    def test_x_cheb_values(self):
        """x_cheb should match Fortran exactly."""
        assert np.allclose(
            self.radial['x_cheb'].numpy(), self.fortran['x_cheb'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"x_cheb max diff: {np.abs(self.radial['x_cheb'].numpy() - self.fortran['x_cheb'].numpy()).max():.6e}"

    def test_drx_values(self):
        """drx should match Fortran exactly."""
        assert np.allclose(
            self.radial['drx'].numpy(), self.fortran['drx'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"drx max diff: {np.abs(self.radial['drx'].numpy() - self.fortran['drx'].numpy()).max():.6e}"

    def test_ddrx_zero(self):
        """ddrx should be zero for linear mapping."""
        assert np.allclose(self.fortran['ddrx'].numpy(), 0.0, atol=1e-14)

    def test_dddrx_zero(self):
        """dddrx should be zero for linear mapping."""
        assert np.allclose(self.fortran['dddrx'].numpy(), 0.0, atol=1e-14)


class TestChebRMat:
    """Test rMat - Chebyshev polynomial values at grid points."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data and compute Python values."""
        self.fortran_rMat = read_cheb_matrix('rMat')
        cfg = get_default_config()
        self.radial = get_radial_grid(cfg)
        self.cheb = get_cheb_derivative_matrices(
            cfg.grid.n_r_max,
            self.radial['x_cheb'],
            self.radial['drx']
        )

    def test_rMat_shape(self):
        """rMat should be n_r_max x n_r_max."""
        n_r_max = 33
        assert self.cheb['rMat'].shape == (n_r_max, n_r_max)
        assert self.fortran_rMat.shape == (n_r_max, n_r_max)

    def test_rMat_values(self):
        """rMat should match Fortran exactly."""
        assert np.allclose(
            self.cheb['rMat'].numpy(), self.fortran_rMat.numpy(),
            rtol=RTOL, atol=ATOL
        ), f"rMat max diff: {np.abs(self.cheb['rMat'].numpy() - self.fortran_rMat.numpy()).max():.6e}"


class TestChebDrMat:
    """Test drMat - first derivative matrix."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data and compute Python values."""
        self.fortran_drMat = read_cheb_matrix('drMat')
        cfg = get_default_config()
        self.radial = get_radial_grid(cfg)
        self.cheb = get_cheb_derivative_matrices(
            cfg.grid.n_r_max,
            self.radial['x_cheb'],
            self.radial['drx']
        )

    def test_drMat_shape(self):
        """drMat should be n_r_max x n_r_max."""
        n_r_max = 33
        assert self.cheb['drMat'].shape == (n_r_max, n_r_max)
        assert self.fortran_drMat.shape == (n_r_max, n_r_max)

    def test_drMat_values(self):
        """drMat should match Fortran exactly."""
        assert np.allclose(
            self.cheb['drMat'].numpy(), self.fortran_drMat.numpy(),
            rtol=RTOL, atol=ATOL
        ), f"drMat max diff: {np.abs(self.cheb['drMat'].numpy() - self.fortran_drMat.numpy()).max():.6e}"


class TestChebD2rMat:
    """Test d2rMat - second derivative matrix."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data and compute Python values."""
        self.fortran_d2rMat = read_cheb_matrix('d2rMat')
        cfg = get_default_config()
        self.radial = get_radial_grid(cfg)
        self.cheb = get_cheb_derivative_matrices(
            cfg.grid.n_r_max,
            self.radial['x_cheb'],
            self.radial['drx']
        )

    def test_d2rMat_shape(self):
        """d2rMat should be n_r_max x n_r_max."""
        n_r_max = 33
        assert self.cheb['d2rMat'].shape == (n_r_max, n_r_max)
        assert self.fortran_d2rMat.shape == (n_r_max, n_r_max)

    def test_d2rMat_values(self):
        """d2rMat should match Fortran exactly."""
        assert np.allclose(
            self.cheb['d2rMat'].numpy(), self.fortran_d2rMat.numpy(),
            rtol=RTOL, atol=ATOL
        ), f"d2rMat max diff: {np.abs(self.cheb['d2rMat'].numpy() - self.fortran_d2rMat.numpy()).max():.6e}"


class TestChebD3rMat:
    """Test d3rMat - third derivative matrix."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data and compute Python values."""
        self.fortran_d3rMat = read_cheb_matrix('d3rMat')
        cfg = get_default_config()
        self.radial = get_radial_grid(cfg)
        self.cheb = get_cheb_derivative_matrices(
            cfg.grid.n_r_max,
            self.radial['x_cheb'],
            self.radial['drx']
        )

    def test_d3rMat_shape(self):
        """d3rMat should be n_r_max x n_r_max."""
        n_r_max = 33
        assert self.cheb['d3rMat'].shape == (n_r_max, n_r_max)
        assert self.fortran_d3rMat.shape == (n_r_max, n_r_max)

    def test_d3rMat_values(self):
        """d3rMat should match Fortran exactly."""
        assert np.allclose(
            self.cheb['d3rMat'].numpy(), self.fortran_d3rMat.numpy(),
            rtol=RTOL, atol=ATOL
        ), f"d3rMat max diff: {np.abs(self.cheb['d3rMat'].numpy() - self.fortran_d3rMat.numpy()).max():.6e}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
