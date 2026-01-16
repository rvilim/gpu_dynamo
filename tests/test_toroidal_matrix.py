"""Test toroidal velocity implicit matrix against Fortran reference data.

Phase 7.4: Toroidal matrix (zMat) construction and verification.

The toroidal implicit matrix for the time stepping is:
    [dLh*or2 - wimp_lin(1) * hdif_V(l) * dLh*or2*visc * D_visc] z_new = RHS

where D_visc is the viscous diffusion operator:
    D_visc = d²/dr² + (dLvisc - beta)*d/dr
           - (dLvisc*beta + 2*dLvisc*or1 + dLh*or2 + dbeta + 2*beta*or1)

For Boussinesq (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1):
    D_visc = d²/dr² - dLh*or2

So the matrix simplifies to:
    Mat = rnorm * dLh*or2 * [rMat - wimp_lin(1)*(d2rMat - dLh*or2*rMat)]
        = rnorm * dLh*or2 * [(1 + wimp_lin(1)*dLh*or2)*rMat - wimp_lin(1)*d2rMat]

Boundary conditions (ktopv=kbotv=2 means no-slip):
    Row 1: dat[0,:] = rnorm * rMat[0,:] (z=0 at CMB)
    Row n_r_max: dat[-1,:] = rnorm * rMat[-1,:] (z=0 at ICB)

The boundary_fac is applied to first and last columns.
"""

import pytest
import numpy as np
import torch
from pathlib import Path

from pydynamo.matrices import compute_toroidal_matrix

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for matrix comparisons
RTOL = 1000 * FLOAT64_EPS  # ~2.2e-13
ATOL = 1e-10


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


def read_cheb_matrices():
    """Read all Chebyshev matrices from separate Fortran dump files."""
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
    r = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')

    return {
        'r_cmb': r_cmb,
        'r_icb': r_icb,
        'r': r,
        'or1': or1,
        'or2': or2,
    }


def read_toroidal_radial_params():
    """Read radial parameters for toroidal equation from Fortran."""
    with open(FORTRAN_DATA_DIR / 'toroidal_radial_params.bin', 'rb') as f:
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


def read_toroidal_hdif_V():
    """Read hyperdiffusion array for velocity from Fortran."""
    with open(FORTRAN_DATA_DIR / 'toroidal_hdif_V.bin', 'rb') as f:
        data = f.read()

    l_max = np.frombuffer(data[:4], dtype='>i4')[0]
    hdif_V = np.frombuffer(data[4:], dtype='>f8')

    return {
        'l_max': l_max,
        'hdif_V': hdif_V,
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
    wimp = np.frombuffer(data[offset:offset+8*wimp_size], dtype='>f8')
    offset += 8 * wimp_size

    wimp_lin_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wimp_lin = np.frombuffer(data[offset:offset+8*wimp_lin_size], dtype='>f8')

    return {
        'alpha': alpha,
        'dt1': dt1,
        'wimp_lin': wimp_lin,
    }


def read_toroidal_matrices():
    """Read toroidal matrices from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'toroidal_matrix.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    l_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    num_l_values = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    l_test_values = np.frombuffer(data[offset:offset+4*num_l_values], dtype='>i4')
    offset += 4 * num_l_values
    wimp_lin1 = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    ktopv = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    kbotv = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    # Read matrices for each l value
    matrices = {}
    for i in range(num_l_values):
        l = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
        offset += 4
        mat = np.frombuffer(data[offset:offset+8*n_r_max*n_r_max], dtype='>f8').reshape(n_r_max, n_r_max, order='F')
        offset += 8 * n_r_max * n_r_max
        matrices[l] = mat

    return {
        'n_r_max': n_r_max,
        'l_max': l_max,
        'l_test_values': l_test_values,
        'wimp_lin1': wimp_lin1,
        'ktopv': ktopv,
        'kbotv': kbotv,
        'matrices': matrices,
    }


def call_compute_toroidal_matrix(l: int, cheb: dict, tp: dict, hdif: dict, ts: dict) -> np.ndarray:
    """Call pydynamo compute_toroidal_matrix with dict-based test data."""
    # Convert numpy arrays to torch tensors (astype copies to native byte order)
    rMat = torch.from_numpy(cheb['rMat'].astype(np.float64))
    drMat = torch.from_numpy(cheb['drMat'].astype(np.float64))
    d2rMat = torch.from_numpy(cheb['d2rMat'].astype(np.float64))
    or1 = torch.from_numpy(tp['or1'].astype(np.float64))
    or2 = torch.from_numpy(tp['or2'].astype(np.float64))
    visc = torch.from_numpy(tp['visc'].astype(np.float64))
    dLvisc = torch.from_numpy(tp['dLvisc'].astype(np.float64))
    beta = torch.from_numpy(tp['beta'].astype(np.float64))
    dbeta = torch.from_numpy(tp['dbeta'].astype(np.float64))
    hdif_V = torch.from_numpy(hdif['hdif_V'].astype(np.float64))

    result = compute_toroidal_matrix(
        l=l,
        rMat=rMat,
        drMat=drMat,
        d2rMat=d2rMat,
        or1=or1,
        or2=or2,
        visc=visc,
        dLvisc=dLvisc,
        beta=beta,
        dbeta=dbeta,
        hdif_V=hdif_V,
        wimp_lin1=ts['wimp_lin'][0],
        rnorm=cheb['rnorm'],
        boundary_fac=cheb['boundary_fac'],
    )
    return result.numpy()


class TestToroidalMatrixFromFortran:
    """Test toroidal matrix against Fortran values."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.tm = read_toroidal_matrices()
        self.cheb = read_cheb_matrices()
        self.tp = read_toroidal_radial_params()
        self.hdif = read_toroidal_hdif_V()
        self.ts = read_time_scheme()

    def test_matrix_header(self):
        """Test header values match config."""
        assert self.tm['n_r_max'] == 33
        assert self.tm['l_max'] == 16
        assert self.tm['ktopv'] == 2  # No-slip at CMB
        assert self.tm['kbotv'] == 2  # No-slip at ICB

    def test_wimp_lin1_matches(self):
        """wimp_lin(1) should match time scheme."""
        assert np.isclose(self.tm['wimp_lin1'], self.ts['wimp_lin'][0], rtol=RTOL, atol=ATOL)

    def test_l_test_values(self):
        """Test l values should be 1, 4, 8, 16."""
        expected = [1, 4, 8, 16]
        assert list(self.tm['l_test_values']) == expected

    def test_matrix_l1(self):
        """Test toroidal matrix for l=1."""
        l = 1
        fortran_mat = self.tm['matrices'][l]
        python_mat = call_compute_toroidal_matrix(l, self.cheb, self.tp, self.hdif, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l4(self):
        """Test toroidal matrix for l=4."""
        l = 4
        fortran_mat = self.tm['matrices'][l]
        python_mat = call_compute_toroidal_matrix(l, self.cheb, self.tp, self.hdif, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l8(self):
        """Test toroidal matrix for l=8."""
        l = 8
        fortran_mat = self.tm['matrices'][l]
        python_mat = call_compute_toroidal_matrix(l, self.cheb, self.tp, self.hdif, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l16(self):
        """Test toroidal matrix for l=16."""
        l = 16
        fortran_mat = self.tm['matrices'][l]
        python_mat = call_compute_toroidal_matrix(l, self.cheb, self.tp, self.hdif, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"


class TestToroidalMatrixStructure:
    """Test structural properties of the toroidal matrix."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.tm = read_toroidal_matrices()

    def test_boundary_rows_are_bc(self):
        """Boundary rows should encode no-slip BC (z=0)."""
        for l, mat in self.tm['matrices'].items():
            # For no-slip BC, rows encode z=0 (Dirichlet)
            assert mat[0, 0] != 0, f"l={l}: BC row has zero first element"
            assert mat[-1, -1] != 0, f"l={l}: BC row has zero last element"

    def test_l_dependence(self):
        """Higher l should have larger matrix values due to dLh*or2 factor."""
        mat1 = self.tm['matrices'][1]
        mat16 = self.tm['matrices'][16]

        # The bulk values should scale with l(l+1)
        # Check that l=16 has larger values than l=1 in the bulk
        bulk_max_1 = np.abs(mat1[1:-1, :]).max()
        bulk_max_16 = np.abs(mat16[1:-1, :]).max()

        # l=16 has dLh=272, l=1 has dLh=2, so ratio should be ~136
        assert bulk_max_16 > bulk_max_1 * 10, \
            f"l=16 bulk max ({bulk_max_16}) should be much larger than l=1 ({bulk_max_1})"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
