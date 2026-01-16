"""Test poloidal-pressure coupled implicit matrix against Fortran reference data.

Phase 7.4: Poloidal-pressure coupled matrix (wpMat) construction and verification.

The poloidal-pressure system is a 2x2 block matrix:
    [ M_ww   M_wp ] [ w_new ]   [ RHS_w ]
    [ M_pw   M_pp ] [ p_new ] = [ RHS_p ]

Matrix size: (2*n_r_max) x (2*n_r_max)
- Rows/cols 0 to n_r_max-1: poloidal velocity w
- Rows/cols n_r_max to 2*n_r_max-1: pressure p

Block formulas (for Boussinesq with beta=0, dbeta=0, dLvisc=0, visc=1):

M_ww: dLh*or2 - wimp*hdif*dLh*or2*[d2r - dLh*or2]
M_wp: wimp*dr
M_pw: -dLh*or2*dr - wimp*hdif*dLh*or2*[-d3r + dLh*or2*dr - dLh*or2*2*or1*r]
M_pp: -wimp*dLh*or2*r

Boundary conditions for no-slip (ktopv=kbotv=2):
    Row 0: w = 0 at CMB
    Row n_r_max-1: w = 0 at ICB
    Row n_r_max: dw/dr = 0 at CMB
    Row 2*n_r_max-1: dw/dr = 0 at ICB
"""

import pytest
import numpy as np
import torch
from pathlib import Path

from pydynamo.matrices import compute_poloidal_matrix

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


def read_poloidal_matrices():
    """Read poloidal-pressure matrices from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'poloidal_matrix.bin', 'rb') as f:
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

    # Matrix size is (2*n_r_max) x (2*n_r_max)
    mat_size = 2 * n_r_max

    # Read matrices for each l value
    matrices = {}
    for i in range(num_l_values):
        l = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
        offset += 4
        mat = np.frombuffer(data[offset:offset+8*mat_size*mat_size], dtype='>f8').reshape(mat_size, mat_size, order='F')
        offset += 8 * mat_size * mat_size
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


def call_compute_poloidal_matrix(l: int, cheb: dict, pp: dict, hdif: dict, ts: dict,
                                  ktopv: int = 2, kbotv: int = 2) -> np.ndarray:
    """Call pydynamo compute_poloidal_matrix with dict-based test data."""
    # Convert numpy arrays to torch tensors (astype copies to native byte order)
    rMat = torch.from_numpy(cheb['rMat'].astype(np.float64))
    drMat = torch.from_numpy(cheb['drMat'].astype(np.float64))
    d2rMat = torch.from_numpy(cheb['d2rMat'].astype(np.float64))
    d3rMat = torch.from_numpy(cheb['d3rMat'].astype(np.float64))
    or1 = torch.from_numpy(pp['or1'].astype(np.float64))
    or2 = torch.from_numpy(pp['or2'].astype(np.float64))
    visc = torch.from_numpy(pp['visc'].astype(np.float64))
    dLvisc = torch.from_numpy(pp['dLvisc'].astype(np.float64))
    beta = torch.from_numpy(pp['beta'].astype(np.float64))
    dbeta = torch.from_numpy(pp['dbeta'].astype(np.float64))
    hdif_V = torch.from_numpy(hdif['hdif_V'].astype(np.float64))

    result = compute_poloidal_matrix(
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
        hdif_V=hdif_V,
        wimp_lin1=ts['wimp_lin'][0],
        rnorm=cheb['rnorm'],
        boundary_fac=cheb['boundary_fac'],
        ktopv=ktopv,
        kbotv=kbotv,
    )
    return result.numpy()


class TestPoloidalMatrixFromFortran:
    """Test poloidal-pressure matrix against Fortran values."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.pm = read_poloidal_matrices()
        self.cheb = read_cheb_matrices()
        self.pp = read_poloidal_radial_params()
        self.hdif = read_poloidal_hdif_V()
        self.ts = read_time_scheme()

    def test_matrix_header(self):
        """Test header values match config."""
        assert self.pm['n_r_max'] == 33
        assert self.pm['l_max'] == 16
        assert self.pm['ktopv'] == 2  # No-slip at CMB
        assert self.pm['kbotv'] == 2  # No-slip at ICB

    def test_wimp_lin1_matches(self):
        """wimp_lin(1) should match time scheme."""
        assert np.isclose(self.pm['wimp_lin1'], self.ts['wimp_lin'][0], rtol=RTOL, atol=ATOL)

    def test_l_test_values(self):
        """Test l values should be 1, 4, 16."""
        expected = [1, 4, 16]
        assert list(self.pm['l_test_values']) == expected

    def test_matrix_l1(self):
        """Test poloidal-pressure matrix for l=1."""
        l = 1
        fortran_mat = self.pm['matrices'][l]
        python_mat = call_compute_poloidal_matrix(l, self.cheb, self.pp, self.hdif, self.ts,
                                             self.pm['ktopv'], self.pm['kbotv'])

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l4(self):
        """Test poloidal-pressure matrix for l=4."""
        l = 4
        fortran_mat = self.pm['matrices'][l]
        python_mat = call_compute_poloidal_matrix(l, self.cheb, self.pp, self.hdif, self.ts,
                                             self.pm['ktopv'], self.pm['kbotv'])

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l16(self):
        """Test poloidal-pressure matrix for l=16."""
        l = 16
        fortran_mat = self.pm['matrices'][l]
        python_mat = call_compute_poloidal_matrix(l, self.cheb, self.pp, self.hdif, self.ts,
                                             self.pm['ktopv'], self.pm['kbotv'])

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"


class TestPoloidalMatrixStructure:
    """Test structural properties of the poloidal-pressure matrix."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.pm = read_poloidal_matrices()

    def test_boundary_rows_w_dirichlet(self):
        """Rows 0 and n_r_max-1 should encode w=0 (Dirichlet for w)."""
        n_r_max = self.pm['n_r_max']
        for l, mat in self.pm['matrices'].items():
            # Row 0 and n_r_max-1 should have non-zero w block, zero p block
            assert mat[0, 0] != 0, f"l={l}: BC row 0 has zero first element"
            assert mat[n_r_max-1, n_r_max-1] != 0, f"l={l}: BC row n_r_max-1 has zero diagonal"

            # Pressure block should be zero in BC rows
            assert np.all(mat[0, n_r_max:] == 0), f"l={l}: BC row 0 has non-zero pressure block"
            assert np.all(mat[n_r_max-1, n_r_max:] == 0), f"l={l}: BC row n_r_max-1 has non-zero pressure block"

    def test_boundary_rows_dw_dr(self):
        """Rows n_r_max and 2*n_r_max-1 should encode dw/dr=0 (for no-slip)."""
        n_r_max = self.pm['n_r_max']
        for l, mat in self.pm['matrices'].items():
            # These rows should have non-zero w block (check column 1 since column 0 has boundary_fac applied to drMat[0,0]=0)
            assert mat[n_r_max, 1] != 0, f"l={l}: BC row n_r_max has zero in column 1"
            assert mat[2*n_r_max-1, n_r_max-2] != 0, f"l={l}: BC row 2*n_r_max-1 has zero in column n_r_max-2"

            # Pressure block should be zero in BC rows
            assert np.all(mat[n_r_max, n_r_max:] == 0), f"l={l}: BC row n_r_max has non-zero pressure block"
            assert np.all(mat[2*n_r_max-1, n_r_max:] == 0), f"l={l}: BC row 2*n_r_max-1 has non-zero pressure block"

    def test_l_dependence(self):
        """Higher l should have larger matrix values due to dLh*or2 factor."""
        n_r_max = self.pm['n_r_max']
        mat1 = self.pm['matrices'][1]
        mat16 = self.pm['matrices'][16]

        # Check the w-w block (rows 1:n_r_max-1, cols 0:n_r_max)
        bulk_ww_1 = np.abs(mat1[1:n_r_max-1, :n_r_max]).max()
        bulk_ww_16 = np.abs(mat16[1:n_r_max-1, :n_r_max]).max()

        # l=16 has dLh=272, l=1 has dLh=2, so ratio should be ~136
        assert bulk_ww_16 > bulk_ww_1 * 10, \
            f"l=16 w-w block max ({bulk_ww_16}) should be much larger than l=1 ({bulk_ww_1})"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
