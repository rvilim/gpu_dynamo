"""Test entropy implicit matrix against Fortran reference data.

Phase 7.3.2-7.3.4: Entropy matrix construction and verification.

The entropy implicit matrix for the time stepping is:
    [I - wimp_lin(1) * opr * hdif_S(l) * kappa * D_diff] s_new = RHS

where D_diff is the diffusion operator in Chebyshev space:
    D_diff = d²/dr² + (beta + dLtemp0 + 2/r + dLkappa) d/dr - l(l+1)/r²

For Boussinesq with Pr=1 and constant diffusivity:
    D_diff = d²/dr² + 2/r * d/dr - l(l+1)/r²

The matrix is constructed in Chebyshev space using:
    rMat[i,j] = T_j(x_i) (value of j-th Chebyshev at i-th collocation point)
    drMat[i,j] = T'_j(x_i) * drx (first derivative)
    d2rMat[i,j] = T''_j(x_i) * drx² + T'_j(x_i) * ddrx (second derivative)

Boundary conditions (ktops=kbots=1 means fixed entropy):
    Row 1: dat[0,:] = rnorm * rMat[0,:] (Dirichlet at CMB)
    Row n_r_max: dat[-1,:] = rnorm * rMat[-1,:] (Dirichlet at ICB)

The boundary_fac is applied to first and last columns.
"""

import pytest
import numpy as np
import torch
from pathlib import Path

from pydynamo.matrices import compute_entropy_matrix

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for matrix comparisons (need larger tolerance due to multiple operations)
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
    # Fortran is column-major, reshape accordingly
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

    n_r_max = 33  # From config
    r = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')  # 1/r
    offset += 8 * n_r_max
    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')  # 1/r²

    return {
        'r_cmb': r_cmb,
        'r_icb': r_icb,
        'r': r,
        'or1': or1,
        'or2': or2,
    }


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

    return {
        'n_r_max': n_r_max,
        'l_max': l_max,
        'opr': opr,
        'kappa': kappa,
        'dLkappa': dLkappa,
        'hdif_S': hdif_S,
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


def read_entropy_matrices():
    """Read entropy matrices from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'entropy_matrix.bin', 'rb') as f:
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
    ktops = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    kbots = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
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
        'ktops': ktops,
        'kbots': kbots,
        'matrices': matrices,
    }


def call_compute_entropy_matrix(l: int, cheb: dict, radial: dict, ec: dict, ts: dict) -> np.ndarray:
    """Call pydynamo compute_entropy_matrix with dict-based test data."""
    # Convert numpy arrays to torch tensors (astype copies to native byte order)
    rMat = torch.from_numpy(cheb['rMat'].astype(np.float64))
    drMat = torch.from_numpy(cheb['drMat'].astype(np.float64))
    d2rMat = torch.from_numpy(cheb['d2rMat'].astype(np.float64))
    or1 = torch.from_numpy(radial['or1'].astype(np.float64))
    or2 = torch.from_numpy(radial['or2'].astype(np.float64))
    kappa = torch.from_numpy(ec['kappa'].astype(np.float64))
    dLkappa = torch.from_numpy(ec['dLkappa'].astype(np.float64))
    hdif_S = torch.from_numpy(ec['hdif_S'].astype(np.float64))

    result = compute_entropy_matrix(
        l=l,
        rMat=rMat,
        drMat=drMat,
        d2rMat=d2rMat,
        or1=or1,
        or2=or2,
        kappa=kappa,
        dLkappa=dLkappa,
        hdif_S=hdif_S,
        opr=ec['opr'],
        wimp_lin1=ts['wimp_lin'][0],
        rnorm=cheb['rnorm'],
        boundary_fac=cheb['boundary_fac'],
    )
    return result.numpy()


class TestEntropyMatrixFromFortran:
    """Test entropy matrix against Fortran values."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.em = read_entropy_matrices()
        self.cheb = read_cheb_matrices()
        self.radial = read_radial_arrays()
        self.ec = read_entropy_coeffs()
        self.ts = read_time_scheme()

    def test_matrix_header(self):
        """Test header values match config."""
        assert self.em['n_r_max'] == 33
        assert self.em['l_max'] == 16
        assert self.em['ktops'] == 1  # Fixed entropy at CMB
        assert self.em['kbots'] == 1  # Fixed entropy at ICB

    def test_wimp_lin1_matches(self):
        """wimp_lin(1) should match time scheme."""
        assert np.isclose(self.em['wimp_lin1'], self.ts['wimp_lin'][0], rtol=RTOL, atol=ATOL)

    def test_l_test_values(self):
        """Test l values should be 0, 1, 4, 16."""
        expected = [0, 1, 4, 16]
        assert list(self.em['l_test_values']) == expected

    def test_matrix_l0(self):
        """Test entropy matrix for l=0."""
        l = 0
        fortran_mat = self.em['matrices'][l]
        python_mat = call_compute_entropy_matrix(l, self.cheb, self.radial, self.ec, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l1(self):
        """Test entropy matrix for l=1."""
        l = 1
        fortran_mat = self.em['matrices'][l]
        python_mat = call_compute_entropy_matrix(l, self.cheb, self.radial, self.ec, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l4(self):
        """Test entropy matrix for l=4."""
        l = 4
        fortran_mat = self.em['matrices'][l]
        python_mat = call_compute_entropy_matrix(l, self.cheb, self.radial, self.ec, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"

    def test_matrix_l16(self):
        """Test entropy matrix for l=16."""
        l = 16
        fortran_mat = self.em['matrices'][l]
        python_mat = call_compute_entropy_matrix(l, self.cheb, self.radial, self.ec, self.ts)

        assert np.allclose(python_mat, fortran_mat, rtol=RTOL, atol=ATOL), \
            f"l={l} matrix mismatch: max diff={np.abs(python_mat - fortran_mat).max()}"


class TestEntropyMatrixStructure:
    """Test structural properties of the entropy matrix."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.em = read_entropy_matrices()

    def test_boundary_rows_are_bc(self):
        """Boundary rows should encode Dirichlet BC (fixed entropy)."""
        for l, mat in self.em['matrices'].items():
            # For Dirichlet BC, row 0 should be rnorm * rMat[0,:]
            # Row 0 sum should be small (close to 0 due to Chebyshev properties at boundary)
            # The diagonal should be non-zero
            assert mat[0, 0] != 0, f"l={l}: BC row has zero first element"
            assert mat[-1, -1] != 0, f"l={l}: BC row has zero last element"

    def test_bulk_rows_have_structure(self):
        """Bulk rows should have diffusion operator structure."""
        for l, mat in self.em['matrices'].items():
            # Bulk rows should differ from boundary rows
            for nR in range(1, len(mat)-1):
                # Should have non-zero diagonal
                assert mat[nR, nR] != 0, f"l={l}, nR={nR}: zero diagonal"

    def test_l_dependence(self):
        """Higher l should have larger l(l+1)/r² term effect."""
        mat0 = self.em['matrices'][0]
        mat16 = self.em['matrices'][16]

        # The matrices should differ (l=0 has no l(l+1)/r² term)
        assert not np.allclose(mat0, mat16), "l=0 and l=16 matrices should differ"

        # The difference should be larger for higher l
        mat1 = self.em['matrices'][1]
        diff_0_1 = np.abs(mat0 - mat1).max()
        diff_0_16 = np.abs(mat0 - mat16).max()
        assert diff_0_16 > diff_0_1, "Higher l should give larger matrix differences"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
