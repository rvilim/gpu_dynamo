"""Test magnetic field implicit matrices against Fortran reference data.

Phase 7.5: Magnetic field matrices (bMat and jMat) construction and verification.

The magnetic field implicit matrices for the time stepping are:
    [dLh*or2 - wimp_lin(1)*opm*lambda*hdif_B*dLh*or2*(d2rMat - dLh*or2*rMat)] b_new = RHS
    [dLh*or2 - wimp_lin(1)*opm*lambda*hdif_B*dLh*or2*(d2rMat + dLlambda*drMat - dLh*or2*rMat)] j_new = RHS

For Boussinesq (lambda=1, dLlambda=0):
    - bMat and jMat have identical bulk formulas
    - Only boundary conditions differ

Boundary conditions (ktopb=kbotb=1, insulating):
    bMat CMB (row 0): drMat + l*or1*rMat (potential field matching)
    bMat ICB (row n_r_max-1): drMat - (l+1)*or1*rMat (potential field matching)
    jMat CMB (row 0): rMat (Dirichlet, aj=0)
    jMat ICB (row n_r_max-1): rMat (Dirichlet, aj=0)

Key parameters:
    opm = 1/Pm = 0.2 (magnetic diffusivity coefficient)
    lambda = 1 (uniform conductivity)
    dLlambda = 0 (d(log lambda)/dr = 0 for uniform)
    hdif_B(l) = 1 (no hyperdiffusion)
"""

import pytest
import numpy as np
import torch
from pathlib import Path

from pydynamo.matrices import compute_magnetic_matrices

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


def read_magnetic_matrices():
    """Read magnetic matrices from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'magnetic_matrix.bin', 'rb') as f:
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
    opm = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    ktopb = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    kbotb = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    # Read matrices for each l value
    bMat_dict = {}
    jMat_dict = {}
    for i in range(num_l_values):
        l = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
        offset += 4
        bMat = np.frombuffer(data[offset:offset+8*n_r_max*n_r_max], dtype='>f8').reshape(n_r_max, n_r_max, order='F')
        offset += 8 * n_r_max * n_r_max
        jMat = np.frombuffer(data[offset:offset+8*n_r_max*n_r_max], dtype='>f8').reshape(n_r_max, n_r_max, order='F')
        offset += 8 * n_r_max * n_r_max
        bMat_dict[l] = bMat
        jMat_dict[l] = jMat

    return {
        'n_r_max': n_r_max,
        'l_max': l_max,
        'l_test_values': l_test_values,
        'wimp_lin1': wimp_lin1,
        'opm': opm,
        'ktopb': ktopb,
        'kbotb': kbotb,
        'bMat': bMat_dict,
        'jMat': jMat_dict,
    }


def call_compute_magnetic_matrices(l: int, cheb: dict, radial: dict, ts: dict,
                                    opm: float, ktopb: int = 1, kbotb: int = 1):
    """Call pydynamo compute_magnetic_matrices with dict-based test data."""
    # Convert numpy arrays to torch tensors (astype copies to native byte order)
    rMat = torch.from_numpy(cheb['rMat'].astype(np.float64))
    drMat = torch.from_numpy(cheb['drMat'].astype(np.float64))
    d2rMat = torch.from_numpy(cheb['d2rMat'].astype(np.float64))
    or1 = torch.from_numpy(radial['or1'].astype(np.float64))
    or2 = torch.from_numpy(radial['or2'].astype(np.float64))

    bMat, jMat = compute_magnetic_matrices(
        l=l,
        rMat=rMat,
        drMat=drMat,
        d2rMat=d2rMat,
        or1=or1,
        or2=or2,
        opm=opm,
        wimp_lin1=ts['wimp_lin'][0],
        rnorm=cheb['rnorm'],
        boundary_fac=cheb['boundary_fac'],
        ktopb=ktopb,
        kbotb=kbotb,
    )
    return bMat.numpy(), jMat.numpy()


class TestMagneticMatrixFromFortran:
    """Test magnetic matrices against Fortran values."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.mm = read_magnetic_matrices()
        self.cheb = read_cheb_matrices()
        self.radial = read_radial_arrays()
        self.ts = read_time_scheme()

    def test_matrix_header(self):
        """Test header values match config."""
        assert self.mm['n_r_max'] == 33
        assert self.mm['l_max'] == 16
        assert self.mm['ktopb'] == 1  # Insulating at CMB
        assert self.mm['kbotb'] == 1  # Insulating at ICB

    def test_opm_value(self):
        """opm should be 1/Pm = 0.2."""
        # prmag = 5.0 in input.nml, so opm = 1/5 = 0.2
        assert np.isclose(self.mm['opm'], 0.2, rtol=RTOL, atol=ATOL)

    def test_wimp_lin1_matches(self):
        """wimp_lin(1) should match time scheme."""
        assert np.isclose(self.mm['wimp_lin1'], self.ts['wimp_lin'][0], rtol=RTOL, atol=ATOL)

    def test_l_test_values(self):
        """Test l values should be 1, 4, 16."""
        expected = [1, 4, 16]
        assert list(self.mm['l_test_values']) == expected

    def test_bMat_l1(self):
        """Test bMat for l=1."""
        l = 1
        fortran_bMat = self.mm['bMat'][l]
        python_bMat, _ = call_compute_magnetic_matrices(l, self.cheb, self.radial, self.ts,
                                                   self.mm['opm'], self.mm['ktopb'], self.mm['kbotb'])

        assert np.allclose(python_bMat, fortran_bMat, rtol=RTOL, atol=ATOL), \
            f"l={l} bMat mismatch: max diff={np.abs(python_bMat - fortran_bMat).max()}"

    def test_jMat_l1(self):
        """Test jMat for l=1."""
        l = 1
        fortran_jMat = self.mm['jMat'][l]
        _, python_jMat = call_compute_magnetic_matrices(l, self.cheb, self.radial, self.ts,
                                                   self.mm['opm'], self.mm['ktopb'], self.mm['kbotb'])

        assert np.allclose(python_jMat, fortran_jMat, rtol=RTOL, atol=ATOL), \
            f"l={l} jMat mismatch: max diff={np.abs(python_jMat - fortran_jMat).max()}"

    def test_bMat_l4(self):
        """Test bMat for l=4."""
        l = 4
        fortran_bMat = self.mm['bMat'][l]
        python_bMat, _ = call_compute_magnetic_matrices(l, self.cheb, self.radial, self.ts,
                                                   self.mm['opm'], self.mm['ktopb'], self.mm['kbotb'])

        assert np.allclose(python_bMat, fortran_bMat, rtol=RTOL, atol=ATOL), \
            f"l={l} bMat mismatch: max diff={np.abs(python_bMat - fortran_bMat).max()}"

    def test_jMat_l4(self):
        """Test jMat for l=4."""
        l = 4
        fortran_jMat = self.mm['jMat'][l]
        _, python_jMat = call_compute_magnetic_matrices(l, self.cheb, self.radial, self.ts,
                                                   self.mm['opm'], self.mm['ktopb'], self.mm['kbotb'])

        assert np.allclose(python_jMat, fortran_jMat, rtol=RTOL, atol=ATOL), \
            f"l={l} jMat mismatch: max diff={np.abs(python_jMat - fortran_jMat).max()}"

    def test_bMat_l16(self):
        """Test bMat for l=16."""
        l = 16
        fortran_bMat = self.mm['bMat'][l]
        python_bMat, _ = call_compute_magnetic_matrices(l, self.cheb, self.radial, self.ts,
                                                   self.mm['opm'], self.mm['ktopb'], self.mm['kbotb'])

        assert np.allclose(python_bMat, fortran_bMat, rtol=RTOL, atol=ATOL), \
            f"l={l} bMat mismatch: max diff={np.abs(python_bMat - fortran_bMat).max()}"

    def test_jMat_l16(self):
        """Test jMat for l=16."""
        l = 16
        fortran_jMat = self.mm['jMat'][l]
        _, python_jMat = call_compute_magnetic_matrices(l, self.cheb, self.radial, self.ts,
                                                   self.mm['opm'], self.mm['ktopb'], self.mm['kbotb'])

        assert np.allclose(python_jMat, fortran_jMat, rtol=RTOL, atol=ATOL), \
            f"l={l} jMat mismatch: max diff={np.abs(python_jMat - fortran_jMat).max()}"


class TestMagneticMatrixStructure:
    """Test structural properties of the magnetic matrices."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.mm = read_magnetic_matrices()

    def test_bulk_identical_for_boussinesq(self):
        """For Boussinesq (dLlambda=0), bMat and jMat bulk should be identical."""
        for l, bMat in self.mm['bMat'].items():
            jMat = self.mm['jMat'][l]
            # Compare bulk rows (1 to n_r_max-2)
            bulk_bMat = bMat[1:-1, :]
            bulk_jMat = jMat[1:-1, :]
            assert np.allclose(bulk_bMat, bulk_jMat, rtol=RTOL, atol=ATOL), \
                f"l={l}: bMat and jMat bulk should be identical for Boussinesq"

    def test_jMat_boundary_dirichlet(self):
        """jMat boundary rows should encode Dirichlet BC (aj=0)."""
        n_r_max = self.mm['n_r_max']
        for l, jMat in self.mm['jMat'].items():
            # Row 0 and row n_r_max-1 should have simple Dirichlet structure
            # After boundary_fac, check that structure is correct
            assert jMat[0, 0] != 0, f"l={l}: jMat BC row 0 has zero first element"
            assert jMat[-1, -1] != 0, f"l={l}: jMat BC row -1 has zero last element"

    def test_bMat_potential_field_bc(self):
        """bMat boundary rows should encode potential field matching."""
        n_r_max = self.mm['n_r_max']
        for l, bMat in self.mm['bMat'].items():
            jMat = self.mm['jMat'][l]
            # bMat boundary rows should differ from jMat boundary rows
            # (potential field vs Dirichlet)
            assert not np.allclose(bMat[0, :], jMat[0, :], rtol=1e-10), \
                f"l={l}: bMat and jMat CMB BC should differ"
            assert not np.allclose(bMat[-1, :], jMat[-1, :], rtol=1e-10), \
                f"l={l}: bMat and jMat ICB BC should differ"

    def test_l_dependence(self):
        """Higher l should have larger matrix values due to dLh*or2 factor."""
        bMat1 = self.mm['bMat'][1]
        bMat16 = self.mm['bMat'][16]

        # The bulk values should scale with l(l+1)
        bulk_max_1 = np.abs(bMat1[1:-1, :]).max()
        bulk_max_16 = np.abs(bMat16[1:-1, :]).max()

        # l=16 has dLh=272, l=1 has dLh=2, so ratio should be ~136
        assert bulk_max_16 > bulk_max_1 * 10, \
            f"l=16 bulk max ({bulk_max_16}) should be much larger than l=1 ({bulk_max_1})"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
