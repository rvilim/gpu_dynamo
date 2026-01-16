"""Test WPS matrix construction against Fortran reference data.

Tests the coupled WPS (poloidal-pressure-entropy) matrix used in SINGLEMAT mode.

The WPS matrix structure is (3*n_r_max) x (3*n_r_max):
    [ M_ww   M_wp   M_ws ]  rows 0:n_r_max
    [ M_pw   M_pp   M_ps ]  rows n_r_max:2*n_r_max
    [ M_sw   M_sp   M_ss ]  rows 2*n_r_max:3*n_r_max

IMPORTANT: The dumped matrix is PRECONDITIONED (row and column scaling).
We must undo the preconditioning before comparing with our implementations.
"""

import pytest
import numpy as np
import torch
from pathlib import Path

from pydynamo.matrices import compute_wps_matrix

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance - may need to be looser due to preconditioning roundtrip
RTOL = 1000 * FLOAT64_EPS  # ~2.2e-13
ATOL = 1e-10


def read_wps_matrix(l: int):
    """Read WPS matrix dump for a specific l value.

    Returns:
        dict with 'l', 'n_r_max', 'wpsMat', 'wpsMat_fac'
    """
    filename = FORTRAN_DATA_DIR / f'wps_matrix_l{l}.bin'
    with open(filename, 'rb') as f:
        data = f.read()

    offset = 0

    # Read header (big-endian integers)
    l_read = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    assert l_read == l, f"l mismatch: expected {l}, got {l_read}"

    # Read matrix: (3*n_r_max) x (3*n_r_max), column-major
    mat_size = 3 * n_r_max
    mat_elements = mat_size * mat_size
    wpsMat = np.frombuffer(data[offset:offset+8*mat_elements], dtype='>f8')
    offset += 8 * mat_elements
    wpsMat = wpsMat.reshape((mat_size, mat_size), order='F')

    # Read preconditioning factors: (3*n_r_max) x 2, column-major
    fac_elements = mat_size * 2
    wpsMat_fac = np.frombuffer(data[offset:offset+8*fac_elements], dtype='>f8')
    wpsMat_fac = wpsMat_fac.reshape((mat_size, 2), order='F')

    return {
        'l': l,
        'n_r_max': n_r_max,
        'wpsMat': wpsMat,
        'wpsMat_fac': wpsMat_fac,
    }


def undo_preconditioning(wpsMat, wpsMat_fac):
    """Undo the row and column preconditioning applied to the WPS matrix.

    The Fortran code does:
        wpsMat(nR,:) = wpsMat(nR,:)*wpsMat_fac(nR,1)  # row scaling
        wpsMat(:,nR) = wpsMat(:,nR)*wpsMat_fac(nR,2)  # column scaling

    So to recover: M_orig[i,j] = M_precond[i,j] / (wpsMat_fac[i,0] * wpsMat_fac[j,1])
    """
    mat_size = wpsMat.shape[0]
    M_orig = wpsMat.copy()

    # Undo column scaling first (reverse order of application)
    for j in range(mat_size):
        M_orig[:, j] = M_orig[:, j] / wpsMat_fac[j, 1]

    # Undo row scaling
    for i in range(mat_size):
        M_orig[i, :] = M_orig[i, :] / wpsMat_fac[i, 0]

    return M_orig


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

    return {
        'l_max': l_max,
        'hdif_V': hdif_V,
    }


class TestFullWPSMatrix:
    """Test full WPS matrix construction against Fortran dump."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.cheb = read_cheb_matrices()
        self.radial = read_radial_arrays()
        self.pp = read_poloidal_radial_params()
        self.ec = read_entropy_coeffs()
        self.hdif = read_poloidal_hdif_V()
        self.buoy = read_buoyancy_params()
        self.ts = read_time_scheme()

    def compute_wps_mat(self, l: int) -> np.ndarray:
        """Compute full WPS matrix using pydynamo."""
        rMat = torch.from_numpy(self.cheb['rMat'].astype(np.float64))
        drMat = torch.from_numpy(self.cheb['drMat'].astype(np.float64))
        d2rMat = torch.from_numpy(self.cheb['d2rMat'].astype(np.float64))
        d3rMat = torch.from_numpy(self.cheb['d3rMat'].astype(np.float64))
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

        result = compute_wps_matrix(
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
            rnorm=self.cheb['rnorm'],
            boundary_fac=self.cheb['boundary_fac'],
        )
        return result.numpy()

    def test_full_matrix_l1(self):
        """Test full WPS matrix for l=1."""
        l = 1
        wps = read_wps_matrix(l)

        # Undo preconditioning on Fortran dump
        wpsMat_fortran = undo_preconditioning(wps['wpsMat'], wps['wpsMat_fac'])

        # Compute using pydynamo
        wpsMat_python = self.compute_wps_mat(l)

        # Compare
        diff = np.abs(wpsMat_fortran - wpsMat_python)
        max_diff = diff.max()
        max_idx = np.unravel_index(diff.argmax(), diff.shape)

        assert np.allclose(wpsMat_fortran, wpsMat_python, rtol=RTOL, atol=ATOL), \
            f"l={l}: Full WPS matrix mismatch. Max diff={max_diff:.6e} at {max_idx}"

    def test_full_matrix_l4(self):
        """Test full WPS matrix for l=4."""
        l = 4
        wps = read_wps_matrix(l)

        wpsMat_fortran = undo_preconditioning(wps['wpsMat'], wps['wpsMat_fac'])
        wpsMat_python = self.compute_wps_mat(l)

        diff = np.abs(wpsMat_fortran - wpsMat_python)
        max_diff = diff.max()

        assert np.allclose(wpsMat_fortran, wpsMat_python, rtol=RTOL, atol=ATOL), \
            f"l={l}: Full WPS matrix mismatch. Max diff={max_diff:.6e}"

    def test_full_matrix_l16(self):
        """Test full WPS matrix for l=16."""
        l = 16
        wps = read_wps_matrix(l)

        wpsMat_fortran = undo_preconditioning(wps['wpsMat'], wps['wpsMat_fac'])
        wpsMat_python = self.compute_wps_mat(l)

        diff = np.abs(wpsMat_fortran - wpsMat_python)
        max_diff = diff.max()

        assert np.allclose(wpsMat_fortran, wpsMat_python, rtol=RTOL, atol=ATOL), \
            f"l={l}: Full WPS matrix mismatch. Max diff={max_diff:.6e}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
