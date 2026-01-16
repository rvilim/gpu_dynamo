"""Tests for PS0 matrix (l=0 entropy-pressure system).

Tests compute_ps0_matrix against Fortran dump to verify exact equivalence.
"""

import numpy as np
import pytest
import torch
import struct
from pathlib import Path

from pydynamo.matrices import compute_ps0_matrix


FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance
RTOL = 1000 * FLOAT64_EPS
ATOL = 1e-10


def read_ps0_matrix():
    """Read PS0 matrix dump from Fortran.

    Returns:
        dict with 'n_r_max', 'psMat', 'psMat_fac'
    """
    filename = FORTRAN_DATA_DIR / "ps0_matrix.bin"
    with open(filename, "rb") as f:
        data = f.read()

    offset = 0

    # Read header
    n_r_max = np.frombuffer(data[offset:offset+4], dtype=">i4")[0]
    offset += 4

    # Read matrix (2*n_r_max) x (2*n_r_max), column-major
    mat_size = 2 * n_r_max
    mat_elements = mat_size * mat_size
    psMat = np.frombuffer(data[offset:offset+8*mat_elements], dtype=">f8")
    offset += 8 * mat_elements
    psMat = psMat.reshape((mat_size, mat_size), order='F')

    # Read preconditioning factors (2*n_r_max) x 2, column-major
    fac_elements = mat_size * 2
    psMat_fac = np.frombuffer(data[offset:offset+8*fac_elements], dtype=">f8")
    psMat_fac = psMat_fac.reshape((mat_size, 2), order='F')

    return {
        "n_r_max": n_r_max,
        "psMat": psMat,
        "psMat_fac": psMat_fac,
    }


def undo_preconditioning(psMat, psMat_fac):
    """Undo row and column preconditioning.

    The Fortran code does:
        psMat(nR,:) = psMat(nR,:)*psMat_fac(nR,1)  # row scaling
        psMat(:,nR) = psMat(:,nR)*psMat_fac(nR,2)  # column scaling

    So to recover: M_orig[i,j] = M_precond[i,j] / (psMat_fac[i,0] * psMat_fac[j,1])
    """
    mat_size = psMat.shape[0]
    M_orig = psMat.copy()

    # Undo column scaling first (reverse order)
    for j in range(mat_size):
        M_orig[:, j] = M_orig[:, j] / psMat_fac[j, 1]

    # Undo row scaling
    for i in range(mat_size):
        M_orig[i, :] = M_orig[i, :] / psMat_fac[i, 0]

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
    r = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)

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
    kappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    dLkappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    hdif_S = np.frombuffer(data[offset:offset+8*(l_max+1)], dtype='>f8').astype(np.float64)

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


def read_buoyancy_params():
    """Read buoyancy parameters from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'buoyancy_params.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    BuoFac = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    rgrav = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    rho0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    orho1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max
    dentropy0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)

    return {
        'n_r_max': n_r_max,
        'BuoFac': BuoFac,
        'rgrav': rgrav,
        'rho0': rho0,
        'orho1': orho1,
        'dentropy0': dentropy0,
    }


class TestPS0Matrix:
    """Test PS0 matrix construction against Fortran."""

    def test_ps0_matrix_shape(self):
        """Test that PS0 matrix has correct shape."""
        ps0_data = read_ps0_matrix()
        n_r_max = ps0_data["n_r_max"]
        assert ps0_data["psMat"].shape == (2 * n_r_max, 2 * n_r_max)

    def test_ps0_matrix_vs_fortran(self):
        """Test PS0 matrix matches Fortran (before preconditioning)."""
        # Load Fortran data
        ps0_data = read_ps0_matrix()
        cheb = read_cheb_matrices()
        radial = read_radial_arrays()
        entropy = read_entropy_coeffs()
        time_scheme = read_time_scheme()
        buoyancy = read_buoyancy_params()

        n_r_max = ps0_data["n_r_max"]

        # Compute Python PS0 matrix
        ps_mat_python = compute_ps0_matrix(
            rMat=torch.from_numpy(cheb['rMat'].copy()),
            drMat=torch.from_numpy(cheb['drMat'].copy()),
            d2rMat=torch.from_numpy(cheb['d2rMat'].copy()),
            or1=torch.from_numpy(radial['or1'].copy()),
            or2=torch.from_numpy(radial['or2'].copy()),
            kappa=torch.from_numpy(entropy['kappa'].copy()),
            dLkappa=torch.from_numpy(entropy['dLkappa'].copy()),
            rgrav=torch.from_numpy(buoyancy['rgrav'].copy()),
            rho0=torch.from_numpy(buoyancy['rho0'].copy()),
            BuoFac=buoyancy['BuoFac'],
            opr=entropy['opr'],
            wimp_lin1=time_scheme['wimp_lin'][0],
            rnorm=cheb['rnorm'],
            boundary_fac=cheb['boundary_fac'],
        )

        # Undo Fortran preconditioning
        ps_mat_fortran_raw = undo_preconditioning(ps0_data["psMat"], ps0_data["psMat_fac"])

        # Compare
        ps_np = ps_mat_python.numpy()

        # Check relative error
        rel_error = np.abs(ps_np - ps_mat_fortran_raw) / (np.abs(ps_mat_fortran_raw) + 1e-15)
        max_rel_error = np.max(rel_error)

        # Find location of max error
        max_idx = np.unravel_index(np.argmax(rel_error), rel_error.shape)
        print(f"\nMax relative error: {max_rel_error:.2e} at index {max_idx}")
        print(f"  Python: {ps_np[max_idx]:.15e}")
        print(f"  Fortran (raw): {ps_mat_fortran_raw[max_idx]:.15e}")

        assert max_rel_error < RTOL, f"Max relative error {max_rel_error:.2e} exceeds tolerance {RTOL:.2e}"

    def test_ps0_matrix_ss_block(self):
        """Test SS block of PS0 matrix (entropy diffusion)."""
        ps0_data = read_ps0_matrix()
        cheb = read_cheb_matrices()
        radial = read_radial_arrays()
        entropy = read_entropy_coeffs()
        time_scheme = read_time_scheme()
        buoyancy = read_buoyancy_params()

        n_r_max = ps0_data["n_r_max"]

        # Compute Python PS0 matrix
        ps_mat_python = compute_ps0_matrix(
            rMat=torch.from_numpy(cheb['rMat'].copy()),
            drMat=torch.from_numpy(cheb['drMat'].copy()),
            d2rMat=torch.from_numpy(cheb['d2rMat'].copy()),
            or1=torch.from_numpy(radial['or1'].copy()),
            or2=torch.from_numpy(radial['or2'].copy()),
            kappa=torch.from_numpy(entropy['kappa'].copy()),
            dLkappa=torch.from_numpy(entropy['dLkappa'].copy()),
            rgrav=torch.from_numpy(buoyancy['rgrav'].copy()),
            rho0=torch.from_numpy(buoyancy['rho0'].copy()),
            BuoFac=buoyancy['BuoFac'],
            opr=entropy['opr'],
            wimp_lin1=time_scheme['wimp_lin'][0],
            rnorm=cheb['rnorm'],
            boundary_fac=cheb['boundary_fac'],
        )

        # Undo Fortran preconditioning
        ps_mat_fortran_raw = undo_preconditioning(ps0_data["psMat"], ps0_data["psMat_fac"])

        # Extract SS block (rows 0:n_r, cols 0:n_r)
        ss_python = ps_mat_python[:n_r_max, :n_r_max].numpy()
        ss_fortran = ps_mat_fortran_raw[:n_r_max, :n_r_max]

        # Compare
        rel_error = np.abs(ss_python - ss_fortran) / (np.abs(ss_fortran) + 1e-15)
        max_rel_error = np.max(rel_error)

        print(f"\nSS block max relative error: {max_rel_error:.2e}")
        assert max_rel_error < RTOL

    def test_ps0_matrix_ps_block(self):
        """Test PS block of PS0 matrix (hydrostatic equilibrium)."""
        ps0_data = read_ps0_matrix()
        cheb = read_cheb_matrices()
        radial = read_radial_arrays()
        entropy = read_entropy_coeffs()
        time_scheme = read_time_scheme()
        buoyancy = read_buoyancy_params()

        n_r_max = ps0_data["n_r_max"]

        # Compute Python PS0 matrix
        ps_mat_python = compute_ps0_matrix(
            rMat=torch.from_numpy(cheb['rMat'].copy()),
            drMat=torch.from_numpy(cheb['drMat'].copy()),
            d2rMat=torch.from_numpy(cheb['d2rMat'].copy()),
            or1=torch.from_numpy(radial['or1'].copy()),
            or2=torch.from_numpy(radial['or2'].copy()),
            kappa=torch.from_numpy(entropy['kappa'].copy()),
            dLkappa=torch.from_numpy(entropy['dLkappa'].copy()),
            rgrav=torch.from_numpy(buoyancy['rgrav'].copy()),
            rho0=torch.from_numpy(buoyancy['rho0'].copy()),
            BuoFac=buoyancy['BuoFac'],
            opr=entropy['opr'],
            wimp_lin1=time_scheme['wimp_lin'][0],
            rnorm=cheb['rnorm'],
            boundary_fac=cheb['boundary_fac'],
        )

        # Undo Fortran preconditioning
        ps_mat_fortran_raw = undo_preconditioning(ps0_data["psMat"], ps0_data["psMat_fac"])

        # Extract PS block (rows n_r:2*n_r, cols 0:n_r)
        ps_block_python = ps_mat_python[n_r_max:2*n_r_max, :n_r_max].numpy()
        ps_block_fortran = ps_mat_fortran_raw[n_r_max:2*n_r_max, :n_r_max]

        # Compare
        rel_error = np.abs(ps_block_python - ps_block_fortran) / (np.abs(ps_block_fortran) + 1e-15)
        max_rel_error = np.max(rel_error)

        print(f"\nPS block max relative error: {max_rel_error:.2e}")
        assert max_rel_error < RTOL

    def test_ps0_matrix_pp_block(self):
        """Test PP block of PS0 matrix (pressure equation)."""
        ps0_data = read_ps0_matrix()
        cheb = read_cheb_matrices()
        radial = read_radial_arrays()
        entropy = read_entropy_coeffs()
        time_scheme = read_time_scheme()
        buoyancy = read_buoyancy_params()

        n_r_max = ps0_data["n_r_max"]

        # Compute Python PS0 matrix
        ps_mat_python = compute_ps0_matrix(
            rMat=torch.from_numpy(cheb['rMat'].copy()),
            drMat=torch.from_numpy(cheb['drMat'].copy()),
            d2rMat=torch.from_numpy(cheb['d2rMat'].copy()),
            or1=torch.from_numpy(radial['or1'].copy()),
            or2=torch.from_numpy(radial['or2'].copy()),
            kappa=torch.from_numpy(entropy['kappa'].copy()),
            dLkappa=torch.from_numpy(entropy['dLkappa'].copy()),
            rgrav=torch.from_numpy(buoyancy['rgrav'].copy()),
            rho0=torch.from_numpy(buoyancy['rho0'].copy()),
            BuoFac=buoyancy['BuoFac'],
            opr=entropy['opr'],
            wimp_lin1=time_scheme['wimp_lin'][0],
            rnorm=cheb['rnorm'],
            boundary_fac=cheb['boundary_fac'],
        )

        # Undo Fortran preconditioning
        ps_mat_fortran_raw = undo_preconditioning(ps0_data["psMat"], ps0_data["psMat_fac"])

        # Extract PP block (rows n_r:2*n_r, cols n_r:2*n_r)
        pp_block_python = ps_mat_python[n_r_max:2*n_r_max, n_r_max:2*n_r_max].numpy()
        pp_block_fortran = ps_mat_fortran_raw[n_r_max:2*n_r_max, n_r_max:2*n_r_max]

        # Compare
        rel_error = np.abs(pp_block_python - pp_block_fortran) / (np.abs(pp_block_fortran) + 1e-15)
        max_rel_error = np.max(rel_error)

        print(f"\nPP block max relative error: {max_rel_error:.2e}")
        assert max_rel_error < RTOL
