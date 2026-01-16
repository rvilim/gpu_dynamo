"""Test Legendre polynomials against Fortran reference data.

Tests one-way computation (not round-trips) to ensure exact equivalence.
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from pydynamo.legendre import plm_theta, compute_plm_arrays
from pydynamo.horizontal import gauleg
from pydynamo.constants import one

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for Legendre polynomials - larger than simple computations
# because the recurrence relation accumulates more floating-point errors.
# 100*eps is still extremely tight (about 2.2e-14).
PLM_RTOL = 100 * FLOAT64_EPS
PLM_ATOL = 100 * FLOAT64_EPS


def read_fortran_truncation():
    """Read truncation parameters from Fortran."""
    with open(FORTRAN_DATA_DIR / 'truncation.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_theta_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_phi_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_phi_tot = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    l_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    m_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    minc = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    lm_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    return {
        'n_r_max': n_r_max,
        'n_theta_max': n_theta_max,
        'n_phi_max': n_phi_max,
        'n_phi_tot': n_phi_tot,
        'l_max': l_max,
        'm_max': m_max,
        'minc': minc,
        'lm_max': lm_max,
    }


def read_fortran_plm_array(name: str):
    """Read a Plm array from Fortran binary file.

    Args:
        name: One of 'plm', 'dplm', 'wplm', 'wdplm'

    Returns:
        Numpy array of shape (lm_max, n_theta_half)
    """
    with open(FORTRAN_DATA_DIR / f'{name}.bin', 'rb') as f:
        data = f.read()

    offset = 0
    lm_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_theta_half = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Real array (lm_max, n_theta_half) in Fortran column-major order
    arr = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64)
    arr = arr.reshape((n_theta_half, lm_max)).T.copy()

    return arr


class TestPlmValues:
    """Test Plm array computation."""

    def test_plm_shape(self):
        """Test Plm output shape."""
        trunc = read_fortran_truncation()
        fortran_plm = read_fortran_plm_array('plm')

        # Compute Python Plm
        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        py_plm, _, _, _ = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        assert py_plm.shape == fortran_plm.shape, \
            f"Shape mismatch: Python {py_plm.shape} vs Fortran {fortran_plm.shape}"

    def test_plm_values(self):
        """Test Plm values match Fortran exactly."""
        trunc = read_fortran_truncation()
        fortran_plm = read_fortran_plm_array('plm')

        # Compute Python Plm using raw gauleg output
        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        py_plm, _, _, _ = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        py_arr = py_plm.numpy()

        if not np.allclose(py_arr, fortran_plm, rtol=PLM_RTOL, atol=PLM_ATOL):
            diff = np.abs(py_arr - fortran_plm)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"Plm differs! Max diff={diff[max_idx]:.6e} at lm={max_idx[0]}, n_theta={max_idx[1]}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_plm[max_idx]}"
            )


class TestDPlmValues:
    """Test dPlm array computation."""

    def test_dplm_shape(self):
        """Test dPlm output shape."""
        trunc = read_fortran_truncation()
        fortran_dplm = read_fortran_plm_array('dplm')

        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        _, py_dplm, _, _ = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        assert py_dplm.shape == fortran_dplm.shape, \
            f"Shape mismatch: Python {py_dplm.shape} vs Fortran {fortran_dplm.shape}"

    def test_dplm_values(self):
        """Test dPlm values match Fortran exactly."""
        trunc = read_fortran_truncation()
        fortran_dplm = read_fortran_plm_array('dplm')

        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        _, py_dplm, _, _ = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        py_arr = py_dplm.numpy()

        if not np.allclose(py_arr, fortran_dplm, rtol=PLM_RTOL, atol=PLM_ATOL):
            diff = np.abs(py_arr - fortran_dplm)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"dPlm differs! Max diff={diff[max_idx]:.6e} at lm={max_idx[0]}, n_theta={max_idx[1]}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_dplm[max_idx]}"
            )


class TestWPlmValues:
    """Test wPlm (weighted Plm) array computation."""

    def test_wplm_shape(self):
        """Test wPlm output shape."""
        trunc = read_fortran_truncation()
        fortran_wplm = read_fortran_plm_array('wplm')

        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        _, _, py_wplm, _ = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        assert py_wplm.shape == fortran_wplm.shape, \
            f"Shape mismatch: Python {py_wplm.shape} vs Fortran {fortran_wplm.shape}"

    def test_wplm_values(self):
        """Test wPlm values match Fortran exactly."""
        trunc = read_fortran_truncation()
        fortran_wplm = read_fortran_plm_array('wplm')

        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        _, _, py_wplm, _ = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        py_arr = py_wplm.numpy()

        if not np.allclose(py_arr, fortran_wplm, rtol=PLM_RTOL, atol=PLM_ATOL):
            diff = np.abs(py_arr - fortran_wplm)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"wPlm differs! Max diff={diff[max_idx]:.6e} at lm={max_idx[0]}, n_theta={max_idx[1]}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_wplm[max_idx]}"
            )


class TestWdPlmValues:
    """Test wdPlm (weighted dPlm) array computation."""

    def test_wdplm_shape(self):
        """Test wdPlm output shape."""
        trunc = read_fortran_truncation()
        fortran_wdplm = read_fortran_plm_array('wdplm')

        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        _, _, _, py_wdplm = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        assert py_wdplm.shape == fortran_wdplm.shape, \
            f"Shape mismatch: Python {py_wdplm.shape} vs Fortran {fortran_wdplm.shape}"

    def test_wdplm_values(self):
        """Test wdPlm values match Fortran exactly."""
        trunc = read_fortran_truncation()
        fortran_wdplm = read_fortran_plm_array('wdplm')

        theta_ord, gauss = gauleg(-one, one, trunc['n_theta_max'])
        _, _, _, py_wdplm = compute_plm_arrays(
            theta_ord, gauss,
            trunc['l_max'], 0, trunc['m_max'], trunc['minc'], trunc['lm_max']
        )

        py_arr = py_wdplm.numpy()

        if not np.allclose(py_arr, fortran_wdplm, rtol=PLM_RTOL, atol=PLM_ATOL):
            diff = np.abs(py_arr - fortran_wdplm)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"wdPlm differs! Max diff={diff[max_idx]:.6e} at lm={max_idx[0]}, n_theta={max_idx[1]}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_wdplm[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
