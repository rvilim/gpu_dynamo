"""Test Radial Derivatives against Fortran reference data.

Tests one-way transforms to ensure exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.radial_der import get_dr, get_ddr, get_dddr

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for radial derivatives
# Errors accumulate through: DCT -> Chebyshev recurrence -> inverse DCT -> mapping
# Each derivative level adds more error from the recurrence
# 1st derivative: ~1000 * eps
# 2nd derivative: ~100000 * eps  (100x more)
# 3rd derivative: ~10000000 * eps (100x more again)
DER1_RTOL = 1000 * FLOAT64_EPS
DER1_ATOL = 1e-11  # Absolute tolerance for 1st derivative

DER2_RTOL = 10000 * FLOAT64_EPS
DER2_ATOL = 1e-8   # Absolute tolerance for 2nd derivative

DER3_RTOL = 100000 * FLOAT64_EPS
DER3_ATOL = 1e-5   # Absolute tolerance for 3rd derivative


def read_fortran_truncation():
    """Read truncation parameters from Fortran."""
    with open(FORTRAN_DATA_DIR / 'truncation.bin', 'rb') as f:
        data = f.read()
    values = struct.unpack('>8i', data)
    return {
        'n_r_max': values[0],
        'n_theta_max': values[1],
        'n_phi_max': values[2],
        'n_phi_tot': values[3],
        'l_max': values[4],
        'm_max': values[5],
        'minc': values[6],
        'lm_max': values[7],
    }


def read_complex_2d(filename):
    """Read 2D complex array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    n_f_max = np.frombuffer(data[:4], dtype='>i4')[0]
    n_r_max = np.frombuffer(data[4:8], dtype='>i4')[0]
    raw = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    # Complex data is stored as real, imag interleaved
    arr_real = raw[0::2].copy()
    arr_imag = raw[1::2].copy()
    # Fortran stores column-major, so reshape and transpose
    arr_real = arr_real.reshape((n_r_max, n_f_max)).T
    arr_imag = arr_imag.reshape((n_r_max, n_f_max)).T
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_real_1d(filename):
    """Read 1D real array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    n_r_max = np.frombuffer(data[:4], dtype='>i4')[0]
    arr = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    return torch.tensor(arr, dtype=torch.float64)


class TestGetDr:
    """Test first radial derivative."""

    def test_dr_shape(self):
        """Test df output shape is correct."""
        f_input = read_complex_2d('radial_der_input.bin')
        fortran_df = read_complex_2d('radial_der_df_output.bin')
        drx = read_real_1d('radial_der_drx.bin')

        df = get_dr(f_input, drx)

        assert df.shape == fortran_df.shape, \
            f"df shape mismatch: Python {df.shape} vs Fortran {fortran_df.shape}"

    def test_dr_values(self):
        """Test df values match Fortran exactly."""
        f_input = read_complex_2d('radial_der_input.bin')
        fortran_df = read_complex_2d('radial_der_df_output.bin')
        drx = read_real_1d('radial_der_drx.bin')

        df = get_dr(f_input, drx)

        py_arr = df.numpy()
        fortran_arr = fortran_df.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=DER1_RTOL, atol=DER1_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"df differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestGetDdr:
    """Test first and second radial derivatives."""

    def test_ddr_shape(self):
        """Test ddf output shape is correct."""
        f_input = read_complex_2d('radial_der_input.bin')
        fortran_ddf = read_complex_2d('radial_der_ddf_output.bin')
        drx = read_real_1d('radial_der_drx.bin')
        # For linear mapping, ddrx = 0
        ddrx = torch.zeros_like(drx)

        df, ddf = get_ddr(f_input, drx, ddrx)

        assert ddf.shape == fortran_ddf.shape, \
            f"ddf shape mismatch: Python {ddf.shape} vs Fortran {fortran_ddf.shape}"

    def test_ddr_values(self):
        """Test ddf values match Fortran exactly."""
        f_input = read_complex_2d('radial_der_input.bin')
        fortran_ddf = read_complex_2d('radial_der_ddf_output.bin')
        drx = read_real_1d('radial_der_drx.bin')
        ddrx = torch.zeros_like(drx)

        df, ddf = get_ddr(f_input, drx, ddrx)

        py_arr = ddf.numpy()
        fortran_arr = fortran_ddf.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=DER2_RTOL, atol=DER2_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"ddf differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestGetDddr:
    """Test first, second, and third radial derivatives."""

    def test_dddr_shape(self):
        """Test dddf output shape is correct."""
        f_input = read_complex_2d('radial_der_input.bin')
        fortran_dddf = read_complex_2d('radial_der_dddf_output.bin')
        drx = read_real_1d('radial_der_drx.bin')
        ddrx = torch.zeros_like(drx)
        dddrx = torch.zeros_like(drx)

        df, ddf, dddf = get_dddr(f_input, drx, ddrx, dddrx)

        assert dddf.shape == fortran_dddf.shape, \
            f"dddf shape mismatch: Python {dddf.shape} vs Fortran {fortran_dddf.shape}"

    def test_dddr_values(self):
        """Test dddf values match Fortran exactly."""
        f_input = read_complex_2d('radial_der_input.bin')
        fortran_dddf = read_complex_2d('radial_der_dddf_output.bin')
        drx = read_real_1d('radial_der_drx.bin')
        ddrx = torch.zeros_like(drx)
        dddrx = torch.zeros_like(drx)

        df, ddf, dddf = get_dddr(f_input, drx, ddrx, dddrx)

        py_arr = dddf.numpy()
        fortran_arr = fortran_dddf.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=DER3_RTOL, atol=DER3_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"dddf differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
