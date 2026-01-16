"""Test DCT against Fortran reference data.

Tests one-way transforms to ensure exact equivalence.
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from pydynamo.dct import dct1, dct1_complex

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for DCT - similar to FFT
DCT_RTOL = 10 * FLOAT64_EPS
DCT_ATOL = 10 * FLOAT64_EPS


def read_fortran_dct_real_input():
    """Read real DCT input from Fortran."""
    with open(FORTRAN_DATA_DIR / 'dct_real_input.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Real array (n_r_max,)
    arr = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64).copy()
    return torch.tensor(arr, dtype=torch.float64)


def read_fortran_dct_real_output():
    """Read real DCT output from Fortran."""
    with open(FORTRAN_DATA_DIR / 'dct_real_output.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    arr = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64).copy()
    return torch.tensor(arr, dtype=torch.float64)


def read_fortran_dct_complex_input():
    """Read complex DCT input from Fortran."""
    with open(FORTRAN_DATA_DIR / 'dct_complex_input.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Complex array - Fortran stores as pairs of reals
    raw = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64)
    arr_real = raw[0::2].copy()
    arr_imag = raw[1::2].copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_fortran_dct_complex_output():
    """Read complex DCT output from Fortran."""
    with open(FORTRAN_DATA_DIR / 'dct_complex_output.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    raw = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64)
    arr_real = raw[0::2].copy()
    arr_imag = raw[1::2].copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


class TestDCTReal:
    """Test real DCT transform."""

    def test_dct_real_shape(self):
        """Test output shape is correct."""
        dct_input = read_fortran_dct_real_input()
        dct_output = dct1(dct_input)
        fortran_output = read_fortran_dct_real_output()

        assert dct_output.shape == fortran_output.shape, \
            f"Shape mismatch: Python {dct_output.shape} vs Fortran {fortran_output.shape}"

    def test_dct_real_values(self):
        """Test real DCT output matches Fortran exactly."""
        dct_input = read_fortran_dct_real_input()
        py_output = dct1(dct_input)
        fortran_output = read_fortran_dct_real_output()

        py_arr = py_output.numpy()
        fortran_arr = fortran_output.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=DCT_RTOL, atol=DCT_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"Real DCT differs! Max diff={diff[max_idx]:.6e} at index {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestDCTComplex:
    """Test complex DCT transform."""

    def test_dct_complex_shape(self):
        """Test output shape is correct."""
        dct_input = read_fortran_dct_complex_input()
        dct_output = dct1_complex(dct_input)
        fortran_output = read_fortran_dct_complex_output()

        assert dct_output.shape == fortran_output.shape, \
            f"Shape mismatch: Python {dct_output.shape} vs Fortran {fortran_output.shape}"

    def test_dct_complex_values(self):
        """Test complex DCT output matches Fortran exactly."""
        dct_input = read_fortran_dct_complex_input()
        py_output = dct1_complex(dct_input)
        fortran_output = read_fortran_dct_complex_output()

        # Compare real and imaginary parts separately
        py_real = py_output.real.numpy()
        py_imag = py_output.imag.numpy()
        fortran_real = fortran_output.real.numpy()
        fortran_imag = fortran_output.imag.numpy()

        # Check real part
        if not np.allclose(py_real, fortran_real, rtol=DCT_RTOL, atol=DCT_ATOL):
            diff = np.abs(py_real - fortran_real)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"Complex DCT real part differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_real[max_idx]}\n"
                f"  Fortran: {fortran_real[max_idx]}"
            )

        # Check imaginary part
        if not np.allclose(py_imag, fortran_imag, rtol=DCT_RTOL, atol=DCT_ATOL):
            diff = np.abs(py_imag - fortran_imag)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"Complex DCT imag part differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_imag[max_idx]}\n"
                f"  Fortran: {fortran_imag[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
