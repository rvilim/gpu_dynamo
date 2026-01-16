"""Test FFT against Fortran reference data.

Tests one-way transforms (not just round-trips) to ensure exact equivalence.
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from pydynamo.fft import fft_many, ifft_many

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps


def read_fortran_fft_forward_input():
    """Read forward FFT input from Fortran."""
    with open(FORTRAN_DATA_DIR / 'fft_forward_input.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_theta = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_phi = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Real array (n_theta, n_phi) in Fortran column-major order
    # Use astype to convert from big-endian to native byte order
    arr = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64).reshape((n_phi, n_theta)).T.copy()
    return torch.tensor(arr, dtype=torch.float64)


def read_fortran_fft_forward_output():
    """Read forward FFT output from Fortran."""
    with open(FORTRAN_DATA_DIR / 'fft_forward_output.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_theta = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_m = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Complex array (n_theta, n_m) - Fortran stores complex as pairs of reals
    # Column-major order, convert to native byte order
    raw = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64)
    # Reshape to (n_m, n_theta, 2) then transpose
    arr_real = raw[0::2].reshape((n_m, n_theta)).T.copy()
    arr_imag = raw[1::2].reshape((n_m, n_theta)).T.copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_fortran_fft_inverse_input():
    """Read inverse FFT input from Fortran."""
    with open(FORTRAN_DATA_DIR / 'fft_inverse_input.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_theta = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_m = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Complex array (n_theta, n_m), convert to native byte order
    raw = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64)
    arr_real = raw[0::2].reshape((n_m, n_theta)).T.copy()
    arr_imag = raw[1::2].reshape((n_m, n_theta)).T.copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_fortran_fft_inverse_output():
    """Read inverse FFT output from Fortran."""
    with open(FORTRAN_DATA_DIR / 'fft_inverse_output.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_theta = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_phi = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Real array (n_theta, n_phi), convert to native byte order
    arr = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64).reshape((n_phi, n_theta)).T.copy()
    return torch.tensor(arr, dtype=torch.float64)


class TestFFTForward:
    """Test forward FFT (physical -> spectral)."""

    def test_forward_fft_shape(self):
        """Test output shape is correct."""
        fft_input = read_fortran_fft_forward_input()
        fft_output = fft_many(fft_input)

        fortran_output = read_fortran_fft_forward_output()

        assert fft_output.shape == fortran_output.shape, \
            f"Shape mismatch: Python {fft_output.shape} vs Fortran {fortran_output.shape}"

    def test_forward_fft_values(self):
        """Test forward FFT output matches Fortran exactly."""
        fft_input = read_fortran_fft_forward_input()
        py_output = fft_many(fft_input)
        fortran_output = read_fortran_fft_forward_output()

        # Compare real and imaginary parts separately for better diagnostics
        py_real = py_output.real.numpy()
        py_imag = py_output.imag.numpy()
        fortran_real = fortran_output.real.numpy()
        fortran_imag = fortran_output.imag.numpy()

        # Check real part - use both rtol and atol for machine precision comparison
        if not np.allclose(py_real, fortran_real, rtol=10*FLOAT64_EPS, atol=10*FLOAT64_EPS):
            diff = np.abs(py_real - fortran_real)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"Forward FFT real part differs! Max diff={diff[max_idx]} at {max_idx}\n"
                f"  Python: {py_real[max_idx]}\n"
                f"  Fortran: {fortran_real[max_idx]}"
            )

        # Check imaginary part
        if not np.allclose(py_imag, fortran_imag, rtol=10*FLOAT64_EPS, atol=10*FLOAT64_EPS):
            diff = np.abs(py_imag - fortran_imag)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"Forward FFT imag part differs! Max diff={diff[max_idx]} at {max_idx}\n"
                f"  Python: {py_imag[max_idx]}\n"
                f"  Fortran: {fortran_imag[max_idx]}"
            )


class TestFFTInverse:
    """Test inverse FFT (spectral -> physical)."""

    def test_inverse_fft_shape(self):
        """Test output shape is correct."""
        ifft_input = read_fortran_fft_inverse_input()
        fortran_output = read_fortran_fft_inverse_output()
        n_phi = fortran_output.shape[1]

        py_output = ifft_many(ifft_input, n_phi)

        assert py_output.shape == fortran_output.shape, \
            f"Shape mismatch: Python {py_output.shape} vs Fortran {fortran_output.shape}"

    def test_inverse_fft_values(self):
        """Test inverse FFT output matches Fortran exactly."""
        ifft_input = read_fortran_fft_inverse_input()
        fortran_output = read_fortran_fft_inverse_output()
        n_phi = fortran_output.shape[1]

        py_output = ifft_many(ifft_input, n_phi)

        py_arr = py_output.numpy()
        fortran_arr = fortran_output.numpy()

        # Use both relative and absolute tolerance for machine precision comparison
        # rtol handles larger values, atol handles values near zero
        if not np.allclose(py_arr, fortran_arr, rtol=10*FLOAT64_EPS, atol=10*FLOAT64_EPS):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"Inverse FFT differs! Max diff={diff[max_idx]} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
