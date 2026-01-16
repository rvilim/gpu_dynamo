"""Test SHT against Fortran reference data.

Tests one-way transforms to ensure exact equivalence.
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from pydynamo.sht import sph_to_spat, spat_to_sph
from pydynamo.legendre import compute_plm_arrays
from pydynamo.horizontal import gauleg

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for SHT - Legendre transform accumulates errors
SHT_RTOL = 100 * FLOAT64_EPS
SHT_ATOL = 100 * FLOAT64_EPS


def read_fortran_truncation():
    """Read truncation parameters from Fortran."""
    import struct
    with open(FORTRAN_DATA_DIR / 'truncation.bin', 'rb') as f:
        data = f.read()

    # 8 integers (4 bytes each = 32 bytes total), big-endian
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


def read_fortran_sht_slm_input():
    """Read spectral input from Fortran."""
    with open(FORTRAN_DATA_DIR / 'sht_slm_input.bin', 'rb') as f:
        data = f.read()

    offset = 0
    lm_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    # Complex array - Fortran stores as pairs of reals
    raw = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64)
    arr_real = raw[0::2].copy()
    arr_imag = raw[1::2].copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_fortran_sht_spatial_output():
    """Read spatial output from Fortran (result of spectral->spatial)."""
    with open(FORTRAN_DATA_DIR / 'sht_spatial_output.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_theta_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_phi_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    arr = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64).reshape(
        (n_phi_max, n_theta_max)).T.copy()
    return torch.tensor(arr, dtype=torch.float64)


def read_fortran_sht_spatial_input():
    """Read spatial input from Fortran (for spatial->spectral test)."""
    with open(FORTRAN_DATA_DIR / 'sht_spatial_input.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_theta_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4
    n_phi_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    arr = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64).reshape(
        (n_phi_max, n_theta_max)).T.copy()
    return torch.tensor(arr, dtype=torch.float64)


def read_fortran_sht_slm_output():
    """Read spectral output from Fortran (result of spatial->spectral)."""
    with open(FORTRAN_DATA_DIR / 'sht_slm_output.bin', 'rb') as f:
        data = f.read()

    offset = 0
    lm_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]; offset += 4

    raw = np.frombuffer(data[offset:], dtype='>f8').astype(np.float64)
    arr_real = raw[0::2].copy()
    arr_imag = raw[1::2].copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def get_plm_arrays():
    """Compute Plm arrays using the same method as Fortran."""
    params = read_fortran_truncation()
    l_max = params['l_max']
    m_max = params['m_max']
    minc = params['minc']
    n_theta_max = params['n_theta_max']
    lm_max = params['lm_max']
    m_min = 0

    # Use raw gauleg output (non-scrambled) for Plm computation
    # This matches Fortran initialize_transforms
    theta_ord, gauss = gauleg(-1.0, 1.0, n_theta_max)

    # Compute Plm arrays - pass full arrays, compute_plm_arrays uses first half
    Plm, dPlm, wPlm, wdPlm = compute_plm_arrays(
        theta_ord,
        gauss,
        l_max, m_min, m_max, minc, lm_max
    )

    return Plm, dPlm, wPlm, wdPlm


class TestSHTForward:
    """Test spectral to spatial transform."""

    def test_sht_forward_shape(self):
        """Test output shape is correct."""
        params = read_fortran_truncation()
        slm_input = read_fortran_sht_slm_input()
        fortran_output = read_fortran_sht_spatial_output()
        Plm, _, wPlm, _ = get_plm_arrays()

        py_output = sph_to_spat(
            slm_input, Plm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        assert py_output.shape == fortran_output.shape, \
            f"Shape mismatch: Python {py_output.shape} vs Fortran {fortran_output.shape}"

    def test_sht_forward_values(self):
        """Test spectral to spatial output matches Fortran exactly."""
        params = read_fortran_truncation()
        slm_input = read_fortran_sht_slm_input()
        fortran_output = read_fortran_sht_spatial_output()
        Plm, _, wPlm, _ = get_plm_arrays()

        py_output = sph_to_spat(
            slm_input, Plm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        py_arr = py_output.numpy()
        fortran_arr = fortran_output.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"SHT forward differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestSHTInverse:
    """Test spatial to spectral transform."""

    def test_sht_inverse_shape(self):
        """Test output shape is correct."""
        params = read_fortran_truncation()
        spatial_input = read_fortran_sht_spatial_input()
        fortran_output = read_fortran_sht_slm_output()
        Plm, _, wPlm, _ = get_plm_arrays()

        py_output = spat_to_sph(
            spatial_input, wPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max'],
            params['lm_max']
        )

        assert py_output.shape == fortran_output.shape, \
            f"Shape mismatch: Python {py_output.shape} vs Fortran {fortran_output.shape}"

    def test_sht_inverse_values(self):
        """Test spatial to spectral output matches Fortran exactly."""
        params = read_fortran_truncation()
        spatial_input = read_fortran_sht_spatial_input()
        fortran_output = read_fortran_sht_slm_output()
        Plm, _, wPlm, _ = get_plm_arrays()

        py_output = spat_to_sph(
            spatial_input.clone(), wPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max'],
            params['lm_max']
        )

        # Compare real and imaginary parts separately
        py_real = py_output.real.numpy()
        py_imag = py_output.imag.numpy()
        fortran_real = fortran_output.real.numpy()
        fortran_imag = fortran_output.imag.numpy()

        # Check real part
        if not np.allclose(py_real, fortran_real, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_real - fortran_real)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"SHT inverse real part differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_real[max_idx]}\n"
                f"  Fortran: {fortran_real[max_idx]}"
            )

        # Check imaginary part
        if not np.allclose(py_imag, fortran_imag, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_imag - fortran_imag)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"SHT inverse imag part differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_imag[max_idx]}\n"
                f"  Fortran: {fortran_imag[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
