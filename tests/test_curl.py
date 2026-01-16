"""Test Curl Operations against Fortran reference data.

Tests pol_to_curlr_spat and torpol_to_curl_spat for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.sht import pol_to_curlr_spat, torpol_to_curl_spat

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for curl transforms
# Same as Phase 2/3 transforms
CURL_RTOL = 100 * FLOAT64_EPS
CURL_ATOL = 1e-14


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


def read_blocking():
    """Read blocking arrays from Fortran."""
    trunc = read_fortran_truncation()
    lm_max = trunc['lm_max']

    with open(FORTRAN_DATA_DIR / 'blocking.bin', 'rb') as f:
        data = f.read()

    lm2l = np.frombuffer(data[:4*lm_max], dtype='>i4').astype(np.int64)
    lm2m = np.frombuffer(data[4*lm_max:8*lm_max], dtype='>i4').astype(np.int64)

    return {
        'lm2l': torch.tensor(lm2l),
        'lm2m': torch.tensor(lm2m),
    }


def read_plm_arrays():
    """Read Plm and dPlm arrays from Fortran."""
    # Read Plm
    with open(FORTRAN_DATA_DIR / 'plm.bin', 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    n_theta_half = np.frombuffer(data[4:8], dtype='>i4')[0]
    plm_flat = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    Plm = plm_flat.reshape((n_theta_half, lm_max)).T

    # Read dPlm
    with open(FORTRAN_DATA_DIR / 'dplm.bin', 'rb') as f:
        data = f.read()
    dplm_flat = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    dPlm = dplm_flat.reshape((n_theta_half, lm_max)).T

    return {
        'Plm': torch.tensor(Plm, dtype=torch.float64),
        'dPlm': torch.tensor(dPlm, dtype=torch.float64),
    }


def read_dLh_array():
    """Read dLh array from Fortran."""
    with open(FORTRAN_DATA_DIR / 'dLh.bin', 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    dLh = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    return torch.tensor(dLh, dtype=torch.float64)


def read_complex_1d(filename):
    """Read 1D complex array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    raw = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    # Complex data is stored as real, imag interleaved
    arr_real = raw[0::2].copy()
    arr_imag = raw[1::2].copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_real_2d(filename):
    """Read 2D real array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    n_theta = np.frombuffer(data[:4], dtype='>i4')[0]
    n_phi = np.frombuffer(data[4:8], dtype='>i4')[0]
    raw = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    # Fortran stores column-major, so reshape and transpose
    arr = raw.reshape((n_phi, n_theta)).T
    return torch.tensor(arr, dtype=torch.float64)


def read_scalar(filename):
    """Read a single scalar value from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    return np.frombuffer(data, dtype='>f8')[0]


class TestPolToCurlrSpat:
    """Test pol_to_curlr_spat transform."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.plm_data = read_plm_arrays()
        self.dLh = read_dLh_array()

        # Load pol_to_curlr inputs
        self.Qlm = read_complex_1d('curl_qlm_input.bin')

        # Load expected output
        self.cvrc_expected = read_real_2d('curl_cvrc_pol_output.bin')

    def test_cvrc_values(self):
        """Test radial curl component matches Fortran exactly."""
        cvrc = pol_to_curlr_spat(
            self.Qlm, self.dLh, self.blocking['lm2l'],
            self.plm_data['Plm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        py_arr = cvrc.numpy()
        fortran_arr = self.cvrc_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=CURL_RTOL, atol=CURL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"cvrc (pol_to_curlr) differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestTorpolToCurlSpat:
    """Test torpol_to_curl_spat transform."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.plm_data = read_plm_arrays()
        self.dLh = read_dLh_array()

        # Load torpol_to_curl inputs
        self.or2 = read_scalar('curl_or2.bin')
        self.Blm = read_complex_1d('curl_blm_input.bin')
        self.ddBlm = read_complex_1d('curl_ddblm_input.bin')
        self.Jlm = read_complex_1d('curl_jlm_input.bin')
        self.dJlm = read_complex_1d('curl_djlm_input.bin')

        # Load expected outputs
        self.cvrc_expected = read_real_2d('curl_cvrc_output.bin')
        self.cvtc_expected = read_real_2d('curl_cvtc_output.bin')
        self.cvpc_expected = read_real_2d('curl_cvpc_output.bin')

    def test_cvrc_values(self):
        """Test radial curl component matches Fortran exactly."""
        cvrc, cvtc, cvpc = torpol_to_curl_spat(
            self.or2, self.Blm, self.ddBlm, self.Jlm, self.dJlm,
            self.dLh, self.blocking['lm2l'],
            self.plm_data['Plm'], self.plm_data['dPlm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        py_arr = cvrc.numpy()
        fortran_arr = self.cvrc_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=CURL_RTOL, atol=CURL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"cvrc (torpol_to_curl) differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_cvtc_values(self):
        """Test theta curl component matches Fortran exactly."""
        cvrc, cvtc, cvpc = torpol_to_curl_spat(
            self.or2, self.Blm, self.ddBlm, self.Jlm, self.dJlm,
            self.dLh, self.blocking['lm2l'],
            self.plm_data['Plm'], self.plm_data['dPlm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        py_arr = cvtc.numpy()
        fortran_arr = self.cvtc_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=CURL_RTOL, atol=CURL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"cvtc (torpol_to_curl) differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_cvpc_values(self):
        """Test phi curl component matches Fortran exactly."""
        cvrc, cvtc, cvpc = torpol_to_curl_spat(
            self.or2, self.Blm, self.ddBlm, self.Jlm, self.dJlm,
            self.dLh, self.blocking['lm2l'],
            self.plm_data['Plm'], self.plm_data['dPlm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        py_arr = cvpc.numpy()
        fortran_arr = self.cvpc_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=CURL_RTOL, atol=CURL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"cvpc (torpol_to_curl) differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
