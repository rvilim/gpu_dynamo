"""Test Toroidal/Poloidal to Physical Transform against Fortran reference data.

Tests torpol_to_spat for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.sht import torpol_to_spat

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for torpol_to_spat
# Uses the same tolerance as qst_to_spat from Phase 2
# Error comes from Legendre transforms + FFT
TORPOL_RTOL = 100 * FLOAT64_EPS
TORPOL_ATOL = 1e-14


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


def read_horizontal_ops():
    """Read dLh and dPhi from Fortran."""
    trunc = read_fortran_truncation()
    lm_max = trunc['lm_max']

    with open(FORTRAN_DATA_DIR / 'horizontal_ops.bin', 'rb') as f:
        data = f.read()

    dLh = np.frombuffer(data[:8*lm_max], dtype='>f8').astype(np.float64)
    dPhi = np.frombuffer(data[8*lm_max:], dtype='>f8').astype(np.float64)

    return {
        'dLh': torch.tensor(dLh, dtype=torch.float64),
        'dPhi': torch.tensor(dPhi, dtype=torch.float64),
    }


def read_plm_arrays():
    """Read Plm and dPlm arrays from Fortran."""
    # Read Plm
    with open(FORTRAN_DATA_DIR / 'plm.bin', 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    n_theta_half = np.frombuffer(data[4:8], dtype='>i4')[0]
    plm_flat = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    # Fortran stores column-major, so reshape and transpose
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


class TestTorpolToSpat:
    """Test torpol_to_spat transform."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.horiz_ops = read_horizontal_ops()
        self.plm_data = read_plm_arrays()

        # Load torpol inputs
        self.Wlm = read_complex_1d('torpol_wlm_input.bin')
        self.dWlm = read_complex_1d('torpol_dwlm_input.bin')
        self.Zlm = read_complex_1d('torpol_zlm_input.bin')

        # Load expected outputs
        self.vrc_expected = read_real_2d('torpol_vrc_output.bin')
        self.vtc_expected = read_real_2d('torpol_vtc_output.bin')
        self.vpc_expected = read_real_2d('torpol_vpc_output.bin')

    def test_vrc_shape(self):
        """Test vrc output shape is correct."""
        vrc, vtc, vpc = torpol_to_spat(
            self.Wlm, self.dWlm, self.Zlm,
            self.horiz_ops['dLh'], self.blocking['lm2l'],
            self.plm_data['Plm'], self.plm_data['dPlm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        assert vrc.shape == self.vrc_expected.shape, \
            f"vrc shape mismatch: Python {vrc.shape} vs Fortran {self.vrc_expected.shape}"

    def test_vrc_values(self):
        """Test vrc values match Fortran exactly."""
        vrc, vtc, vpc = torpol_to_spat(
            self.Wlm, self.dWlm, self.Zlm,
            self.horiz_ops['dLh'], self.blocking['lm2l'],
            self.plm_data['Plm'], self.plm_data['dPlm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        py_arr = vrc.numpy()
        fortran_arr = self.vrc_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=TORPOL_RTOL, atol=TORPOL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"vrc differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_vtc_values(self):
        """Test vtc values match Fortran exactly."""
        vrc, vtc, vpc = torpol_to_spat(
            self.Wlm, self.dWlm, self.Zlm,
            self.horiz_ops['dLh'], self.blocking['lm2l'],
            self.plm_data['Plm'], self.plm_data['dPlm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        py_arr = vtc.numpy()
        fortran_arr = self.vtc_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=TORPOL_RTOL, atol=TORPOL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"vtc differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_vpc_values(self):
        """Test vpc values match Fortran exactly."""
        vrc, vtc, vpc = torpol_to_spat(
            self.Wlm, self.dWlm, self.Zlm,
            self.horiz_ops['dLh'], self.blocking['lm2l'],
            self.plm_data['Plm'], self.plm_data['dPlm'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max']
        )

        py_arr = vpc.numpy()
        fortran_arr = self.vpc_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=TORPOL_RTOL, atol=TORPOL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"vpc differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
