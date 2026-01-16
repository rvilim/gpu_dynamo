"""Test Physical to Spectral Vector Transforms against Fortran reference data.

Tests spat_to_qst and spat_to_sphertor for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.sht import spat_to_qst, spat_to_sphertor

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for inverse transforms
# Same as forward transforms from Phase 2
INVERSE_RTOL = 100 * FLOAT64_EPS
INVERSE_ATOL = 1e-14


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


def read_theta_arrays():
    """Read theta arrays from Fortran."""
    trunc = read_fortran_truncation()
    n_theta_max = trunc['n_theta_max']

    with open(FORTRAN_DATA_DIR / 'theta.bin', 'rb') as f:
        data = f.read()

    offset = 0
    theta_ord = np.frombuffer(data[offset:offset + 8*n_theta_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_theta_max
    gauss = np.frombuffer(data[offset:offset + 8*n_theta_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_theta_max
    sinTheta = np.frombuffer(data[offset:offset + 8*n_theta_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_theta_max
    cosTheta = np.frombuffer(data[offset:offset + 8*n_theta_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_theta_max
    O_sin_theta = np.frombuffer(data[offset:offset + 8*n_theta_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_theta_max
    O_sin_theta_E2 = np.frombuffer(data[offset:offset + 8*n_theta_max], dtype='>f8').astype(np.float64)

    return {
        'O_sin_theta_E2': torch.tensor(O_sin_theta_E2, dtype=torch.float64),
    }


def read_plm_arrays():
    """Read Plm, wPlm, and wdPlm arrays from Fortran."""
    # Read wPlm
    with open(FORTRAN_DATA_DIR / 'wplm.bin', 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    n_theta_half = np.frombuffer(data[4:8], dtype='>i4')[0]
    wplm_flat = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    wPlm = wplm_flat.reshape((n_theta_half, lm_max)).T

    # Read wdPlm
    with open(FORTRAN_DATA_DIR / 'wdplm.bin', 'rb') as f:
        data = f.read()
    wdplm_flat = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    wdPlm = wdplm_flat.reshape((n_theta_half, lm_max)).T

    return {
        'wPlm': torch.tensor(wPlm, dtype=torch.float64),
        'wdPlm': torch.tensor(wdPlm, dtype=torch.float64),
    }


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


class TestSpatToQst:
    """Test spat_to_qst transform."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.theta_data = read_theta_arrays()
        self.plm_data = read_plm_arrays()

        # Load spat_to_qst inputs
        self.vrc = read_real_2d('spat_to_qst_vrc_input.bin')
        self.vtc = read_real_2d('spat_to_qst_vtc_input.bin')
        self.vpc = read_real_2d('spat_to_qst_vpc_input.bin')

        # Load expected outputs
        self.qLM_expected = read_complex_1d('spat_to_qst_qlm_output.bin')
        self.sLM_expected = read_complex_1d('spat_to_qst_slm_output.bin')
        self.tLM_expected = read_complex_1d('spat_to_qst_tlm_output.bin')

    def test_qlm_values(self):
        """Test qLM values match Fortran exactly."""
        qLM, sLM, tLM = spat_to_qst(
            self.vrc, self.vtc, self.vpc,
            self.theta_data['O_sin_theta_E2'],
            self.plm_data['wPlm'], self.plm_data['wdPlm'],
            self.blocking['lm2l'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max'], self.trunc['lm_max']
        )

        py_arr = qLM.numpy()
        fortran_arr = self.qLM_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=INVERSE_RTOL, atol=INVERSE_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"qLM differs! Max diff={diff[max_idx]:.6e} at lm={max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_slm_values(self):
        """Test sLM values match Fortran exactly."""
        qLM, sLM, tLM = spat_to_qst(
            self.vrc, self.vtc, self.vpc,
            self.theta_data['O_sin_theta_E2'],
            self.plm_data['wPlm'], self.plm_data['wdPlm'],
            self.blocking['lm2l'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max'], self.trunc['lm_max']
        )

        py_arr = sLM.numpy()
        fortran_arr = self.sLM_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=INVERSE_RTOL, atol=INVERSE_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"sLM differs! Max diff={diff[max_idx]:.6e} at lm={max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_tlm_values(self):
        """Test tLM values match Fortran exactly."""
        qLM, sLM, tLM = spat_to_qst(
            self.vrc, self.vtc, self.vpc,
            self.theta_data['O_sin_theta_E2'],
            self.plm_data['wPlm'], self.plm_data['wdPlm'],
            self.blocking['lm2l'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max'], self.trunc['lm_max']
        )

        py_arr = tLM.numpy()
        fortran_arr = self.tLM_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=INVERSE_RTOL, atol=INVERSE_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"tLM differs! Max diff={diff[max_idx]:.6e} at lm={max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestSpatToSphertor:
    """Test spat_to_sphertor transform."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.theta_data = read_theta_arrays()
        self.plm_data = read_plm_arrays()

        # Load spat_to_sphertor inputs
        self.ftc = read_real_2d('spat_to_sphertor_ftc_input.bin')
        self.fpc = read_real_2d('spat_to_sphertor_fpc_input.bin')

        # Load expected outputs
        self.fLM_expected = read_complex_1d('spat_to_sphertor_flm_output.bin')
        self.gLM_expected = read_complex_1d('spat_to_sphertor_glm_output.bin')

    def test_flm_values(self):
        """Test fLM (spheroidal) values match Fortran exactly."""
        fLM, gLM = spat_to_sphertor(
            self.ftc, self.fpc,
            self.theta_data['O_sin_theta_E2'],
            self.plm_data['wPlm'], self.plm_data['wdPlm'],
            self.blocking['lm2l'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max'], self.trunc['lm_max']
        )

        py_arr = fLM.numpy()
        fortran_arr = self.fLM_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=INVERSE_RTOL, atol=INVERSE_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"fLM differs! Max diff={diff[max_idx]:.6e} at lm={max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_glm_values(self):
        """Test gLM (toroidal) values match Fortran exactly."""
        fLM, gLM = spat_to_sphertor(
            self.ftc, self.fpc,
            self.theta_data['O_sin_theta_E2'],
            self.plm_data['wPlm'], self.plm_data['wdPlm'],
            self.blocking['lm2l'],
            self.trunc['l_max'], self.trunc['m_max'], self.trunc['minc'],
            self.trunc['n_theta_max'], self.trunc['n_phi_max'],
            self.trunc['l_max'], self.trunc['lm_max']
        )

        py_arr = gLM.numpy()
        fortran_arr = self.gLM_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=INVERSE_RTOL, atol=INVERSE_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"gLM differs! Max diff={diff[max_idx]:.6e} at lm={max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
