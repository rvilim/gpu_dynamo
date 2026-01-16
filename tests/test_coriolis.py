"""Test Coriolis terms against Fortran reference data.

Tests the Coriolis coupling terms from get_td.f90:

Poloidal Coriolis (for dwdt):
    CorPol = 2*CorFac*or1(nR) * (
        dPhi(lm)*dw(lm) +
        dTheta2A(lm)*z(lmA) -
        dTheta2S(lm)*z(lmS)
    )

Toroidal Coriolis (for dzdt):
    CorTor = 2*CorFac*or2(nR) * (
        dPhi(lm)*z(lm) +
        dTheta3A(lm)*dw(lmA) + or1(nR)*dTheta4A(lm)*w(lmA) +
        dTheta3S(lm)*dw(lmS) - or1(nR)*dTheta4S(lm)*w(lmS)
    )

Where:
- lmA = index for (l+1, m) mode
- lmS = index for (l-1, m) mode
- CorFac = 1/Ek for rotating convection
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.coriolis import (
    compute_clm,
    compute_dtheta_operators,
    compute_pol_coriolis,
    compute_tor_coriolis,
    compute_pressure_coriolis,
)

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for formula test (strict)
RTOL = 100 * FLOAT64_EPS
ATOL = 1e-14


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


def read_coriolis_dtheta():
    """Read dTheta operators from Fortran."""
    with open(FORTRAN_DATA_DIR / 'coriolis_dtheta.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    # 6 real arrays, each of size lm_max
    arrays = {}
    for name in ['dTheta2S', 'dTheta2A', 'dTheta3S', 'dTheta3A', 'dTheta4S', 'dTheta4A']:
        arr = np.frombuffer(data[offset:offset + 8*lm_max], dtype='>f8').astype(np.float64)
        arrays[name] = torch.tensor(arr, dtype=torch.float64)
        offset += 8 * lm_max

    return arrays


def read_coriolis_radial():
    """Read radial values and CorFac from Fortran."""
    with open(FORTRAN_DATA_DIR / 'coriolis_radial.bin', 'rb') as f:
        data = f.read()

    nR = np.frombuffer(data[:4], dtype='>i4')[0]
    r_val = np.frombuffer(data[4:12], dtype='>f8')[0]
    or1_val = np.frombuffer(data[12:20], dtype='>f8')[0]
    or2_val = np.frombuffer(data[20:28], dtype='>f8')[0]
    CorFac = np.frombuffer(data[28:36], dtype='>f8')[0]

    return {
        'nR': nR,
        'r': r_val,
        'or1': or1_val,
        'or2': or2_val,
        'CorFac': CorFac,
    }


def read_coriolis_blocking():
    """Read lm2lmS and lm2lmA arrays from Fortran."""
    with open(FORTRAN_DATA_DIR / 'coriolis_blocking.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    lm2lmS = np.frombuffer(data[offset:offset + 4*lm_max], dtype='>i4').astype(np.int64)
    offset += 4 * lm_max
    lm2lmA = np.frombuffer(data[offset:offset + 4*lm_max], dtype='>i4').astype(np.int64)

    return {
        'lm2lmS': torch.tensor(lm2lmS),
        'lm2lmA': torch.tensor(lm2lmA),
    }


def read_coriolis_velocity():
    """Read velocity coefficients from Fortran."""
    with open(FORTRAN_DATA_DIR / 'coriolis_velocity.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    # 3 complex arrays, each of size lm_max
    arrays = {}
    for name in ['Wlm', 'dWlm', 'Zlm']:
        raw = np.frombuffer(data[offset:offset + 16*lm_max], dtype='>f8').astype(np.float64)
        arr_real = raw[0::2]
        arr_imag = raw[1::2]
        arrays[name] = torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))
        offset += 16 * lm_max

    return arrays


def read_complex_1d(filename):
    """Read 1D complex array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    raw = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    arr_real = raw[0::2]
    arr_imag = raw[1::2]

    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


class TestCoriolisRadialParams:
    """Test that Coriolis radial parameters are correct."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.radial = read_coriolis_radial()

    def test_CorFac_value(self):
        """CorFac should be 1/Ek = 1000 for Ek=1e-3."""
        assert np.isclose(self.radial['CorFac'], 1000.0, rtol=1e-10)


class TestDThetaOperators:
    """Test dTheta operators match Fortran."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.dtheta_fortran = read_coriolis_dtheta()

    def test_dTheta2S_values(self):
        """Test dTheta2S = (l-1) * clm(l,m) matches Fortran."""
        dtheta_python = compute_dtheta_operators(
            self.blocking['lm2l'], self.blocking['lm2m'], self.trunc['l_max']
        )

        assert np.allclose(
            dtheta_python['dTheta2S'].numpy(),
            self.dtheta_fortran['dTheta2S'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dTheta2S max diff: {np.abs(dtheta_python['dTheta2S'].numpy() - self.dtheta_fortran['dTheta2S'].numpy()).max()}"

    def test_dTheta2A_values(self):
        """Test dTheta2A = (l+2) * clm(l+1,m) matches Fortran."""
        dtheta_python = compute_dtheta_operators(
            self.blocking['lm2l'], self.blocking['lm2m'], self.trunc['l_max']
        )

        assert np.allclose(
            dtheta_python['dTheta2A'].numpy(),
            self.dtheta_fortran['dTheta2A'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dTheta2A max diff: {np.abs(dtheta_python['dTheta2A'].numpy() - self.dtheta_fortran['dTheta2A'].numpy()).max()}"

    def test_dTheta3S_values(self):
        """Test dTheta3S = (l-1)*(l+1) * clm(l,m) matches Fortran."""
        dtheta_python = compute_dtheta_operators(
            self.blocking['lm2l'], self.blocking['lm2m'], self.trunc['l_max']
        )

        assert np.allclose(
            dtheta_python['dTheta3S'].numpy(),
            self.dtheta_fortran['dTheta3S'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dTheta3S max diff: {np.abs(dtheta_python['dTheta3S'].numpy() - self.dtheta_fortran['dTheta3S'].numpy()).max()}"

    def test_dTheta3A_values(self):
        """Test dTheta3A = l*(l+2) * clm(l+1,m) matches Fortran."""
        dtheta_python = compute_dtheta_operators(
            self.blocking['lm2l'], self.blocking['lm2m'], self.trunc['l_max']
        )

        assert np.allclose(
            dtheta_python['dTheta3A'].numpy(),
            self.dtheta_fortran['dTheta3A'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dTheta3A max diff: {np.abs(dtheta_python['dTheta3A'].numpy() - self.dtheta_fortran['dTheta3A'].numpy()).max()}"

    def test_dTheta4S_values(self):
        """Test dTheta4S = (l+1)*clm(l,m)*(l-1)*l matches Fortran."""
        dtheta_python = compute_dtheta_operators(
            self.blocking['lm2l'], self.blocking['lm2m'], self.trunc['l_max']
        )

        assert np.allclose(
            dtheta_python['dTheta4S'].numpy(),
            self.dtheta_fortran['dTheta4S'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dTheta4S max diff: {np.abs(dtheta_python['dTheta4S'].numpy() - self.dtheta_fortran['dTheta4S'].numpy()).max()}"

    def test_dTheta4A_values(self):
        """Test dTheta4A = l*clm(l+1,m)*(l+1)*(l+2) matches Fortran."""
        dtheta_python = compute_dtheta_operators(
            self.blocking['lm2l'], self.blocking['lm2m'], self.trunc['l_max']
        )

        assert np.allclose(
            dtheta_python['dTheta4A'].numpy(),
            self.dtheta_fortran['dTheta4A'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dTheta4A max diff: {np.abs(dtheta_python['dTheta4A'].numpy() - self.dtheta_fortran['dTheta4A'].numpy()).max()}"


class TestPoloidalCoriolis:
    """Test poloidal Coriolis term matches Fortran."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.dtheta = read_coriolis_dtheta()
        self.radial = read_coriolis_radial()
        self.velocity = read_coriolis_velocity()
        self.coriolis_blocking = read_coriolis_blocking()
        self.CorPol_expected = read_complex_1d('coriolis_pol.bin')

        # Read dPhi from horizontal_ops.bin (no header, uses truncation for lm_max)
        lm_max = self.trunc['lm_max']
        with open(FORTRAN_DATA_DIR / 'horizontal_ops.bin', 'rb') as f:
            data = f.read()
        # dLh: lm_max doubles, dPhi: lm_max complex (16 bytes each)
        dLh_raw = np.frombuffer(data[:8*lm_max], dtype='>f8').astype(np.float64)
        dPhi_raw = np.frombuffer(data[8*lm_max:8*lm_max+16*lm_max], dtype='>f8').astype(np.float64)
        dPhi_real = dPhi_raw[0::2]
        dPhi_imag = dPhi_raw[1::2]
        self.dPhi = torch.complex(torch.tensor(dPhi_real), torch.tensor(dPhi_imag))

    def test_poloidal_coriolis(self):
        """Test CorPol computation matches Fortran."""
        CorPol = compute_pol_coriolis(
            self.velocity['dWlm'],
            self.velocity['Zlm'],
            self.dPhi,
            self.dtheta['dTheta2S'],
            self.dtheta['dTheta2A'],
            self.coriolis_blocking['lm2lmS'],
            self.coriolis_blocking['lm2lmA'],
            self.radial['or1'],
            self.radial['CorFac']
        )

        assert np.allclose(
            CorPol.numpy(), self.CorPol_expected.numpy(),
            rtol=RTOL, atol=ATOL
        ), f"CorPol max diff: {np.abs(CorPol.numpy() - self.CorPol_expected.numpy()).max():.6e}"


class TestToroidalCoriolis:
    """Test toroidal Coriolis term matches Fortran."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.dtheta = read_coriolis_dtheta()
        self.radial = read_coriolis_radial()
        self.velocity = read_coriolis_velocity()
        self.coriolis_blocking = read_coriolis_blocking()
        self.CorTor_expected = read_complex_1d('coriolis_tor.bin')

        # Read dPhi from horizontal_ops.bin (no header, uses truncation for lm_max)
        lm_max = self.trunc['lm_max']
        with open(FORTRAN_DATA_DIR / 'horizontal_ops.bin', 'rb') as f:
            data = f.read()
        # dLh: lm_max doubles, dPhi: lm_max complex (16 bytes each)
        dLh_raw = np.frombuffer(data[:8*lm_max], dtype='>f8').astype(np.float64)
        dPhi_raw = np.frombuffer(data[8*lm_max:8*lm_max+16*lm_max], dtype='>f8').astype(np.float64)
        dPhi_real = dPhi_raw[0::2]
        dPhi_imag = dPhi_raw[1::2]
        self.dPhi = torch.complex(torch.tensor(dPhi_real), torch.tensor(dPhi_imag))

    def test_toroidal_coriolis(self):
        """Test CorTor computation matches Fortran."""
        CorTor = compute_tor_coriolis(
            self.velocity['Wlm'],
            self.velocity['dWlm'],
            self.velocity['Zlm'],
            self.dPhi,
            self.dtheta['dTheta3S'],
            self.dtheta['dTheta3A'],
            self.dtheta['dTheta4S'],
            self.dtheta['dTheta4A'],
            self.coriolis_blocking['lm2lmS'],
            self.coriolis_blocking['lm2lmA'],
            self.radial['or1'],
            self.radial['or2'],
            self.radial['CorFac']
        )

        assert np.allclose(
            CorTor.numpy(), self.CorTor_expected.numpy(),
            rtol=RTOL, atol=ATOL
        ), f"CorTor max diff: {np.abs(CorTor.numpy() - self.CorTor_expected.numpy()).max():.6e}"


class TestPressureCoriolis:
    """Test pressure Coriolis term matches Fortran."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.dtheta = read_coriolis_dtheta()
        self.radial = read_coriolis_radial()
        self.velocity = read_coriolis_velocity()
        self.coriolis_blocking = read_coriolis_blocking()
        self.CorPressure_expected = read_complex_1d('coriolis_pressure.bin')

        # Read dLh and dPhi from horizontal_ops.bin (no header, uses truncation for lm_max)
        lm_max = self.trunc['lm_max']
        with open(FORTRAN_DATA_DIR / 'horizontal_ops.bin', 'rb') as f:
            data = f.read()
        # dLh: lm_max doubles, dPhi: lm_max complex (16 bytes each)
        dLh_raw = np.frombuffer(data[:8*lm_max], dtype='>f8').astype(np.float64)
        self.dLh = torch.tensor(dLh_raw, dtype=torch.float64)
        dPhi_raw = np.frombuffer(data[8*lm_max:8*lm_max+16*lm_max], dtype='>f8').astype(np.float64)
        dPhi_real = dPhi_raw[0::2]
        dPhi_imag = dPhi_raw[1::2]
        self.dPhi = torch.complex(torch.tensor(dPhi_real), torch.tensor(dPhi_imag))

    def test_pressure_coriolis(self):
        """Test CorPressure computation matches Fortran."""
        CorPressure = compute_pressure_coriolis(
            self.velocity['Wlm'],
            self.velocity['dWlm'],
            self.velocity['Zlm'],
            self.dPhi,
            self.dLh,
            self.dtheta['dTheta3S'],
            self.dtheta['dTheta3A'],
            self.coriolis_blocking['lm2lmS'],
            self.coriolis_blocking['lm2lmA'],
            self.radial['or1'],
            self.radial['or2'],
            self.radial['CorFac']
        )

        assert np.allclose(
            CorPressure.numpy(), self.CorPressure_expected.numpy(),
            rtol=RTOL, atol=ATOL
        ), f"CorPressure max diff: {np.abs(CorPressure.numpy() - self.CorPressure_expected.numpy()).max():.6e}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
