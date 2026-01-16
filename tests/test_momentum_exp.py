"""Test Momentum Explicit RHS against Fortran reference data.

Tests the advection terms from get_td.f90:
  Poloidal: dwdt_exp = or2(nR) * AdvrLM(lm)
  Toroidal: dzdt_exp = dLh(lm) * AdvpLM(lm)

Where AdvrLM, AdvtLM, AdvpLM come from spat_to_qst of physical advection
and advection is computed as -curl(u) x u (l_adv_curl=.true.)

Each component is tested separately for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.momentum import get_pol_rhs_exp, get_tor_rhs_exp, get_pressure_rhs_exp

# Note: torpol_to_spat, spat_to_qst were tested in earlier phases
# This module tests the explicit RHS assembly formulas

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


def read_momentum_exp_radial():
    """Read radial level info for momentum explicit test."""
    with open(FORTRAN_DATA_DIR / 'momentum_exp_radial.bin', 'rb') as f:
        data = f.read()

    nR = np.frombuffer(data[:4], dtype='>i4')[0]
    r_val = np.frombuffer(data[4:12], dtype='>f8')[0]
    or2_val = np.frombuffer(data[12:20], dtype='>f8')[0]
    or4_val = np.frombuffer(data[20:28], dtype='>f8')[0]

    return {
        'nR': nR,
        'r': r_val,
        'or2': or2_val,
        'or4': or4_val,
    }


def read_momentum_exp_dLh():
    """Read dLh array from Fortran."""
    with open(FORTRAN_DATA_DIR / 'momentum_exp_dLh.bin', 'rb') as f:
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
    arr_real = raw[0::2]
    arr_imag = raw[1::2]

    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_real_2d(filename):
    """Read 2D real array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()

    n_theta = np.frombuffer(data[:4], dtype='>i4')[0]
    n_phi = np.frombuffer(data[4:8], dtype='>i4')[0]

    raw = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    # Fortran stores column-major
    arr = raw.reshape((n_phi, n_theta)).T.copy()

    return torch.tensor(arr, dtype=torch.float64)


class TestMomentumExpExplicitRHS:
    """Test explicit RHS formulas match Fortran."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.radial = read_momentum_exp_radial()
        self.dLh = read_momentum_exp_dLh()

        # Load spectral advection from Fortran
        self.AdvrLM = read_complex_1d('momentum_exp_AdvrLM.bin')
        self.AdvtLM = read_complex_1d('momentum_exp_AdvtLM.bin')
        self.AdvpLM = read_complex_1d('momentum_exp_AdvpLM.bin')

        # Load expected explicit RHS
        self.dwdt_expected = read_complex_1d('momentum_exp_dwdt.bin')
        self.dzdt_expected = read_complex_1d('momentum_exp_dzdt.bin')
        self.dpdt_expected = read_complex_1d('momentum_exp_dpdt.bin')

    def test_poloidal_explicit_rhs(self):
        """Test dwdt_exp using pydynamo get_pol_rhs_exp."""
        or2 = self.radial['or2']

        # Use pydynamo function
        dwdt_exp = get_pol_rhs_exp(self.AdvrLM, or2)

        assert np.allclose(dwdt_exp.numpy(), self.dwdt_expected.numpy(), rtol=RTOL, atol=ATOL), \
            f"dwdt_exp differs! Max diff={np.abs(dwdt_exp.numpy() - self.dwdt_expected.numpy()).max():.6e}"

    def test_toroidal_explicit_rhs(self):
        """Test dzdt_exp using pydynamo get_tor_rhs_exp."""
        lm2l = self.blocking['lm2l']

        # Use pydynamo function
        dzdt_exp = get_tor_rhs_exp(self.AdvpLM, self.dLh, lm2l)

        assert np.allclose(dzdt_exp.numpy(), self.dzdt_expected.numpy(), rtol=RTOL, atol=ATOL), \
            f"dzdt_exp differs! Max diff={np.abs(dzdt_exp.numpy() - self.dzdt_expected.numpy()).max():.6e}"

    def test_pressure_explicit_rhs(self):
        """Test dpdt_exp using pydynamo get_pressure_rhs_exp."""
        # Use pydynamo function
        dpdt_exp = get_pressure_rhs_exp(self.AdvtLM, self.dLh)

        assert np.allclose(dpdt_exp.numpy(), self.dpdt_expected.numpy(), rtol=RTOL, atol=ATOL), \
            f"dpdt_exp differs! Max diff={np.abs(dpdt_exp.numpy() - self.dpdt_expected.numpy()).max():.6e}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
