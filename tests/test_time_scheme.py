"""Test CNAB2 time scheme weights against Fortran reference data.

Phase 7.2: CNAB2 (Crank-Nicolson Adams-Bashforth 2) weights.

For CNAB2 with parameter alpha and timesteps dt(1), dt(2):
    wimp(1)     = 1.0                                    (weight for old state)
    wimp_lin(1) = alpha * dt(1)                          (implicit operator weight)
    wimp_lin(2) = (1 - alpha) * dt(1)                    (previous implicit RHS weight)
    wexp(1)     = (1 + 0.5 * dt(1)/dt(2)) * dt(1)       (current explicit weight)
    wexp(2)     = -0.5 * dt(1) * dt(1) / dt(2)          (previous explicit weight)

For constant timestep (dt(1) = dt(2) = dt):
    wexp(1) = 1.5 * dt
    wexp(2) = -0.5 * dt

The RHS assembly is:
    RHS = wimp(1) * f_old
        + wimp_lin(2) * dfdt_impl_old
        + wexp(1) * dfdt_expl_curr
        + wexp(2) * dfdt_expl_old

And the implicit system is:
    [I - wimp_lin(1) * D_op] f_new = RHS
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from pydynamo import get_default_config

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for exact formula tests
RTOL = 100 * FLOAT64_EPS
ATOL = 1e-14


def read_time_scheme():
    """Read time scheme parameters and weights from Fortran."""
    with open(FORTRAN_DATA_DIR / 'time_scheme.bin', 'rb') as f:
        data = f.read()

    offset = 0

    # Basic parameters (3 integers + 1 float)
    nold = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    nexp = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    nimp = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    alpha = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8

    # Timesteps
    dt1 = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    dt2 = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8

    # wimp array
    wimp_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wimp = np.frombuffer(data[offset:offset+8*wimp_size], dtype='>f8').astype(np.float64)
    offset += 8 * wimp_size

    # wimp_lin array
    wimp_lin_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wimp_lin = np.frombuffer(data[offset:offset+8*wimp_lin_size], dtype='>f8').astype(np.float64)
    offset += 8 * wimp_lin_size

    # wexp array
    wexp_size = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    wexp = np.frombuffer(data[offset:offset+8*wexp_size], dtype='>f8').astype(np.float64)

    return {
        'nold': nold,
        'nexp': nexp,
        'nimp': nimp,
        'alpha': alpha,
        'dt1': dt1,
        'dt2': dt2,
        'wimp': wimp,
        'wimp_lin': wimp_lin,
        'wexp': wexp,
    }


def compute_cnab2_weights(alpha: float, dt1: float, dt2: float) -> dict:
    """
    Compute CNAB2 weights.

    Args:
        alpha: Implicit weighting parameter (0.5 = Crank-Nicolson, 1.0 = fully implicit)
        dt1: Current timestep
        dt2: Previous timestep

    Returns:
        Dictionary with wimp, wimp_lin, wexp arrays
    """
    # wimp: weight for old state
    wimp = np.array([1.0])

    # wimp_lin: weights for implicit terms
    # wimp_lin(1) multiplies the implicit operator in the matrix
    # wimp_lin(2) multiplies the previous implicit RHS
    wimp_lin = np.array([
        alpha * dt1,
        (1.0 - alpha) * dt1,
    ])

    # wexp: weights for explicit terms (Adams-Bashforth 2)
    # Uses linear extrapolation from current and previous explicit RHS
    wexp = np.array([
        (1.0 + 0.5 * dt1 / dt2) * dt1,
        -0.5 * dt1 * dt1 / dt2,
    ])

    return {
        'wimp': wimp,
        'wimp_lin': wimp_lin,
        'wexp': wexp,
    }


class TestTimeSchemeParams:
    """Test time scheme parameters."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.ts = read_time_scheme()

    def test_nold(self):
        """CNAB2 uses 1 old state."""
        assert self.ts['nold'] == 1

    def test_nexp(self):
        """CNAB2 uses 2 explicit terms (AB2)."""
        assert self.ts['nexp'] == 2

    def test_nimp(self):
        """CNAB2 uses 1 implicit term."""
        assert self.ts['nimp'] == 1

    def test_alpha_value(self):
        """Alpha should be 0.6 for dynamo benchmark."""
        # Note: input.nml sets alpha=0.6, not the default 0.5
        assert np.isclose(self.ts['alpha'], 0.6, rtol=1e-10)

    def test_timestep_equal(self):
        """dt1 and dt2 should be equal at start."""
        assert np.isclose(self.ts['dt1'], self.ts['dt2'], rtol=1e-10)


class TestCNAB2Weights:
    """Test CNAB2 weight calculations."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data and compute Python values."""
        self.ts = read_time_scheme()
        self.py = compute_cnab2_weights(
            self.ts['alpha'],
            self.ts['dt1'],
            self.ts['dt2']
        )

    def test_wimp_values(self):
        """wimp(1) should be 1.0."""
        assert np.allclose(
            self.py['wimp'], self.ts['wimp'],
            rtol=RTOL, atol=ATOL
        ), f"wimp diff: Python={self.py['wimp']}, Fortran={self.ts['wimp']}"

    def test_wimp_lin_values(self):
        """wimp_lin should match CNAB2 formula."""
        assert np.allclose(
            self.py['wimp_lin'], self.ts['wimp_lin'],
            rtol=RTOL, atol=ATOL
        ), f"wimp_lin diff: Python={self.py['wimp_lin']}, Fortran={self.ts['wimp_lin']}"

    def test_wexp_values(self):
        """wexp should match Adams-Bashforth 2 formula."""
        assert np.allclose(
            self.py['wexp'], self.ts['wexp'],
            rtol=RTOL, atol=ATOL
        ), f"wexp diff: Python={self.py['wexp']}, Fortran={self.ts['wexp']}"


class TestCNAB2WeightFormulas:
    """Verify the CNAB2 weight formulas are correct."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.ts = read_time_scheme()
        self.alpha = self.ts['alpha']
        self.dt = self.ts['dt1']  # dt1 = dt2

    def test_wimp_lin1_formula(self):
        """wimp_lin(1) = alpha * dt."""
        expected = self.alpha * self.dt
        actual = self.ts['wimp_lin'][0]
        assert np.isclose(actual, expected, rtol=RTOL, atol=ATOL), \
            f"wimp_lin(1): expected {expected}, got {actual}"

    def test_wimp_lin2_formula(self):
        """wimp_lin(2) = (1 - alpha) * dt."""
        expected = (1.0 - self.alpha) * self.dt
        actual = self.ts['wimp_lin'][1]
        assert np.isclose(actual, expected, rtol=RTOL, atol=ATOL), \
            f"wimp_lin(2): expected {expected}, got {actual}"

    def test_wexp1_formula(self):
        """wexp(1) = 1.5 * dt for constant timestep."""
        expected = 1.5 * self.dt
        actual = self.ts['wexp'][0]
        assert np.isclose(actual, expected, rtol=RTOL, atol=ATOL), \
            f"wexp(1): expected {expected}, got {actual}"

    def test_wexp2_formula(self):
        """wexp(2) = -0.5 * dt for constant timestep."""
        expected = -0.5 * self.dt
        actual = self.ts['wexp'][1]
        assert np.isclose(actual, expected, rtol=RTOL, atol=ATOL), \
            f"wexp(2): expected {expected}, got {actual}"


class TestConfigMatchesFortran:
    """Verify Python config matches Fortran values."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data and config."""
        self.ts = read_time_scheme()
        self.cfg = get_default_config()

    def test_alpha_matches_config(self):
        """Config alpha should match Fortran alpha."""
        assert np.isclose(self.cfg.time_stepping.alpha, self.ts['alpha'], rtol=1e-10), \
            f"Config alpha={self.cfg.time_stepping.alpha}, Fortran alpha={self.ts['alpha']}"

    def test_dtmax_matches_fortran_dt(self):
        """Config dtmax should match Fortran initial dt."""
        assert np.isclose(self.cfg.time_stepping.dtmax, self.ts['dt1'], rtol=1e-10), \
            f"Config dtmax={self.cfg.time_stepping.dtmax}, Fortran dt={self.ts['dt1']}"

    def test_time_scheme_is_cnab2(self):
        """Config time_scheme should be CNAB2."""
        assert self.cfg.time_stepping.time_scheme == "CNAB2"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
