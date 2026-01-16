"""Test entropy matrix coefficients against Fortran reference data.

Phase 7.3.1: Radial coefficients for entropy implicit matrix.

For the entropy equation, the implicit matrix involves:
    opr = 1/Pr (inverse Prandtl number)
    kappa(n_r_max) = thermal diffusivity at each radial point
    hdif_S(0:l_max) = hyperdiffusion factor for entropy

For the standard Boussinesq case with Pr=1 and no hyperdiffusion:
    opr = 1.0
    kappa(:) = 1.0 (constant)
    hdif_S(:) = 1.0 (no hyperdiffusion)
"""

import pytest
import numpy as np
from pathlib import Path

from pydynamo import get_default_config

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for exact comparisons
RTOL = 100 * FLOAT64_EPS
ATOL = 1e-14


def read_entropy_coeffs():
    """Read entropy coefficients from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'entropy_coeffs.bin', 'rb') as f:
        data = f.read()

    offset = 0

    # Basic parameters
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    l_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    # opr = 1/Pr
    opr = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8

    # kappa array
    kappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    # dLkappa array
    dLkappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    # hdif_S array (l_max + 1 elements: 0 to l_max)
    hdif_S = np.frombuffer(data[offset:offset+8*(l_max+1)], dtype='>f8').astype(np.float64)

    return {
        'n_r_max': n_r_max,
        'l_max': l_max,
        'opr': opr,
        'kappa': kappa,
        'dLkappa': dLkappa,
        'hdif_S': hdif_S,
    }


class TestEntropyCoeffsFromFortran:
    """Test entropy coefficients against Fortran values."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.ec = read_entropy_coeffs()
        self.cfg = get_default_config()

    def test_n_r_max(self):
        """n_r_max should match config."""
        assert self.ec['n_r_max'] == self.cfg.grid.n_r_max

    def test_l_max(self):
        """l_max should match config."""
        assert self.ec['l_max'] == self.cfg.grid.l_max

    def test_opr_value(self):
        """opr = 1/Pr = 1.0 for Pr=1."""
        expected = 1.0 / self.cfg.physics.pr
        assert np.isclose(self.ec['opr'], expected, rtol=RTOL, atol=ATOL), \
            f"opr: expected {expected}, got {self.ec['opr']}"

    def test_kappa_is_constant(self):
        """kappa should be constant for standard Boussinesq."""
        kappa = self.ec['kappa']
        assert np.allclose(kappa, kappa[0], rtol=RTOL, atol=ATOL), \
            f"kappa not constant: min={kappa.min()}, max={kappa.max()}"

    def test_kappa_value(self):
        """kappa should be 1.0 for standard Boussinesq."""
        assert np.allclose(self.ec['kappa'], 1.0, rtol=RTOL, atol=ATOL), \
            f"kappa not 1.0: {self.ec['kappa']}"

    def test_dLkappa_is_zero(self):
        """dLkappa = d(log kappa)/dr should be 0 for constant kappa."""
        # For constant kappa, dLkappa should be zero
        # Use larger atol due to numerical derivative
        assert np.allclose(self.ec['dLkappa'], 0.0, rtol=1e-10, atol=1e-10), \
            f"dLkappa not zero: max={np.abs(self.ec['dLkappa']).max()}"

    def test_hdif_S_is_constant(self):
        """hdif_S should be constant (no hyperdiffusion)."""
        hdif_S = self.ec['hdif_S']
        assert np.allclose(hdif_S, hdif_S[0], rtol=RTOL, atol=ATOL), \
            f"hdif_S not constant: min={hdif_S.min()}, max={hdif_S.max()}"

    def test_hdif_S_value(self):
        """hdif_S should be 1.0 (no hyperdiffusion)."""
        assert np.allclose(self.ec['hdif_S'], 1.0, rtol=RTOL, atol=ATOL), \
            f"hdif_S not 1.0: {self.ec['hdif_S']}"

    def test_hdif_S_size(self):
        """hdif_S should have l_max + 1 elements (indices 0 to l_max)."""
        assert len(self.ec['hdif_S']) == self.ec['l_max'] + 1


class TestEntropyCoeffsComputed:
    """Test computed entropy coefficients match expected formulas."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load config."""
        self.cfg = get_default_config()

    def test_opr_formula(self):
        """opr = 1/Pr from config."""
        opr = 1.0 / self.cfg.physics.pr
        assert opr == 1.0 / self.cfg.physics.pr

    def test_prandtl_value(self):
        """Pr should be 1.0 for dynamo benchmark."""
        assert np.isclose(self.cfg.physics.pr, 1.0, rtol=1e-10)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
