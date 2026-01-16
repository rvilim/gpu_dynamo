"""Test Toroidal Implicit RHS against Fortran reference data.

Tests the toroidal diffusion formula from updateZ.f90:
  Dif_Z = hdif_V(l) * dL * or2 * visc * (
      ddz + (dLvisc - beta) * dz
      - (dLvisc*beta + 2*dLvisc*or1 + dL*or2 + dbeta + 2*beta*or1) * z
  )

For Boussinesq (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1):
  Dif_Z = dL * or2 * (ddz - dL*or2 * z)

Each component is tested separately for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.momentum import get_tor_rhs_imp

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


def read_toroidal_radial_params():
    """Read radial parameters for toroidal equation from Fortran."""
    with open(FORTRAN_DATA_DIR / 'toroidal_radial_params.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    visc = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    dLvisc = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    beta = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    dbeta = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)

    return {
        'n_r_max': n_r_max,
        'visc': torch.tensor(visc, dtype=torch.float64),
        'dLvisc': torch.tensor(dLvisc, dtype=torch.float64),
        'beta': torch.tensor(beta, dtype=torch.float64),
        'dbeta': torch.tensor(dbeta, dtype=torch.float64),
        'or1': torch.tensor(or1, dtype=torch.float64),
        'or2': torch.tensor(or2, dtype=torch.float64),
    }


def read_toroidal_hdif_V():
    """Read hyperdiffusion array for velocity from Fortran."""
    with open(FORTRAN_DATA_DIR / 'toroidal_hdif_V.bin', 'rb') as f:
        data = f.read()

    l_max = np.frombuffer(data[:4], dtype='>i4')[0]
    hdif_V = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)

    return {
        'l_max': l_max,
        'hdif_V': torch.tensor(hdif_V, dtype=torch.float64),
    }


def read_complex_2d(filename):
    """Read 2D complex array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    n_r_max = np.frombuffer(data[4:8], dtype='>i4')[0]

    raw = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    # Fortran stores column-major, complex as (real, imag) pairs
    # Shape is (lm_max, n_r_max) with 2 floats per complex
    arr_real = raw[0::2].reshape((n_r_max, lm_max)).T.copy()
    arr_imag = raw[1::2].reshape((n_r_max, lm_max)).T.copy()

    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


class TestToroidalRadialParams:
    """Test that toroidal radial parameters are loaded correctly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load radial parameters."""
        self.params = read_toroidal_radial_params()
        self.hdif = read_toroidal_hdif_V()
        self.trunc = read_fortran_truncation()

    def test_visc_constant(self):
        """Test visc is constant (=1 for standard Boussinesq)."""
        visc = self.params['visc'].numpy()
        assert np.allclose(visc, 1.0, rtol=RTOL, atol=ATOL), \
            f"visc should be 1.0, got min={visc.min()}, max={visc.max()}"

    def test_dLvisc_zero(self):
        """Test dLvisc=0 for constant viscosity."""
        dLvisc = self.params['dLvisc'].numpy()
        assert np.allclose(dLvisc, 0.0, rtol=RTOL, atol=ATOL), \
            f"dLvisc should be 0.0, got min={dLvisc.min()}, max={dLvisc.max()}"

    def test_beta_zero(self):
        """Test beta=0 for Boussinesq (no density stratification)."""
        beta = self.params['beta'].numpy()
        assert np.allclose(beta, 0.0, rtol=RTOL, atol=ATOL), \
            f"beta should be 0.0 for Boussinesq, got min={beta.min()}, max={beta.max()}"

    def test_dbeta_zero(self):
        """Test dbeta=0 for Boussinesq."""
        dbeta = self.params['dbeta'].numpy()
        assert np.allclose(dbeta, 0.0, rtol=RTOL, atol=ATOL), \
            f"dbeta should be 0.0 for Boussinesq, got min={dbeta.min()}, max={dbeta.max()}"

    def test_hdif_V_unity(self):
        """Test hdif_V=1 (no hyperdiffusion)."""
        hdif_V = self.hdif['hdif_V'].numpy()
        assert np.allclose(hdif_V, 1.0, rtol=RTOL, atol=ATOL), \
            f"hdif_V should be 1.0, got min={hdif_V.min()}, max={hdif_V.max()}"


class TestToroidalImplicitRHS:
    """Test toroidal implicit RHS formula matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_toroidal_radial_params()
        self.hdif = read_toroidal_hdif_V()

        # Load fields
        self.zLm = read_complex_2d('toroidal_zLm.bin')
        self.dz = read_complex_2d('toroidal_dz.bin')
        self.ddz = read_complex_2d('toroidal_ddz.bin')
        self.dzdt_impl_expected = read_complex_2d('toroidal_dzdt_impl.bin')

    def test_dzdt_impl_values(self):
        """Test dzdt_impl matches Fortran exactly using get_tor_rhs_imp."""
        lm2l = self.blocking['lm2l']

        # Compute implicit RHS using the actual implementation
        dzdt_impl = get_tor_rhs_imp(
            z=self.zLm,
            dz=self.dz,
            ddz=self.ddz,
            lm2l=lm2l,
            hdif_V=self.hdif['hdif_V'],
            visc=self.params['visc'],
            dLvisc=self.params['dLvisc'],
            beta=self.params['beta'],
            dbeta=self.params['dbeta'],
            or1=self.params['or1'],
            or2=self.params['or2'],
        )

        py_arr = dzdt_impl.numpy()
        fortran_arr = self.dzdt_impl_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"dzdt_impl differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
