"""Test Poloidal Implicit RHS against Fortran reference data.

Tests the poloidal diffusion formula from updateWP.f90:

Diffusion:
  Dif = hdif_V(l) * dL * or2 * visc * (
      ddw + (2*dLvisc - beta/3) * dw
      - (dL*or2 + 4/3*(dbeta + dLvisc*beta + (3*dLvisc + beta)*or1)) * w
  )

Pressure:
  Pre = -dp + beta * p

Buoyancy:
  Buo = BuoFac * rho0 * rgrav * s

Combined:
  dwdt_impl = Pre + Dif + Buo

For Boussinesq (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1):
  Dif = dL * or2 * (ddw - dL*or2 * w)
  Pre = -dp
  dwdt_impl = -dp + dL*or2*(ddw - dL*or2*w) + BuoFac*rho0*rgrav*s

Each component is tested separately for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.momentum import get_pol_rhs_imp, get_pol_diffusion, get_pol_pressure, get_pol_buoyancy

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


def read_poloidal_radial_params():
    """Read radial parameters for poloidal equation from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_radial_params.bin', 'rb') as f:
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
    offset += 8 * n_r_max

    rho0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    rgrav = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)

    return {
        'n_r_max': n_r_max,
        'visc': torch.tensor(visc, dtype=torch.float64),
        'dLvisc': torch.tensor(dLvisc, dtype=torch.float64),
        'beta': torch.tensor(beta, dtype=torch.float64),
        'dbeta': torch.tensor(dbeta, dtype=torch.float64),
        'or1': torch.tensor(or1, dtype=torch.float64),
        'or2': torch.tensor(or2, dtype=torch.float64),
        'rho0': torch.tensor(rho0, dtype=torch.float64),
        'rgrav': torch.tensor(rgrav, dtype=torch.float64),
    }


def read_poloidal_buofac():
    """Read BuoFac from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_buofac.bin', 'rb') as f:
        data = f.read()
    return np.frombuffer(data, dtype='>f8')[0]


def read_poloidal_hdif_V():
    """Read hyperdiffusion array for velocity from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_hdif_V.bin', 'rb') as f:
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


class TestPoloidalRadialParams:
    """Test that poloidal radial parameters are loaded correctly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load radial parameters."""
        self.params = read_poloidal_radial_params()
        self.hdif = read_poloidal_hdif_V()
        self.buofac = read_poloidal_buofac()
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

    def test_buofac(self):
        """Test BuoFac = Ra/Pr = 1e5."""
        assert np.isclose(self.buofac, 1e5, rtol=RTOL, atol=ATOL), \
            f"BuoFac should be 1e5, got {self.buofac}"

    def test_rho0_unity(self):
        """Test rho0=1 for Boussinesq."""
        rho0 = self.params['rho0'].numpy()
        assert np.allclose(rho0, 1.0, rtol=RTOL, atol=ATOL), \
            f"rho0 should be 1.0, got min={rho0.min()}, max={rho0.max()}"


class TestPoloidalDiffusion:
    """Test poloidal diffusion term matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_poloidal_radial_params()
        self.hdif = read_poloidal_hdif_V()

        # Load fields
        self.wLm = read_complex_2d('poloidal_wLm.bin')
        self.dw = read_complex_2d('poloidal_dw.bin')
        self.ddw = read_complex_2d('poloidal_ddw.bin')
        self.Dif_expected = read_complex_2d('poloidal_Dif.bin')

    def test_diffusion_term(self):
        """Test diffusion term matches Fortran exactly."""
        lm2l = self.blocking['lm2l']

        # Compute diffusion using Python
        Dif = get_pol_diffusion(
            w=self.wLm,
            dw=self.dw,
            ddw=self.ddw,
            lm2l=lm2l,
            hdif_V=self.hdif['hdif_V'],
            visc=self.params['visc'],
            dLvisc=self.params['dLvisc'],
            beta=self.params['beta'],
            dbeta=self.params['dbeta'],
            or1=self.params['or1'],
            or2=self.params['or2'],
        )

        py_arr = Dif.numpy()
        fortran_arr = self.Dif_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"Diffusion differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestPoloidalPressure:
    """Test poloidal pressure term matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_poloidal_radial_params()

        # Load fields
        self.pLm = read_complex_2d('poloidal_pLm.bin')
        self.dp = read_complex_2d('poloidal_dp.bin')
        self.Pre_expected = read_complex_2d('poloidal_Pre.bin')

    def test_pressure_term(self):
        """Test pressure term matches Fortran exactly."""
        lm2l = self.blocking['lm2l']

        # Compute pressure using Python
        Pre = get_pol_pressure(
            p=self.pLm,
            dp=self.dp,
            lm2l=lm2l,
            beta=self.params['beta'],
        )

        py_arr = Pre.numpy()
        fortran_arr = self.Pre_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"Pressure differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestPoloidalBuoyancy:
    """Test poloidal buoyancy term matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_poloidal_radial_params()
        self.buofac = read_poloidal_buofac()

        # Load fields
        self.sLm = read_complex_2d('poloidal_sLm.bin')
        self.Buo_expected = read_complex_2d('poloidal_Buo.bin')

    def test_buoyancy_term(self):
        """Test buoyancy term matches Fortran exactly."""
        lm2l = self.blocking['lm2l']

        # Compute buoyancy using Python
        Buo = get_pol_buoyancy(
            s=self.sLm,
            lm2l=lm2l,
            BuoFac=self.buofac,
            rho0=self.params['rho0'],
            rgrav=self.params['rgrav'],
        )

        py_arr = Buo.numpy()
        fortran_arr = self.Buo_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"Buoyancy differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestPoloidalImplicitRHS:
    """Test combined poloidal implicit RHS matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_poloidal_radial_params()
        self.hdif = read_poloidal_hdif_V()
        self.buofac = read_poloidal_buofac()

        # Load fields
        self.wLm = read_complex_2d('poloidal_wLm.bin')
        self.dw = read_complex_2d('poloidal_dw.bin')
        self.ddw = read_complex_2d('poloidal_ddw.bin')
        self.pLm = read_complex_2d('poloidal_pLm.bin')
        self.dp = read_complex_2d('poloidal_dp.bin')
        self.sLm = read_complex_2d('poloidal_sLm.bin')
        self.dwdt_impl_expected = read_complex_2d('poloidal_dwdt_impl.bin')

    def test_dwdt_impl_values(self):
        """Test dwdt_impl matches Fortran exactly using get_pol_rhs_imp."""
        lm2l = self.blocking['lm2l']

        # Compute implicit RHS using the actual implementation
        dwdt_impl = get_pol_rhs_imp(
            w=self.wLm,
            dw=self.dw,
            ddw=self.ddw,
            p=self.pLm,
            dp=self.dp,
            s=self.sLm,
            lm2l=lm2l,
            hdif_V=self.hdif['hdif_V'],
            visc=self.params['visc'],
            dLvisc=self.params['dLvisc'],
            beta=self.params['beta'],
            dbeta=self.params['dbeta'],
            or1=self.params['or1'],
            or2=self.params['or2'],
            BuoFac=self.buofac,
            rho0=self.params['rho0'],
            rgrav=self.params['rgrav'],
        )

        py_arr = dwdt_impl.numpy()
        fortran_arr = self.dwdt_impl_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"dwdt_impl differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
