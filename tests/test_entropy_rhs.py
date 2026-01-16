"""Test Entropy RHS against Fortran reference data.

Tests both implicit (diffusion) and explicit (advection) RHS terms.

Implicit RHS (diffusion) from updateS.f90:
  dsdt_impl = opr * hdif_S(l) * kappa(n_r) * (
      d²s/dr² + (beta + dLtemp0 + 2/r + dLkappa) * ds/dr - l(l+1)/r² * s
  )

Explicit RHS (advection) from finish_exp_entropy:
  dsdt_exp = orho1 * (dLh*VStLM - or2*d(VSrLM)/dr - dL*or2*dentropy0*w)

Each component is tested separately for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.radial_der import get_ddr
from pydynamo.entropy import get_entropy_rhs_imp, get_entropy_rhs_exp

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for formula test (strict)
RTOL = 100 * FLOAT64_EPS
ATOL = 1e-14

# Tolerance for derivative tests (from test_radial_der.py)
# Higher derivatives amplify numerical errors
DER1_RTOL = 1000 * FLOAT64_EPS
DER1_ATOL = 1e-11
DER2_RTOL = 10000 * FLOAT64_EPS
DER2_ATOL = 1e-8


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


def read_entropy_radial_params():
    """Read radial parameters for entropy equation from Fortran."""
    with open(FORTRAN_DATA_DIR / 'entropy_radial_params.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    opr = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8

    kappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    dLkappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    beta = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    dLtemp0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)

    return {
        'n_r_max': n_r_max,
        'opr': opr,
        'kappa': torch.tensor(kappa, dtype=torch.float64),
        'dLkappa': torch.tensor(dLkappa, dtype=torch.float64),
        'beta': torch.tensor(beta, dtype=torch.float64),
        'dLtemp0': torch.tensor(dLtemp0, dtype=torch.float64),
        'or1': torch.tensor(or1, dtype=torch.float64),
        'or2': torch.tensor(or2, dtype=torch.float64),
    }


def read_entropy_hdif_S():
    """Read hyperdiffusion array for entropy from Fortran."""
    with open(FORTRAN_DATA_DIR / 'entropy_hdif_S.bin', 'rb') as f:
        data = f.read()

    l_max = np.frombuffer(data[:4], dtype='>i4')[0]
    hdif_S = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)

    return {
        'l_max': l_max,
        'hdif_S': torch.tensor(hdif_S, dtype=torch.float64),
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


def read_entropy_exp_params():
    """Read explicit RHS parameters from Fortran."""
    with open(FORTRAN_DATA_DIR / 'entropy_exp_params.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    orho1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    dentropy0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)
    offset += 8 * n_r_max

    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8').astype(np.float64)

    return {
        'n_r_max': n_r_max,
        'orho1': torch.tensor(orho1, dtype=torch.float64),
        'dentropy0': torch.tensor(dentropy0, dtype=torch.float64),
        'or2': torch.tensor(or2, dtype=torch.float64),
    }


def read_entropy_exp_dLh():
    """Read horizontal Laplacian factor dLh from Fortran."""
    with open(FORTRAN_DATA_DIR / 'entropy_exp_dLh.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    dLh = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)

    return torch.tensor(dLh, dtype=torch.float64)


class TestRadialParams:
    """Test that radial parameters are loaded correctly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load radial parameters."""
        self.params = read_entropy_radial_params()
        self.hdif = read_entropy_hdif_S()
        self.trunc = read_fortran_truncation()

    def test_opr_value(self):
        """Test opr = 1/Pr."""
        # For Pr=1, opr should be 1.0
        assert self.params['opr'] == 1.0, f"opr should be 1.0, got {self.params['opr']}"

    def test_kappa_constant(self):
        """Test kappa is constant (=1 for standard Boussinesq)."""
        kappa = self.params['kappa'].numpy()
        assert np.allclose(kappa, 1.0, rtol=RTOL, atol=ATOL), \
            f"kappa should be 1.0, got min={kappa.min()}, max={kappa.max()}"

    def test_beta_zero(self):
        """Test beta=0 for Boussinesq (no density stratification)."""
        beta = self.params['beta'].numpy()
        assert np.allclose(beta, 0.0, rtol=RTOL, atol=ATOL), \
            f"beta should be 0.0 for Boussinesq, got min={beta.min()}, max={beta.max()}"

    def test_hdif_S_unity(self):
        """Test hdif_S=1 (no hyperdiffusion)."""
        hdif_S = self.hdif['hdif_S'].numpy()
        assert np.allclose(hdif_S, 1.0, rtol=RTOL, atol=ATOL), \
            f"hdif_S should be 1.0, got min={hdif_S.min()}, max={hdif_S.max()}"

    def test_or1_or2_consistent(self):
        """Test or2 = or1²."""
        or1 = self.params['or1'].numpy()
        or2 = self.params['or2'].numpy()
        expected_or2 = or1 ** 2
        if not np.allclose(or2, expected_or2, rtol=RTOL, atol=ATOL):
            diff = np.abs(or2 - expected_or2)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"or2 should equal or1². Max diff={diff[max_idx]:.6e} at index {max_idx}\n"
                f"  or1[{max_idx}]={or1[max_idx]}, or1²={or1[max_idx]**2}, or2={or2[max_idx]}"
            )


class TestEntropyDerivatives:
    """Test that entropy derivatives match Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_entropy_radial_params()

        # Load entropy field and derivatives from Fortran
        self.sLm = read_complex_2d('entropy_sLm.bin')
        self.ds_expected = read_complex_2d('entropy_ds.bin')
        self.dds_expected = read_complex_2d('entropy_dds.bin')

        # Set up mapping factors for get_ddr
        # For Boussinesq with linear mapping:
        #   drx = 2/(r_cmb - r_icb) = 2/1 = 2 (constant)
        #   ddrx = 0 (no second-order mapping for linear mapping)
        n_r_max = self.trunc['n_r_max']
        radratio = 0.35  # From dynamo benchmark
        r_cmb = 1.0 / (1.0 - radratio)
        r_icb = r_cmb - 1.0

        self.drx = torch.tensor(2.0 / (r_cmb - r_icb), dtype=torch.float64)
        self.ddrx = torch.tensor(0.0, dtype=torch.float64)

    def test_ds_values(self):
        """Test ds (first derivative) matches Fortran exactly."""
        # Compute derivatives using our Python implementation
        ds_py, dds_py = get_ddr(
            self.sLm,
            self.drx,
            self.ddrx
        )

        py_arr = ds_py.numpy()
        fortran_arr = self.ds_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=DER1_RTOL, atol=DER1_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"ds differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_dds_values(self):
        """Test dds (second derivative) matches Fortran exactly."""
        # Compute derivatives using our Python implementation
        ds_py, dds_py = get_ddr(
            self.sLm,
            self.drx,
            self.ddrx
        )

        py_arr = dds_py.numpy()
        fortran_arr = self.dds_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=DER2_RTOL, atol=DER2_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"dds differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestEntropyImplicitRHS:
    """Test entropy implicit RHS formula matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_entropy_radial_params()
        self.hdif = read_entropy_hdif_S()

        # Load fields
        self.sLm = read_complex_2d('entropy_sLm.bin')
        self.ds = read_complex_2d('entropy_ds.bin')
        self.dds = read_complex_2d('entropy_dds.bin')
        self.dsdt_impl_expected = read_complex_2d('entropy_dsdt_impl.bin')

    def test_dsdt_impl_values(self):
        """Test dsdt_impl matches Fortran exactly using get_entropy_rhs_imp."""
        lm2l = self.blocking['lm2l']

        # Compute implicit RHS using the actual implementation
        dsdt_impl = get_entropy_rhs_imp(
            s=self.sLm,
            ds=self.ds,
            dds=self.dds,
            lm2l=lm2l,
            opr=self.params['opr'],
            hdif_S=self.hdif['hdif_S'],
            kappa=self.params['kappa'],
            beta=self.params['beta'],
            dLtemp0=self.params['dLtemp0'],
            dLkappa=self.params['dLkappa'],
            or1=self.params['or1'],
            or2=self.params['or2'],
        )

        py_arr = dsdt_impl.numpy()
        fortran_arr = self.dsdt_impl_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"dsdt_impl differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestEntropyExplicitRHSParams:
    """Test that explicit RHS parameters are loaded correctly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load parameters."""
        self.params = read_entropy_exp_params()
        self.dLh = read_entropy_exp_dLh()
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()

    def test_orho1_unity(self):
        """Test orho1=1 for Boussinesq (constant density)."""
        orho1 = self.params['orho1'].numpy()
        assert np.allclose(orho1, 1.0, rtol=RTOL, atol=ATOL), \
            f"orho1 should be 1.0 for Boussinesq, got min={orho1.min()}, max={orho1.max()}"

    def test_dLh_values(self):
        """Test dLh = l*(l+1) for each lm mode."""
        lm2l = self.blocking['lm2l'].numpy()
        dLh = self.dLh.numpy()
        expected_dLh = lm2l.astype(np.float64) * (lm2l + 1)

        if not np.allclose(dLh, expected_dLh, rtol=RTOL, atol=ATOL):
            diff = np.abs(dLh - expected_dLh)
            max_idx = np.argmax(diff)
            pytest.fail(
                f"dLh should equal l*(l+1). Max diff={diff[max_idx]:.6e} at lm={max_idx}\n"
                f"  dLh={dLh[max_idx]}, l={lm2l[max_idx]}, l*(l+1)={expected_dLh[max_idx]}"
            )


class TestEntropyExplicitRHS:
    """Test entropy explicit RHS formula matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.params = read_entropy_exp_params()
        self.dLh = read_entropy_exp_dLh()

        # Load spectral fields from Fortran
        self.VSrLM = read_complex_2d('entropy_exp_VSrLM.bin')
        self.VStLM = read_complex_2d('entropy_exp_VStLM.bin')
        self.dVSrLM_dr = read_complex_2d('entropy_exp_dVSrLM_dr.bin')
        self.wLm = read_complex_2d('entropy_exp_wLm.bin')

        # Load expected outputs
        self.dsdt_divH_expected = read_complex_2d('entropy_exp_dsdt_divH.bin')
        self.dsdt_exp_expected = read_complex_2d('entropy_exp_dsdt.bin')

    def test_dsdt_divH_values(self):
        """Test horizontal divergence term: dLh * VStLM."""
        lm2l = self.blocking['lm2l']

        # Compute horizontal divergence using vectorized operations
        # dLh has shape (lm_max,), VStLM has shape (lm_max, n_r_max)
        dsdt_divH = self.dLh.unsqueeze(1) * self.VStLM

        py_arr = dsdt_divH.numpy()
        fortran_arr = self.dsdt_divH_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"dsdt_divH differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_dsdt_exp_values(self):
        """Test full explicit RHS matches Fortran using get_entropy_rhs_exp."""
        lm2l = self.blocking['lm2l']

        # Compute explicit RHS using the actual implementation
        dsdt_exp = get_entropy_rhs_exp(
            VStLM=self.VStLM,
            dVSrLM_dr=self.dVSrLM_dr,
            w=self.wLm,
            lm2l=lm2l,
            dLh=self.dLh,
            orho1=self.params['orho1'],
            or2=self.params['or2'],
            dentropy0=self.params['dentropy0'],
        )

        py_arr = dsdt_exp.numpy()
        fortran_arr = self.dsdt_exp_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=RTOL, atol=ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            lm, nR = max_idx
            l = lm2l[lm].item()
            pytest.fail(
                f"dsdt_exp differs! Max diff={diff[max_idx]:.6e} at lm={lm} (l={l}), nR={nR}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
