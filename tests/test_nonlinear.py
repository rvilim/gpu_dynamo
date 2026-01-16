"""Test Nonlinear Terms against Fortran reference data.

Tests V×B (induction term), Lorentz force, V·S (entropy advection),
and curl-based advection for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.nonlinear import compute_vxb, compute_lorentz_force, compute_vs, compute_advection_curl
from pydynamo.sht import torpol_to_spat, torpol_to_curl_spat

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for nonlinear terms
# Same as SHT transforms
NL_RTOL = 100 * FLOAT64_EPS
NL_ATOL = 1e-14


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
    """Read Plm and dPlm arrays from Fortran."""
    with open(FORTRAN_DATA_DIR / 'plm.bin', 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    n_theta_half = np.frombuffer(data[4:8], dtype='>i4')[0]
    plm_flat = np.frombuffer(data[8:], dtype='>f8').astype(np.float64)
    Plm = plm_flat.reshape((n_theta_half, lm_max)).T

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


def read_nl_params():
    """Read nonlinear parameters from Fortran."""
    with open(FORTRAN_DATA_DIR / 'nl_params.bin', 'rb') as f:
        data = f.read()
    nR = np.frombuffer(data[0:4], dtype='>i4')[0]
    r_val = np.frombuffer(data[4:12], dtype='>f8')[0]
    or2 = np.frombuffer(data[12:20], dtype='>f8')[0]
    or4 = np.frombuffer(data[20:28], dtype='>f8')[0]
    orho1 = np.frombuffer(data[28:36], dtype='>f8')[0]
    LFfac = np.frombuffer(data[36:44], dtype='>f8')[0]
    return {
        'nR': nR,
        'r': r_val,
        'or2': or2,
        'or4': or4,
        'orho1': orho1,
        'LFfac': LFfac,
    }


def read_complex_1d(filename):
    """Read 1D complex array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    raw = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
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


class TestVxB:
    """Test V×B (induction term) computation."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.theta_data = read_theta_arrays()
        self.plm_data = read_plm_arrays()
        self.dLh = read_dLh_array()
        self.nl_params = read_nl_params()

        # Load physical space fields from Fortran
        self.vrc = read_real_2d('nl_vrc.bin')
        self.vtc = read_real_2d('nl_vtc.bin')
        self.vpc = read_real_2d('nl_vpc.bin')
        self.brc = read_real_2d('nl_brc.bin')
        self.btc = read_real_2d('nl_btc.bin')
        self.bpc = read_real_2d('nl_bpc.bin')

        # Load expected V×B outputs
        self.VxBr_expected = read_real_2d('nl_vxbr.bin')
        self.VxBt_expected = read_real_2d('nl_vxbt.bin')
        self.VxBp_expected = read_real_2d('nl_vxbp.bin')

    def test_vxbr_values(self):
        """Test VxBr values match Fortran exactly."""
        VxBr, VxBt, VxBp = compute_vxb(
            self.vrc, self.vtc, self.vpc,
            self.brc, self.btc, self.bpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl_params['or4'], self.nl_params['orho1']
        )

        py_arr = VxBr.numpy()
        fortran_arr = self.VxBr_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"VxBr differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_vxbt_values(self):
        """Test VxBt values match Fortran exactly."""
        VxBr, VxBt, VxBp = compute_vxb(
            self.vrc, self.vtc, self.vpc,
            self.brc, self.btc, self.bpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl_params['or4'], self.nl_params['orho1']
        )

        py_arr = VxBt.numpy()
        fortran_arr = self.VxBt_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"VxBt differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_vxbp_values(self):
        """Test VxBp values match Fortran exactly."""
        VxBr, VxBt, VxBp = compute_vxb(
            self.vrc, self.vtc, self.vpc,
            self.brc, self.btc, self.bpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl_params['or4'], self.nl_params['orho1']
        )

        py_arr = VxBp.numpy()
        fortran_arr = self.VxBp_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"VxBp differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestLorentzForce:
    """Test Lorentz force (curl(B) × B) computation."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.theta_data = read_theta_arrays()
        self.plm_data = read_plm_arrays()
        self.dLh = read_dLh_array()
        self.nl_params = read_nl_params()

        # Load physical space fields from Fortran
        self.brc = read_real_2d('nl_brc.bin')
        self.btc = read_real_2d('nl_btc.bin')
        self.bpc = read_real_2d('nl_bpc.bin')
        self.cbrc = read_real_2d('nl_cbrc.bin')
        self.cbtc = read_real_2d('nl_cbtc.bin')
        self.cbpc = read_real_2d('nl_cbpc.bin')

        # Load expected Lorentz force outputs
        self.LFr_expected = read_real_2d('nl_lfr.bin')
        self.LFt_expected = read_real_2d('nl_lft.bin')
        self.LFp_expected = read_real_2d('nl_lfp.bin')

    def test_lfr_values(self):
        """Test LFr values match Fortran exactly."""
        LFr, LFt, LFp = compute_lorentz_force(
            self.cbrc, self.cbtc, self.cbpc,
            self.brc, self.btc, self.bpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl_params['or4'], self.nl_params['LFfac']
        )

        py_arr = LFr.numpy()
        fortran_arr = self.LFr_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"LFr differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_lft_values(self):
        """Test LFt values match Fortran exactly."""
        LFr, LFt, LFp = compute_lorentz_force(
            self.cbrc, self.cbtc, self.cbpc,
            self.brc, self.btc, self.bpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl_params['or4'], self.nl_params['LFfac']
        )

        py_arr = LFt.numpy()
        fortran_arr = self.LFt_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"LFt differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_lfp_values(self):
        """Test LFp values match Fortran exactly."""
        LFr, LFt, LFp = compute_lorentz_force(
            self.cbrc, self.cbtc, self.cbpc,
            self.brc, self.btc, self.bpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl_params['or4'], self.nl_params['LFfac']
        )

        py_arr = LFp.numpy()
        fortran_arr = self.LFp_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"LFp differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


def read_nl2_params():
    """Read nonlinear parameters from Fortran (Phase 3.6)."""
    with open(FORTRAN_DATA_DIR / 'nl2_params.bin', 'rb') as f:
        data = f.read()
    nR = np.frombuffer(data[0:4], dtype='>i4')[0]
    r_val = np.frombuffer(data[4:12], dtype='>f8')[0]
    or2 = np.frombuffer(data[12:20], dtype='>f8')[0]
    or4 = np.frombuffer(data[20:28], dtype='>f8')[0]
    return {
        'nR': nR,
        'r': r_val,
        'or2': or2,
        'or4': or4,
    }


class TestVS:
    """Test V·S (entropy advection) computation."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.theta_data = read_theta_arrays()
        self.nl2_params = read_nl2_params()

        # Load physical space fields from Fortran
        self.vrc = read_real_2d('nl2_vrc.bin')
        self.vtc = read_real_2d('nl2_vtc.bin')
        self.vpc = read_real_2d('nl2_vpc.bin')
        self.sc = read_real_2d('nl2_sc.bin')

        # Load expected V·S outputs
        self.VSr_expected = read_real_2d('nl2_vsr.bin')
        self.VSt_expected = read_real_2d('nl2_vst.bin')
        self.VSp_expected = read_real_2d('nl2_vsp.bin')

    def test_vsr_values(self):
        """Test VSr values match Fortran exactly."""
        VSr, VSt, VSp = compute_vs(
            self.vrc, self.vtc, self.vpc,
            self.sc, self.nl2_params['or2']
        )

        py_arr = VSr.numpy()
        fortran_arr = self.VSr_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"VSr differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_vst_values(self):
        """Test VSt values match Fortran exactly."""
        VSr, VSt, VSp = compute_vs(
            self.vrc, self.vtc, self.vpc,
            self.sc, self.nl2_params['or2']
        )

        py_arr = VSt.numpy()
        fortran_arr = self.VSt_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"VSt differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_vsp_values(self):
        """Test VSp values match Fortran exactly."""
        VSr, VSt, VSp = compute_vs(
            self.vrc, self.vtc, self.vpc,
            self.sc, self.nl2_params['or2']
        )

        py_arr = VSp.numpy()
        fortran_arr = self.VSp_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"VSp differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestAdvectionCurl:
    """Test curl-based advection (-curl(u) × u) computation."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all required data."""
        self.trunc = read_fortran_truncation()
        self.theta_data = read_theta_arrays()
        self.nl2_params = read_nl2_params()

        # Load physical space fields from Fortran
        self.vrc = read_real_2d('nl2_vrc.bin')
        self.vtc = read_real_2d('nl2_vtc.bin')
        self.vpc = read_real_2d('nl2_vpc.bin')
        self.cvrc = read_real_2d('nl2_cvrc.bin')
        self.cvtc = read_real_2d('nl2_cvtc.bin')
        self.cvpc = read_real_2d('nl2_cvpc.bin')

        # Load expected advection outputs
        self.Advr_expected = read_real_2d('nl2_advr.bin')
        self.Advt_expected = read_real_2d('nl2_advt.bin')
        self.Advp_expected = read_real_2d('nl2_advp.bin')

    def test_advr_values(self):
        """Test Advr values match Fortran exactly."""
        Advr, Advt, Advp = compute_advection_curl(
            self.cvrc, self.cvtc, self.cvpc,
            self.vrc, self.vtc, self.vpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl2_params['or4']
        )

        py_arr = Advr.numpy()
        fortran_arr = self.Advr_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"Advr differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_advt_values(self):
        """Test Advt values match Fortran exactly."""
        Advr, Advt, Advp = compute_advection_curl(
            self.cvrc, self.cvtc, self.cvpc,
            self.vrc, self.vtc, self.vpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl2_params['or4']
        )

        py_arr = Advt.numpy()
        fortran_arr = self.Advt_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"Advt differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_advp_values(self):
        """Test Advp values match Fortran exactly."""
        Advr, Advt, Advp = compute_advection_curl(
            self.cvrc, self.cvtc, self.cvpc,
            self.vrc, self.vtc, self.vpc,
            self.theta_data['O_sin_theta_E2'],
            self.nl2_params['or4']
        )

        py_arr = Advp.numpy()
        fortran_arr = self.Advp_expected.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=NL_RTOL, atol=NL_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"Advp differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
