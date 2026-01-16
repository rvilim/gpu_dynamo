"""Test Induction Equation against Fortran reference data.

Tests the magnetic field evolution terms from updateB.f90 and get_td.f90:

Implicit (diffusion) from updateB.f90:1633-1637:
    dbdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddb - dL*or2*b)
    djdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddj + dLlambda*dj - dL*or2*aj)

For Boussinesq (lambda=1, dLlambda=0, hdif_B=1):
    dbdt_impl = opm * dL * or2 * (ddb - dL*or2*b)
    djdt_impl = opm * dL * or2 * (ddj - dL*or2*aj)

Explicit (induction) from get_td.f90:583-585:
    dbdt_exp = dLh * VxBpLM
    djdt_exp = dLh * or4 * VxBrLM
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.induction import (
    get_db_rhs_imp,
    get_dj_rhs_imp,
    get_db_rhs_exp,
    get_dj_rhs_exp,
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


def read_induction_radial():
    """Read radial parameters for induction test."""
    with open(FORTRAN_DATA_DIR / 'induction_radial.bin', 'rb') as f:
        data = f.read()

    nR = np.frombuffer(data[:4], dtype='>i4')[0]
    r_val = np.frombuffer(data[4:12], dtype='>f8')[0]
    or2_val = np.frombuffer(data[12:20], dtype='>f8')[0]
    or4_val = np.frombuffer(data[20:28], dtype='>f8')[0]
    opm_val = np.frombuffer(data[28:36], dtype='>f8')[0]
    lambda_val = np.frombuffer(data[36:44], dtype='>f8')[0]
    dLlambda_val = np.frombuffer(data[44:52], dtype='>f8')[0]

    return {
        'nR': nR,
        'r': r_val,
        'or2': or2_val,
        'or4': or4_val,
        'opm': opm_val,
        'lambda': lambda_val,
        'dLlambda': dLlambda_val,
    }


def read_induction_hdif_B():
    """Read hdif_B array from Fortran."""
    with open(FORTRAN_DATA_DIR / 'induction_hdif_B.bin', 'rb') as f:
        data = f.read()

    l_max_plus1 = np.frombuffer(data[:4], dtype='>i4')[0]
    hdif_B = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)

    return torch.tensor(hdif_B, dtype=torch.float64)


def read_induction_mag_field():
    """Read magnetic field coefficients from Fortran."""
    with open(FORTRAN_DATA_DIR / 'induction_mag_field.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    arrays = {}
    for name in ['blm', 'dblm', 'ddblm', 'ajlm', 'dajlm', 'ddajlm']:
        raw = np.frombuffer(data[offset:offset + 16*lm_max], dtype='>f8').astype(np.float64)
        arr_real = raw[0::2]
        arr_imag = raw[1::2]
        arrays[name] = torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))
        offset += 16 * lm_max

    return arrays


def read_induction_impl():
    """Read implicit RHS from Fortran."""
    with open(FORTRAN_DATA_DIR / 'induction_impl.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    arrays = {}
    for name in ['dbdt_impl', 'djdt_impl']:
        raw = np.frombuffer(data[offset:offset + 16*lm_max], dtype='>f8').astype(np.float64)
        arr_real = raw[0::2]
        arr_imag = raw[1::2]
        arrays[name] = torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))
        offset += 16 * lm_max

    return arrays


def read_induction_VxB():
    """Read V×B spectral coefficients from Fortran."""
    with open(FORTRAN_DATA_DIR / 'induction_VxB.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    arrays = {}
    for name in ['VxBrLM', 'VxBtLM', 'VxBpLM']:
        raw = np.frombuffer(data[offset:offset + 16*lm_max], dtype='>f8').astype(np.float64)
        arr_real = raw[0::2]
        arr_imag = raw[1::2]
        arrays[name] = torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))
        offset += 16 * lm_max

    return arrays


def read_induction_exp():
    """Read explicit RHS from Fortran."""
    with open(FORTRAN_DATA_DIR / 'induction_exp.bin', 'rb') as f:
        data = f.read()

    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    offset = 4

    arrays = {}
    for name in ['dbdt_exp', 'djdt_exp']:
        raw = np.frombuffer(data[offset:offset + 16*lm_max], dtype='>f8').astype(np.float64)
        arr_real = raw[0::2]
        arr_imag = raw[1::2]
        arrays[name] = torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))
        offset += 16 * lm_max

    return arrays


def read_dLh():
    """Read dLh from horizontal_ops.bin."""
    trunc = read_fortran_truncation()
    lm_max = trunc['lm_max']

    with open(FORTRAN_DATA_DIR / 'horizontal_ops.bin', 'rb') as f:
        data = f.read()

    dLh = np.frombuffer(data[:8*lm_max], dtype='>f8').astype(np.float64)
    return torch.tensor(dLh, dtype=torch.float64)


class TestInductionRadialParams:
    """Test that induction radial parameters are correct."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.radial = read_induction_radial()

    def test_opm_value(self):
        """opm should be 1/Pm = 0.2 for Pm=5."""
        assert np.isclose(self.radial['opm'], 0.2, rtol=1e-10)

    def test_lambda_value(self):
        """lambda should be 1.0 for Boussinesq."""
        assert np.isclose(self.radial['lambda'], 1.0, rtol=1e-10)

    def test_dLlambda_value(self):
        """dLlambda should be 0.0 for Boussinesq."""
        assert np.isclose(self.radial['dLlambda'], 0.0, atol=1e-14)


class TestInductionHdifB:
    """Test that hdif_B is unity for Boussinesq."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load test data."""
        self.hdif_B = read_induction_hdif_B()

    def test_hdif_B_unity(self):
        """hdif_B should be 1.0 for all l (no hyperdiffusion)."""
        assert np.allclose(self.hdif_B.numpy(), 1.0, rtol=1e-10)


class TestPoloidalMagneticDiffusion:
    """Test poloidal magnetic diffusion (dbdt_impl)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.radial = read_induction_radial()
        self.hdif_B = read_induction_hdif_B()
        self.mag_field = read_induction_mag_field()
        self.impl = read_induction_impl()

    def test_dbdt_impl_values(self):
        """Test dbdt_impl using pydynamo get_db_rhs_imp."""
        lm2l = self.blocking['lm2l']

        opm = self.radial['opm']
        lambda_val = self.radial['lambda']
        or2 = self.radial['or2']

        blm = self.mag_field['blm']
        ddblm = self.mag_field['ddblm']

        # Compute dL and hdif_B indexed by lm
        l = lm2l.double()
        dL = l * (l + 1)
        hdif_B_lm = self.hdif_B[lm2l]

        # Use pydynamo function
        dbdt_impl = get_db_rhs_imp(
            blm, ddblm, opm, lambda_val, hdif_B_lm, dL, or2
        )

        assert np.allclose(
            dbdt_impl.numpy(), self.impl['dbdt_impl'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dbdt_impl max diff: {np.abs(dbdt_impl.numpy() - self.impl['dbdt_impl'].numpy()).max():.6e}"


class TestToroidalMagneticDiffusion:
    """Test toroidal magnetic diffusion (djdt_impl)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.blocking = read_blocking()
        self.radial = read_induction_radial()
        self.hdif_B = read_induction_hdif_B()
        self.mag_field = read_induction_mag_field()
        self.impl = read_induction_impl()

    def test_djdt_impl_values(self):
        """Test djdt_impl using pydynamo get_dj_rhs_imp."""
        lm2l = self.blocking['lm2l']

        opm = self.radial['opm']
        lambda_val = self.radial['lambda']
        dLlambda = self.radial['dLlambda']
        or2 = self.radial['or2']

        ajlm = self.mag_field['ajlm']
        dajlm = self.mag_field['dajlm']
        ddajlm = self.mag_field['ddajlm']

        # Compute dL and hdif_B indexed by lm
        l = lm2l.double()
        dL = l * (l + 1)
        hdif_B_lm = self.hdif_B[lm2l]

        # Use pydynamo function
        djdt_impl = get_dj_rhs_imp(
            ajlm, dajlm, ddajlm, opm, lambda_val, dLlambda, hdif_B_lm, dL, or2
        )

        assert np.allclose(
            djdt_impl.numpy(), self.impl['djdt_impl'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"djdt_impl max diff: {np.abs(djdt_impl.numpy() - self.impl['djdt_impl'].numpy()).max():.6e}"


class TestInductionExplicitRHS:
    """Test induction explicit RHS (V×B terms)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.radial = read_induction_radial()
        self.VxB = read_induction_VxB()
        self.exp = read_induction_exp()
        self.dLh = read_dLh()

    def test_dbdt_exp_values(self):
        """Test dbdt_exp using pydynamo get_db_rhs_exp."""
        # Use pydynamo function
        dbdt_exp = get_db_rhs_exp(self.VxB['VxBpLM'], self.dLh)

        assert np.allclose(
            dbdt_exp.numpy(), self.exp['dbdt_exp'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"dbdt_exp max diff: {np.abs(dbdt_exp.numpy() - self.exp['dbdt_exp'].numpy()).max():.6e}"

    def test_djdt_exp_values(self):
        """Test djdt_exp using pydynamo get_dj_rhs_exp."""
        or4 = self.radial['or4']

        # Use pydynamo function
        djdt_exp = get_dj_rhs_exp(self.VxB['VxBrLM'], self.dLh, or4)

        assert np.allclose(
            djdt_exp.numpy(), self.exp['djdt_exp'].numpy(),
            rtol=RTOL, atol=ATOL
        ), f"djdt_exp max diff: {np.abs(djdt_exp.numpy() - self.exp['djdt_exp'].numpy()).max():.6e}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
