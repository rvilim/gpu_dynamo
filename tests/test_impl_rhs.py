"""
Test Phase 7.9: Implicit RHS Computation

Tests that pydynamo implicit RHS functions exactly match Fortran output:
- dsdt%impl: entropy implicit RHS (pydynamo.entropy.get_entropy_rhs_imp)
- dwdt%impl: poloidal velocity implicit RHS (pydynamo.momentum.get_pol_rhs_imp)
- dpdt%impl: pressure implicit RHS (pydynamo.momentum.get_pressure_rhs_imp)

Formulas for Boussinesq (beta=0, dLvisc=0, visc=1, kappa=1, etc.):

dsdt%impl = opr * hdif_S(l) * kappa * (dds + 2*or1*ds - dL*or2*s)

dwdt%impl = Pre + Buo + Dif
  where:
    Pre = -dp
    Buo = BuoFac * rho0 * rgrav * s
    Dif = hdif_V(l) * dL * or2 * (ddw - dL*or2*w)

dpdt%impl = dL*or2*p + hdif_V(l)*dL*or2*(-dddw + dL*or2*dw - 2*dL*or2*or1*w)
"""

import numpy as np
import torch
import pytest
import struct
from pathlib import Path

from pydynamo.entropy import get_entropy_rhs_imp
from pydynamo.momentum import get_pol_rhs_imp, get_pressure_rhs_imp

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for exact comparisons
RTOL = 100 * FLOAT64_EPS
ATOL = 1e-14


def load_impl_rhs_data(test_dir: Path):
    """Load implicit RHS dump from Fortran (Phase 7.9)."""
    with open(test_dir / "impl_rhs.bin", "rb") as f:
        llm = struct.unpack(">i", f.read(4))[0]
        ulm = struct.unpack(">i", f.read(4))[0]
        n_r_max = struct.unpack(">i", f.read(4))[0]

        n_lm = ulm - llm + 1

        # Read lo_map%lm2l (the correct lm->l mapping for this data)
        lm2l = np.frombuffer(f.read(n_lm * 4), dtype=">i4").astype(np.int64)

        def read_complex_array(n_lm, n_r):
            # Fortran writes in column-major order
            data = np.frombuffer(f.read(n_lm * n_r * 16), dtype=">f8")
            real = data[0::2]
            imag = data[1::2]
            return (real + 1j * imag).reshape(n_lm, n_r, order="F")

        # Implicit RHS arrays (Fortran output - what we compare to)
        dsdt_impl = read_complex_array(n_lm, n_r_max)
        dsdt_old = read_complex_array(n_lm, n_r_max)
        dwdt_impl = read_complex_array(n_lm, n_r_max)
        dwdt_old = read_complex_array(n_lm, n_r_max)
        dpdt_impl = read_complex_array(n_lm, n_r_max)
        dpdt_old = read_complex_array(n_lm, n_r_max)

        # Fields in physical space (inputs to the computation)
        s = read_complex_array(n_lm, n_r_max)
        ds = read_complex_array(n_lm, n_r_max)
        dds = read_complex_array(n_lm, n_r_max)   # d²s/dr²
        w = read_complex_array(n_lm, n_r_max)
        dw = read_complex_array(n_lm, n_r_max)
        ddw = read_complex_array(n_lm, n_r_max)
        dddw = read_complex_array(n_lm, n_r_max)  # d³w/dr³
        p = read_complex_array(n_lm, n_r_max)
        dp = read_complex_array(n_lm, n_r_max)
        ddp = read_complex_array(n_lm, n_r_max)   # d²p/dr²

    return {
        "llm": llm,
        "ulm": ulm,
        "n_r_max": n_r_max,
        "lm2l": lm2l,  # lo_map%lm2l - the correct mapping
        # Fortran outputs
        "dsdt_impl": dsdt_impl,
        "dsdt_old": dsdt_old,
        "dwdt_impl": dwdt_impl,
        "dwdt_old": dwdt_old,
        "dpdt_impl": dpdt_impl,
        "dpdt_old": dpdt_old,
        # Input fields
        "s": s,
        "ds": ds,
        "dds": dds,
        "w": w,
        "dw": dw,
        "ddw": ddw,
        "dddw": dddw,
        "p": p,
        "dp": dp,
        "ddp": ddp,
    }


def read_blocking():
    """Read blocking arrays from Fortran."""
    with open(FORTRAN_DATA_DIR / 'truncation.bin', 'rb') as f:
        data = f.read()
    values = struct.unpack('>8i', data)
    lm_max = values[7]

    with open(FORTRAN_DATA_DIR / 'blocking.bin', 'rb') as f:
        data = f.read()

    lm2l = np.frombuffer(data[:4*lm_max], dtype='>i4').astype(np.int64)
    lm2m = np.frombuffer(data[4*lm_max:8*lm_max], dtype='>i4').astype(np.int64)

    return {'lm2l': lm2l, 'lm2m': lm2m}


def read_poloidal_radial_params():
    """Read radial parameters for poloidal equation from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_radial_params.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4

    visc = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max

    dLvisc = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max

    beta = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max

    dbeta = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max

    or1 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max

    or2 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max

    rho0 = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max

    rgrav = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')

    return {
        'n_r_max': n_r_max,
        'visc': visc,
        'dLvisc': dLvisc,
        'beta': beta,
        'dbeta': dbeta,
        'or1': or1,
        'or2': or2,
        'rho0': rho0,
        'rgrav': rgrav,
    }


def read_entropy_coeffs():
    """Read entropy coefficients from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'entropy_coeffs.bin', 'rb') as f:
        data = f.read()

    offset = 0
    n_r_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    l_max = np.frombuffer(data[offset:offset+4], dtype='>i4')[0]
    offset += 4
    opr = np.frombuffer(data[offset:offset+8], dtype='>f8')[0]
    offset += 8
    kappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    dLkappa = np.frombuffer(data[offset:offset+8*n_r_max], dtype='>f8')
    offset += 8 * n_r_max
    hdif_S = np.frombuffer(data[offset:offset+8*(l_max+1)], dtype='>f8')

    return {
        'n_r_max': n_r_max,
        'l_max': l_max,
        'opr': opr,
        'kappa': kappa,
        'dLkappa': dLkappa,
        'hdif_S': hdif_S,
    }


def read_poloidal_hdif_V():
    """Read hyperdiffusion array for velocity from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_hdif_V.bin', 'rb') as f:
        data = f.read()

    l_max = np.frombuffer(data[:4], dtype='>i4')[0]
    hdif_V = np.frombuffer(data[4:], dtype='>f8')

    return {'l_max': l_max, 'hdif_V': hdif_V}


def read_poloidal_buofac():
    """Read BuoFac from Fortran."""
    with open(FORTRAN_DATA_DIR / 'poloidal_buofac.bin', 'rb') as f:
        data = f.read()
    return np.frombuffer(data, dtype='>f8')[0]


class TestEntropyImplicitRHS:
    """Test entropy implicit RHS (dsdt%impl) matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.data = load_impl_rhs_data(FORTRAN_DATA_DIR)
        self.entropy_coeffs = read_entropy_coeffs()

    def test_dsdt_impl_exact(self):
        """
        Test dsdt%impl matches Fortran exactly using pydynamo function.

        Formula: dsdt%impl = opr * hdif_S(l) * kappa * (dds + 2*or1*ds - dL*or2*s)

        For Boussinesq: opr=1, kappa=1, hdif_S=1, beta=0, dLtemp0=0, dLkappa=0
        """
        # Convert numpy arrays to torch tensors (astype converts byte order)
        lm2l = torch.from_numpy(self.data['lm2l'].astype(np.int64))
        s = torch.from_numpy(self.data['s'].astype(np.complex128))
        ds = torch.from_numpy(self.data['ds'].astype(np.complex128))
        dds = torch.from_numpy(self.data['dds'].astype(np.complex128))

        # Load parameters
        opr = self.entropy_coeffs['opr']
        kappa = torch.from_numpy(self.entropy_coeffs['kappa'].astype(np.float64))
        hdif_S = torch.from_numpy(self.entropy_coeffs['hdif_S'].astype(np.float64))
        dLkappa = torch.from_numpy(self.entropy_coeffs['dLkappa'].astype(np.float64))

        # Load radial params
        radial = read_poloidal_radial_params()
        beta = torch.from_numpy(radial['beta'].astype(np.float64))
        or1 = torch.from_numpy(radial['or1'].astype(np.float64))
        or2 = torch.from_numpy(radial['or2'].astype(np.float64))

        # dLtemp0 = 0 for Boussinesq (no background temperature gradient)
        n_r_max = self.data['n_r_max']
        dLtemp0 = torch.zeros(n_r_max, dtype=torch.float64)

        # Call pydynamo function
        dsdt_impl_computed = get_entropy_rhs_imp(
            s=s,
            ds=ds,
            dds=dds,
            lm2l=lm2l,
            opr=opr,
            hdif_S=hdif_S,
            kappa=kappa,
            beta=beta,
            dLtemp0=dLtemp0,
            dLkappa=dLkappa,
            or1=or1,
            or2=or2,
        )

        # Compare to Fortran (bulk points only)
        fortran = self.data['dsdt_impl'][:, 1:-1]
        computed = dsdt_impl_computed.numpy()[:, 1:-1]

        np.testing.assert_allclose(
            computed, fortran, rtol=RTOL, atol=ATOL,
            err_msg="dsdt%impl does not match Fortran"
        )


class TestPoloidalImplicitRHS:
    """Test poloidal velocity implicit RHS (dwdt%impl) matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.data = load_impl_rhs_data(FORTRAN_DATA_DIR)
        self.radial = read_poloidal_radial_params()
        self.hdif = read_poloidal_hdif_V()
        self.BuoFac = read_poloidal_buofac()

    def test_dwdt_impl_exact(self):
        """
        Test dwdt%impl matches Fortran exactly using pydynamo function.

        Formula: dwdt%impl = Pre + Buo + Dif

        For Boussinesq (beta=0):
          Pre = -dp
          Buo = BuoFac * rho0 * rgrav * s
          Dif = hdif_V(l) * dL * or2 * (ddw - dL*or2*w)
        """
        # Convert numpy arrays to torch tensors (astype converts byte order)
        lm2l = torch.from_numpy(self.data['lm2l'].astype(np.int64))
        s = torch.from_numpy(self.data['s'].astype(np.complex128))
        w = torch.from_numpy(self.data['w'].astype(np.complex128))
        dw = torch.from_numpy(self.data['dw'].astype(np.complex128))
        ddw = torch.from_numpy(self.data['ddw'].astype(np.complex128))
        p = torch.from_numpy(self.data['p'].astype(np.complex128))
        dp = torch.from_numpy(self.data['dp'].astype(np.complex128))

        # Load parameters
        hdif_V = torch.from_numpy(self.hdif['hdif_V'].astype(np.float64))
        visc = torch.from_numpy(self.radial['visc'].astype(np.float64))
        dLvisc = torch.from_numpy(self.radial['dLvisc'].astype(np.float64))
        beta = torch.from_numpy(self.radial['beta'].astype(np.float64))
        dbeta = torch.from_numpy(self.radial['dbeta'].astype(np.float64))
        or1 = torch.from_numpy(self.radial['or1'].astype(np.float64))
        or2 = torch.from_numpy(self.radial['or2'].astype(np.float64))
        rho0 = torch.from_numpy(self.radial['rho0'].astype(np.float64))
        rgrav = torch.from_numpy(self.radial['rgrav'].astype(np.float64))
        BuoFac = self.BuoFac

        # Call pydynamo function
        dwdt_impl_computed = get_pol_rhs_imp(
            w=w,
            dw=dw,
            ddw=ddw,
            p=p,
            dp=dp,
            s=s,
            lm2l=lm2l,
            hdif_V=hdif_V,
            visc=visc,
            dLvisc=dLvisc,
            beta=beta,
            dbeta=dbeta,
            or1=or1,
            or2=or2,
            BuoFac=BuoFac,
            rho0=rho0,
            rgrav=rgrav,
        )

        # Compare to Fortran (bulk points only)
        fortran = self.data['dwdt_impl'][:, 1:-1]
        computed = dwdt_impl_computed.numpy()[:, 1:-1]

        np.testing.assert_allclose(
            computed, fortran, rtol=RTOL, atol=ATOL,
            err_msg="dwdt%impl does not match Fortran"
        )


class TestPressureImplicitRHS:
    """Test pressure implicit RHS (dpdt%impl) matches Fortran exactly."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.data = load_impl_rhs_data(FORTRAN_DATA_DIR)
        self.radial = read_poloidal_radial_params()
        self.hdif = read_poloidal_hdif_V()

    def test_dpdt_impl_exact(self):
        """
        Test dpdt%impl matches Fortran exactly using pydynamo function.

        Formula from Fortran (lines 896-904):
        dpdt%impl = dL*or2*p + hdif_V(l)*visc*dL*or2*(
            -dddw + (beta-dLvisc)*ddw
            + (dL*or2 + dLvisc*beta + dbeta + 2*(dLvisc+beta)*or1) * dw
            - dL*or2*(2*or1 + 2/3*beta + dLvisc) * w
        )
        """
        # Convert numpy arrays to torch tensors (astype converts byte order)
        lm2l = torch.from_numpy(self.data['lm2l'].astype(np.int64))
        w = torch.from_numpy(self.data['w'].astype(np.complex128))
        dw = torch.from_numpy(self.data['dw'].astype(np.complex128))
        ddw = torch.from_numpy(self.data['ddw'].astype(np.complex128))
        dddw = torch.from_numpy(self.data['dddw'].astype(np.complex128))
        p = torch.from_numpy(self.data['p'].astype(np.complex128))

        hdif_V = torch.from_numpy(self.hdif['hdif_V'].astype(np.float64))
        visc = torch.from_numpy(self.radial['visc'].astype(np.float64))
        dLvisc = torch.from_numpy(self.radial['dLvisc'].astype(np.float64))
        beta = torch.from_numpy(self.radial['beta'].astype(np.float64))
        dbeta = torch.from_numpy(self.radial['dbeta'].astype(np.float64))
        or1 = torch.from_numpy(self.radial['or1'].astype(np.float64))
        or2 = torch.from_numpy(self.radial['or2'].astype(np.float64))

        # Call pydynamo function
        dpdt_impl_computed = get_pressure_rhs_imp(
            w=w,
            dw=dw,
            ddw=ddw,
            dddw=dddw,
            p=p,
            lm2l=lm2l,
            hdif_V=hdif_V,
            visc=visc,
            dLvisc=dLvisc,
            beta=beta,
            dbeta=dbeta,
            or1=or1,
            or2=or2,
        )

        # Compare to Fortran (bulk points only)
        fortran = self.data['dpdt_impl'][:, 1:-1]
        computed = dpdt_impl_computed.numpy()[:, 1:-1]

        np.testing.assert_allclose(
            computed, fortran, rtol=RTOL, atol=ATOL,
            err_msg="dpdt%impl does not match Fortran"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
