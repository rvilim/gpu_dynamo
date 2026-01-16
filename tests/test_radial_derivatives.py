"""
Test Phase 7.8: Radial Derivatives

Tests that pydynamo's radial derivatives match Fortran exactly.
This verifies:
1. Inverse DCT (Chebyshev to physical space)
2. Radial derivative computation (get_dr, get_ddr)
3. Chain rule for radial mapping
"""

import numpy as np
import torch
import pytest
import struct
from pathlib import Path

from pydynamo.dct import dct1_complex
from pydynamo.radial_der import get_dr, get_ddr
from pydynamo.constants import DTYPE, CDTYPE


def load_radial_derivatives_data(test_dir: Path):
    """Load radial derivatives dump from Fortran (Phase 7.8)."""
    with open(test_dir / "radial_derivatives.bin", "rb") as f:
        llm = struct.unpack(">i", f.read(4))[0]
        ulm = struct.unpack(">i", f.read(4))[0]
        n_r_max = struct.unpack(">i", f.read(4))[0]

        n_lm = ulm - llm + 1

        def read_complex_array(n_lm, n_r):
            # Fortran writes in column-major order
            data = np.frombuffer(f.read(n_lm * n_r * 16), dtype=">f8")
            real = data[0::2]
            imag = data[1::2]
            return (real + 1j * imag).reshape(n_lm, n_r, order="F")

        # Solution in physical space (after inverse DCT)
        s_phys = read_complex_array(n_lm, n_r_max)
        w_phys = read_complex_array(n_lm, n_r_max)
        p_phys = read_complex_array(n_lm, n_r_max)

        # Radial derivatives
        ds = read_complex_array(n_lm, n_r_max)
        dw = read_complex_array(n_lm, n_r_max)
        ddw = read_complex_array(n_lm, n_r_max)
        dp = read_complex_array(n_lm, n_r_max)

    return {
        "llm": llm,
        "ulm": ulm,
        "n_r_max": n_r_max,
        "s_phys": s_phys,   # Entropy in physical space
        "w_phys": w_phys,   # Poloidal velocity in physical space
        "p_phys": p_phys,   # Pressure in physical space
        "ds": ds,           # d(s)/dr
        "dw": dw,           # d(w)/dr
        "ddw": ddw,         # d²(w)/dr²
        "dp": dp,           # d(p)/dr
    }


def load_linear_solve_data(test_dir: Path):
    """Load linear solve solution dump (Chebyshev space)."""
    with open(test_dir / "linear_solve_solution.bin", "rb") as f:
        llm = struct.unpack(">i", f.read(4))[0]
        ulm = struct.unpack(">i", f.read(4))[0]
        n_r_max = struct.unpack(">i", f.read(4))[0]

        n_lm = ulm - llm + 1

        def read_complex_array(n_lm, n_r):
            data = np.frombuffer(f.read(n_lm * n_r * 16), dtype=">f8")
            real = data[0::2]
            imag = data[1::2]
            return (real + 1j * imag).reshape(n_lm, n_r, order="F")

        w = read_complex_array(n_lm, n_r_max)
        p = read_complex_array(n_lm, n_r_max)
        s = read_complex_array(n_lm, n_r_max)

    return {"w_cheb": w, "p_cheb": p, "s_cheb": s}


class TestDerivativeShapes:
    """Test array shapes and dimensions."""

    @pytest.fixture
    def data(self):
        """Load derivative data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_radial_derivatives_data(test_dir)

    def test_dimensions(self, data):
        """Verify array dimensions."""
        n_lm = data["ulm"] - data["llm"] + 1
        assert n_lm == 153  # l_max = 16
        assert data["n_r_max"] == 33

    def test_s_phys_shape(self, data):
        """Verify entropy physical shape."""
        n_lm = data["ulm"] - data["llm"] + 1
        assert data["s_phys"].shape == (n_lm, data["n_r_max"])

    def test_derivative_shapes(self, data):
        """Verify all derivative arrays have correct shape."""
        n_lm = data["ulm"] - data["llm"] + 1
        n_r = data["n_r_max"]

        assert data["ds"].shape == (n_lm, n_r)
        assert data["dw"].shape == (n_lm, n_r)
        assert data["ddw"].shape == (n_lm, n_r)
        assert data["dp"].shape == (n_lm, n_r)


class TestPhysicalSpaceSolution:
    """Test solution after inverse DCT."""

    @pytest.fixture
    def data(self):
        """Load derivative data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_radial_derivatives_data(test_dir)

    def test_s_phys_at_boundaries(self, data):
        """Test entropy in physical space at boundaries."""
        s = data["s_phys"]

        # For l=0, m=0: entropy boundary conditions
        # After inverse DCT, should see the boundary values applied
        # s(l=0) at CMB should be close to 0 (tops = 0)
        assert np.abs(s[0, 0]) < 1e-10, f"s(l=0) at CMB should be ~0, got {s[0, 0]}"

    def test_w_phys_l0_is_zero(self, data):
        """Verify l=0 poloidal velocity is zero in physical space."""
        w = data["w_phys"]
        np.testing.assert_allclose(
            w[0, :], 0.0, atol=1e-14,
            err_msg="l=0 poloidal velocity should be zero"
        )

    def test_p_phys_at_cmb(self, data):
        """Test pressure in physical space at CMB."""
        p = data["p_phys"]

        # Pressure at CMB for l=0 should be close to 0 after DCT
        # (The large value -201851 was in Chebyshev space)
        assert np.abs(p[0, 0]) < 1e-8, f"p(l=0) at CMB in physical space should be ~0, got {p[0, 0]}"

    def test_m0_modes_real(self, data):
        """Verify m=0 modes are real in physical space."""
        for name, field in [("s_phys", data["s_phys"]),
                            ("w_phys", data["w_phys"]),
                            ("p_phys", data["p_phys"])]:
            # First 17 lm indices are m=0 (l=0 to l=16)
            for lm in range(17):
                np.testing.assert_allclose(
                    field[lm, :].imag, 0.0, atol=1e-14,
                    err_msg=f"{name}[lm={lm}] (m=0) should be purely real"
                )


class TestRadialDerivatives:
    """Test radial derivative values."""

    @pytest.fixture
    def data(self):
        """Load derivative data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_radial_derivatives_data(test_dir)

    def test_ds_has_values(self, data):
        """Verify entropy derivative has non-zero values."""
        ds = data["ds"]
        assert np.any(np.abs(ds) > 0), "ds should have non-zero values"

    def test_ds_l0_at_cmb(self, data):
        """Test specific value of ds at l=0, CMB."""
        ds = data["ds"]
        # From Fortran output: ds(1,1)= (-1.2407176956338946, 0)
        expected_ds_l0_cmb = -1.2407176956338946
        assert np.isclose(ds[0, 0].real, expected_ds_l0_cmb, rtol=1e-10), \
            f"ds(l=0) at CMB: expected {expected_ds_l0_cmb}, got {ds[0, 0].real}"

    def test_dw_l0_is_zero(self, data):
        """Verify l=0 dw is zero."""
        dw = data["dw"]
        np.testing.assert_allclose(
            dw[0, :], 0.0, atol=1e-14,
            err_msg="dw(l=0) should be zero"
        )

    def test_ddw_l0_is_zero(self, data):
        """Verify l=0 ddw is zero."""
        ddw = data["ddw"]
        np.testing.assert_allclose(
            ddw[0, :], 0.0, atol=1e-14,
            err_msg="ddw(l=0) should be zero"
        )

    def test_dp_has_values(self, data):
        """Verify pressure derivative has non-zero values."""
        dp = data["dp"]
        assert np.any(np.abs(dp) > 0), "dp should have non-zero values"

    def test_dp_l0_at_cmb(self, data):
        """Test specific value of dp at l=0, CMB."""
        dp = data["dp"]
        # From Fortran output: dp(1,1)= (14375.521627367241, 0)
        expected_dp_l0_cmb = 14375.521627367241
        assert np.isclose(dp[0, 0].real, expected_dp_l0_cmb, rtol=1e-10), \
            f"dp(l=0) at CMB: expected {expected_dp_l0_cmb}, got {dp[0, 0].real}"

    def test_derivatives_finite(self, data):
        """Verify all derivatives contain no NaN or Inf."""
        for name, field in [("ds", data["ds"]),
                            ("dw", data["dw"]),
                            ("ddw", data["ddw"]),
                            ("dp", data["dp"])]:
            assert np.all(np.isfinite(field)), f"{name} contains NaN or Inf"

    def test_m0_derivatives_real(self, data):
        """Verify m=0 derivatives are real."""
        for name, field in [("ds", data["ds"]),
                            ("dw", data["dw"]),
                            ("ddw", data["ddw"]),
                            ("dp", data["dp"])]:
            # First 17 lm indices are m=0
            for lm in range(17):
                np.testing.assert_allclose(
                    field[lm, :].imag, 0.0, atol=1e-14,
                    err_msg=f"{name}[lm={lm}] (m=0) should be purely real"
                )


class TestDerivativeConsistency:
    """Test consistency between Chebyshev and physical space."""

    @pytest.fixture
    def deriv_data(self):
        """Load derivative data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_radial_derivatives_data(test_dir)

    @pytest.fixture
    def solve_data(self):
        """Load linear solve data (Chebyshev space)."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_linear_solve_data(test_dir)

    def test_dimensions_match(self, deriv_data, solve_data):
        """Verify Chebyshev and physical data have same dimensions."""
        assert deriv_data["s_phys"].shape == solve_data["s_cheb"].shape
        assert deriv_data["w_phys"].shape == solve_data["w_cheb"].shape
        assert deriv_data["p_phys"].shape == solve_data["p_cheb"].shape


class TestEntropyGradient:
    """Specific tests for entropy gradient."""

    @pytest.fixture
    def data(self):
        """Load derivative data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_radial_derivatives_data(test_dir)

    def test_ds_sign_at_cmb(self, data):
        """Test that ds(l=0) has correct sign at CMB."""
        ds = data["ds"]
        # For a conductive profile, entropy decreases with radius
        # So ds/dr should be negative at CMB
        assert ds[0, 0].real < 0, "ds(l=0) at CMB should be negative"

    def test_ds_magnitude_reasonable(self, data):
        """Test that ds(l=0) has reasonable magnitude."""
        ds = data["ds"]
        # The gradient shouldn't be too large or too small
        assert 0.1 < np.abs(ds[0, 0].real) < 100, \
            f"ds(l=0) magnitude {np.abs(ds[0, 0].real)} seems unreasonable"


class TestPydynamoRadialDerivatives:
    """Test pydynamo radial derivative functions against Fortran output."""

    @pytest.fixture
    def fortran_data(self):
        """Load Fortran derivative data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_radial_derivatives_data(test_dir)

    @pytest.fixture
    def solve_data(self):
        """Load Chebyshev solution data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_linear_solve_data(test_dir)

    @pytest.fixture
    def drx(self, fortran_data):
        """Mapping factor for Boussinesq shell (linear mapping)."""
        n_r_max = fortran_data["n_r_max"]
        # For Boussinesq with shell thickness = 1: drx = 2
        return torch.full((n_r_max,), 2.0, dtype=DTYPE)

    @pytest.fixture
    def ddrx(self, fortran_data):
        """Second mapping factor (zero for linear mapping)."""
        n_r_max = fortran_data["n_r_max"]
        return torch.zeros(n_r_max, dtype=DTYPE)

    def test_entropy_physical_space(self, fortran_data, solve_data):
        """Test inverse DCT: Chebyshev -> physical space for entropy."""
        s_cheb = torch.tensor(solve_data["s_cheb"], dtype=CDTYPE)
        s_phys_fortran = fortran_data["s_phys"]

        # Apply inverse DCT (DCT-I is self-inverse)
        s_phys_py = dct1_complex(s_cheb)

        np.testing.assert_allclose(
            s_phys_py.numpy(), s_phys_fortran,
            rtol=1e-12, atol=1e-10,
            err_msg="Entropy physical space does not match Fortran"
        )

    def test_poloidal_physical_space(self, fortran_data, solve_data):
        """Test inverse DCT: Chebyshev -> physical space for poloidal."""
        w_cheb = torch.tensor(solve_data["w_cheb"], dtype=CDTYPE)
        w_phys_fortran = fortran_data["w_phys"]

        # Apply inverse DCT
        w_phys_py = dct1_complex(w_cheb)

        np.testing.assert_allclose(
            w_phys_py.numpy(), w_phys_fortran,
            rtol=1e-12, atol=1e-10,
            err_msg="Poloidal physical space does not match Fortran"
        )

    def test_pressure_physical_space(self, fortran_data, solve_data):
        """Test inverse DCT: Chebyshev -> physical space for pressure."""
        p_cheb = torch.tensor(solve_data["p_cheb"], dtype=CDTYPE)
        p_phys_fortran = fortran_data["p_phys"]

        # Apply inverse DCT
        p_phys_py = dct1_complex(p_cheb)

        np.testing.assert_allclose(
            p_phys_py.numpy(), p_phys_fortran,
            rtol=1e-12, atol=1e-10,
            err_msg="Pressure physical space does not match Fortran"
        )

    def test_ds_derivative(self, fortran_data, solve_data, drx):
        """Test entropy first derivative using pydynamo get_dr."""
        s_cheb = torch.tensor(solve_data["s_cheb"], dtype=CDTYPE)
        ds_fortran = fortran_data["ds"]

        # Transform to physical space first
        s_phys = dct1_complex(s_cheb)

        # Compute derivative using pydynamo
        ds_py = get_dr(s_phys, drx)

        np.testing.assert_allclose(
            ds_py.numpy(), ds_fortran,
            rtol=1e-12, atol=1e-10,
            err_msg="Entropy derivative ds does not match Fortran"
        )

    def test_dp_derivative(self, fortran_data, solve_data, drx):
        """Test pressure first derivative using pydynamo get_dr."""
        p_cheb = torch.tensor(solve_data["p_cheb"], dtype=CDTYPE)
        dp_fortran = fortran_data["dp"]

        # Transform to physical space first
        p_phys = dct1_complex(p_cheb)

        # Compute derivative using pydynamo
        dp_py = get_dr(p_phys, drx)

        # Use rtol=1e-11 to allow for accumulation of floating-point errors
        # through multiple DCT transforms
        np.testing.assert_allclose(
            dp_py.numpy(), dp_fortran,
            rtol=1e-11, atol=1e-10,
            err_msg="Pressure derivative dp does not match Fortran"
        )

    def test_dw_ddw_derivatives(self, fortran_data, solve_data, drx, ddrx):
        """Test poloidal first and second derivatives using pydynamo get_ddr."""
        w_cheb = torch.tensor(solve_data["w_cheb"], dtype=CDTYPE)
        dw_fortran = fortran_data["dw"]
        ddw_fortran = fortran_data["ddw"]

        # Transform to physical space first
        w_phys = dct1_complex(w_cheb)

        # Compute first and second derivatives using pydynamo
        dw_py, ddw_py = get_ddr(w_phys, drx, ddrx)

        np.testing.assert_allclose(
            dw_py.numpy(), dw_fortran,
            rtol=1e-12, atol=1e-10,
            err_msg="Poloidal derivative dw does not match Fortran"
        )

        np.testing.assert_allclose(
            ddw_py.numpy(), ddw_fortran,
            rtol=1e-12, atol=1e-10,
            err_msg="Poloidal second derivative ddw does not match Fortran"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
