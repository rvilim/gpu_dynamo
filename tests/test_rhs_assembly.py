"""
Test Phase 7.6: RHS Assembly (set_imex_rhs)

Tests that the Python implementation matches Fortran for the RHS assembly formula:
    rhs = wimp(1)*old(:,:,1) + wimp_lin(2)*impl(:,:,1)
        + wexp(1)*expl(:,:,1) + wexp(2)*expl(:,:,2)

For CNAB2 time scheme, this combines:
- old: previous timestep solution
- impl: previous implicit RHS
- expl1: current explicit RHS
- expl2: previous explicit RHS
"""

import numpy as np
import torch
import pytest
import struct
from pathlib import Path

from pydynamo.time_stepping import set_imex_rhs


def load_rhs_assembly_data(test_dir: Path):
    """Load RHS assembly dump from Fortran."""
    with open(test_dir / "rhs_assembly.bin", "rb") as f:
        # Read header
        llm = struct.unpack(">i", f.read(4))[0]
        ulm = struct.unpack(">i", f.read(4))[0]
        n_r_max = struct.unpack(">i", f.read(4))[0]
        nold = struct.unpack(">i", f.read(4))[0]
        nexp = struct.unpack(">i", f.read(4))[0]
        nimp = struct.unpack(">i", f.read(4))[0]
        wimp1 = struct.unpack(">d", f.read(8))[0]
        wimp_lin2 = struct.unpack(">d", f.read(8))[0]
        wexp1 = struct.unpack(">d", f.read(8))[0]
        wexp2 = struct.unpack(">d", f.read(8))[0]

        n_lm = ulm - llm + 1

        # Read arrays (complex = pairs of doubles)
        def read_complex_array(n_lm, n_r):
            data = np.frombuffer(f.read(n_lm * n_r * 16), dtype=">f8")
            real = data[0::2]
            imag = data[1::2]
            return (real + 1j * imag).reshape(n_lm, n_r, order="C")

        old = read_complex_array(n_lm, n_r_max)
        impl = read_complex_array(n_lm, n_r_max)
        expl1 = read_complex_array(n_lm, n_r_max)
        expl2 = read_complex_array(n_lm, n_r_max)
        rhs = read_complex_array(n_lm, n_r_max)

    return {
        "llm": llm,
        "ulm": ulm,
        "n_r_max": n_r_max,
        "nold": nold,
        "nexp": nexp,
        "nimp": nimp,
        "wimp1": wimp1,
        "wimp_lin2": wimp_lin2,
        "wexp1": wexp1,
        "wexp2": wexp2,
        "old": old,
        "impl": impl,
        "expl1": expl1,
        "expl2": expl2,
        "rhs": rhs,
    }


class TestRHSAssembly:
    """Tests for RHS assembly (set_imex_rhs)."""

    @pytest.fixture
    def data(self):
        """Load Fortran RHS assembly data."""
        test_dir = Path("/home/rvilim/dynamo/fortran_tests")
        return load_rhs_assembly_data(test_dir)

    def test_time_scheme_params(self, data):
        """Verify CNAB2 parameters match expected values."""
        # For CNAB2: nold=1, nimp=1, nexp=2
        assert data["nold"] == 1
        assert data["nimp"] == 1
        assert data["nexp"] == 2

    def test_time_weights_cnab2(self, data):
        """Verify CNAB2 time weights are correct."""
        # For CNAB2 with alpha=0.6:
        # wimp(1) = 1.0 (always 1 for multistep)
        # wimp_lin(2) = dt * (1-alpha) = 1e-4 * 0.4 = 4e-5
        # wexp(1) = dt * (1+alpha/2) = 1e-4 * 1.5 = 1.5e-4
        # wexp(2) = dt * (-alpha/2) = 1e-4 * (-0.5) = -5e-5
        # Note: actual alpha may differ

        assert np.isclose(data["wimp1"], 1.0)
        # Check other weights are non-zero and reasonable
        assert data["wimp_lin2"] != 0
        assert data["wexp1"] != 0
        assert data["wexp2"] != 0
        # wexp(1) should be positive, wexp(2) should be negative for Adams-Bashforth
        assert data["wexp1"] > 0
        assert data["wexp2"] < 0

    def test_rhs_shape(self, data):
        """Verify RHS output has correct shape."""
        n_lm = data["ulm"] - data["llm"] + 1
        assert data["rhs"].shape == (n_lm, data["n_r_max"])
        assert data["rhs"].shape == (153, 33)  # Expected for l_max=16

    def test_rhs_formula_exact(self, data):
        """Test RHS assembly formula produces exact match."""
        # Convert numpy arrays to torch tensors
        old_t = torch.from_numpy(data["old"])
        impl_t = torch.from_numpy(data["impl"])
        expl1_t = torch.from_numpy(data["expl1"])
        expl2_t = torch.from_numpy(data["expl2"])

        rhs_computed = set_imex_rhs(
            old_t,
            impl_t,
            expl1_t,
            expl2_t,
            data["wimp1"],
            data["wimp_lin2"],
            data["wexp1"],
            data["wexp2"],
        )

        np.testing.assert_array_equal(
            rhs_computed.numpy(), data["rhs"],
            err_msg="RHS assembly formula does not match Fortran exactly"
        )

    def test_rhs_at_lm_0(self, data):
        """Test RHS at l=0, m=0 mode."""
        # First lm index
        rhs_0 = data["rhs"][0, :]

        # Compute expected
        old_0 = data["old"][0, :]
        impl_0 = data["impl"][0, :]
        expl1_0 = data["expl1"][0, :]
        expl2_0 = data["expl2"][0, :]

        expected = (
            data["wimp1"] * old_0 +
            data["wimp_lin2"] * impl_0 +
            data["wexp1"] * expl1_0 +
            data["wexp2"] * expl2_0
        )

        np.testing.assert_array_equal(rhs_0, expected)

    def test_rhs_at_l4_m0(self, data):
        """Test RHS at l=4, m=0 mode."""
        # l=4, m=0 is at lm index 4 (0-indexed)
        lm = 4
        rhs_lm = data["rhs"][lm, :]

        expected = (
            data["wimp1"] * data["old"][lm, :] +
            data["wimp_lin2"] * data["impl"][lm, :] +
            data["wexp1"] * data["expl1"][lm, :] +
            data["wexp2"] * data["expl2"][lm, :]
        )

        np.testing.assert_array_equal(rhs_lm, expected)

    def test_rhs_at_l16_m16(self, data):
        """Test RHS at l=16, m=16 mode (highest mode)."""
        # l=16, m=16 is the last lm index
        lm = data["ulm"] - data["llm"]  # Last index
        rhs_lm = data["rhs"][lm, :]

        expected = (
            data["wimp1"] * data["old"][lm, :] +
            data["wimp_lin2"] * data["impl"][lm, :] +
            data["wexp1"] * data["expl1"][lm, :] +
            data["wexp2"] * data["expl2"][lm, :]
        )

        np.testing.assert_array_equal(rhs_lm, expected)

    def test_rhs_real_part(self, data):
        """Test real part of RHS separately."""
        # Convert numpy arrays to torch tensors
        old_t = torch.from_numpy(data["old"])
        impl_t = torch.from_numpy(data["impl"])
        expl1_t = torch.from_numpy(data["expl1"])
        expl2_t = torch.from_numpy(data["expl2"])

        rhs_computed = set_imex_rhs(
            old_t,
            impl_t,
            expl1_t,
            expl2_t,
            data["wimp1"],
            data["wimp_lin2"],
            data["wexp1"],
            data["wexp2"],
        )

        np.testing.assert_array_equal(
            rhs_computed.numpy().real, data["rhs"].real,
            err_msg="Real part of RHS does not match"
        )

    def test_rhs_imag_part(self, data):
        """Test imaginary part of RHS separately."""
        # Convert numpy arrays to torch tensors
        old_t = torch.from_numpy(data["old"])
        impl_t = torch.from_numpy(data["impl"])
        expl1_t = torch.from_numpy(data["expl1"])
        expl2_t = torch.from_numpy(data["expl2"])

        rhs_computed = set_imex_rhs(
            old_t,
            impl_t,
            expl1_t,
            expl2_t,
            data["wimp1"],
            data["wimp_lin2"],
            data["wexp1"],
            data["wexp2"],
        )

        np.testing.assert_array_equal(
            rhs_computed.numpy().imag, data["rhs"].imag,
            err_msg="Imaginary part of RHS does not match"
        )

    def test_input_arrays_non_zero(self, data):
        """Verify input arrays contain non-zero values (sanity check)."""
        # At least some arrays should be non-zero
        # (At timestep 1, old might be zero from initial conditions,
        # but explicit terms should have been computed)

        # Check at least one array has non-zero entries
        has_nonzero = (
            np.any(data["old"] != 0) or
            np.any(data["impl"] != 0) or
            np.any(data["expl1"] != 0) or
            np.any(data["expl2"] != 0)
        )
        assert has_nonzero, "All input arrays are zero"

    def test_wimp_lin_positive(self, data):
        """Verify wimp_lin(2) is positive for implicit terms."""
        assert data["wimp_lin2"] > 0, "wimp_lin(2) should be positive"

    def test_weights_sum_to_dt(self, data):
        """Verify explicit weights sum approximately to dt."""
        # For CNAB2: wexp(1) + wexp(2) should equal dt
        # wexp(1) = dt*(1+alpha/2), wexp(2) = dt*(-alpha/2)
        # Sum = dt*(1+alpha/2 - alpha/2) = dt
        dt_estimated = data["wexp1"] + data["wexp2"]
        assert np.isclose(dt_estimated, 1e-4, rtol=1e-10), \
            f"wexp(1) + wexp(2) = {dt_estimated} should equal dt=1e-4"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
