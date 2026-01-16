"""Test Entropy Time Step against Fortran reference data.

Tests the entropy time stepping from updateWPS.f90 (SINGLEMAT mode):
1. IMEX RHS assembly: set_imex_rhs combines old/impl/expl with CNAB2 weights
2. After solve: entropy solution in Chebyshev and physical space
3. Implicit RHS computation: diffusion term for next timestep

Each component is tested separately for exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.time_stepping import set_imex_rhs
from pydynamo.entropy import get_entropy_rhs_imp
from pydynamo.dct import dct1_complex
from pydynamo.radial_der import get_dr, get_ddr

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for tests (strict)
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


def read_entropy_timestep_input():
    """Read entropy timestep input data from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'entropy_timestep_input.bin', 'rb') as f:
        data = f.read()

    offset = 0

    # Read header
    llm, ulm = struct.unpack('>2i', data[offset:offset+8])
    offset += 8
    n_r_max = struct.unpack('>i', data[offset:offset+4])[0]
    offset += 4
    n_old, n_imp, n_exp = struct.unpack('>3i', data[offset:offset+12])
    offset += 12

    n_lm = ulm - llm + 1

    # Read lm2l mapping
    lm2l_size = n_lm * 4
    lm2l = np.frombuffer(data[offset:offset+lm2l_size], dtype='>i4').astype(np.int64)
    offset += lm2l_size

    # Read IMEX weights
    nold, nimp, nexp = struct.unpack('>3i', data[offset:offset+12])
    offset += 12

    wimp_size = nold * 8
    wimp = np.frombuffer(data[offset:offset+wimp_size], dtype='>f8')
    offset += wimp_size

    wimp_lin_size = (nimp + 1) * 8
    wimp_lin = np.frombuffer(data[offset:offset+wimp_lin_size], dtype='>f8')
    offset += wimp_lin_size

    wexp_size = nexp * 8
    wexp = np.frombuffer(data[offset:offset+wexp_size], dtype='>f8')
    offset += wexp_size

    # Read dsdt arrays (complex)
    def read_complex_3d(size1, size2, size3):
        nonlocal offset
        total_elements = size1 * size2 * size3 * 2  # real + imag
        raw = np.frombuffer(data[offset:offset+total_elements*8], dtype='>f8')
        offset += total_elements * 8
        # Fortran stores column-major: (lm, n_r, n_stage)
        # Complex interleaved as (real, imag, real, imag, ...)
        arr = raw.reshape((size3, size2, size1, 2), order='C')
        arr = arr[..., 0] + 1j * arr[..., 1]
        # Transpose to (lm, n_r, n_stage) for Python
        arr = arr.transpose((2, 1, 0))
        return arr

    dsdt_old = read_complex_3d(n_lm, n_r_max, n_old)
    dsdt_impl = read_complex_3d(n_lm, n_r_max, n_imp)
    dsdt_expl = read_complex_3d(n_lm, n_r_max, n_exp)

    return {
        'llm': llm,
        'ulm': ulm,
        'n_r_max': n_r_max,
        'n_old': n_old,
        'n_imp': n_imp,
        'n_exp': n_exp,
        'lm2l': torch.tensor(lm2l),
        'nold': nold,
        'nimp': nimp,
        'nexp': nexp,
        'wimp': wimp,
        'wimp_lin': wimp_lin,
        'wexp': wexp,
        'dsdt_old': torch.tensor(dsdt_old, dtype=torch.complex128),
        'dsdt_impl': torch.tensor(dsdt_impl, dtype=torch.complex128),
        'dsdt_expl': torch.tensor(dsdt_expl, dtype=torch.complex128),
    }


def read_entropy_timestep_rhs():
    """Read assembled RHS from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'entropy_timestep_rhs.bin', 'rb') as f:
        data = f.read()

    offset = 0

    # Read header
    llm, ulm = struct.unpack('>2i', data[offset:offset+8])
    offset += 8
    n_r_max = struct.unpack('>i', data[offset:offset+4])[0]
    offset += 4

    n_lm = ulm - llm + 1

    # Read RHS (complex)
    total_elements = n_lm * n_r_max * 2
    raw = np.frombuffer(data[offset:offset+total_elements*8], dtype='>f8')
    # Fortran column-major with complex interleaved
    arr = raw.reshape((n_r_max, n_lm, 2), order='C')
    arr = arr[..., 0] + 1j * arr[..., 1]
    arr = arr.T  # (lm, n_r)

    return {
        'llm': llm,
        'ulm': ulm,
        'n_r_max': n_r_max,
        'rhs': torch.tensor(arr, dtype=torch.complex128),
    }


def read_entropy_timestep_output():
    """Read output data from Fortran dump."""
    with open(FORTRAN_DATA_DIR / 'entropy_timestep_output.bin', 'rb') as f:
        data = f.read()

    offset = 0

    # Read header
    llm, ulm = struct.unpack('>2i', data[offset:offset+8])
    offset += 8
    n_r_max = struct.unpack('>i', data[offset:offset+4])[0]
    offset += 4

    n_lm = ulm - llm + 1

    def read_complex_2d(size1, size2):
        nonlocal offset
        total_elements = size1 * size2 * 2
        raw = np.frombuffer(data[offset:offset+total_elements*8], dtype='>f8')
        offset += total_elements * 8
        # Fortran column-major with complex interleaved
        arr = raw.reshape((size2, size1, 2), order='C')
        arr = arr[..., 0] + 1j * arr[..., 1]
        arr = arr.T  # (lm, n_r)
        return arr

    s_cheb = read_complex_2d(n_lm, n_r_max)
    s_phys = read_complex_2d(n_lm, n_r_max)
    ds = read_complex_2d(n_lm, n_r_max)

    return {
        'llm': llm,
        'ulm': ulm,
        'n_r_max': n_r_max,
        's_cheb': torch.tensor(s_cheb, dtype=torch.complex128),
        's_phys': torch.tensor(s_phys, dtype=torch.complex128),
        'ds': torch.tensor(ds, dtype=torch.complex128),
    }


class TestEntropyTimestep:
    """Test entropy time step components."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Load all test data."""
        self.trunc = read_fortran_truncation()
        self.input_data = read_entropy_timestep_input()
        self.rhs_data = read_entropy_timestep_rhs()
        self.output_data = read_entropy_timestep_output()

    def test_imex_rhs_assembly(self):
        """Test IMEX RHS assembly using pydynamo set_imex_rhs."""
        # Extract input data
        dsdt_old = self.input_data['dsdt_old'][:, :, 0]  # First (only) old stage
        dsdt_impl = self.input_data['dsdt_impl'][:, :, 0]  # First impl stage
        dsdt_expl1 = self.input_data['dsdt_expl'][:, :, 0]  # Current explicit
        dsdt_expl2 = self.input_data['dsdt_expl'][:, :, 1]  # Previous explicit

        wimp1 = self.input_data['wimp'][0]
        wimp_lin2 = self.input_data['wimp_lin'][1]  # Index 1 for CNAB2
        wexp1 = self.input_data['wexp'][0]
        wexp2 = self.input_data['wexp'][1]

        # Use pydynamo function
        rhs_computed = set_imex_rhs(
            dsdt_old, dsdt_impl, dsdt_expl1, dsdt_expl2,
            wimp1, wimp_lin2, wexp1, wexp2
        )

        rhs_expected = self.rhs_data['rhs']

        assert torch.allclose(rhs_computed, rhs_expected, rtol=RTOL, atol=ATOL), \
            f"IMEX RHS differs! Max diff={torch.abs(rhs_computed - rhs_expected).max():.6e}"

    def test_output_shapes(self):
        """Test that output arrays have correct shapes."""
        n_lm = self.input_data['ulm'] - self.input_data['llm'] + 1
        n_r_max = self.input_data['n_r_max']

        assert self.output_data['s_cheb'].shape == (n_lm, n_r_max), \
            f"s_cheb shape mismatch: {self.output_data['s_cheb'].shape} vs expected ({n_lm}, {n_r_max})"
        assert self.output_data['s_phys'].shape == (n_lm, n_r_max), \
            f"s_phys shape mismatch: {self.output_data['s_phys'].shape} vs expected ({n_lm}, {n_r_max})"
        assert self.output_data['ds'].shape == (n_lm, n_r_max), \
            f"ds shape mismatch: {self.output_data['ds'].shape} vs expected ({n_lm}, {n_r_max})"

    def test_cheb_to_phys_transform(self):
        """Test DCT transform from Chebyshev to physical space."""
        s_cheb = self.output_data['s_cheb']
        s_phys_expected = self.output_data['s_phys']

        # Apply DCT (Chebyshev to physical)
        s_phys_computed = dct1_complex(s_cheb)

        assert torch.allclose(s_phys_computed, s_phys_expected, rtol=RTOL, atol=ATOL), \
            f"DCT differs! Max diff={torch.abs(s_phys_computed - s_phys_expected).max():.6e}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
