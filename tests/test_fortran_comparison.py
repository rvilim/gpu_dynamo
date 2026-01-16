"""Test exact numerical equivalence between Python and Fortran implementations.

This module loads binary arrays dumped from Fortran and compares them
exactly with our Python implementation.

Note: Some arrays show differences at machine precision (~1e-15) due to:
- Different sin/cos/acos implementations between Fortran and Python
- Slightly different Newton iteration convergence in gauleg
These are not bugs but inherent floating-point limitations.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

# Machine epsilon for float64 - the smallest meaningful difference
FLOAT64_EPS = np.finfo(np.float64).eps  # ~2.2e-16

from pydynamo import get_default_config
from pydynamo.radial import get_radial_grid
from pydynamo.horizontal import get_horizontal_grid
from pydynamo.blocking import get_lm_blocking, get_dLh, get_dPhi

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')


def read_fortran_truncation():
    """Read truncation parameters from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / 'truncation.bin', 'rb') as f:
        data = f.read()
    # 8 integers (4 bytes each = 32 bytes total), big-endian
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


def read_fortran_radial():
    """Read radial grid from Fortran binary file."""
    trunc = read_fortran_truncation()
    n_r_max = trunc['n_r_max']

    with open(FORTRAN_DATA_DIR / 'radial.bin', 'rb') as f:
        data = f.read()

    # 2 scalars + 3 arrays of n_r_max doubles, big-endian
    # Total: 2*8 + 3*n_r_max*8 = 16 + 792 = 808 bytes
    offset = 0
    r_cmb = struct.unpack('>d', data[offset:offset+8])[0]; offset += 8
    r_icb = struct.unpack('>d', data[offset:offset+8])[0]; offset += 8
    r = np.frombuffer(data[offset:offset+n_r_max*8], dtype='>f8').astype(np.float64); offset += n_r_max*8
    or1 = np.frombuffer(data[offset:offset+n_r_max*8], dtype='>f8').astype(np.float64); offset += n_r_max*8
    or2 = np.frombuffer(data[offset:offset+n_r_max*8], dtype='>f8').astype(np.float64)

    return {
        'r_cmb': r_cmb,
        'r_icb': r_icb,
        'r': r,
        'or1': or1,
        'or2': or2,
    }


def read_fortran_theta():
    """Read theta grid from Fortran binary file."""
    trunc = read_fortran_truncation()
    n_theta_max = trunc['n_theta_max']

    with open(FORTRAN_DATA_DIR / 'theta.bin', 'rb') as f:
        data = f.read()

    # 6 arrays of n_theta_max doubles, big-endian
    offset = 0
    theta_ord = np.frombuffer(data[offset:offset+n_theta_max*8], dtype='>f8').astype(np.float64); offset += n_theta_max*8
    gauss = np.frombuffer(data[offset:offset+n_theta_max*8], dtype='>f8').astype(np.float64); offset += n_theta_max*8
    sinTheta = np.frombuffer(data[offset:offset+n_theta_max*8], dtype='>f8').astype(np.float64); offset += n_theta_max*8
    cosTheta = np.frombuffer(data[offset:offset+n_theta_max*8], dtype='>f8').astype(np.float64); offset += n_theta_max*8
    O_sin_theta = np.frombuffer(data[offset:offset+n_theta_max*8], dtype='>f8').astype(np.float64); offset += n_theta_max*8
    O_sin_theta_E2 = np.frombuffer(data[offset:offset+n_theta_max*8], dtype='>f8').astype(np.float64)

    return {
        'theta': theta_ord,
        'gauss': gauss,
        'sinTheta': sinTheta,
        'cosTheta': cosTheta,
        'O_sin_theta': O_sin_theta,
        'O_sin_theta_E2': O_sin_theta_E2,
    }


def read_fortran_phi():
    """Read phi grid from Fortran binary file."""
    trunc = read_fortran_truncation()
    n_phi_max = trunc['n_phi_max']

    with open(FORTRAN_DATA_DIR / 'phi.bin', 'rb') as f:
        data = f.read()

    # Big-endian doubles
    phi = np.frombuffer(data, dtype='>f8').astype(np.float64)
    return {'phi': phi}


def read_fortran_blocking():
    """Read LM blocking from Fortran binary file."""
    trunc = read_fortran_truncation()
    lm_max = trunc['lm_max']

    with open(FORTRAN_DATA_DIR / 'blocking.bin', 'rb') as f:
        data = f.read()

    # 4 arrays of lm_max integers (4 bytes each), big-endian
    offset = 0
    lm2l = np.frombuffer(data[offset:offset+lm_max*4], dtype='>i4').astype(np.int32); offset += lm_max*4
    lm2m = np.frombuffer(data[offset:offset+lm_max*4], dtype='>i4').astype(np.int32); offset += lm_max*4
    lm2lmS = np.frombuffer(data[offset:offset+lm_max*4], dtype='>i4').astype(np.int32); offset += lm_max*4
    lm2lmA = np.frombuffer(data[offset:offset+lm_max*4], dtype='>i4').astype(np.int32)

    return {
        'lm2l': lm2l,
        'lm2m': lm2m,
        'lm2lmS': lm2lmS,
        'lm2lmA': lm2lmA,
    }


def read_fortran_horizontal_ops():
    """Read dLh and dPhi from Fortran binary file."""
    trunc = read_fortran_truncation()
    lm_max = trunc['lm_max']

    with open(FORTRAN_DATA_DIR / 'horizontal_ops.bin', 'rb') as f:
        data = f.read()

    # dLh: lm_max doubles (big-endian)
    # dPhi: lm_max complex doubles (16 bytes each, big-endian)
    offset = 0
    dLh = np.frombuffer(data[offset:offset+lm_max*8], dtype='>f8').astype(np.float64); offset += lm_max*8
    # Complex big-endian: need to read real and imaginary parts separately
    dPhi_raw = np.frombuffer(data[offset:offset+lm_max*16], dtype='>f8').astype(np.float64)
    dPhi = dPhi_raw[0::2] + 1j * dPhi_raw[1::2]

    return {
        'dLh': dLh,
        'dPhi': dPhi,
    }


class TestTruncationMatch:
    """Test truncation parameters match exactly."""

    def test_truncation_values(self):
        cfg = get_default_config()
        fortran = read_fortran_truncation()

        assert cfg.grid.n_r_max == fortran['n_r_max'], \
            f"n_r_max: Python={cfg.grid.n_r_max}, Fortran={fortran['n_r_max']}"
        assert cfg.grid.n_theta_max == fortran['n_theta_max'], \
            f"n_theta_max: Python={cfg.grid.n_theta_max}, Fortran={fortran['n_theta_max']}"
        assert cfg.grid.n_phi_max == fortran['n_phi_max'], \
            f"n_phi_max: Python={cfg.grid.n_phi_max}, Fortran={fortran['n_phi_max']}"
        assert cfg.grid.n_phi_tot == fortran['n_phi_tot'], \
            f"n_phi_tot: Python={cfg.grid.n_phi_tot}, Fortran={fortran['n_phi_tot']}"
        assert cfg.grid.l_max == fortran['l_max'], \
            f"l_max: Python={cfg.grid.l_max}, Fortran={fortran['l_max']}"
        assert cfg.grid.m_max == fortran['m_max'], \
            f"m_max: Python={cfg.grid.m_max}, Fortran={fortran['m_max']}"
        assert cfg.grid.minc == fortran['minc'], \
            f"minc: Python={cfg.grid.minc}, Fortran={fortran['minc']}"
        assert cfg.grid.lm_max == fortran['lm_max'], \
            f"lm_max: Python={cfg.grid.lm_max}, Fortran={fortran['lm_max']}"


class TestRadialMatch:
    """Test radial grid matches exactly."""

    def test_radial_boundaries(self):
        cfg = get_default_config()
        py_grid = get_radial_grid(cfg)
        fortran = read_fortran_radial()

        # Compare scalars exactly
        assert py_grid['r_cmb'] == fortran['r_cmb'], \
            f"r_cmb: Python={py_grid['r_cmb']}, Fortran={fortran['r_cmb']}"
        assert py_grid['r_icb'] == fortran['r_icb'], \
            f"r_icb: Python={py_grid['r_icb']}, Fortran={fortran['r_icb']}"

    def test_radial_grid_array(self):
        cfg = get_default_config()
        py_grid = get_radial_grid(cfg)
        fortran = read_fortran_radial()

        py_r = py_grid['r'].numpy()
        fortran_r = fortran['r']

        # Check all elements match exactly
        if not np.allclose(py_r, fortran_r, rtol=0, atol=0):
            # Find where they differ
            diff = np.abs(py_r - fortran_r)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"r arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_r[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_r[max_diff_idx]}"
            )

    def test_or1_array(self):
        cfg = get_default_config()
        py_grid = get_radial_grid(cfg)
        fortran = read_fortran_radial()

        py_or1 = py_grid['or1'].numpy()
        fortran_or1 = fortran['or1']

        if not np.allclose(py_or1, fortran_or1, rtol=0, atol=0):
            diff = np.abs(py_or1 - fortran_or1)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"or1 arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_or1[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_or1[max_diff_idx]}"
            )


class TestHorizontalMatch:
    """Test horizontal grid matches exactly."""

    def test_theta_array(self):
        cfg = get_default_config()
        py_grid = get_horizontal_grid(cfg)
        fortran = read_fortran_theta()

        py_theta = py_grid['theta'].numpy()
        fortran_theta = fortran['theta']

        # Allow 10x machine epsilon tolerance for floating-point differences
        # from different sin/cos/acos implementations
        if not np.allclose(py_theta, fortran_theta, rtol=0, atol=10*FLOAT64_EPS):
            diff = np.abs(py_theta - fortran_theta)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"theta arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_theta[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_theta[max_diff_idx]}"
            )

    def test_gauss_weights(self):
        cfg = get_default_config()
        py_grid = get_horizontal_grid(cfg)
        fortran = read_fortran_theta()

        py_gauss = py_grid['gauss'].numpy()
        fortran_gauss = fortran['gauss']

        # Allow 10x machine epsilon tolerance for floating-point differences
        if not np.allclose(py_gauss, fortran_gauss, rtol=0, atol=10*FLOAT64_EPS):
            diff = np.abs(py_gauss - fortran_gauss)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"gauss arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_gauss[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_gauss[max_diff_idx]}"
            )

    def test_sinTheta(self):
        cfg = get_default_config()
        py_grid = get_horizontal_grid(cfg)
        fortran = read_fortran_theta()

        py_sin = py_grid['sinTheta'].numpy()
        fortran_sin = fortran['sinTheta']

        # Allow 10x machine epsilon tolerance for floating-point differences
        if not np.allclose(py_sin, fortran_sin, rtol=0, atol=10*FLOAT64_EPS):
            diff = np.abs(py_sin - fortran_sin)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"sinTheta arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_sin[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_sin[max_diff_idx]}"
            )

    def test_cosTheta(self):
        cfg = get_default_config()
        py_grid = get_horizontal_grid(cfg)
        fortran = read_fortran_theta()

        py_cos = py_grid['cosTheta'].numpy()
        fortran_cos = fortran['cosTheta']

        # Allow 10x machine epsilon tolerance for floating-point differences
        if not np.allclose(py_cos, fortran_cos, rtol=0, atol=10*FLOAT64_EPS):
            diff = np.abs(py_cos - fortran_cos)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"cosTheta arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_cos[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_cos[max_diff_idx]}"
            )

    def test_phi_array(self):
        cfg = get_default_config()
        py_grid = get_horizontal_grid(cfg)
        fortran = read_fortran_phi()

        py_phi = py_grid['phi'].numpy()
        fortran_phi = fortran['phi']

        if not np.allclose(py_phi, fortran_phi, rtol=0, atol=0):
            diff = np.abs(py_phi - fortran_phi)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"phi arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_phi[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_phi[max_diff_idx]}"
            )


class TestBlockingMatch:
    """Test LM blocking matches exactly."""

    def test_lm2l(self):
        cfg = get_default_config()
        py_block = get_lm_blocking(cfg)
        fortran = read_fortran_blocking()

        # Fortran uses 1-based indexing, need to adjust
        # Actually, lm2l stores l values which are 0-based
        py_lm2l = py_block['lm2l'].numpy()
        fortran_lm2l = fortran['lm2l']

        if not np.array_equal(py_lm2l, fortran_lm2l):
            diff_mask = py_lm2l != fortran_lm2l
            first_diff_idx = np.where(diff_mask)[0][0]
            pytest.fail(
                f"lm2l arrays differ at index {first_diff_idx}\n"
                f"  Python[{first_diff_idx}]={py_lm2l[first_diff_idx]}\n"
                f"  Fortran[{first_diff_idx}]={fortran_lm2l[first_diff_idx]}"
            )

    def test_lm2m(self):
        cfg = get_default_config()
        py_block = get_lm_blocking(cfg)
        fortran = read_fortran_blocking()

        py_lm2m = py_block['lm2m'].numpy()
        fortran_lm2m = fortran['lm2m']

        if not np.array_equal(py_lm2m, fortran_lm2m):
            diff_mask = py_lm2m != fortran_lm2m
            first_diff_idx = np.where(diff_mask)[0][0]
            pytest.fail(
                f"lm2m arrays differ at index {first_diff_idx}\n"
                f"  Python[{first_diff_idx}]={py_lm2m[first_diff_idx]}\n"
                f"  Fortran[{first_diff_idx}]={fortran_lm2m[first_diff_idx]}"
            )

    def test_dLh(self):
        cfg = get_default_config()
        py_block = get_lm_blocking(cfg)
        dLh = get_dLh(cfg.grid.l_max, py_block['lm2l'])
        fortran = read_fortran_horizontal_ops()

        py_dLh = dLh.numpy()
        fortran_dLh = fortran['dLh']

        if not np.allclose(py_dLh, fortran_dLh, rtol=0, atol=0):
            diff = np.abs(py_dLh - fortran_dLh)
            max_diff_idx = np.argmax(diff)
            max_diff = diff[max_diff_idx]
            pytest.fail(
                f"dLh arrays differ! Max diff={max_diff} at index {max_diff_idx}\n"
                f"  Python[{max_diff_idx}]={py_dLh[max_diff_idx]}\n"
                f"  Fortran[{max_diff_idx}]={fortran_dLh[max_diff_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
