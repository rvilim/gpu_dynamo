"""Test Vector SHT against Fortran reference data.

Tests one-way transforms to ensure exact equivalence.
"""

import pytest
import torch
import numpy as np
import struct
from pathlib import Path

from pydynamo.sht import sphtor_to_spat, qst_to_spat
from pydynamo.legendre import compute_plm_arrays
from pydynamo.horizontal import gauleg

FORTRAN_DATA_DIR = Path('/home/rvilim/dynamo/fortran_tests')

# Machine epsilon for float64
FLOAT64_EPS = np.finfo(np.float64).eps

# Tolerance for vector SHT - similar to scalar SHT
SHT_RTOL = 100 * FLOAT64_EPS
SHT_ATOL = 100 * FLOAT64_EPS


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


def read_complex_spectral(filename):
    """Read complex spectral array from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    lm_max = np.frombuffer(data[:4], dtype='>i4')[0]
    raw = np.frombuffer(data[4:], dtype='>f8').astype(np.float64)
    arr_real = raw[0::2].copy()
    arr_imag = raw[1::2].copy()
    return torch.complex(torch.tensor(arr_real), torch.tensor(arr_imag))


def read_spatial_field(filename):
    """Read real spatial field from Fortran binary file."""
    with open(FORTRAN_DATA_DIR / filename, 'rb') as f:
        data = f.read()
    n_theta_max = np.frombuffer(data[:4], dtype='>i4')[0]
    n_phi_max = np.frombuffer(data[4:8], dtype='>i4')[0]
    arr = np.frombuffer(data[8:], dtype='>f8').astype(np.float64).reshape(
        (n_phi_max, n_theta_max)).T.copy()
    return torch.tensor(arr, dtype=torch.float64)


def get_plm_arrays():
    """Compute Plm arrays using the same method as Fortran."""
    params = read_fortran_truncation()
    l_max = params['l_max']
    m_max = params['m_max']
    minc = params['minc']
    n_theta_max = params['n_theta_max']
    lm_max = params['lm_max']
    m_min = 0

    theta_ord, gauss = gauleg(-1.0, 1.0, n_theta_max)
    Plm, dPlm, wPlm, wdPlm = compute_plm_arrays(
        theta_ord, gauss, l_max, m_min, m_max, minc, lm_max
    )
    return Plm, dPlm, wPlm, wdPlm


class TestSphTorToSpat:
    """Test spheroidal/toroidal to spatial transform."""

    def test_sphtor_btc_shape(self):
        """Test btc output shape is correct."""
        params = read_fortran_truncation()
        Slm = read_complex_spectral('sht_vec_slm_input.bin')
        Tlm = read_complex_spectral('sht_vec_tlm_input.bin')
        fortran_btc = read_spatial_field('sht_vec_btc_output.bin')
        Plm, dPlm, _, _ = get_plm_arrays()

        btc, bpc = sphtor_to_spat(
            Slm, Tlm, Plm, dPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        assert btc.shape == fortran_btc.shape, \
            f"btc shape mismatch: Python {btc.shape} vs Fortran {fortran_btc.shape}"

    def test_sphtor_btc_values(self):
        """Test btc values match Fortran exactly."""
        params = read_fortran_truncation()
        Slm = read_complex_spectral('sht_vec_slm_input.bin')
        Tlm = read_complex_spectral('sht_vec_tlm_input.bin')
        fortran_btc = read_spatial_field('sht_vec_btc_output.bin')
        Plm, dPlm, _, _ = get_plm_arrays()

        btc, bpc = sphtor_to_spat(
            Slm, Tlm, Plm, dPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        py_arr = btc.numpy()
        fortran_arr = fortran_btc.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"btc differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_sphtor_bpc_values(self):
        """Test bpc values match Fortran exactly."""
        params = read_fortran_truncation()
        Slm = read_complex_spectral('sht_vec_slm_input.bin')
        Tlm = read_complex_spectral('sht_vec_tlm_input.bin')
        fortran_bpc = read_spatial_field('sht_vec_bpc_output.bin')
        Plm, dPlm, _, _ = get_plm_arrays()

        btc, bpc = sphtor_to_spat(
            Slm, Tlm, Plm, dPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        py_arr = bpc.numpy()
        fortran_arr = fortran_bpc.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"bpc differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


class TestQSTToSpat:
    """Test QST to spatial transform."""

    def test_qst_brc_values(self):
        """Test brc values match Fortran exactly."""
        params = read_fortran_truncation()
        Qlm = read_complex_spectral('sht_vec_qlm_input.bin')
        Slm = read_complex_spectral('sht_vec_slm_input.bin')
        Tlm = read_complex_spectral('sht_vec_tlm_input.bin')
        fortran_brc = read_spatial_field('sht_vec_brc_output.bin')
        Plm, dPlm, _, _ = get_plm_arrays()

        brc, btc, bpc = qst_to_spat(
            Qlm, Slm, Tlm, Plm, dPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        py_arr = brc.numpy()
        fortran_arr = fortran_brc.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"brc differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_qst_btc_values(self):
        """Test btc values match Fortran exactly."""
        params = read_fortran_truncation()
        Qlm = read_complex_spectral('sht_vec_qlm_input.bin')
        Slm = read_complex_spectral('sht_vec_slm_input.bin')
        Tlm = read_complex_spectral('sht_vec_tlm_input.bin')
        fortran_btc = read_spatial_field('sht_vec_btc_qst_output.bin')
        Plm, dPlm, _, _ = get_plm_arrays()

        brc, btc, bpc = qst_to_spat(
            Qlm, Slm, Tlm, Plm, dPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        py_arr = btc.numpy()
        fortran_arr = fortran_btc.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"btc (qst) differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )

    def test_qst_bpc_values(self):
        """Test bpc values match Fortran exactly."""
        params = read_fortran_truncation()
        Qlm = read_complex_spectral('sht_vec_qlm_input.bin')
        Slm = read_complex_spectral('sht_vec_slm_input.bin')
        Tlm = read_complex_spectral('sht_vec_tlm_input.bin')
        fortran_bpc = read_spatial_field('sht_vec_bpc_qst_output.bin')
        Plm, dPlm, _, _ = get_plm_arrays()

        brc, btc, bpc = qst_to_spat(
            Qlm, Slm, Tlm, Plm, dPlm,
            params['l_max'], params['m_max'], params['minc'],
            params['n_theta_max'], params['n_phi_max'], params['l_max']
        )

        py_arr = bpc.numpy()
        fortran_arr = fortran_bpc.numpy()

        if not np.allclose(py_arr, fortran_arr, rtol=SHT_RTOL, atol=SHT_ATOL):
            diff = np.abs(py_arr - fortran_arr)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            pytest.fail(
                f"bpc (qst) differs! Max diff={diff[max_idx]:.6e} at {max_idx}\n"
                f"  Python: {py_arr[max_idx]}\n"
                f"  Fortran: {fortran_arr[max_idx]}"
            )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
