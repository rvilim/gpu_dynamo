"""Tests for Phase 1: Foundation - Grid and Constants.

These tests verify exact numerical equivalence with Fortran.
"""

import pytest
import torch
import math

from pydynamo import get_default_config, constants
from pydynamo.radial import cheb_grid, get_radial_grid, get_cheb_derivative_matrices
from pydynamo.horizontal import gauleg, get_horizontal_grid
from pydynamo.blocking import get_lm_blocking, get_dLh, get_dPhi


class TestConstants:
    """Test mathematical constants match Fortran exactly."""

    def test_pi(self):
        # Fortran: pi = 4.0_cp * atan(1.0_cp)
        expected = 4.0 * math.atan(1.0)
        assert constants.pi == expected

    def test_sq4pi(self):
        expected = math.sqrt(4.0 * constants.pi)
        assert constants.sq4pi == expected

    def test_osq4pi(self):
        expected = 1.0 / constants.sq4pi
        assert constants.osq4pi == expected

    def test_third(self):
        expected = 1.0 / 3.0
        assert constants.third == expected

    def test_ci(self):
        assert constants.ci == complex(0.0, 1.0)

    def test_trig_constants(self):
        assert constants.sin60 == 0.5 * math.sqrt(3.0)
        assert abs(constants.sin36 - math.sin(36.0 * math.pi / 180.0)) < 1e-15
        assert abs(constants.cos36 - math.cos(36.0 * math.pi / 180.0)) < 1e-15


class TestConfig:
    """Test configuration loading and derived quantities."""

    def test_load_default_config(self):
        cfg = get_default_config()
        assert cfg.grid.n_r_max == 33
        assert cfg.grid.l_max == 16
        assert cfg.grid.m_max == 16
        assert cfg.physics.ra == 1.0e5
        assert cfg.physics.radratio == 0.35

    def test_derived_quantities(self):
        cfg = get_default_config()
        # n_theta_max = (30 * l_max) / nalias -> prime decomp -> n_phi_tot / 2
        assert cfg.grid.n_theta_max == 24
        assert cfg.grid.n_phi_tot == 48
        assert cfg.grid.n_phi_max == 48
        # lm_max = sum(l_max - m + 1) for m = 0 to m_max
        assert cfg.grid.lm_max == 153


class TestRadialGrid:
    """Test radial grid (Chebyshev-Gauss-Lobatto points)."""

    def test_cheb_grid_basic(self):
        """Test Chebyshev grid for simple case."""
        x, y = cheb_grid(0.0, 1.0, 4)
        assert x.shape == (5,)
        assert y.shape == (5,)
        # y should be cos(k*pi/4) for k=0..4
        assert torch.allclose(y[0], torch.tensor(1.0, dtype=torch.float64))
        assert torch.allclose(y[-1], torch.tensor(-1.0, dtype=torch.float64))
        # x[0] should be outer boundary, x[-1] inner
        assert torch.allclose(x[0], torch.tensor(1.0, dtype=torch.float64))
        assert torch.allclose(x[-1], torch.tensor(0.0, dtype=torch.float64))

    def test_cheb_grid_ordering(self):
        """Verify ordering: x[0]=b (outer), x[-1]=a (inner)."""
        x, y = cheb_grid(0.5, 2.0, 10)
        assert x[0] > x[-1]  # Outer > Inner
        assert y[0] > y[-1]  # 1 > -1

    def test_radial_grid_dimensions(self):
        """Test radial grid has correct dimensions."""
        cfg = get_default_config()
        grid = get_radial_grid(cfg)
        n_r_max = cfg.grid.n_r_max
        assert grid['r'].shape == (n_r_max,)
        assert grid['or1'].shape == (n_r_max,)
        assert grid['x_cheb'].shape == (n_r_max,)

    def test_radial_grid_boundaries(self):
        """Test radial boundaries are correct."""
        cfg = get_default_config()
        grid = get_radial_grid(cfg)
        r_icb = grid['r_icb']
        r_cmb = grid['r_cmb']
        # Shell thickness should be 1
        assert abs((r_cmb - r_icb) - 1.0) < 1e-14
        # Ratio should match config
        assert abs(r_icb / r_cmb - cfg.physics.radratio) < 1e-14
        # r[0] = r_cmb (outer), r[-1] = r_icb (inner)
        assert torch.allclose(grid['r'][0], torch.tensor(r_cmb, dtype=torch.float64))
        assert torch.allclose(grid['r'][-1], torch.tensor(r_icb, dtype=torch.float64))

    def test_inverse_radii(self):
        """Test 1/r arrays are correct."""
        cfg = get_default_config()
        grid = get_radial_grid(cfg)
        r = grid['r']
        assert torch.allclose(grid['or1'], 1.0 / r)
        assert torch.allclose(grid['or2'], 1.0 / r**2)
        assert torch.allclose(grid['or3'], 1.0 / r**3)
        assert torch.allclose(grid['or4'], 1.0 / r**4)


class TestChebyshevDerivatives:
    """Test Chebyshev derivative matrices."""

    def test_derivative_matrices_shape(self):
        cfg = get_default_config()
        grid = get_radial_grid(cfg)
        n_r_max = cfg.grid.n_r_max
        mats = get_cheb_derivative_matrices(n_r_max, grid['x_cheb'], grid['drx'])
        assert mats['rMat'].shape == (n_r_max, n_r_max)
        assert mats['drMat'].shape == (n_r_max, n_r_max)
        assert mats['d2rMat'].shape == (n_r_max, n_r_max)
        assert mats['d3rMat'].shape == (n_r_max, n_r_max)

    def test_chebyshev_T0_T1(self):
        """Test T_0 = 1 and T_1 = x."""
        cfg = get_default_config()
        grid = get_radial_grid(cfg)
        n_r_max = cfg.grid.n_r_max
        mats = get_cheb_derivative_matrices(n_r_max, grid['x_cheb'], grid['drx'])
        # T_0(x) = 1 for all x
        assert torch.allclose(mats['rMat'][:, 0], torch.ones(n_r_max, dtype=torch.float64))
        # T_1(x) = x
        assert torch.allclose(mats['rMat'][:, 1], grid['x_cheb'])


class TestHorizontalGrid:
    """Test horizontal grid (Gauss-Legendre theta, uniform phi)."""

    def test_gauleg_basic(self):
        """Test Gauss-Legendre points are symmetric."""
        theta, gauss = gauleg(-1.0, 1.0, 8)
        assert theta.shape == (8,)
        assert gauss.shape == (8,)
        # Weights should be positive
        assert (gauss > 0).all()
        # Sum of weights should equal integral of 1 over [-1,1] = 2
        assert abs(gauss.sum().item() - 2.0) < 1e-12

    def test_gauleg_symmetry(self):
        """Test weights are symmetric."""
        theta, gauss = gauleg(-1.0, 1.0, 10)
        # Weights should be symmetric: w[i] = w[n-1-i]
        for i in range(5):
            assert abs(gauss[i] - gauss[9 - i]) < 1e-14

    def test_horizontal_grid_dimensions(self):
        """Test horizontal grid dimensions."""
        cfg = get_default_config()
        hgrid = get_horizontal_grid(cfg)
        assert hgrid['theta'].shape == (cfg.grid.n_theta_max,)
        assert hgrid['phi'].shape == (cfg.grid.n_phi_max,)
        assert hgrid['sinTheta'].shape == (cfg.grid.n_theta_max,)

    def test_phi_grid_uniform(self):
        """Test phi grid is uniformly spaced."""
        cfg = get_default_config()
        hgrid = get_horizontal_grid(cfg)
        phi = hgrid['phi']
        # First point should be 0
        assert phi[0] == 0.0
        # Spacing should be uniform
        dphi = phi[1] - phi[0]
        for i in range(1, len(phi)):
            assert abs((phi[i] - phi[i-1]) - dphi) < 1e-14

    def test_sin_cos_consistency(self):
        """Test sin/cos arrays are consistent with theta."""
        cfg = get_default_config()
        hgrid = get_horizontal_grid(cfg)
        theta = hgrid['theta']
        sin_th = hgrid['sinTheta']
        cos_th = hgrid['cosTheta']
        # sin^2 + cos^2 = 1
        for i in range(cfg.grid.n_theta_max):
            assert abs(sin_th[i]**2 + cos_th[i]**2 - 1.0) < 1e-14


class TestLMBlocking:
    """Test LM indexing."""

    def test_lm_max_count(self):
        """Test total LM count is correct."""
        cfg = get_default_config()
        blocking = get_lm_blocking(cfg)
        assert blocking['lm_max'] == cfg.grid.lm_max

    def test_lm_mapping_coverage(self):
        """Test all valid (l,m) pairs are covered exactly once."""
        cfg = get_default_config()
        blocking = get_lm_blocking(cfg)
        lm2 = blocking['lm2']
        lm2l = blocking['lm2l']
        lm2m = blocking['lm2m']

        # Count coverage
        covered = set()
        for lm in range(blocking['lm_max']):
            l = lm2l[lm].item()
            m = lm2m[lm].item()
            assert (l, m) not in covered, f"Duplicate (l,m) = ({l}, {m})"
            covered.add((l, m))
            # Verify inverse mapping
            assert lm2[l, m] == lm

        # Verify all valid pairs are covered
        for m in range(0, cfg.grid.m_max + 1, cfg.grid.minc):
            for l in range(m, cfg.grid.l_max + 1):
                assert (l, m) in covered, f"Missing (l,m) = ({l}, {m})"

    def test_dLh_values(self):
        """Test dLh = l*(l+1)."""
        cfg = get_default_config()
        blocking = get_lm_blocking(cfg)
        dLh = get_dLh(cfg.grid.l_max, blocking['lm2l'])
        for lm in range(blocking['lm_max']):
            l = blocking['lm2l'][lm].item()
            expected = l * (l + 1)
            assert dLh[lm] == expected

    def test_dPhi_values(self):
        """Test dPhi = i*m."""
        cfg = get_default_config()
        blocking = get_lm_blocking(cfg)
        dPhi = get_dPhi(blocking['lm2m'])
        for lm in range(blocking['lm_max']):
            m = blocking['lm2m'][lm].item()
            expected = complex(0.0, float(m))
            assert dPhi[lm] == expected


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
