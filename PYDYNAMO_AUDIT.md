# PyDynamo Implementation Audit

## Summary

All functions are now properly implemented in pydynamo. Tests import and call pydynamo functions with Fortran reference data.

## What EXISTS in pydynamo (properly tested)

| Module | Functions | Test File |
|--------|-----------|-----------|
| `blocking.py` | `get_standard_lm_blocking`, `get_lm_blocking`, `get_dLh`, `get_dPhi` | `test_phase1_foundation.py` |
| `config.py` | Config classes, `load_config`, `get_default_config` | `test_phase1_foundation.py` |
| `coriolis.py` | `compute_clm`, `compute_dtheta_operators`, `compute_pol_coriolis`, `compute_tor_coriolis` | `test_coriolis.py` |
| `dct.py` | `dct1`, `dct1_complex` | `test_dct.py` |
| `entropy.py` | `get_entropy_rhs_imp`, `get_entropy_rhs_exp` | `test_entropy_rhs.py` |
| `fft.py` | `fft_many`, `ifft_many` | `test_fft.py` |
| `horizontal.py` | `gauleg`, `get_horizontal_grid` | `test_phase1_foundation.py` |
| `legendre.py` | `plm_theta`, `compute_plm_arrays` | `test_legendre.py` |
| `matrices.py` | `compute_entropy_matrix`, `compute_toroidal_matrix`, `compute_poloidal_matrix`, `compute_magnetic_matrices` | `test_entropy_matrix.py`, `test_toroidal_matrix.py`, `test_poloidal_matrix.py`, `test_magnetic_matrix.py` |
| `momentum.py` | `get_tor_rhs_imp`, `get_pol_diffusion`, `get_pol_pressure`, `get_pol_buoyancy`, `get_pol_rhs_imp`, `get_pressure_rhs_imp`, `get_pol_rhs_exp`, `get_tor_rhs_exp` | `test_poloidal_rhs.py`, `test_toroidal_rhs.py`, `test_impl_rhs.py`, `test_momentum_exp.py` |
| `induction.py` | `get_db_rhs_imp`, `get_dj_rhs_imp`, `get_db_rhs_exp`, `get_dj_rhs_exp` | `test_induction.py` |
| `nonlinear.py` | `compute_vxb`, `compute_lorentz_force`, `compute_vs`, `compute_advection_curl` | `test_nonlinear.py` |
| `radial_der.py` | `get_dcheb`, `get_ddcheb`, `get_dddcheb`, `get_dr`, `get_ddr`, `get_dddr` | `test_radial_der.py` |
| `radial.py` | `cheb_grid`, `get_radial_grid`, `get_cheb_derivative_matrices` | `test_phase1_foundation.py`, `test_cheb_matrices.py` |
| `sht.py` | All SHT functions | `test_sht.py`, `test_sht_vector.py`, `test_spat_to_qst.py`, `test_torpol.py`, `test_curl.py` |
| `time_stepping.py` | `set_imex_rhs` | `test_rhs_assembly.py` |
| `solve.py` | `solve_linear`, `solve_entropy`, `solve_toroidal`, `solve_poloidal` | `test_linear_solve.py` |

## Still MISSING from pydynamo

No major functions are missing. All core components are implemented:
- Grid setup (radial, horizontal)
- Transforms (SHT, FFT, DCT)
- RHS computation (implicit and explicit)
- Matrix construction
- Linear solve

## Tests that verify Fortran dump consistency

All tests now call pydynamo functions and compare against Fortran reference data:
- `test_radial_derivatives.py` - Tests `dct1_complex`, `get_dr`, `get_ddr` against Fortran
- `test_induction.py` - Tests `get_db_rhs_imp`, `get_dj_rhs_imp`, `get_db_rhs_exp`, `get_dj_rhs_exp` against Fortran
- `test_momentum_exp.py` - Tests `get_pol_rhs_exp`, `get_tor_rhs_exp` against Fortran

## Completed Migration

The following functions were moved from inline test implementations to pydynamo modules:

1. `set_imex_rhs` -> `pydynamo/time_stepping.py`
2. `compute_clm` -> `pydynamo/coriolis.py`
3. `compute_dtheta_operators` -> `pydynamo/coriolis.py`
4. `compute_pol_coriolis` -> `pydynamo/coriolis.py`
5. `compute_tor_coriolis` -> `pydynamo/coriolis.py`
6. `compute_entropy_matrix` -> `pydynamo/matrices.py`
7. `compute_toroidal_matrix` -> `pydynamo/matrices.py`
8. `compute_poloidal_matrix` -> `pydynamo/matrices.py`
9. `compute_magnetic_matrices` -> `pydynamo/matrices.py`
10. `get_pressure_rhs_imp` -> `pydynamo/momentum.py`
11. `solve_linear`, `solve_entropy`, `solve_toroidal`, `solve_poloidal` -> `pydynamo/solve.py` (new)
12. `get_db_rhs_imp`, `get_dj_rhs_imp`, `get_db_rhs_exp`, `get_dj_rhs_exp` -> `pydynamo/induction.py` (new)
13. `get_pol_rhs_exp`, `get_tor_rhs_exp` -> `pydynamo/momentum.py`
