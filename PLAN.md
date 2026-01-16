# MagIC to PyTorch Porting Plan

## Overview
Port Boussinesq MHD dynamo simulation from Fortran to PyTorch, testing exact numerical equivalence at each step.

## Target Configuration
- Grid: n_r_max=33, l_max=16, m_max=16
- Physics: Ra=1e5, Ek=1e-3, Pr=1.0, Pm=5.0, radratio=0.35
- Build: no SHTNS, no OMP, no MPI, JW libraries

---

## Phase 1: Foundation - Grid and Constants

### 1.1 Physical Constants and Parameters
- Port `precision_mod.f90`, `constants.f90`
- Port `physical_parameters.f90` (Ra, Ek, Pr, Pm, etc.)
- **Test:** Compare all constants to Fortran values

### 1.2 Truncation Parameters
- Port `truncation.f90`
- Compute derived quantities: n_theta_max, n_phi_max, lm_max
- **Test:** Verify all truncation values match

### 1.3 Radial Grid Setup
- Port `radial_functions.f90` - Chebyshev collocation points
- Gauss-Lobatto points mapping to physical radius
- **Test:** Compare r(1:n_r_max) arrays exactly

### 1.4 Horizontal Grid Setup
- Port `horizontal_data.f90`
- Gauss-Legendre points (theta) via `gauleg()`
- Uniform phi grid
- Helper arrays: sinTheta, cosTheta, O_sin_theta
- **Test:** Compare theta, phi, sin/cos arrays

### 1.5 LM Indexing
- Port `blocking.f90` - lm2l, lm2m mappings
- Single-process version (no MPI decomposition)
- **Test:** Verify lm index arrays

---

## Phase 2: Spectral Transforms

### 2.1 Chebyshev Transforms (Radial)
- Port `chebyshev.f90` - `type_cheb_odd` class
- DCT-I variant (`costf_odd`)
- **Test:** Round-trip transform on test data

### 2.2 Chebyshev Derivative Matrices
- Port derivative matrix construction (drMat, d2rMat, d3rMat)
- **Test:** Compare derivative matrices element-by-element

### 2.3 Legendre Polynomials
- Port `plm_theta.f90` - Associated Legendre functions
- Compute Plm(lm_max, n_theta_max/2)
- **Test:** Compare Plm arrays exactly

### 2.4 Native Spherical Harmonic Transform (Forward)
- Port `sht_native.f90` - `native_spat_to_sph`
- Physical (theta, phi) → Spectral (l, m)
- **Test:** Transform test pattern, compare coefficients

### 2.5 Native Spherical Harmonic Transform (Inverse)
- Port `native_sph_to_spat`
- Spectral (l, m) → Physical (theta, phi)
- **Test:** Round-trip transform, verify reconstruction

### 2.6 Vector Spherical Harmonic Transforms
- Port `native_sphtor_to_spat` (poloidal/toroidal → physical)
- Port `native_sph_to_grad_spat` (gradients)
- **Test:** Compare vector field reconstructions

---

## Phase 3: Radial Operators

### 3.1 Radial Derivatives
- Port `radial_der.f90` - get_dr, get_ddr, etc.
- Apply derivative matrices to spectral data
- **Test:** Differentiate known functions, compare

### 3.2 Radial Integration
- Port integration operators for pressure solve
- **Test:** Integrate and verify against known solutions

---

## Phase 4: Field Initialization

### 4.1 Field Data Structures
- Port `fields.f90` - w, z, s, b, aj arrays
- Complex arrays of shape (lm_max, n_r_max)
- **Test:** Verify array shapes and dtypes

### 4.2 Temperature/Entropy Initialization
- Port `init_fields.f90` - init_s1=0404 mode
- **Test:** Compare initial s_LMloc exactly

### 4.3 Magnetic Field Initialization
- Port init_b1=3 mode (dipole + perturbation)
- **Test:** Compare initial b_LMloc, aj_LMloc exactly

### 4.4 Velocity Initialization
- Initialize w, z (typically zero or from restart)
- **Test:** Verify initial state

---

## Phase 5: Physical Space Operations

### 5.1 LM to Physical Transform
- Port `lm2phy` - transform all fields to grid space
- Compute vr, vt, vp, Br, Bt, Bp, s
- **Test:** Compare physical space arrays at t=0

### 5.2 Curl Operations
- Compute curl(v), curl(B) in physical space
- **Test:** Compare curl components

### 5.3 Nonlinear Products
- Port `get_nl.f90` - compute products:
  - v × (curl v) for advection
  - (curl B) × B for Lorentz force
  - v · grad(s) for heat advection
- **Test:** Compare nonlinear term arrays

### 5.4 Physical to LM Transform
- Port `phy2lm` - transform RHS back to spectral
- **Test:** Compare spectral RHS arrays

---

## Phase 6: Linear Solvers

### 6.1 Matrix Assembly - Velocity
- Port `updateWP_mod.f90` - coupled w-p system
- Boundary condition incorporation
- **Test:** Compare assembled matrices

### 6.2 Matrix Assembly - Toroidal Velocity
- Port `updateZ_mod.f90`
- **Test:** Compare matrices

### 6.3 Matrix Assembly - Magnetic Field
- Port `updateB_mod.f90` - poloidal and toroidal
- **Test:** Compare matrices

### 6.4 Matrix Assembly - Temperature
- Port `updateS_mod.f90`
- **Test:** Compare matrices

### 6.5 LU Factorization and Solve
- Port `algebra.f90` solver interface
- Use torch.linalg.solve or scipy.linalg
- **Test:** Solve test systems, compare solutions

---

## Phase 7: Time Integration

### 7.1 Time Scheme Setup
- Port `multistep_schemes.f90` - CNAB2 scheme
- Coefficients for implicit/explicit parts
- **Test:** Verify scheme coefficients

### 7.2 Single Timestep
- Port `step_time.f90` - one full timestep
- Chain all operations: transform → NL → solve → update
- **Test:** Compare all fields after 1 timestep exactly

### 7.3 Timestep Control
- Port CFL/Alfvén timestep selection
- **Test:** Compare computed dt

---

## Phase 8: Validation

### 8.1 Multi-step Validation
- Run 10 timesteps, compare field evolution
- **Test:** Exact match at each step

### 8.2 Energy Diagnostics
- Port kinetic/magnetic energy computation
- Compare time series

### 8.3 Benchmark Comparison
- Run full 1000 timesteps
- Compare to published dynamo benchmark results

---

## Testing Strategy

For each component:
1. Add Fortran debug output (write arrays to binary files)
2. Load in Python and compare with PyTorch implementation
3. Use `torch.allclose()` with rtol=0, atol=0 for exact match
4. If mismatch, bisect to find exact line of divergence
5. Document findings in development.md

## File Structure

```
src/pydynamo/
├── constants.py       # Physical constants, parameters
├── truncation.py      # Grid truncation
├── radial.py          # Radial grid and Chebyshev
├── horizontal.py      # Theta/phi grid, Legendre
├── blocking.py        # LM indexing
├── transforms.py      # SH and Chebyshev transforms
├── fields.py          # Field arrays
├── init.py            # Field initialization
├── nonlinear.py       # Physical space operations
├── matrices.py        # Linear system assembly
├── solvers.py         # Linear algebra
├── timestep.py        # Time integration
└── io.py              # File I/O for comparison

tests/
├── test_constants.py
├── test_radial.py
├── test_transforms.py
├── test_init.py
├── test_nonlinear.py
├── test_solvers.py
└── test_timestep.py
```

## Priority Order

Start with the foundation and work up:
1. **Phase 1** - Get grids matching (no physics yet)
2. **Phase 2** - Get transforms working (key building block)
3. **Phase 4** - Get initial conditions matching
4. **Phase 5** - Get single RHS evaluation matching
5. **Phase 6** - Get linear solves matching
6. **Phase 7** - Get single timestep matching
7. **Phase 8** - Full validation

Each phase must have exact numerical agreement before proceeding.
