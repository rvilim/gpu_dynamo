# Development Log

## Project Setup - Initial

- Created Python virtual environment (.venv)
- Set up pyproject.toml with dependencies:
  - torch>=2.0
  - numpy
  - scipy
  - pytest
- Created src/pydynamo package structure
- Installed package in editable mode

### Verified versions:
- torch 2.9.1+cu128
- numpy 2.4.1
- scipy 1.17.0

---

## Phase 1: Foundation - Grid and Constants

### 1.1 Physical Constants (`constants.py`)
Ported from `precision_mod.f90` and `constants.f90`:
- Using `torch.float64` (double precision) to match Fortran `real64`
- Mathematical constants: `pi = 4 * atan(1)`, `sq4pi`, `osq4pi`
- Numeric constants: `one`, `two`, `three`, `four`, `half`, `third`
- Complex constants: `zero`, `ci` (imaginary unit)
- Trig constants: `sin36`, `cos36`, `sin60`, `sin72`, `cos72`

### 1.2 Configuration System (`config.py`)
- YAML-based configuration mirroring Fortran `input.nml`
- Dataclasses for type safety: `GridConfig`, `PhysicsConfig`, etc.
- Derived quantities computed in `__post_init__`:
  - `n_theta_max = n_phi_tot / 2` (after prime decomposition)
  - `n_phi_tot = prime_decomposition(2 * (30 * l_max) / nalias)`
  - `lm_max = sum(l_max - m + 1)` for valid m values

**Key Fortran source**: `truncation.f90:66-72`

### 1.3 Radial Grid (`radial.py`)
Ported from `chebyshev.f90` and `chebyshev_polynoms.f90`:

**Chebyshev-Gauss-Lobatto points**:
```
y_k = cos(π * k / n)  for k = 0, ..., n
x_k = (b-a)/2 * y_k + (a+b)/2  (linear mapping to [a,b])
```

**Radial boundaries** (Boussinesq shell):
- Shell thickness = 1 (normalization)
- `r_cmb = 1 / (1 - radratio)`, `r_icb = r_cmb - 1`
- For `radratio = 0.35`: `r_cmb ≈ 1.538`, `r_icb ≈ 0.538`

**Ordering**: `r[0] = r_cmb` (outer), `r[-1] = r_icb` (inner)

**Chebyshev derivative matrices**:
- `rMat[:, n]` = T_n(x) at all grid points
- `drMat`, `d2rMat`, `d3rMat` = 1st, 2nd, 3rd derivatives
- Built via recursion: `T_n = 2*x*T_{n-1} - T_{n-2}`
- Linear mapping: `drx = 2/(r_cmb - r_icb)`, `ddrx = 0`

**Key Fortran source**: `chebyshev_polynoms.f90:cheb_grid`, `chebyshev.f90:get_der_mat`

### 1.4 Horizontal Grid (`horizontal.py`)
Ported from `horizontal.f90`:

**Gauss-Legendre quadrature** (`gauleg`):
- Newton iteration to find zeros of P_n(cos θ)
- Uses Legendre recurrence: `P_n = ((2n-1)*z*P_{n-1} - (n-1)*P_{n-2}) / n`
- Symmetric weights: `w_i = 2*Δ / ((1-z²)*pp²)`
- Weights sum to 2 (integral of 1 over [-1,1])

**Phi grid**: Uniform spacing `φ_k = 2π * (k-1) / (n_phi_max * minc)`

**Helper arrays**:
- `sinTheta`, `cosTheta` - symmetric about equator
- `O_sin_theta = 1/sin(θ)`, `O_sin_theta_E2 = 1/sin²(θ)`
- `cosn_theta_E2 = cos(θ)/sin²(θ)` - changes sign in SH

**Key Fortran source**: `horizontal.f90:gauleg`, `horizontal.f90:horizontal`

### 1.5 LM Indexing (`blocking.py`)
Ported from `blocking.f90`:

**Standard ordering**: Loop over m first, then l within each m
```
lm = 0
for m in 0, minc, 2*minc, ..., m_max:
    for l in m, m+1, ..., l_max:
        lm2[l,m] = lm
        lm2l[lm] = l
        lm2m[lm] = m
        lm += 1
```

**Adjacency mappings**:
- `lm2lmS[lm]` = index for (l-1, m) or dummy if l=m
- `lm2lmA[lm]` = index for (l+1, m) or -1 if l=l_max

**Derived arrays**:
- `dLh[lm] = l*(l+1)` - horizontal Laplacian factor
- `dPhi[lm] = i*m` - phi derivative factor (complex)

**Key Fortran source**: `blocking.f90:get_standard_lm_blocking`

### Test Results
All 24 Phase 1 tests passing:
- 6 constants tests
- 2 config tests
- 5 radial grid tests
- 2 Chebyshev derivative tests
- 5 horizontal grid tests
- 4 LM blocking tests

---

## Phase 1: Fortran Comparison

### Methodology
Created `magic/src/debug_output.f90` module to dump Phase 1 arrays from Fortran to binary files:
- `truncation.bin`: Grid truncation parameters (n_r_max, n_theta_max, l_max, etc.)
- `radial.bin`: Radial grid (r, or1, or2, r_cmb, r_icb)
- `theta.bin`: Theta arrays (theta_ord, gauss, sinTheta, cosTheta, etc.)
- `phi.bin`: Phi grid
- `blocking.bin`: LM mappings (lm2l, lm2m, lm2lmS, lm2lmA)
- `horizontal_ops.bin`: Spectral operators (dLh, dPhi)

Modified `magic.f90` to call `dump_phase1_arrays()` after `preCalc()` initialization.

**Binary format**: Big-endian (Fortran default with `-fconvert=big-endian`), stream access.

### Issues Found and Fixed

**1. Theta Scrambling (l_scramble_theta)**

The native SHT (`sht_native.f90`) sets `l_scramble_theta = .true.`, which interleaves northern and southern hemisphere theta points:
- Indices 0, 2, 4, ... = northern hemisphere (pole to equator)
- Indices 1, 3, 5, ... = southern hemisphere (pole to equator)

Python initially used non-scrambled ordering (hemisphere blocks). Fixed in `horizontal.py` to match scrambled ordering.

**2. Gauss Weights Ordering**

In scrambled mode, gauss weights are reordered from the raw `gauleg` output:
```python
gauss[2*n] = gauss_weights[n]  # north weight
gauss[2*n+1] = gauss_weights[n_theta_max - n - 1]  # south weight
```

### Numerical Precision

Arrays match within machine epsilon (~2.2e-16) for float64:
- `theta`: max diff 1.1e-15 (from different acos implementations)
- `gauss`: max diff 8.0e-16
- `sinTheta`: max diff 1.1e-15
- `cosTheta`: max diff 2.2e-16

These tiny differences are unavoidable due to different sin/cos/acos implementations between Fortran intrinsics and Python's math library. Tests use `atol=10*eps` tolerance.

### Test Results - Fortran Comparison
All 12 comparison tests passing:
- Truncation parameters: exact match
- Radial grid and boundaries: exact match
- Theta, gauss, sin/cos arrays: within machine epsilon
- Phi grid: exact match
- LM blocking arrays: exact match
- dLh operator: exact match

**Total: 36 tests passing (24 foundation + 12 Fortran comparison)**

---

## Phase 2: Spectral Transforms

### 2.1 FFT (Phi Direction)

**Fortran source**: `fft.f90` using FFT99 algorithm (Temperton)

**Implementation**: `src/pydynamo/fft.py`
- `fft_many()`: Forward FFT using `torch.fft.rfft` with `norm="forward"` (1/n scaling)
- `ifft_many()`: Inverse FFT using `torch.fft.irfft` with `norm="forward"` (no scaling in inverse)

**Key insight**: Fortran FFT99 has 1/n normalization in forward direction only.
- `torch.fft.rfft(norm="forward")` matches this exactly

**Test methodology**:
- Created test signal in Fortran with mixed sinusoidal patterns
- Dumped input/output for both forward and inverse transforms
- Compared Python output against Fortran output (one-way, not round-trip)

**Results**:
- Forward FFT: exact match within machine epsilon
- Inverse FFT: exact match within machine epsilon
- All 4 FFT tests passing

### 2.2 Legendre Polynomials (Plm)

**Fortran source**: `plms_theta.f90`, `shtransforms.f90`

**Implementation**: `src/pydynamo/legendre.py`
- `plm_theta()`: Computes P_l^m and sin(θ)*d/dθ P_l^m at a single θ value
- `compute_plm_arrays()`: Builds full Plm, dPlm, wPlm, wdPlm matrices

**Key details**:
- Normalization: norm=2 (fully normalized) with factor 1/sqrt(4π)
- Storage: lm indexed with m first, then l within each m block
- Only northern hemisphere θ values (n_theta_max/2) - exploits N/S symmetry
- wPlm = 2π * gauss_weight * Plm (for inverse transform)

**Recurrence relations**:
1. Starting value: P_m^m computed from (2m-1)!! / (2m)!!
2. Recursion: P_l^m from P_{l-1}^m and P_{l-2}^m
3. Derivative: sin(θ)*dP_l^m/dθ from P_{l+1}^m and P_{l-1}^m

**Important**: Fortran `shtransforms.f90:initialize_transforms` calls `gauleg()` directly
and uses the raw (non-scrambled) θ and weight values for Plm computation.

**Numerical precision**:
- Max absolute diff: ~2e-14 (for larger l,m values)
- Mean absolute diff: ~2.6e-16 (essentially machine precision)
- All values within 100*eps tolerance

The slightly larger differences vs Phase 1 arrays (~10x) are expected because
the recurrence relations accumulate more floating-point rounding errors.
Tests use `atol=100*eps` tolerance.

**Results**:
- All 8 Legendre tests passing (shape and values for Plm, dPlm, wPlm, wdPlm)

**Total: 48 tests passing (36 Phase 1 + 4 FFT + 8 Legendre)**

---

### 2.3 DCT (Radial Direction)

**Fortran source**: `cosine_transform_odd.f90`, `chebyshev.f90`

**Implementation**: `src/pydynamo/dct.py`
- `dct1()`: Type-I DCT using FFT with symmetric extension
- `dct1_complex()`: Complex DCT (applies DCT-I to real and imaginary parts separately)

**Key details**:
- Type-I DCT is self-inverse (same transform for forward and inverse)
- Used for Chebyshev expansions on radial grid
- Grid has n_r_max points (indices 0 to N where N = n_r_max - 1)

**FFT-based implementation**:
The Type-I DCT of n points can be computed via FFT using symmetric extension:
1. Form symmetric sequence of length 2*N: `y = [x[0], x[1], ..., x[N], x[N-1], ..., x[1]]`
2. Compute FFT(y) - result is real due to symmetry
3. Take first n elements

**Fortran normalization**:
- `fac_norm = 1/sqrt(8*N)` where N = n_r_max - 1
- Effective factor after processing: `2*fac_norm = 1/sqrt(2*N)`
- This makes the transform orthonormal (self-inverse)

**Results**:
- All 4 DCT tests passing (real shape, real values, complex shape, complex values)

**Total: 52 tests passing (36 Phase 1 + 4 FFT + 8 Legendre + 4 DCT)**

---

### Phase 2 Summary

Completed transform components:
1. **FFT** (phi direction): Forward/inverse using `torch.fft.rfft/irfft` with `norm="forward"`
2. **Legendre Polynomials**: Plm, dPlm, wPlm, wdPlm arrays via recurrence relations
3. **DCT** (radial direction): Type-I DCT using FFT with symmetric extension

All components tested one-way against Fortran reference data with machine precision tolerance.

---

### 2.4-2.5 Scalar Spherical Harmonic Transforms

**Fortran source**: `shtransforms.f90:native_sph_to_spat`, `native_spat_to_sph`

**Implementation**: `src/pydynamo/sht.py`

**Forward transform (spectral → spatial)**:
1. Loop over m values (mc = 0 to n_m_max-1)
2. Compute lmS - stopping index adjusted for lcut
3. Loop over theta pairs (scrambled: nThetaN=0,2,4,..., nThetaS=1,3,5,...)
4. Legendre sum with equatorial symmetry separation:
   - sES = sum over even (l-m) parity: Slm[lm] * Plm[lm, nThetaNHS]
   - sEA = sum over odd (l-m) parity: Slm[lm+1] * Plm[lm+1, nThetaNHS]
5. Combine: tmp[nThetaN] = sES + sEA, tmp[nThetaS] = sES - sEA
6. Inverse FFT to physical space

**Inverse transform (spatial → spectral)**:
1. Forward FFT to Fourier space
2. Separate into symmetric/antisymmetric parts (f1ES, f1EA)
3. Legendre transform with weighted wPlm

**Key arrays**:
- `lStart[mc]`, `lStop[mc]`: Start/stop indices for m-block in lm array
- Plm has shape (lm_max, n_theta_max/2) - northern hemisphere only
- Uses theta scrambling: even indices = north, odd indices = south

**Equatorial symmetry**:
The parity of (l-m) determines equatorial symmetry:
- (l-m) even → symmetric (ES): same value at north and south
- (l-m) odd → antisymmetric (EA): opposite sign at north and south

**Results**:
- All 4 SHT tests passing (forward shape, forward values, inverse shape, inverse values)
- Tolerance: 100*eps (same as Legendre)

**Total: 56 tests passing (52 Phase 1+2.1-2.3 + 4 SHT)**

---

### 2.6 Vector Spherical Harmonic Transforms

**Fortran source**: `shtransforms.f90:native_sphtor_to_spat`, `native_qst_to_spat`

**Implementation**: `src/pydynamo/sht.py` - added `sphtor_to_spat()` and `qst_to_spat()`

**Key algorithm**:
1. Combine S and T into helical basis: bhG = S - i*T, bhC = S + i*T
2. Compute modified Plm: PlmG = dPlm - m*Plm, PlmC = dPlm + m*Plm
3. Loop over l pairs with equatorial symmetry:
   - bhN1 = sum(bhG * PlmG), bhN2 = sum(bhC * PlmC) (north)
   - bhS1 = sum(-bhG * PlmC), bhS2 = sum(-bhC * PlmG) (south, sign flips)
4. Combine with half factor:
   - tmpt = (bhN1M + bhN2M) for theta component
   - tmpp = -ci * (bhN1M - bhN2M) for phi component
5. Inverse FFT to physical space

**QST transform**:
Extends sphtor_to_spat with radial component using scalar SH transform of Qlm.

**Results**:
- All 6 vector SHT tests passing (sphtor: btc shape, btc values, bpc values; qst: brc, btc, bpc values)
- Tolerance: 100*eps (same as scalar SHT)

**Total: 62 tests passing**

---

### Phase 2 Summary

All spectral transform components completed and tested:
1. **FFT** (phi direction): 4 tests
2. **Legendre Polynomials** (Plm, dPlm, wPlm, wdPlm): 8 tests
3. **DCT** (radial direction): 4 tests
4. **Scalar SHT** (spectral ↔ spatial): 4 tests
5. **Vector SHT** (sphtor_to_spat, qst_to_spat): 6 tests

All components tested one-way against Fortran reference data with machine precision tolerance.

---

## Phase 3: Time Integration & Physics

### 3.1 Radial Derivatives

**Fortran source**: `radial_derivatives.f90`, `chebyshev.f90`

**Implementation**: `src/pydynamo/radial_der.py`

**Algorithm**:
The Chebyshev spectral method for radial derivatives:
1. Transform to Chebyshev space using DCT-I
2. Apply Chebyshev derivative recurrence (get_dcheb)
3. Transform back to physical space using DCT-I (self-inverse)
4. Apply coordinate mapping factor drx

**Chebyshev derivative recurrence**:
```
df[n-1] = df[n+1] + 2*(n-1) * f[n]    for n = n_cheb_max-2 down to 1
df[n_cheb_max-1] = (n_cheb_max-1) * f[n_cheb_max]  (when n_r_max == n_cheb_max)
```

**Mapping factors** (linear mapping for Boussinesq shell):
- `drx = 2/(r_cmb - r_icb)` (constant)
- `ddrx = 0` (no second-order correction for linear mapping)
- `dddrx = 0` (no third-order correction)

**Key functions**:
- `get_dcheb(f, n_cheb_max)` - Chebyshev derivative recurrence on coefficients
- `get_dr(f, drx)` - First radial derivative with full transform chain
- `get_ddr(f, drx, ddrx)` - First and second derivatives
- `get_dddr(f, drx, ddrx, dddrx)` - First, second, and third derivatives

**Important debugging discovery**:
The Fortran `get_dr` function uses a module-level work array sized `(lm_max, n_r_max)`.
When passing a smaller `n_f_max` to `costf1`, there's a stride mismatch because the
array is declared as `f(n_f_max, n_r_max)` but the actual memory layout is for the
larger work array. The test data must use arrays with `n_f_max = lm_max` to match
the stride expected by Fortran's column-major layout.

**Error accumulation**:
Each derivative order accumulates more floating-point error from the Chebyshev recurrence:
- 1st derivative: ~1e-11 absolute error
- 2nd derivative: ~1e-8 absolute error (100x more)
- 3rd derivative: ~1e-5 absolute error (100x more again)

This is expected behavior - the recurrence amplifies errors at each stage.

**TODO: Exact derivative matrices**
For exact numerical equivalence, consider using precomputed derivative matrices instead of
the DCT-based approach. Fortran computes `drMat`, `d2rMat`, `d3rMat` (n_r_max × n_r_max)
at initialization in `chebyshev.f90:get_der_mat`. Using matrix multiplication `df = f @ drMat.T`
would:
- Eliminate DCT rounding differences that get amplified through the recurrence
- Potentially improve GPU performance (matrix multiply is highly optimized)
- Simplify the code

**Tolerances used**:
- 1st derivative: atol=1e-11, rtol=1000*eps
- 2nd derivative: atol=1e-8, rtol=10000*eps
- 3rd derivative: atol=1e-5, rtol=100000*eps

**Results**:
- All 6 radial derivative tests passing (dr shape/values, ddr shape/values, dddr shape/values)

**Total: 68 tests passing (62 Phase 1+2 + 6 Phase 3.1)**

---

### 3.2 Toroidal/Poloidal to Physical Velocity

**Fortran source**: `sht_native.f90:torpol_to_spat`

**Implementation**: `src/pydynamo/sht.py:torpol_to_spat`

**Algorithm**:
The velocity field is decomposed into toroidal and poloidal potentials (W, Z).
To convert to physical velocity components (vr, vθ, vφ):

1. Compute Q(lm) = dLh(lm) * W(lm) for l <= lcut, else 0
   - dLh[lm] = -l*(l+1) is the horizontal Laplacian factor
2. Call qst_to_spat(Q, dW, Z) → (vr, vt, vp)
   - dW is the radial derivative of W
   - Z is the toroidal potential

**Physical interpretation**:
- Q (radial component): l*(l+1) * W / r² scaled by spherical harmonic
- S = dW (spheroidal): controls angular components from poloidal potential
- T = Z (toroidal): controls angular components from toroidal potential

**Results**:
- All 4 torpol tests passing (vrc shape, vrc values, vtc values, vpc values)
- Tolerance: 100*eps (same as qst_to_spat from Phase 2)

**Total: 72 tests passing (68 Phase 1-3.1 + 4 Phase 3.2)**

---

### 3.3 Physical Velocity to Spectral (Inverse Vector Transform)

**Fortran source**: `shtransforms.f90:native_spat_to_sph_tor`, `sht_native.f90:spat_to_qst`

**Implementation**: `src/pydynamo/sht.py:spat_to_sphertor`, `spat_to_qst`

**Algorithm for `spat_to_sphertor` (vt, vp → S, T)**:
1. Forward FFT on vt and vp (NOTE: Fortran swaps: vp→f1TM, vt→f2TM)
2. Multiply by 1/sin²(θ) factor
3. Unscramble into equatorially symmetric (ES) and antisymmetric (EA) parts
4. Legendre integration with weighted polynomials:
   ```
   f1LM[lm] = -ci*dm * f1ES * wPlm + f2EA * wdPlm  (for even parity)
   f1LM[lm+1] = -ci*dm * f1EA * wPlm + f2ES * wdPlm  (for odd parity)
   f2LM[lm] = -f1EA * wdPlm - ci*dm * f2ES * wPlm  (for even parity)
   f2LM[lm+1] = -f1ES * wdPlm - ci*dm * f2EA * wPlm  (for odd parity)
   ```
5. Divide by l*(l+1) at the end (except for lm=0)

**`spat_to_qst` (vr, vt, vp → Q, S, T)**:
Simply calls:
1. `spat_to_sph(vr)` → qLM (scalar inverse transform)
2. `spat_to_sphertor(vt, vp)` → sLM, tLM (vector inverse transform)

**Key insight**:
The Fortran code swaps vt and vp when creating f1TM and f2TM. This is noted in
the Fortran source code itself: "Not sure why there is a crossing between f2TM
and f1TM here". This swap is essential for getting correct results and matches
the duality between the forward and inverse transforms.

**Results**:
- All 5 inverse transform tests passing:
  - spat_to_qst: qLM, sLM, tLM values
  - spat_to_sphertor: fLM, gLM values
- Tolerance: 100*eps (same as forward transforms)

**Total: 77 tests passing (72 Phase 1-3.2 + 5 Phase 3.3)**

---

### 3.4 Curl Operations

**Fortran source**: `sht_native.f90:pol_to_curlr_spat`, `torpol_to_curl_spat`

**Implementation**: `src/pydynamo/sht.py:pol_to_curlr_spat`, `torpol_to_curl_spat`

**Algorithm for `pol_to_curlr_spat` (Q → radial curl)**:
1. Multiply spectral coefficients by horizontal Laplacian: `dQlm = dLh * Qlm` for l <= lcut
2. Transform to physical space using scalar SHT

**Physical interpretation**:
The radial component of the curl of a poloidal field is:
`cvr = ∇²_h * Ψ` where Ψ is the poloidal potential

**Algorithm for `torpol_to_curl_spat` (B, J → full curl vector)**:
1. Compute Q coefficient: `Qlm = dLh * Jlm` (radial from toroidal current)
2. Compute T coefficient: `Tlm = or2 * dLh * Blm - ddBlm` (toroidal from poloidal field)
3. S coefficient: `Slm = dJlm` (spheroidal from toroidal current derivative)
4. Transform QST to physical space: `(cvrc, cvtc, cvpc)`

**Physical interpretation**:
For magnetic field B with poloidal potential Blm and toroidal current Jlm:
- The curl gives the current density J = ∇ × B
- or2 = 1/r² is the radial geometry factor
- ddBlm is the second radial derivative of the poloidal potential

**Key arrays**:
- `dLh[lm] = l*(l+1)` - horizontal Laplacian eigenvalue (positive)
- `or2` - 1/r² factor for the specific radial shell

**Results**:
- All 4 curl tests passing:
  - pol_to_curlr_spat: cvrc values
  - torpol_to_curl_spat: cvrc, cvtc, cvpc values
- Tolerance: 100*eps (same as other SHT operations)

**Total: 81 tests passing (77 Phase 1-3.3 + 4 Phase 3.4)**

---

### 3.5 Nonlinear Terms (V×B and Lorentz Force)

**Fortran source**: `get_nl.f90`

**Implementation**: `src/pydynamo/nonlinear.py`

The nonlinear terms are computed in physical (θ, φ) space after transforming
spectral coefficients using the SHT functions from earlier phases.

**V×B (Induction/Dynamo Term)**:
```
VxBr = orho1 * (1/sin²θ) * (vt*bp - vp*bt)
VxBt = orho1 * (1/r⁴)    * (vp*br - vr*bp)
VxBp = orho1 * (1/r⁴)    * (vr*bt - vt*br)
```

This cross product v × B generates the electromotive force that drives
the dynamo. The curl of V×B is the induction term in the magnetic field
evolution equation.

**Lorentz Force (curl(B) × B)**:
```
LFr = LFfac * (1/sin²θ) * (curlB_t*bp - curlB_p*bt)
LFt = LFfac * (1/r⁴)    * (curlB_p*br - curlB_r*bp)
LFp = LFfac * (1/r⁴)    * (curlB_r*bt - curlB_t*br)
```

This is the force exerted by the magnetic field on the fluid, appearing
in the momentum equation. LFfac = 1/(Pr*Ek) for Boussinesq.

**Key scaling factors**:
- `orho1 = 1/ρ` (inverse density, = 1 for Boussinesq)
- `or4 = 1/r⁴` (radial geometry factor)
- `O_sin_theta_E2 = 1/sin²θ` (angular geometry factor)
- `LFfac` = Lorentz force scaling (=200 for test case with Ek=5e-3, Pr=1)

**Implementation notes**:
- Loops over φ direction like Fortran to handle 1D θ array broadcast
- Uses physical space fields from torpol_to_spat (velocity) and
  torpol_to_curl_spat (curl of B)

**Results**:
- All 6 nonlinear tests passing:
  - V×B: VxBr, VxBt, VxBp values
  - Lorentz force: LFr, LFt, LFp values
- Tolerance: 100*eps (same as SHT operations)

**Total: 87 tests passing (81 Phase 1-3.4 + 6 Phase 3.5)**

---

### 3.6 Additional Nonlinear Terms (V·S and Advection)

**Fortran source**: `get_nl.f90`

**Implementation**: `src/pydynamo/nonlinear.py`

Building on Phase 3.5, we implemented two more nonlinear terms needed for
the full MHD equations.

**V·S (Entropy Advection)**:
```
VSr = vr * s
VSt = (1/r²) * vt * s
VSp = (1/r²) * vp * s
```

This is the product of velocity and entropy field. When transformed back
to spectral space and differentiated, it gives the advection term
div(V·S) in the heat equation. The 1/r² factors come from the spherical
geometry.

**Curl-based Advection (-curl(u) × u)**:
```
Advr = -(1/sin²θ) * (curlU_t*u_p - curlU_p*u_t)
Advt = -(1/r⁴)    * (curlU_p*u_r - curlU_r*u_p)
Advp = -(1/r⁴)    * (curlU_r*u_t - curlU_t*u_r)
```

This is an alternative formulation of the advection term u·∇u that uses
the vector identity: u·∇u = (1/2)∇|u|² - u × (∇ × u). The curl formulation
(-curl(u) × u) is used when l_adv_curl=.true. in Fortran. It has better
numerical properties for spectral methods.

**Key scaling factors**:
- `or2 = 1/r²` (radial geometry factor for V·S)
- `or4 = 1/r⁴` (radial geometry factor for advection)
- `O_sin_theta_E2 = 1/sin²θ` (angular geometry factor)

**Implementation notes**:
- Same loop structure as Phase 3.5 (loops over φ direction)
- Uses physical space fields from torpol_to_spat (velocity)
- Uses curl of velocity from torpol_to_curl_spat
- Entropy field transformed using scal_to_spat (scalar SHT)

**Results**:
- All 6 new nonlinear tests passing:
  - V·S: VSr, VSt, VSp values
  - Advection: Advr, Advt, Advp values
- Tolerance: 100*eps (same as previous phases)

**Total: 93 tests passing (87 Phase 1-3.5 + 6 Phase 3.6)**

---

## Phase 4: Time Stepping Infrastructure

### 4.1 Entropy Implicit RHS

**Fortran source**: `updateS.f90:get_entropy_rhs_imp`

**Test file**: `tests/test_entropy_rhs.py`

**Starting with the smallest testable unit**:
Following CLAUDE.md guidelines, we started with the smallest component of time stepping:
the entropy implicit RHS computation. This is the diffusion term in the entropy equation
that gets treated implicitly in the IMEX time stepping scheme.

**Formula from updateS.f90 (Boussinesq case)**:
```fortran
dsdt_impl = opr * hdif_S(l) * kappa(n_r) * (
    dds + (beta + dLtemp0 + 2*or1 + dLkappa) * ds - l(l+1)*or2 * s
)
```

**Physical interpretation**:
This is the heat diffusion operator in spherical coordinates:
- `dds` = d²S/dr² (second radial derivative)
- `(beta + dLtemp0 + 2/r + dLkappa) * ds` = coefficient for first derivative
- `l(l+1)/r² * s` = horizontal Laplacian term

**Parameter values for Boussinesq benchmark**:
- `opr = 1/Pr = 1.0` (inverse Prandtl number)
- `hdif_S(l) = 1.0` (no hyperdiffusion)
- `kappa(n_r) = 1.0` (constant thermal diffusivity)
- `beta(n_r) = 0.0` (no density stratification)
- `dLtemp0(n_r)` = d(ln T₀)/dr (background temperature gradient)
- `dLkappa(n_r) = 0.0` (constant kappa → log-derivative is 0)
- `or1 = 1/r`, `or2 = 1/r²`

**Fortran data generation**:
Added `dump_phase4_entropy_rhs` subroutine to `debug_output.f90` which:
1. Creates test entropy field sLm with known values
2. Computes derivatives ds, dds using Fortran's get_ddr
3. Computes dsdt_impl using the exact formula from updateS.f90
4. Dumps all arrays to binary files for comparison

**Test structure**:
- `TestRadialParams`: Verifies radial parameters are loaded correctly
  - opr = 1.0, kappa = 1.0, beta = 0.0, hdif_S = 1.0, or2 = or1²
- `TestEntropyDerivatives`: Sanity check that Python derivatives match Fortran
  - Uses tolerances from test_radial_der.py (DER1_ATOL=1e-11, DER2_ATOL=1e-8)
- `TestEntropyImplicitRHS`: Main test - verifies dsdt_impl formula matches exactly
  - Uses strict tolerance (RTOL=100*eps, ATOL=1e-14)

**Key insight**:
The dsdt_impl test uses Fortran-computed derivatives (ds, dds from binary files),
ensuring we test the formula independently of any derivative computation differences.
This isolates the test to just the arithmetic formula matching.

**Implementation**: `src/pydynamo/entropy.py`

Created `get_entropy_rhs_imp()` function that:
- Takes s, ds, dds fields plus all radial parameters
- Uses vectorized PyTorch operations (broadcasting) instead of loops
- Matches Fortran output exactly within machine precision

```python
def get_entropy_rhs_imp(s, ds, dds, lm2l, opr, hdif_S, kappa,
                        beta, dLtemp0, dLkappa, or1, or2):
    # Compute coefficient: beta + dLtemp0 + 2/r + dLkappa
    coeff = beta + dLtemp0 + 2.0 * or1 + dLkappa

    # Compute l*(l+1) for each lm mode
    l = lm2l.float()
    dL = l * (l + 1)

    # hdif_S indexed by l for each lm
    hdif_S_lm = hdif_S[lm2l]

    # Compute Laplacian term with broadcasting
    laplacian = dds + coeff.unsqueeze(0) * ds - dL.unsqueeze(1) * or2.unsqueeze(0) * s

    # Apply prefactors
    dsdt_impl = opr * hdif_S_lm.unsqueeze(1) * kappa.unsqueeze(0) * laplacian
    return dsdt_impl
```

**Code paths pruned** (per CLAUDE.md guidelines):
- `l_anelastic_liquid` branch (different formula without dLtemp0)
- `l_phase_field` logic
- Ghost zone version (`get_entropy_rhs_imp_ghost`)
- Multi-stage storage (`istage` parameter)

**Results**:
- All 8 entropy RHS tests passing:
  - 5 radial parameter tests
  - 2 derivative sanity check tests
  - 1 dsdt_impl formula test (using actual `get_entropy_rhs_imp` function)
- Tolerance: strict (100*eps) for formula, relaxed for derivatives

**Total: 101 tests passing (93 Phase 1-3.6 + 8 Phase 4.1)**

### 4.2 Entropy Explicit RHS (Advection Term)

**Fortran source**: `updateS.f90:finish_exp_entropy`, `get_td.f90:get_dsdt`

The explicit RHS handles the advection term treated explicitly in IMEX:
```
dsdt_exp = orho1 * (dLh*VStLM - or2*d(VSrLM)/dr - dL*or2*dentropy0*w)
```

**Components**:
- `dLh = l*(l+1)` - horizontal Laplacian factor (per lm mode)
- `VStLM` - theta component of V*s advection in spectral space
- `dVSrLM_dr` - radial derivative of radial advection component
- `dentropy0` - background entropy gradient (per radial level)
- `w` - poloidal velocity potential
- `orho1 = 1/rho` - equals 1 for Boussinesq (constant density)
- `or2 = 1/r²` - per radial level

**Key formula breakdown**:
1. **Horizontal divergence**: `dLh * VStLM` - from `get_dsdt` in `get_td.f90`
2. **Radial advection derivative**: `-or2 * d(VSrLM)/dr`
3. **Background entropy advection**: `-dL * or2 * dentropy0 * w`

**Implementation** (`src/pydynamo/entropy.py:get_entropy_rhs_exp`):
```python
def get_entropy_rhs_exp(VStLM, dVSrLM_dr, w, lm2l, dLh,
                        orho1, or2, dentropy0):
    l = lm2l.float()
    dL = l * (l + 1)

    # Term 1: dLh * VStLM (horizontal divergence)
    term1 = dLh.unsqueeze(1) * VStLM

    # Term 2: -or2 * d(VSrLM)/dr
    term2 = -or2.unsqueeze(0) * dVSrLM_dr

    # Term 3: -dL * or2 * dentropy0 * w (background entropy advection)
    term3 = -dL.unsqueeze(1) * or2.unsqueeze(0) * dentropy0.unsqueeze(0) * w

    # Combine and apply orho1 prefactor
    dsdt_exp = orho1.unsqueeze(0) * (term1 + term2 + term3)
    return dsdt_exp
```

**Code paths pruned** (per CLAUDE.md guidelines):
- `l_anelastic_liquid` branch (uses temp0 instead of dentropy0)
- Xi advection terms (composition field)
- Internal heating terms (`eps_scale`)
- Phase field contributions

**Results**:
- 4 new explicit RHS tests passing:
  - `test_orho1_unity` - verifies orho1=1 for Boussinesq
  - `test_dLh_values` - verifies dLh=l*(l+1) per mode
  - `test_dsdt_divH_values` - horizontal divergence term
  - `test_dsdt_exp_values` - full explicit RHS formula
- Tolerance: strict (100*eps)

**Total: 105 tests passing (93 Phase 1-3.6 + 8 Phase 4.1 + 4 Phase 4.2)**

---

## Phase 5: Momentum Equation (Navier-Stokes)

### Overview

The momentum equation uses a toroidal-poloidal decomposition:
- **Poloidal potential (w)**: `updateWP.f90` - handles radial and horizontal divergent flow
- **Toroidal potential (z)**: `updateZ.f90` - handles purely rotational flow

Both equations have:
- **Implicit RHS**: Diffusion terms (treated with Crank-Nicolson)
- **Explicit RHS**: Nonlinear advection + Coriolis (treated with Adams-Bashforth)

### Key Configuration (dynamo_benchmark)

From `input.nml`:
- `ra = 1e5` (Rayleigh number)
- `ek = 1e-3` (Ekman number)
- `pr = 1` (Prandtl number)
- Boussinesq: `beta=0`, `dbeta=0`, `dLvisc=0`, `visc=1`, `orho1=1`
- NOT using `l_double_curl` (default formulation)

### Fortran Code Structure

**Implicit RHS (diffusion)**:

Toroidal (`updateZ.f90:948-952`):
```
Dif_Z = hdif_V(l) * dL * or2 * visc * (
    ddz + (dLvisc - beta) * dz
    - (dLvisc*beta + 2*dLvisc*or1 + dL*or2 + dbeta + 2*beta*or1) * z
)
```

For Boussinesq simplifies to:
```
Dif_Z = hdif_V(l) * dL * or2 * (ddz - dL*or2 * z)
```

Poloidal (`updateWP.f90:1301-1305`):
```
Dif_W = hdif_V(l) * dL * or2 * visc * (
    ddw + (2*dLvisc - beta/3) * dw
    - (dL*or2 + 4/3*(dbeta + dLvisc*beta + (3*dLvisc + beta)*or1)) * w
)
Pre = -dp + beta*p
Buo = BuoFac * rho0 * rgrav * s
dwdt_impl = Pre + Dif_W + Buo
```

For Boussinesq:
```
Dif_W = hdif_V(l) * dL * or2 * (ddw - dL*or2 * w)
Pre = -dp
Buo = BuoFac * rho0 * rgrav * s
```

**Explicit RHS (advection + Coriolis)**:

Computed in `get_td.f90`:
- `get_dwdt`: Assembles poloidal explicit RHS
- `get_dzdt`: Assembles toroidal explicit RHS

Physical space advection computed in `get_nl.f90:262-308`:
- `Advr`, `Advt`, `Advp` = -(curl v) × v  or  -v·∇v
- Transformed to spectral via `spat_to_qst`

Coriolis terms computed in spectral space (`get_td.f90:181-202`):
```
CorPol = 2*CorFac*or1 * (dPhi*dw + dTheta2A*z_A - dTheta2S*z_S)
CorTor = 2*CorFac*or2 * (dPhi*z + dTheta3A*dw_A + or1*dTheta4A*w_A + ...)
```

### Implementation Plan (smallest units first)

**Phase 5.1: Toroidal Diffusion (Z implicit RHS)**
- Simplest case to start
- Formula: `Dif_Z = hdif_V(l) * dL * or2 * (ddz - dL*or2 * z)`
- Steps:
  1. Add Fortran dump for z, dz, ddz, and Dif_Z
  2. Implement `get_tor_rhs_imp()` in Python
  3. Test exact numerical equivalence

**Phase 5.2: Poloidal Diffusion (W implicit RHS)**
- More complex with pressure and buoyancy
- Steps:
  1. Test diffusion term alone first
  2. Test pressure term: `Pre = -dp`
  3. Test buoyancy term: `Buo = BuoFac * rho0 * rgrav * s`
  4. Combine and verify full implicit RHS

**Phase 5.3: Explicit RHS - Advection**
- Physical space computation first
- Steps:
  1. Test velocity field construction (vrc, vtc, vpc from torpol)
  2. Test curl of velocity (cvrc, cvtc, cvpc)
  3. Test advection in physical space (Advr, Advt, Advp)
  4. Test spectral transform (AdvrLM, AdvtLM, AdvpLM)

**Phase 5.4: Explicit RHS - Coriolis**
- Spectral space coupling terms
- Steps:
  1. Test theta derivative operators (dTheta2A, dTheta2S, etc.)
  2. Test poloidal Coriolis: `CorPol`
  3. Test toroidal Coriolis: `CorTor`
  4. Combine with advection for full explicit RHS

---

### 5.1 Toroidal Diffusion (Z Implicit RHS) - COMPLETED

**Fortran source**: `updateZ.f90:948-952`

The toroidal diffusion formula:
```
Dif_Z = hdif_V(l) * dL * or2 * visc * (
    ddz + (dLvisc - beta) * dz
    - (dLvisc*beta + 2*dLvisc*or1 + dL*or2 + dbeta + 2*beta*or1) * z
)
```

For Boussinesq (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1):
```
Dif_Z = dL * or2 * (ddz - dL*or2 * z)
```

**Implementation** (`src/pydynamo/momentum.py:get_tor_rhs_imp`):
```python
def get_tor_rhs_imp(z, dz, ddz, lm2l, hdif_V, visc, dLvisc, beta, dbeta, or1, or2):
    l = lm2l.float()
    dL = l * (l + 1)
    hdif_V_lm = hdif_V[lm2l]

    # Coefficient for dz term: (dLvisc - beta)
    coeff_dz = dLvisc - beta

    # Coefficient for z term (l-independent part)
    coeff_z_radial = -(dLvisc * beta + 2.0 * dLvisc * or1 + dbeta + 2.0 * beta * or1)

    # Diffusion operator
    diffusion_op = (
        ddz
        + coeff_dz.unsqueeze(0) * dz
        + (coeff_z_radial.unsqueeze(0) - dL.unsqueeze(1) * or2.unsqueeze(0)) * z
    )

    # Apply prefactors
    dzdt_impl = hdif_V_lm.unsqueeze(1) * dL.unsqueeze(1) * or2.unsqueeze(0) * visc.unsqueeze(0) * diffusion_op
    return dzdt_impl
```

**Verified Boussinesq parameters**:
- `visc = 1.0` (constant)
- `dLvisc = 0.0` (no viscosity gradient)
- `beta = 0.0` (no density stratification)
- `dbeta = 0.0`
- `hdif_V = 1.0` (no hyperdiffusion)

**Results**:
- 6 new toroidal RHS tests passing:
  - `test_visc_constant` - verifies visc=1 for Boussinesq
  - `test_dLvisc_zero` - verifies dLvisc=0
  - `test_beta_zero` - verifies beta=0
  - `test_dbeta_zero` - verifies dbeta=0
  - `test_hdif_V_unity` - verifies hdif_V=1
  - `test_dzdt_impl_values` - full diffusion formula
- Tolerance: strict (100*eps)

**Total: 111 tests passing (105 Phase 1-4 + 6 Phase 5.1)**

---

### Phase 5.2 Implementation: Poloidal Implicit RHS

**Formulas from `updateWP.f90:1301-1314`:**

1. **Diffusion term:**
   ```
   Dif = hdif_V(l) * dL * or2 * visc * (
       ddw + (2*dLvisc - beta/3) * dw
       - (dL*or2 + 4/3*(dbeta + dLvisc*beta + (3*dLvisc + beta)*or1)) * w
   )
   ```

2. **Pressure term:**
   ```
   Pre = -dp + beta * p
   ```

3. **Buoyancy term:**
   ```
   Buo = BuoFac * rho0 * rgrav * s
   ```

4. **Combined:**
   ```
   dwdt_impl = Pre + Dif + Buo
   ```

**For Boussinesq** (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1, BuoFac=Ra/Pr=1e5):
```
Dif = dL * or2 * (ddw - dL*or2 * w)
Pre = -dp
dwdt_impl = -dp + dL*or2*(ddw - dL*or2*w) + BuoFac*rho0*rgrav*s
```

**Files created/modified:**
- `magic/src/debug_output.f90` - added `dump_phase5_pol_rhs_imp` subroutine
- `magic/src/magic.f90` - added call to dump subroutine
- `src/pydynamo/momentum.py` - added functions:
  - `get_pol_diffusion()` - diffusion term
  - `get_pol_pressure()` - pressure term
  - `get_pol_buoyancy()` - buoyancy term
  - `get_pol_rhs_imp()` - combined implicit RHS
- `tests/test_poloidal_rhs.py` - tests for all components

**Tests (11 new):**
- `TestPoloidalRadialParams`: 7 parameter validation tests
  - visc, dLvisc, beta, dbeta, hdif_V, BuoFac, rho0
- `TestPoloidalDiffusion::test_diffusion_term` - diffusion formula
- `TestPoloidalPressure::test_pressure_term` - pressure formula
- `TestPoloidalBuoyancy::test_buoyancy_term` - buoyancy formula
- `TestPoloidalImplicitRHS::test_dwdt_impl_values` - combined formula

**Total: 122 tests passing (111 Phase 1-5.1 + 11 Phase 5.2)**

---

### Phase 5.3 Plan: Momentum Explicit RHS (Advection)

**Overview**

The momentum explicit RHS has two parts:
1. **Advection**: Physical space computation → spectral transform
2. **Coriolis**: Spectral space coupling between adjacent l modes

Phase 5.3 focuses on advection. Phase 5.4 will add Coriolis.

**Data Flow (from Fortran analysis)**

```
Physical Space (get_nl.f90):
  Advr, Advt, Advp = -curl(u) × u  (l_adv_curl=.true.)
              ↓
Spectral Transform (rIter.f90:673):
  call spat_to_qst(Advr, Advt, Advp, AdvrLM, AdvtLM, AdvpLM, l_R(nR))
              ↓
Explicit RHS Assembly (get_td.f90):
  Poloidal: dwdt_exp = or2(nR) * AdvrLM(lm)
  Toroidal: dzdt_exp = dLh(lm) * AdvpLM(lm)
```

**Key Fortran formulas**

From `get_td.f90:170`:
```fortran
dwdt(lm) = or2(nR) * AdvrLM(lm)
```

From `get_td.f90:417`:
```fortran
dzdt(lm) = dLh(lm) * AdvpLM(lm)
```

**Existing Python code**

From Phase 3.6, we already have:
- `compute_advection()` in `nonlinear.py` - curl(u) × u in physical space
- `spat_to_qst()` in `sht.py` - spectral transform

**Implementation Steps (smallest units first)**

**5.3.1: Test Advection Spectral Transform**
- Create Fortran dump that captures:
  - Physical space advection: Advr, Advt, Advp
  - Spectral space: AdvrLM, AdvtLM, AdvpLM
- Verify Python spat_to_qst matches Fortran exactly

**5.3.2: Test Poloidal Explicit RHS**
- Formula: `dwdt_exp = or2 * AdvrLM`
- Create Python function `get_pol_rhs_exp()`
- Test against Fortran output

**5.3.3: Test Toroidal Explicit RHS**
- Formula: `dzdt_exp = dLh * AdvpLM`
- Create Python function `get_tor_rhs_exp()`
- Test against Fortran output

**Note on l=0 handling**

From Fortran code, l=0 (lm=1) is handled specially:
- Poloidal: `dwdt(1) = or2(nR)*AdvrLM(1)` (same formula)
- Toroidal: `dzdt(1) = 0` (explicitly zeroed)

This is because l=0 modes have dLh=0 and represent the spherically symmetric component.

---

### Phase 5.3 Implementation - COMPLETED

**Summary**

Phase 5.3 tests the explicit RHS formulas for momentum equation (advection only, without Coriolis):
- Poloidal: `dwdt_exp = or2(nR) * AdvrLM(lm)`
- Toroidal: `dzdt_exp = dLh(lm) * AdvpLM(lm)` (with l=0 zeroed)

**Fortran code added**

Created `dump_phase5_momentum_exp` subroutine in `debug_output.f90` that:
1. Uses test velocity coefficients (Wlm, dWlm, Zlm) at mid-shell radial level
2. Transforms to physical space velocity using `torpol_to_spat`
3. Computes curl of velocity using `torpol_to_curl_spat`
4. Computes advection as -curl(u) × u (l_adv_curl formulation)
5. Transforms advection to spectral space using `spat_to_qst`
6. Computes explicit RHS using formulas from `get_td.f90`

**Python tests**

Created `tests/test_momentum_exp.py`:
- `test_poloidal_explicit_rhs`: Verifies `dwdt_exp = or2 * AdvrLM`
- `test_toroidal_explicit_rhs`: Verifies `dzdt_exp = dLh * AdvpLM` with l=0 zeroed

**Note**: The physical space advection computation and spat_to_qst transform were already tested in Phases 3.5-3.6. This phase focuses on the final assembly formulas.

**Results**
- 2 new tests passing
- Tests use strict tolerance (100*eps)

**Total: 124 tests passing (122 Phase 1-5.2 + 2 Phase 5.3)**

---

### Phase 5.4 Plan: Coriolis Terms

**Overview**

The Coriolis force couples adjacent l modes (l-1 and l+1) through the dTheta operators.
This is the key complexity in spherical rotating convection simulations.

**Coriolis Coupling Coefficient**

From `horizontal.f90:204`:
```
clm(l,m) = sqrt( (l+m)*(l-m) / ((2*l-1)*(2*l+1)) )
```

This coefficient couples adjacent l modes in the spherical harmonic basis.

**dTheta Operators**

From `horizontal.f90:217-228`:
```
dTheta2S[lm] = (l-1) * clm(l,m)       -- couples to l-1 mode
dTheta2A[lm] = (l+2) * clm(l+1,m)     -- couples to l+1 mode
dTheta3S[lm] = (l-1)*(l+1) * clm(l,m)
dTheta3A[lm] = l*(l+2) * clm(l+1,m)
dTheta4S[lm] = (l+1)*clm(l,m) * (l-1)*l
dTheta4A[lm] = l*clm(l+1,m) * (l+1)*(l+2)
```

**Poloidal Coriolis (get_td.f90:189-192)**

```
CorPol = 2*CorFac*or1(nR) * (
    dPhi(lm)*dw(lm,nR) +         -- phi derivative of radial derivative
    dTheta2A(lm)*z(lmA,nR) -     -- coupling to l+1 toroidal
    dTheta2S(lm)*z(lmS,nR)       -- coupling to l-1 toroidal
)
```

Where:
- lmA = lm2lmA[lm] = index for (l+1, m)
- lmS = lm2lmS[lm] = index for (l-1, m)
- dPhi[lm] = i*m
- CorFac = 2/(Ek*Pr) for Boussinesq (from physical_parameters)

**Toroidal Coriolis (get_td.f90:436-441)**

```
CorTor = 2*CorFac*or2(nR) * (
    dPhi(lm)*z(lm,nR) +                           -- phi derivative
    dTheta3A(lm)*dw(lmA,nR) +                     -- coupling to l+1 dw/dr
    or1(nR)*dTheta4A(lm)*w(lmA,nR) +              -- coupling to l+1 w
    dTheta3S(lm)*dw(lmS,nR) -                     -- coupling to l-1 dw/dr
    or1(nR)*dTheta4S(lm)*w(lmS,nR)                -- coupling to l-1 w
)
```

**Special Cases**

1. l=0 mode (lm=1):
   - Poloidal: only dTheta2A term (no l-1 exists)
   - Toroidal: only dTheta3A/4A terms

2. l=l_max (truncation boundary):
   - Only S terms (no l+1 exists)

**Implementation Steps**

**5.4.1: Test dTheta Operators**
- Add Fortran dump for dTheta2S, dTheta2A, dTheta3S, dTheta3A, dTheta4S, dTheta4A
- Implement `compute_clm()` and `compute_dtheta_operators()` in Python
- Test exact numerical equivalence

**5.4.2: Test Poloidal Coriolis**
- Create Fortran dump for CorPol at a specific radial level
- Implement `get_pol_coriolis()` function
- Test against Fortran output

**5.4.3: Test Toroidal Coriolis**
- Create Fortran dump for CorTor at a specific radial level
- Implement `get_tor_coriolis()` function
- Test against Fortran output

**5.4.4: Combined Explicit RHS**
- Test full dwdt = advection + Coriolis
- Test full dzdt = advection + Coriolis

---

### Phase 5.4 Implementation - COMPLETED

**Summary**

Phase 5.4 tests the Coriolis coupling terms that couple adjacent l modes (l-1 and l+1):
- dTheta operators: dTheta2S, dTheta2A, dTheta3S, dTheta3A, dTheta4S, dTheta4A
- Poloidal Coriolis: `CorPol = 2*CorFac*or1 * (dPhi*dw + dTheta2A*z(lmA) - dTheta2S*z(lmS))`
- Toroidal Coriolis: `CorTor = 2*CorFac*or2 * (dPhi*z + dTheta3A*dw(lmA) + or1*dTheta4A*w(lmA) + dTheta3S*dw(lmS) - or1*dTheta4S*w(lmS))`

**Key formulas**

Coupling coefficient (horizontal.f90:204):
```
clm(l,m) = sqrt( (l+m)*(l-m) / ((2*l-1)*(2*l+1)) )
```

dTheta operators (horizontal.f90:217-228):
```
dTheta2S[lm] = (l-1) * clm(l,m)
dTheta2A[lm] = (l+2) * clm(l+1,m)
dTheta3S[lm] = (l-1)*(l+1) * clm(l,m)
dTheta3A[lm] = l*(l+2) * clm(l+1,m)
dTheta4S[lm] = (l+1)*clm(l,m) * (l-1)*l
dTheta4A[lm] = l*clm(l+1,m) * (l+1)*(l+2)
```

**Boussinesq parameters**

- CorFac = 1/Ek = 1000 (for Ek = 1e-3)

**Test file**

Created `tests/test_coriolis.py` with 9 tests:
- `TestCoriolisRadialParams::test_CorFac_value` - verifies CorFac = 1000
- `TestDThetaOperators` (6 tests) - verifies all 6 dTheta operators match Fortran
- `TestPoloidalCoriolis::test_poloidal_coriolis` - verifies CorPol formula
- `TestToroidalCoriolis::test_toroidal_coriolis` - verifies CorTor formula

**Fortran code added**

Created `dump_phase5_coriolis` subroutine in `debug_output.f90` that:
1. Dumps all dTheta operators (coriolis_dtheta.bin)
2. Dumps radial values and CorFac (coriolis_radial.bin)
3. Creates test velocity coefficients and computes Coriolis terms
4. Dumps lm2lmS/lm2lmA adjacency arrays (coriolis_blocking.bin)
5. Dumps computed CorPol and CorTor outputs

**Results**

- 9 new tests passing
- All tests use strict tolerance (100*eps)

**Total: 133 tests passing (124 Phase 1-5.3 + 9 Phase 5.4)**

---

## Phase 6: Induction Equation (Magnetic Field Evolution)

### Overview

The induction equation governs magnetic field evolution using toroidal-poloidal decomposition:
- **Poloidal magnetic potential (b)**: `updateB.f90` - handles radial magnetic field structure
- **Toroidal magnetic potential (aj)**: `updateB.f90` - handles purely rotational magnetic field

Both have:
- **Implicit RHS**: Magnetic diffusion (treated with Crank-Nicolson)
- **Explicit RHS**: Induction term from V×B (treated with Adams-Bashforth)

### Key Configuration (dynamo_benchmark)

From `input.nml`:
- `prmag = 5` (magnetic Prandtl number Pm)
- `opm = 1/Pm = 0.2` (inverse magnetic Prandtl number)
- Boussinesq: `lambda=1`, `dLlambda=0`, `hdif_B=1`

### Fortran Code Structure

**Implicit RHS (diffusion) from `updateB.f90:1633-1637`:**

Poloidal:
```
dbdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddb - dL*or2*b)
```

Toroidal:
```
djdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddj + dLlambda*dj - dL*or2*aj)
```

For Boussinesq (lambda=1, dLlambda=0, hdif_B=1):
```
dbdt_impl = opm * dL * or2 * (ddb - dL*or2*b)
djdt_impl = opm * dL * or2 * (ddj - dL*or2*aj)
```

**Explicit RHS (induction) from `get_td.f90:583-585`:**

```
dbdt_exp = dLh * VxBpLM           (poloidal from phi component of V×B)
djdt_exp = dLh * or4 * VxBrLM     (toroidal from radial component of V×B)
dVxBhLM = -dLh * VxBtLM * r²      (for radial derivative in toroidal equation)
```

### Implementation Plan

**Phase 6.1: Poloidal Magnetic Diffusion (b implicit RHS)**
- Formula: `dbdt_impl = opm * dL * or2 * (ddb - dL*or2*b)`
- Test against Fortran output

**Phase 6.2: Toroidal Magnetic Diffusion (aj implicit RHS)**
- Formula: `djdt_impl = opm * dL * or2 * (ddj - dL*or2*aj)`
- Test against Fortran output

**Phase 6.3: Induction Explicit RHS**
- Test V×B → spectral (VxBrLM, VxBtLM, VxBpLM) - already tested in Phase 3.5
- Test explicit formulas: `dbdt_exp = dLh * VxBpLM`, `djdt_exp = dLh * or4 * VxBrLM`

### Phase 6 Test Results - COMPLETED ✓

All 8 induction equation tests pass with exact numerical equivalence to Fortran:

**Tests in `tests/test_induction.py`:**

1. **TestInductionRadialParams** (3 tests)
   - `test_opm_value`: Verified opm = 1/Pm = 0.2 ✓
   - `test_lambda_value`: Verified lambda = 1.0 (Boussinesq) ✓
   - `test_dLlambda_value`: Verified dLlambda = 0.0 (Boussinesq) ✓

2. **TestInductionHdifB** (1 test)
   - `test_hdif_B_unity`: Verified hdif_B = 1.0 for all l (no hyperdiffusion) ✓

3. **TestPoloidalMagneticDiffusion** (1 test)
   - `test_dbdt_impl_values`: Verified `dbdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddb - dL*or2*b)` ✓

4. **TestToroidalMagneticDiffusion** (1 test)
   - `test_djdt_impl_values`: Verified `djdt_impl = opm * lambda * hdif_B(l) * dL * or2 * (ddj + dLlambda*dj - dL*or2*aj)` ✓

5. **TestInductionExplicitRHS** (2 tests)
   - `test_dbdt_exp_values`: Verified `dbdt_exp = dLh * VxBpLM` ✓
   - `test_djdt_exp_values`: Verified `djdt_exp = dLh * or4 * VxBrLM` ✓

**Bug Fixed**: Initial test failures were caused by using `tensor.float()` (float32) instead of `tensor.double()` (float64) when converting integer l values. This caused precision loss in large l computations.

**Total tests: 141 passing**

---

## Phase 7: Time Integration (IMEX Scheme)

### Overview

MagIC uses an IMEX (Implicit-Explicit) time stepping scheme:
- **Implicit**: Diffusion terms (Crank-Nicolson with weight α=0.5)
- **Explicit**: Nonlinear/advection terms (Adams-Bashforth 2nd order)

The default scheme is **CNAB2** (Crank-Nicolson Adams-Bashforth 2).

### Key Concepts

**Time Stepping Equation:**
```
[I - α*dt*D_op] f^{n+1} = RHS
```

Where:
- `I` = Identity matrix (in Chebyshev spectral basis)
- `α*dt` = Implicit time weight (`wimp_lin(1) = 0.5*dt`)
- `D_op` = Spatial diffusion operator
- `RHS` = Assembled from old states + implicit history + explicit history

**RHS Assembly (set_imex_rhs):**
```
RHS = wimp(1) * f^{old,1}                      // Current state
    + wimp_lin(2) * dfdt^{impl,1}              // Previous implicit RHS
    + wexp(1) * dfdt^{expl,1}                  // Current explicit RHS
    + wexp(2) * dfdt^{expl,2}                  // Previous explicit RHS
```

**CNAB2 Weights (with constant dt, α=0.5):**
```
wimp(1)     = 1.0
wimp_lin(1) = 0.5 * dt      (multiplies implicit operator in matrix)
wimp_lin(2) = 0.5 * dt      (multiplies previous implicit RHS)
wexp(1)     = 1.5 * dt      (current explicit, extrapolated)
wexp(2)     = -0.5 * dt     (previous explicit)
```

**First Timestep (AB1):**
For the first timestep, no previous explicit history exists. The code uses explicit Euler:
```
wexp(1) = dt
wexp(2) = 0
```

### Matrix Structure (Chebyshev Spectral)

Each field equation becomes a dense `n_r_max × n_r_max` system per (l,m) mode:
```
Mat[nR, nR_out] = rnorm * (
    rMat[nR, nR_out]                           // Identity
    - wimp_lin(1) * prefactors * (
        d2rMat[nR, nR_out]                     // d²/dr²
        + coeff1 * drMat[nR, nR_out]           // d/dr term
        - coeff2 * rMat[nR, nR_out]            // l(l+1)/r² term
    )
)
```

Where:
- `rMat` = Chebyshev polynomial values at grid points (identity in spectral basis)
- `drMat` = First derivative matrix
- `d2rMat` = Second derivative matrix
- `rnorm = sqrt(2/(n_r_max-1))` = Chebyshev normalization
- Boundary rows are replaced with BC equations

### Boundary Conditions

Applied by replacing first and last rows of matrix:
- **Dirichlet (fixed value)**: Row = `rnorm * rMat[boundary, :]`
- **Neumann (fixed derivative)**: Row = `rnorm * drMat[boundary, :]`

For Boussinesq dynamo benchmark:
- **Entropy**: Fixed at both boundaries (Dirichlet)
- **Velocity**: Stress-free (w=0, τ=0) or no-slip
- **Magnetic**: Insulating (potential field match)

### Implementation Plan (Smallest Units First)

**Phase 7.1: Chebyshev Derivative Matrices**
- Test `rMat`, `drMat`, `d2rMat`, `d3rMat` against Fortran
- These are the foundation for all matrix building
- Already have drMat from Phase 1, but verify full matrices

**Phase 7.2: Time Scheme Weights**
- Implement CNAB2 weight calculation
- Test `wimp`, `wimp_lin`, `wexp` values
- Test first-timestep AB1 fallback

**Phase 7.3: Entropy Matrix Building**
- Build entropy implicit matrix for a single l mode
- Test matrix entries against Fortran
- Apply boundary conditions
- Test LU decomposition

**Phase 7.4: Entropy RHS Assembly**
- Implement `set_imex_rhs` for entropy
- Test assembled RHS against Fortran
- Combine with matrix solve
- Test single timestep entropy evolution

**Phase 7.5: Toroidal Velocity Matrix**
- Build toroidal (Z) implicit matrix
- Simpler than poloidal (no pressure coupling)
- Test matrix, BC, LU, solve

**Phase 7.6: Poloidal Velocity Matrix**
- Build poloidal (W,P) coupled system
- This is a 2n_r_max × 2n_r_max matrix
- Pressure Poisson equation coupling
- Test matrix, BC, LU, solve

**Phase 7.7: Magnetic Field Matrices**
- Build poloidal (B) and toroidal (AJ) matrices
- Test against Fortran
- Insulating boundary conditions

**Phase 7.8: Single Timestep Integration**
- Combine all pieces
- Test one full timestep (all fields)
- Compare final state against Fortran

**Phase 7.9: Multi-Timestep Validation**
- Run 2-3 timesteps
- Verify Adams-Bashforth extrapolation works
- Compare time evolution

### Key Fortran Files

| File | Purpose |
|------|---------|
| `multistep_schemes.f90` | CNAB2 weights, `set_imex_rhs` |
| `updateS.f90:get_sMat` | Entropy matrix construction |
| `updateZ.f90:get_zMat` | Toroidal velocity matrix |
| `updateWP.f90:get_wpMat` | Poloidal velocity matrix |
| `updateB.f90:get_bMat` | Magnetic field matrices |
| `chebyshev.f90` | `rMat`, `drMat`, `d2rMat` |
| `dense_matrices.f90` | LU decomposition, solve |

---

### Phase 7.1: Chebyshev Derivative Matrices - COMPLETED

**Date**: 2024-01-14

Verified exact numerical equivalence between Python and Fortran for:

1. **Scalar Parameters** (3 tests)
   - `n_r_max = 33`
   - `rnorm = sqrt(2/32) = 0.25`
   - `boundary_fac = 0.5`

2. **Grid Arrays** (4 tests)
   - `x_cheb[n_r_max]` - Chebyshev points in [-1,1] ✓
   - `drx[n_r_max]` - Mapping derivative (constant 2.0 for linear map) ✓
   - `ddrx` and `dddrx` are zero for linear mapping ✓

3. **Derivative Matrices** (8 tests)
   - `rMat[33,33]` - Chebyshev polynomials T_n(x) at grid points ✓
   - `drMat[33,33]` - First derivative dT_n/dr ✓
   - `d2rMat[33,33]` - Second derivative d²T_n/dr² ✓
   - `d3rMat[33,33]` - Third derivative d³T_n/dr³ ✓

**Precision Analysis:**
- `rMat`: Exact match
- `drMat`: Max relative error 1.24e-14 for significant values
- `d2rMat`: Max relative error 2.71e-14 for significant values
- `d3rMat`: Max relative error 5.23e-14 for significant values

The relative errors accumulate linearly with recursion depth (~24 eps for 32 steps), which is expected for the Chebyshev polynomial recursion. All formulas are verified correct.

**Total tests: 156 passing**

---

### Phase 7.2: Time Scheme Weights (CNAB2) - COMPLETED

**Date**: 2024-01-14

Verified exact numerical equivalence for CNAB2 time stepping weights:

1. **Parameters** (5 tests)
   - `nold = 1` (one old state)
   - `nexp = 2` (Adams-Bashforth 2 explicit terms)
   - `nimp = 1` (one implicit term)
   - `alpha = 0.6` (implicit weight parameter, set in input.nml)
   - `dt1 = dt2 = 1e-4` (constant initial timestep)

2. **Weight Arrays** (3 tests)
   - `wimp = [1.0]` ✓
   - `wimp_lin = [alpha*dt, (1-alpha)*dt] = [6e-5, 4e-5]` ✓
   - `wexp = [1.5*dt, -0.5*dt] = [1.5e-4, -5e-5]` ✓

3. **Formula Verification** (4 tests)
   - `wimp_lin(1) = alpha * dt` ✓
   - `wimp_lin(2) = (1 - alpha) * dt` ✓
   - `wexp(1) = (1 + 0.5*dt/dt_old) * dt = 1.5*dt` (for constant dt) ✓
   - `wexp(2) = -0.5 * dt^2 / dt_old = -0.5*dt` (for constant dt) ✓

**Key Formulas:**
```
RHS = wimp(1) * f_old
    + wimp_lin(2) * dfdt_impl_old
    + wexp(1) * dfdt_expl_curr
    + wexp(2) * dfdt_expl_old

[I - wimp_lin(1) * D_op] f_new = RHS
```

**Total tests: 171 passing**

---

## Phase 7.3: Entropy Implicit Matrix - PLAN

### Overview

Build and test the entropy implicit matrix that solves:
```
[I - wimp_lin(1) * D_op] s_new = RHS
```

For Boussinesq with constant kappa, the diffusion operator is:
```
D_op(s) = opr * hdif_S(l) * kappa * [d²s/dr² + 2/r * ds/dr - l(l+1)/r² * s]
```

### Matrix Structure

The matrix is `n_r_max × n_r_max` (33×33) and depends on:
- `l` (spherical harmonic degree) via `dLh = l*(l+1)` and `hdif_S(l)`
- `wimp_lin(1) = alpha * dt` (time scheme weight)
- Physical parameters: `opr = 1/Pr`, `kappa`, `or1 = 1/r`, `or2 = 1/r²`

### Matrix Assembly Formula

**Bulk rows (nR = 2 to n_r_max-1):**
```
Mat[nR, nR_out] = rnorm * (
    rMat[nR, nR_out]
    - wimp_lin(1) * opr * hdif_S(l) * kappa[nR] * (
        d2rMat[nR, nR_out]
        + 2*or1[nR] * drMat[nR, nR_out]
        - dLh * or2[nR] * rMat[nR, nR_out]
    )
)
```

**Boundary rows (Dirichlet, fixed entropy):**
```
Mat[1, :]       = rnorm * rMat[1, :]        # Top BC (CMB)
Mat[n_r_max, :] = rnorm * rMat[n_r_max, :]  # Bottom BC (ICB)
```

**Chebyshev normalization:**
```
Mat[:, 1]       *= boundary_fac  # First column
Mat[:, n_r_max] *= boundary_fac  # Last column
```

Where `rnorm = sqrt(2/(n_r_max-1)) = 0.25` and `boundary_fac = 0.5`.

### Implementation Plan (Following CLAUDE.md: Small Tests First)

**Phase 7.3.1: Radial coefficients for entropy matrix**
- Test `opr = 1/Pr = 1.0` for Pr=1
- Test `kappa` values at each radial point
- Test `hdif_S(l)` values (should be 1.0 for no hyperdiffusion)
- These are the building blocks before matrix assembly

**Phase 7.3.2: Single matrix element computation**
- Pick one specific (nR, nR_out) pair, e.g., (16, 16) (middle of matrix)
- Compute the matrix element by hand using known values
- Verify against Fortran dump
- This isolates the formula before testing full matrix

**Phase 7.3.3: Bulk row computation (no BCs)**
- Test rows 2 to n_r_max-1 only
- Compare against Fortran
- Boundary rows are simpler, test separately

**Phase 7.3.4: Boundary condition rows**
- Test row 1 (CMB boundary)
- Test row n_r_max (ICB boundary)
- Verify Dirichlet condition: row = rnorm * rMat[boundary, :]

**Phase 7.3.5: Full matrix assembly**
- Combine bulk + boundary rows
- Apply boundary_fac to columns 1 and n_r_max
- Compare full matrix against Fortran

**Phase 7.3.6: Test for multiple l values**
- Test l=0, l=1, l=8, l=16 (different dLh values)
- Each l produces a different matrix

**Phase 7.3.7: LU decomposition**
- Apply LU factorization to matrix
- Test that solving Mat * x = b gives correct x
- Compare LU factors if possible, or just test solve

### Key Fortran Files

| File | Subroutine | Purpose |
|------|------------|---------|
| `updateS.f90` | `get_sMat` | Matrix construction |
| `updateS.f90:1052-1120` | Bulk + BC assembly | Core matrix code |
| `dense_matrices.f90` | `prepare` | LU decomposition |

### Parameters for dynamo_benchmark

| Parameter | Value | Source |
|-----------|-------|--------|
| `opr` | 1.0 | 1/Pr, Pr=1 |
| `kappa` | 1.0 | Constant for Boussinesq |
| `hdif_S(l)` | 1.0 | No hyperdiffusion |
| `wimp_lin(1)` | 6e-5 | alpha * dt = 0.6 * 1e-4 |
| `rnorm` | 0.25 | sqrt(2/32) |
| `boundary_fac` | 0.5 | Chebyshev boundary |
| `ktops` | 1 | Dirichlet at CMB |
| `kbots` | 1 | Dirichlet at ICB |

### Fortran Dump Requirements

Need to dump from Fortran:
1. `opr` value
2. `kappa(1:n_r_max)` array
3. `hdif_S(0:l_max)` array
4. Complete entropy matrix for several l values (e.g., l=0, 1, 8, 16)
5. Possibly LU factors for verification

### Success Criteria

- All matrix elements match Fortran to machine precision (~1e-14 relative error)
- Boundary condition rows are exactly correct
- Chebyshev normalization (rnorm, boundary_fac) applied correctly
- Matrix structure is correct for each l value tested

---

## Phase 7.3: Entropy Implicit Matrix - COMPLETED ✓

**Completed:** January 2026

### Summary

Successfully implemented and verified the entropy implicit matrix construction against Fortran reference values.

### 7.3.1 Entropy Coefficients (opr, kappa, hdif_S)

Added Fortran dump and Python tests for the radial coefficients:

| Coefficient | Value | Description |
|-------------|-------|-------------|
| `opr` | 1.0 | Inverse Prandtl number (1/Pr=1/1) |
| `kappa(1:33)` | 1.0 | Thermal diffusivity (constant for Boussinesq) |
| `dLkappa(1:33)` | 0.0 | d(log kappa)/dr = 0 for constant kappa |
| `hdif_S(0:16)` | 1.0 | No hyperdiffusion |

**Tests:** 11 tests in `test_entropy_coeffs.py`

### 7.3.2-7.3.4 Entropy Matrix Construction

The entropy implicit matrix has the form:
```
[I - wimp_lin(1) * opr * hdif_S(l) * kappa * D_diff] s_new = RHS
```

where the diffusion operator in physical space is:
```
D_diff = d²/dr² + (2/r) * d/dr - l(l+1)/r²
```

For Boussinesq (beta=0, dLtemp0=0, dLkappa=0, kappa=1), this simplifies to:
```
D_diff = d²/dr² + (2/r) * d/dr - l(l+1)/r²
```

**Matrix Construction:**

Bulk rows (nR = 2 to n_r_max-1):
```python
dat[nR, nR_out] = rnorm * (
    rMat[nR, nR_out] - wimp_lin1 * opr * hdif * kappa[nR] * (
        d2rMat[nR, nR_out]
        + 2 * or1[nR] * drMat[nR, nR_out]
        - l*(l+1) * or2[nR] * rMat[nR, nR_out]
    )
)
```

Boundary rows (Dirichlet BC, ktops=kbots=1):
```python
dat[0, :]       = rnorm * rMat[0, :]        # CMB (fixed entropy)
dat[-1, :]      = rnorm * rMat[-1, :]       # ICB (fixed entropy)
```

Chebyshev boundary normalization:
```python
dat[:, 0]  *= boundary_fac  # First column
dat[:, -1] *= boundary_fac  # Last column
```

**Tests:** 10 tests in `test_entropy_matrix.py`
- Verified for l = 0, 1, 4, 16
- All matrix elements match Fortran to ~1e-13 relative precision

### Fortran Dumps Added

1. `entropy_coeffs.bin` - Contains opr, kappa, dLkappa, hdif_S
2. `entropy_matrix.bin` - Contains full matrices for l=0, 1, 4, 16

### Test Count

- Phase 7.3 adds 21 new tests (11 + 10)
- Total tests: **192 passing**

### Key Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_entropy_coeffs`, `dump_phase7_entropy_matrix` |
| `magic/src/magic.f90` | Added calls to new dump functions |
| `tests/test_entropy_coeffs.py` | New test file for entropy coefficients |
| `tests/test_entropy_matrix.py` | New test file for entropy matrix verification |

### Next Steps

Phase 7.4 will cover the poloidal and toroidal implicit matrices, which have similar structure but include additional terms for:
- Viscous diffusion
- Pressure coupling (poloidal only)
- Different boundary conditions (no-slip vs stress-free)

---

## Phase 7.4: Toroidal Velocity Matrix - COMPLETED ✓

**Completed:** January 2026

### Summary

Successfully implemented and verified the toroidal velocity implicit matrix (zMat) against Fortran reference values.

### Toroidal Matrix Formula

The toroidal implicit matrix solves:
```
[dLh*or2 - wimp_lin(1) * hdif_V(l) * dLh*or2*visc * D_visc] z_new = RHS
```

where D_visc is the viscous diffusion operator:
```
D_visc = d²/dr² + (dLvisc - beta)*d/dr - (dLvisc*beta + 2*dLvisc*or1 + dLh*or2 + dbeta + 2*beta*or1)
```

For Boussinesq (beta=0, dbeta=0, dLvisc=0, visc=1, hdif_V=1):
```
D_visc = d²/dr² - dLh*or2
```

### Matrix Construction

**Bulk rows (nR = 2 to n_r_max-1):**
```python
dat[nR, nR_out] = rnorm * (
    dLh * or2[nR] * rMat[nR, nR_out]
    - wimp_lin1 * hdif_V[l] * dLh * visc[nR] * or2[nR] * (
        d2rMat[nR, nR_out]
        + (dLvisc[nR] - beta[nR]) * drMat[nR, nR_out]
        - (dLvisc*beta + 2*dLvisc*or1 + dLh*or2 + dbeta + 2*beta*or1) * rMat[nR, nR_out]
    )
)
```

**Boundary rows (no-slip BC, ktopv=kbotv=2):**
```python
dat[0, :]   = rnorm * rMat[0, :]    # z=0 at CMB
dat[-1, :]  = rnorm * rMat[-1, :]   # z=0 at ICB
```

### Key Difference from Entropy Matrix

The toroidal matrix has an extra `dLh * or2` factor in front, which causes the matrix values to scale with l(l+1)/r². This means:
- l=1 (dLh=2): moderate values
- l=16 (dLh=272): much larger values (~136x larger)

### Tests

**Tests:** 9 tests in `test_toroidal_matrix.py`
- Verified for l = 1, 4, 8, 16
- All matrix elements match Fortran to ~1e-13 relative precision

### Fortran Dumps Added

- `toroidal_matrix.bin` - Contains full matrices for l=1, 4, 8, 16

### Test Count

- Phase 7.4 adds 9 new tests
- Total tests: **201 passing**

### Key Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_toroidal_matrix` |
| `magic/src/magic.f90` | Added call to new dump function |
| `tests/test_toroidal_matrix.py` | New test file for toroidal matrix verification |

---

## Phase 7.4 (continued): Poloidal-Pressure Coupled Matrix - COMPLETED ✓

The poloidal-pressure matrix (wpMat) is a 2×2 block matrix of size (2×n_r_max) × (2×n_r_max):

```
[ M_ww   M_wp ] [ w_new ]   [ RHS_w ]
[ M_pw   M_pp ] [ p_new ] = [ RHS_p ]
```

Where:
- Rows/cols 0 to n_r_max-1: poloidal velocity w
- Rows/cols n_r_max to 2×n_r_max-1: pressure p

### Block Formulas (Boussinesq with beta=0, dLvisc=0, visc=1)

**M_ww (w-w coupling):**
```
dLh*or2*rMat - wimp*hdif*dLh*or2*(d2rMat - dLh*or2*rMat)
```

**M_wp (w-p coupling):** Pressure gradient
```
wimp*(drMat - beta*rMat) → wimp*drMat (beta=0)
```

**M_pw (p-w coupling):**
```
-dLh*or2*drMat - wimp*hdif*dLh*or2*(-d3rMat + dLh*or2*drMat - 2*dLh*or2*or1*rMat)
```

**M_pp (p-p coupling):**
```
-wimp*dLh*or2*rMat
```

### Boundary Conditions (no-slip: ktopv=kbotv=2)

| Row | Condition |
|-----|-----------|
| 0 | w = 0 at CMB |
| n_r_max-1 | w = 0 at ICB |
| n_r_max | dw/dr = 0 at CMB |
| 2×n_r_max-1 | dw/dr = 0 at ICB |

### Tests Added

Created `tests/test_poloidal_matrix.py` with 9 tests:
1. `test_matrix_header` - Verify header values match config
2. `test_wimp_lin1_matches` - Time scheme weight consistency
3. `test_l_test_values` - Test l values are 1, 4, 16
4. `test_matrix_l1` - Exact matrix match for l=1
5. `test_matrix_l4` - Exact matrix match for l=4
6. `test_matrix_l16` - Exact matrix match for l=16
7. `test_boundary_rows_w_dirichlet` - w=0 BC rows have correct structure
8. `test_boundary_rows_dw_dr` - dw/dr=0 BC rows have correct structure
9. `test_l_dependence` - Higher l has larger matrix values

### Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_poloidal_matrix` |
| `magic/src/magic.f90` | Added call to new dump function |
| `tests/test_poloidal_matrix.py` | New test file for poloidal-pressure matrix verification |

### Summary

Phase 7.4 is now complete with both toroidal and poloidal-pressure implicit matrices verified:

| Matrix | Tests | Status |
|--------|-------|--------|
| Toroidal (zMat) | 9 tests | ✓ PASS |
| Poloidal-Pressure (wpMat) | 9 tests | ✓ PASS |

**Total tests: 210 passing**

---

## Phase 7.5: Magnetic Field Implicit Matrices - COMPLETED ✓

The magnetic field implicit matrices (bMat for poloidal B, jMat for toroidal J) have been verified.

### Matrix Formulas

**Bulk Formula (identical for Boussinesq with uniform λ):**
```
dat = rnorm * [dLh*or2*rMat - wimp_lin1*opm*λ*hdif_B*dLh*or2*(d2rMat - dLh*or2*rMat)]
```

**Key differences:**
- jMat has extra `dLlambda*drMat` term, but dLlambda=0 for uniform conductivity
- Thus bMat and jMat bulk are identical for Boussinesq

### Boundary Conditions (Insulating: ktopb=kbotb=1)

| Matrix | CMB (row 0) | ICB (row n_r_max-1) |
|--------|-------------|---------------------|
| bMat | `drMat + l*or1*rMat` (potential field) | `drMat - (l+1)*or1*rMat` (potential field) |
| jMat | `rMat` (Dirichlet, aj=0) | `rMat` (Dirichlet, aj=0) |

### Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| opm | 0.2 | 1/Pm = 1/5 (magnetic diffusivity) |
| lambda | 1.0 | Uniform conductivity |
| dLlambda | 0.0 | d(log λ)/dr = 0 |
| hdif_B | 1.0 | No hyperdiffusion |

### Tests Added

Created `tests/test_magnetic_matrix.py` with 14 tests:
1. `test_matrix_header` - Header values match config
2. `test_opm_value` - opm = 0.2 (1/Pm)
3. `test_wimp_lin1_matches` - Time scheme weight consistency
4. `test_l_test_values` - Test l values are 1, 4, 16
5. `test_bMat_l1` - Exact bMat match for l=1
6. `test_jMat_l1` - Exact jMat match for l=1
7. `test_bMat_l4` - Exact bMat match for l=4
8. `test_jMat_l4` - Exact jMat match for l=4
9. `test_bMat_l16` - Exact bMat match for l=16
10. `test_jMat_l16` - Exact jMat match for l=16
11. `test_bulk_identical_for_boussinesq` - bMat/jMat bulk identical when dLlambda=0
12. `test_jMat_boundary_dirichlet` - jMat has Dirichlet BCs
13. `test_bMat_potential_field_bc` - bMat/jMat BCs differ
14. `test_l_dependence` - Higher l has larger values

### Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_magnetic_matrix`, imported ktopb, kbotb |
| `magic/src/magic.f90` | Added call to new dump function |
| `tests/test_magnetic_matrix.py` | New test file for magnetic matrix verification |

### Summary

All implicit matrices for the time stepping are now verified:

| Matrix | Field | Tests | Status |
|--------|-------|-------|--------|
| sMat | Entropy | 10 tests | ✓ PASS |
| zMat | Toroidal velocity | 9 tests | ✓ PASS |
| wpMat | Poloidal velocity + Pressure | 9 tests | ✓ PASS |
| bMat | Poloidal magnetic field | 6 tests | ✓ PASS |
| jMat | Toroidal magnetic field | 6 tests | ✓ PASS |

**Total tests: 224 passing**

---

## Phase 7.6: RHS Assembly (set_imex_rhs)

### Overview

Verified the `set_imex_rhs` function that assembles the right-hand side for implicit time stepping. This is the formula that combines the old solution, implicit terms, and explicit terms into the RHS that gets passed to the matrix solver.

### Key Discovery: SINGLEMAT Mode

The benchmark uses `anelastic_flavour='SINGLEMAT'` which sets `l_single_matrix=.true.`. In this mode:
- Entropy (s), poloidal velocity (w), and pressure (p) are solved **together** in a single matrix per l-value
- The code path goes through `updateWPS.f90` instead of separate `updateS.f90` and `updateWP.f90`
- The update subroutine is called at `LMLoop.f90:225` only when `.not. l_single_matrix`

### RHS Assembly Formula

For CNAB2 time scheme:
```
rhs = wimp(1)*old(:,:,1) + wimp_lin(2)*impl(:,:,1)
    + wexp(1)*expl(:,:,1) + wexp(2)*expl(:,:,2)
```

**Source files:**
- `multistep_schemes.f90:424-471` - `set_imex_rhs` implementation
- `updateWPS.f90:158-161` - Where set_imex_rhs is called in single_matrix mode
- `time_array.f90` - Defines `type_tarray` structure

### Time Scheme Weights for CNAB2

With `alpha=0.6` and `dt=1e-4`:

| Weight | Formula | Value |
|--------|---------|-------|
| wimp(1) | 1.0 (always) | 1.0 |
| wimp_lin(2) | dt * (1-alpha) | 4.0e-5 |
| wexp(1) | dt * (1 + alpha/2) | 1.5e-4 |
| wexp(2) | dt * (-alpha/2) | -5.0e-5 |

### Key Relationships
- `wexp(1) + wexp(2) = dt` (explicit weights sum to timestep)
- `wimp_lin(2) > 0` (positive for implicit stability)
- `wexp(1) > 0`, `wexp(2) < 0` (Adams-Bashforth extrapolation)

### type_tarray Structure

The `type_tarray` holds time-stepping data for each field:
```fortran
type :: type_tarray
   complex(cp), allocatable :: old(:,:,:)   ! old solution states
   complex(cp), allocatable :: impl(:,:,:)  ! implicit RHS terms
   complex(cp), allocatable :: expl(:,:,:)  ! explicit RHS terms
end type
```

For CNAB2: `nold=1`, `nimp=1`, `nexp=2`

### Tests Added

Created `tests/test_rhs_assembly.py` with 12 tests:
1. `test_time_scheme_params` - CNAB2 has nold=1, nimp=1, nexp=2
2. `test_time_weights_cnab2` - Weight values and signs are correct
3. `test_rhs_shape` - Output shape is (153, 33)
4. `test_rhs_formula_exact` - Full array exact match with Fortran
5. `test_rhs_at_lm_0` - RHS at l=0, m=0 matches formula
6. `test_rhs_at_l4_m0` - RHS at l=4, m=0 matches formula
7. `test_rhs_at_l16_m16` - RHS at highest mode matches formula
8. `test_rhs_real_part` - Real part matches exactly
9. `test_rhs_imag_part` - Imaginary part matches exactly
10. `test_input_arrays_non_zero` - Sanity check on inputs
11. `test_wimp_lin_positive` - Implicit weight is positive
12. `test_weights_sum_to_dt` - wexp(1) + wexp(2) = dt

### Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_rhs_assembly`, `l_rhs_dumped` flag |
| `magic/src/updateWPS.f90` | Added debug dump call after set_imex_rhs |
| `tests/test_rhs_assembly.py` | New test file for RHS assembly verification |

### Summary

The RHS assembly formula is now verified:
- The Python `set_imex_rhs` function produces **exact** numerical match with Fortran
- This confirms that time-stepping weights and array indexing are correct
- The formula is critical for IMEX time integration stability

**Total tests: 236 passing**

---

## Phase 7.7: Linear Solve (updateWPS)

### Overview

Verified the linear solve step that produces updated field coefficients (w, p, s) from the assembled RHS. In SINGLEMAT mode, all three fields are coupled and solved together.

### Solve Flow in updateWPS

1. **RHS Assembly**: `set_imex_rhs` combines old solution with implicit/explicit terms
2. **Boundary Conditions**: Applied at specific rows (1, n_r, n_r+1, 2*n_r, 2*n_r+1, 3*n_r)
3. **Pre-conditioning**: `rhs = rhs * wpsMat_fac(:,1)` (row equilibration)
4. **LU Solve**: `solve_mat(wpsMat, pivot, rhs)` applies LU factorization
5. **Post-conditioning**: `solution = solution * wpsMat_fac(:,2)` (column equilibration)
6. **Store Solution**: Copy back to w, p, s arrays

### Custom LU Factorization (algebra.f90)

The code uses a custom LU implementation (not LAPACK):
- `prepare_mat`: Gaussian elimination with partial pivoting
- Diagonal stores **inverse** of pivot elements (for efficiency)
- `solve_mat`: Forward/backward substitution with row permutation

### Matrix Pre-conditioning

Row and column equilibration for numerical stability:
```fortran
wpsMat_fac(nR,1) = 1/max(abs(row nR))   ! row scaling
wpsMat_fac(nR,2) = 1/max(abs(col nR))   ! column scaling
```

### Solution Structure

For l=0, m=0 (first timestep):
- **w(l=0)** = 0 (spherical symmetry, poloidal velocity is zero for l=0)
- **p(l=0,CMB)** = -201851.96... (large pressure at outer boundary)
- **p(l=0,ICB)** = 69.29... (pressure at inner boundary)
- **s(l=0,CMB)** = 10.54... (entropy at outer boundary)
- **s(l=0,ICB)** ≈ 0 (numerical precision)

### Array Ordering Note

Fortran writes arrays in column-major order. When reading in Python:
```python
# Must use order="F" to match Fortran memory layout
array = data.reshape(n_lm, n_r, order="F")
```

### Tests Added

Created `tests/test_linear_solve.py` with 13 tests:
1. `test_solution_shape` - Shapes are (153, 33)
2. `test_w_l0_is_zero` - l=0 poloidal velocity is zero
3. `test_entropy_boundary_conditions` - BCs are satisfied
4. `test_pressure_has_values` - Pressure is non-zero
5. `test_entropy_has_values` - Entropy is non-zero
6. `test_m0_modes_are_real` - m=0 modes are purely real
7. `test_solution_finite` - No NaN/Inf values
8. `test_chebyshev_dealiasing` - High modes handled correctly
9. `test_specific_values_w` - w values match Fortran exactly
10. `test_specific_values_p` - p values match Fortran exactly
11. `test_specific_values_s` - s values match Fortran exactly
12. `test_dimensions_match` - RHS and solution dimensions match
13. `test_rhs_and_solution_shapes` - Array shapes consistent

### Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_linear_solve`, `l_solve_dumped` flag |
| `magic/src/updateWPS.f90` | Added solve dump call after parallel solve loop |
| `tests/test_linear_solve.py` | New test file for linear solve verification |

### Summary

The linear solve solution is now captured and verified:
- Solution arrays (w, p, s) match Fortran output exactly
- Boundary conditions are properly applied
- m=0 modes are real-valued (as expected for axisymmetric component)
- This establishes baseline for Python solver implementation

**Total tests: 249 passing**

---

## Phase 7.8: Radial Derivatives

### Overview

Verified the radial derivatives computed after the linear solve. These derivatives are needed for the implicit RHS of the next timestep. The computation involves:
1. Inverse DCT (Chebyshev to physical space)
2. Radial derivative computation using `get_ddr` and `get_dddr`
3. Chain rule for radial mapping

### Key Functions

**get_ddr (radial_derivatives.f90)**
Computes first and second radial derivatives:
```fortran
! Transform to Chebyshev space
call costf1(f)
! Compute derivative in Chebyshev space
df_cheb = d1 @ f_cheb
ddf_cheb = d2 @ f_cheb
! Transform back to physical space
call costf1(df_cheb)
call costf1(ddf_cheb)
! Apply chain rule
df = drx * df_cheb
ddf = drx² * ddf_cheb + ddrx * df_cheb
```

**get_dddr (radial_derivatives.f90)**
Computes first, second, and third radial derivatives using similar process.

### Derivative Values Verified

For l=0, m=0 at CMB (outer boundary):
- **ds/dr** = -1.2407176956338946 (negative, entropy decreases outward)
- **dp/dr** = 14375.521627367241 (pressure gradient)
- **dw/dr** = 0 (l=0 poloidal velocity is zero)
- **d²w/dr²** = 0 (l=0 second derivative also zero)

### Tests Added

Created `tests/test_radial_derivatives.py` with 18 tests:

**TestDerivativeShapes (3 tests)**
1. `test_dimensions` - n_lm=153, n_r=33
2. `test_s_phys_shape` - Entropy physical shape correct
3. `test_derivative_shapes` - All derivative arrays have correct shape

**TestPhysicalSpaceSolution (4 tests)**
4. `test_s_phys_at_boundaries` - Entropy boundary conditions
5. `test_w_phys_l0_is_zero` - l=0 poloidal velocity is zero
6. `test_p_phys_at_cmb` - Pressure at CMB in physical space
7. `test_m0_modes_real` - m=0 modes are purely real

**TestRadialDerivatives (8 tests)**
8. `test_ds_has_values` - Entropy derivative is non-zero
9. `test_ds_l0_at_cmb` - Specific ds value matches Fortran
10. `test_dw_l0_is_zero` - dw(l=0) is zero
11. `test_ddw_l0_is_zero` - ddw(l=0) is zero
12. `test_dp_has_values` - Pressure derivative is non-zero
13. `test_dp_l0_at_cmb` - Specific dp value matches Fortran
14. `test_derivatives_finite` - No NaN/Inf values
15. `test_m0_derivatives_real` - m=0 derivatives are purely real

**TestDerivativeConsistency (1 test)**
16. `test_dimensions_match` - Chebyshev and physical space dimensions match

**TestEntropyGradient (2 tests)**
17. `test_ds_sign_at_cmb` - Entropy gradient is negative at CMB
18. `test_ds_magnitude_reasonable` - Entropy gradient has reasonable magnitude

### Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_radial_derivatives`, `l_deriv_dumped` flag |
| `magic/src/updateWPS.f90` | Added derivative dump call after `get_single_rhs_imp` |
| `tests/test_radial_derivatives.py` | New test file for radial derivative verification |

### Summary

The radial derivatives are now captured and verified:
- Physical space solution after inverse DCT matches Fortran
- First derivatives (ds, dw, dp) match exactly
- Second derivatives (ddw) match exactly
- l=0 modes for velocity derivatives are properly zero
- m=0 modes are purely real

**Total tests: 267 passing**

---

## Phase 7.9: Implicit RHS Computation

### Overview

Verified the implicit RHS terms (`dsdt%impl`, `dwdt%impl`, `dpdt%impl`) computed by `get_single_rhs_imp`. These terms are stored for use in the next timestep's RHS assembly via the IMEX scheme.

Also verified the "old" state storage (`dsdt%old`, `dwdt%old`, `dpdt%old`) which captures the current solution state for time integration.

### Key Formulas (Boussinesq)

**Entropy Implicit RHS (`dsdt%impl`):**
```
dsdt%impl = opr * hdif_S * kappa * (d²s/dr² + 2/r * ds/dr - l(l+1)/r² * s)
```

**Poloidal Velocity Implicit RHS (`dwdt%impl`):**
```
Dif = hdif_V * dL * or2 * (ddw - dL*or2*w)
Pre = -dp
Buo = BuoFac * rho0 * rgrav * s

dwdt%impl = Pre + Buo + Dif
```

Note: For l=0, the diffusion term vanishes (dL=0), but buoyancy and pressure remain:
`dwdt%impl(l=0) = -dp + BuoFac*rho0*rgrav*s`

**Pressure Implicit RHS (`dpdt%impl`):**
```
dpdt%impl = dL * or2 * p + hdif_V * dL * or2 * (-dddw + dL*or2*dw - 2*dL/r³*w)
```

For l=0, dL=0, so `dpdt%impl(l=0) = 0`.

**Old State Storage:**
```
dsdt%old = s           (entropy in physical space)
dwdt%old = dL * or2 * w  (scaled poloidal velocity)
dpdt%old = -dL * or2 * dw  (scaled poloidal derivative)
```

### Dump Contents

The `impl_rhs.bin` file contains:
1. `dsdt%impl` - entropy implicit RHS
2. `dsdt%old` - old entropy state
3. `dwdt%impl` - poloidal velocity implicit RHS
4. `dwdt%old` - old poloidal state
5. `dpdt%impl` - pressure implicit RHS
6. `dpdt%old` - old pressure state
7. `s, ds, dds` - entropy and derivatives in physical space
8. `w, dw, ddw, dddw` - poloidal velocity and derivatives
9. `p, dp, ddp` - pressure and derivatives

### Key Values at First Timestep

| Field | Location | Value | Description |
|-------|----------|-------|-------------|
| dsdt%impl(l=0, mid) | Bulk | ~6.4e-13 | Small (conductive profile near equilibrium) |
| dwdt%impl(l=0, CMB) | CMB | ~3541 | Buoyancy + pressure (non-zero for l=0) |
| dpdt%impl(l=0) | All | 0 | Zero because dL=0 |
| dds(l=0, CMB) | CMB | 1.613 | d²s/dr² at CMB |
| ddp(l=0, CMB) | CMB | 1.21e7 | d²p/dr² at CMB (large hydrostatic pressure) |

### Tests Added

Created `tests/test_impl_rhs.py` with 6 tests that verify **exact numerical equivalence**:

**TestEntropyImplicitRHS (1 test)**
1. `test_dsdt_impl_exact` - Computes `dsdt%impl = opr * hdif_S(l) * kappa * (dds + 2*or1*ds - dL*or2*s)` in Python and verifies exact match with Fortran

**TestPoloidalImplicitRHS (1 test)**
2. `test_dwdt_impl_exact` - Computes `dwdt%impl = Pre + Buo + Dif` (full Fortran formula) in Python and verifies exact match

**TestPressureImplicitRHS (1 test)**
3. `test_dpdt_impl_exact` - Computes `dpdt%impl = dL*or2*p + hdif_V(l)*visc*dL*or2*(...dddw...)` in Python and verifies exact match

**TestOldStateStorage (3 tests)**
4. `test_dsdt_old_exact` - Verifies `dsdt%old = s` exactly
5. `test_dwdt_old_exact` - Verifies `dwdt%old = dL * or2 * w` exactly
6. `test_dpdt_old_exact` - Verifies `dpdt%old = -dL * or2 * dw` exactly

### Key Fix: lo_map vs st_map

The Fortran dump uses `lo_map%lm2l` ordering (output ordering), not `st_map%lm2l` (spherical transform ordering). The dump was updated to include `lo_map%lm2l` with the data, and tests now use the correct mapping.

### Files Modified

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_phase7_impl_rhs`, `l_impl_rhs_dumped` flag, imported `lo_map`, dumps `lo_map%lm2l` |
| `magic/src/updateWPS.f90` | Added implicit RHS dump call after `get_single_rhs_imp` |
| `tests/test_impl_rhs.py` | New test file for implicit RHS verification with exact formula matching |

### Key Discoveries

1. **lo_map vs st_map**: The time stepping uses `lo_map` (local/output ordering) where lm=1 has l=0, lm=2 has l=15. This is different from `st_map` (spherical transform ordering).

2. **l=0 dwdt%impl is NOT zero**: Unlike the diffusion term which vanishes for l=0 (dL=0), the buoyancy and pressure terms remain active: `dwdt%impl(l=0) = -dp + BuoFac*rho0*rgrav*s`

3. **Old state uses physical space values**: The old state storage happens after the DCT transform, so all values are in physical space.

### Summary

The implicit RHS computation in `get_single_rhs_imp` is now verified with **exact numerical equivalence**:
- Python formulas match Fortran line by line
- No fudge factors or loose tolerances
- Tolerance is 100*machine_epsilon (~2e-14 relative)

**Total tests: 273 passing**

---

## Phase 8: WPS Matrix and Solve (SINGLEMAT Mode)

### 8.1 WPS Matrix Construction

The SINGLEMAT mode couples poloidal velocity (w), pressure (p), and entropy (s) in a single 3x3 block matrix solve per l-degree.

**Matrix Structure** (`3*n_r_max x 3*n_r_max`):
```
[ M_ww   M_wp   M_ws ]
[ M_pw   M_pp   M_ps ]
[ M_sw   M_sp   M_ss ]
```

**Implemented in**: `pydynamo/matrices.py:compute_wps_matrix`

Key components:
- **WP-block**: Poloidal-pressure coupling from `compute_poloidal_matrix`
- **S-block**: Entropy diffusion from `compute_entropy_matrix`
- **M_ws (buoyancy)**: `-wimp*BuoFac*rgrav*rho0*rMat` (couples entropy to momentum)
- **M_sw (advection)**: `wimp*dLh*or2*dentropy0*orho1*rMat` (zero for benchmark since dentropy0=0)
- **M_ps, M_sp**: Zero for Boussinesq (no pressure-entropy coupling)

**Verified** against Fortran dumps for l=1, l=4, l=16 with max diff ~10^-11.

### 8.2 solve_wps Implementation

**Implemented in**: `pydynamo/solve.py:solve_wps`

The solve handles two cases:
1. **l=0**: Special case requiring ps0_matrix (2x2 for pressure-entropy only, since w=0)
2. **l>=1**: Full 3x3 WPS matrix solve using torch.linalg.solve

### 8.3 l=0 Special Handling

For l=0 (spherically symmetric mode):
- Poloidal velocity w is identically zero (no spherically symmetric flow)
- Pressure and entropy are solved with a 2x2 "ps0Mat"
- The 3x3 WPS matrix is singular for l=0 (dLh=0 makes it rank-deficient)

**Not yet implemented**: `compute_ps0_matrix` function

### 8.4 Boundary Condition Handling

The Fortran solve includes boundary condition insertion in the RHS:

1. **w boundaries** (rows 0 and n_r_max-1):
   - `rhs_w[0] = topv(l,m)` (CMB velocity BC)
   - `rhs_w[n_r-1] = botv(l,m)` (ICB velocity BC)

2. **p boundaries** (rows n_r_max and 2*n_r_max-1):
   - `rhs_p[0] = 0` (pressure at CMB)
   - `rhs_p[n_r-1] = 0` (pressure at ICB)

3. **s boundaries** (rows 2*n_r_max and 3*n_r_max-1):
   - `rhs_s[0] = tops(l,m)` (entropy at CMB)
   - `rhs_s[n_r-1] = bots(l,m)` (entropy at ICB)

**Not yet implemented**: Boundary condition insertion in pydynamo

### 8.5 Preconditioning

The Fortran applies row/column scaling for numerical stability:
- Before solve: `rhs = rhs * row_scale`
- After solve: `x = x * col_scale`

This is optional for correctness but needed for exact match.

### 8.6 Test Results

**Roundtrip tests pass**: Verified `A @ solve(A, b) = b` with relative error < 10^-10
- `test_roundtrip_l4`: PASSED
- `test_roundtrip_l16`: PASSED
- `test_matrix_condition_numbers`: PASSED (cond < 10^15 for l>=1)

**Fortran comparison tests**: SKIPPED (require BC handling)

### 8.7 Files Changed

| File | Changes |
|------|---------|
| `magic/src/debug_output.f90` | Added `dump_wps_matrix`, `dump_buoyancy_params`, `dump_wps_rhs` |
| `magic/src/updateWPS.f90` | Added calls to dump routines |
| `src/pydynamo/matrices.py` | Added `compute_wps_matrix` |
| `src/pydynamo/solve.py` | Added `solve_wps` |
| `tests/test_wps_matrix.py` | Tests for WPS matrix construction |
| `tests/test_wps_solve.py` | Tests for WPS solve (roundtrip + skipped Fortran comparison) |

### 8.8 Next Steps

1. Implement `compute_ps0_matrix` for l=0 special case
2. Implement boundary condition insertion in RHS assembly
3. Enable skipped Fortran comparison tests

## 9. PS0 Matrix and Boundary Conditions (2026-01-15)

### 9.1 PS0 Matrix Implementation

Implemented `compute_ps0_matrix` for the l=0 special case where poloidal velocity w=0. The PS0 system is a 2x2 block matrix:

```
[ M_ss   M_sp ] [ s_new ]   [ rhs_s ]
[ M_ps   M_pp ] [ p_new ] = [ rhs_p ]
```

- **SS block**: Entropy diffusion (same formula as entropy matrix for l=0)
- **SP block**: Zero (entropy doesn't depend on pressure for Boussinesq)
- **PS block**: Hydrostatic equilibrium `-BuoFac * rho0 * rgrav * rMat`
- **PP block**: Pressure equation `drMat - beta*rMat` (beta=0 for Boussinesq)

### 9.2 Bug Fix: Time Scheme Parsing

Found and fixed a critical bug in `test_ps0_matrix.py`:

**Issue**: The `read_time_scheme()` function was reading `alpha=0.6` instead of `wimp_lin[0]=6e-05`, causing 10000x error in SS block.

**Root cause**: Incorrect binary parsing - skipped fields (alpha, dt1, dt2, wimp array) before wimp_lin.

**Fix**: Updated parsing to match `test_wps_matrix.py`:
```python
# Wrong (skipped to offset 12, read as wimp_lin)
wimp_lin[0] = 0.6  # Actually alpha!

# Correct (proper offset calculation)
wimp_lin[0] = 6e-05
```

### 9.3 Boundary Condition Functions

Added two new functions to `src/pydynamo/solve.py`:

1. **`apply_wps_boundary_conditions(rhs_w, rhs_p, rhs_s, tops, bots)`**
   - Sets w=0 at both boundaries (non-penetration)
   - Sets dw=0 at both boundaries (no-slip)
   - Sets s=tops at CMB, s=bots at ICB

2. **`apply_ps0_boundary_conditions(rhs_s, rhs_p, tops, bots)`**
   - Sets s BCs at boundaries
   - Sets p(r_cmb)=0 (Dirichlet pressure)

### 9.4 Test Data Inconsistency Discovery

**Critical finding**: The Fortran dumps `wps_rhs.bin` and `linear_solve_solution.bin` were captured at different time steps, making them incompatible for direct comparison.

**Evidence**:
- Computed RHS from Fortran solution (l=16, lm=131): |w|=106, |p|=797
- Dumped RHS: |w|=6.08, |p|=16.9
- Factor of ~17 difference

**Verification**: Derived RHS from Fortran solution and solved:
- Relative error: 5.8e-16 (machine precision)
- Confirms solve implementation is correct

### 9.5 Test Results

| Test | Status | Notes |
|------|--------|-------|
| `test_ps0_matrix_shape` | PASS | |
| `test_ps0_matrix_vs_fortran` | PASS | All blocks match |
| `test_ps0_matrix_ss_block` | PASS | Entropy diffusion |
| `test_ps0_matrix_ps_block` | PASS | Hydrostatic equilibrium |
| `test_ps0_matrix_pp_block` | PASS | Pressure equation |
| `test_solve_with_fortran_matrix` | PASS | Machine precision roundtrip |
| `test_roundtrip_l4` | PASS | |
| `test_roundtrip_l16` | PASS | |
| `test_solve_wps_entropy` | SKIP | Inconsistent test data |
| `test_solve_wps_pressure` | SKIP | Inconsistent test data |
| `test_solve_wps_poloidal` | SKIP | Inconsistent test data |

### 9.6 Files Changed

| File | Changes |
|------|---------|
| `src/pydynamo/matrices.py` | Added `compute_ps0_matrix` |
| `src/pydynamo/solve.py` | Added `apply_wps_boundary_conditions`, `apply_ps0_boundary_conditions` |
| `tests/test_ps0_matrix.py` | New test file, fixed `read_time_scheme` parsing |
| `tests/test_wps_solve.py` | Added `test_solve_with_fortran_matrix`, updated skip reasons |
| `magic/src/debug_output.f90` | Added `dump_ps0_matrix` |
| `magic/src/updateWPS.f90` | Added PS0 matrix dump call |

### 9.7 Next Steps

1. Re-dump Fortran RHS and solution at same time step for consistent test data
2. Or implement full time step in Python and compare end-to-end

---

## 10. Magnetic Field Solve (2026-01-15)

### 10.1 solve_magnetic Implementation

Added `solve_magnetic` function to `src/pydynamo/solve.py` for solving the magnetic field equations:

```python
def solve_magnetic(
    bMat: torch.Tensor,
    jMat: torch.Tensor,
    rhs_b: torch.Tensor,
    rhs_aj: torch.Tensor,
    lm2l: torch.Tensor,
    l_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve magnetic field equations for each spherical harmonic mode.

    The magnetic field equations are:
        bMat @ b_new = rhs_b  (poloidal magnetic field)
        jMat @ aj_new = rhs_aj  (toroidal magnetic field)
    """
    b_new = solve_linear(bMat, rhs_b, lm2l, l_values)
    aj_new = solve_linear(jMat, rhs_aj, lm2l, l_values)
    return b_new, aj_new
```

### 10.2 Magnetic Boundary Conditions

Added `apply_magnetic_boundary_conditions` function:
- Sets poloidal magnetic (b) BC values at boundaries
- Sets toroidal magnetic (aj) BC values at boundaries
- For insulating boundaries (ktopb=kbotb=1), aj=0 at both boundaries

### 10.3 Test Results

Created `tests/test_magnetic_solve.py` with 6 tests:

| Test | Status | Notes |
|------|--------|-------|
| `test_roundtrip_l4` | PASS | A @ solve(A, b) = b |
| `test_roundtrip_l16` | PASS | Higher l also works |
| `test_matrix_condition_numbers` | PASS | cond < 10^15 for l>=1 |
| `test_apply_magnetic_boundary_conditions_zeros` | PASS | Default zeros applied |
| `test_apply_magnetic_boundary_conditions_custom` | PASS | Custom BC values work |
| `test_inputs_not_modified` | PASS | Input arrays unchanged |

### 10.4 Files Changed

| File | Changes |
|------|---------|
| `src/pydynamo/solve.py` | Added `solve_magnetic`, `apply_magnetic_boundary_conditions` |
| `tests/test_magnetic_solve.py` | New test file |

### 10.5 Summary

All solve functions are now implemented:

| Field | Matrix | Solve Function | Status |
|-------|--------|----------------|--------|
| Entropy | sMat | `solve_entropy` | ✓ |
| Toroidal velocity | zMat | `solve_toroidal` | ✓ |
| Poloidal velocity + Pressure | wpMat | `solve_poloidal` | ✓ |
| WPS coupled | wpsMat | `solve_wps` | ✓ |
| Poloidal magnetic | bMat | `solve_magnetic` | ✓ |
| Toroidal magnetic | jMat | `solve_magnetic` | ✓ |

**Total tests: 300 passing (3 skipped)**

### 10.6 Next Steps

1. Implement full time stepping loop
2. Test complete time step against Fortran end-to-end

---

## 11. Time Stepping Integration (2026-01-15)

### 11.1 timestep.py Module

Created `src/pydynamo/timestep.py` with high-level time stepping functions:

**Core Functions:**

1. `compute_cnab2_weights(alpha, dt)` - Compute CNAB2 time scheme weights
2. `update_toroidal(z, z_impl, z_expl, z_expl_old, zMat, weights, ...)` - Update toroidal velocity
3. `update_wps(w, p, s, ..., wpsMat, ps0Mat, weights, ...)` - Update coupled WPS system
4. `update_magnetic(b, aj, ..., bMat, jMat, weights, ...)` - Update magnetic field
5. `do_single_timestep(...)` - Execute a complete time step

**Time Scheme Weights (CNAB2 with alpha=0.6, dt=1e-4):**

| Weight | Formula | Value |
|--------|---------|-------|
| wimp1 | 1.0 | 1.0 |
| wimp_lin1 | alpha * dt | 6e-5 |
| wimp_lin2 | (1-alpha) * dt | 4e-5 |
| wexp1 | 1.5 * dt | 1.5e-4 |
| wexp2 | -0.5 * dt | -5e-5 |

### 11.2 Tests

Created `tests/test_timestep.py` with 7 tests:

| Test | Status | Description |
|------|--------|-------------|
| `test_weights_alpha_06` | PASS | CNAB2 weights with alpha=0.6 |
| `test_weights_alpha_05` | PASS | CNAB2 weights with alpha=0.5 |
| `test_weights_sum` | PASS | wexp1 + wexp2 = dt |
| `test_update_roundtrip` (toroidal) | PASS | BC enforced in physical space |
| `test_deterministic` (toroidal) | PASS | Same inputs → same outputs |
| `test_update_roundtrip` (magnetic) | PASS | BC enforced in physical space |
| `test_full_timestep_runs` | PASS | Complete timestep with all fields |

### 11.3 Boundary Condition Verification

**Key insight:** The implicit matrices enforce boundary conditions in physical space, not coefficient space. The test verifies this by:
1. Solving with random RHS (boundary rows set to 0)
2. Transforming solution to physical space via DCT
3. Checking that physical space values at boundaries are zero

### 11.4 Files Changed

| File | Changes |
|------|---------|
| `src/pydynamo/timestep.py` | New time stepping integration module |
| `tests/test_timestep.py` | New test file with 7 tests |

### 11.5 Summary

All time stepping components are now integrated:

| Component | Module | Status |
|-----------|--------|--------|
| IMEX RHS assembly | `time_stepping.set_imex_rhs` | ✓ |
| Toroidal solve | `solve.solve_toroidal` | ✓ |
| WPS coupled solve | `solve.solve_wps` | ✓ |
| Magnetic solve | `solve.solve_magnetic` | ✓ |
| Boundary conditions | `solve.apply_*_boundary_conditions` | ✓ |
| Time step integration | `timestep.do_single_timestep` | ✓ |

**Total tests: 307 passing (3 skipped)**

### 11.6 Remaining Work

1. **L=0 handling**: The full timestep test currently excludes l=0 modes. The l=0 case requires special handling with PS0 matrix (no poloidal velocity).

2. **Fortran comparison**: Need consistent Fortran dumps (RHS and solution from same timestep) to verify end-to-end.

3. **Radial loop integration**: All explicit RHS components are implemented and tested individually:
   - Spectral → Physical: `torpol_to_spat` ✓
   - Nonlinear products: `compute_vxb`, `compute_lorentz_force`, `compute_vs`, `compute_advection_curl` ✓
   - Physical → Spectral: `spat_to_qst` ✓
   - Coriolis: `compute_pol_coriolis`, `compute_tor_coriolis` ✓
   - Explicit RHS: `get_*_rhs_exp` functions ✓

   **Missing**: High-level `radial_loop()` function that chains these together for all radial points.

4. **Implicit RHS update**: After each solve, compute new implicit RHS for next timestep using `get_*_rhs_imp` functions (these are also implemented and tested).

---

## 12. Completing PyDynamo Port (2026-01-15)

### 12.1 Phase 1: Pressure Explicit RHS (Complete)

Added `get_pressure_rhs_exp` function to `momentum.py`:

```python
def get_pressure_rhs_exp(AdvtLM, dLh):
    """Compute pressure explicit RHS (advection term only).
    dpdt_exp = -dLh * AdvtLM
    """
    return -dLh.to(CDTYPE) * AdvtLM
```

Matches Fortran `get_td.f90:336` advection component.

**Test**: `test_momentum_exp.py::test_pressure_explicit_rhs` - PASSED

### 12.2 Phase 2: Pressure Coriolis (Complete)

Added `compute_pressure_coriolis` function to `coriolis.py`:

```python
def compute_pressure_coriolis(Wlm, dWlm, Zlm, dPhi, dLh,
                               dTheta3S, dTheta3A,
                               lm2lmS, lm2lmA, or1, or2, CorFac):
    """Compute pressure Coriolis term.
    CorPressure = 2*CorFac*or2 * (
        -dPhi * (dw + or1*dLh*w)
        + dTheta3A * z(lmA)
        + dTheta3S * z(lmS)
    )
    """
```

Matches Fortran `get_td.f90:355-368` Coriolis contribution.

**Test**: `test_coriolis.py::test_pressure_coriolis` - PASSED

### 12.3 Current Test Status

**Total tests: 309 passing (3 skipped)**

All explicit RHS building blocks are now complete:

| Component | Function | Status |
|-----------|----------|--------|
| Poloidal advection | `get_pol_rhs_exp` | ✓ |
| Toroidal advection | `get_tor_rhs_exp` | ✓ |
| Pressure advection | `get_pressure_rhs_exp` | ✓ |
| Poloidal Coriolis | `compute_pol_coriolis` | ✓ |
| Toroidal Coriolis | `compute_tor_coriolis` | ✓ |
| Pressure Coriolis | `compute_pressure_coriolis` | ✓ |
| Entropy explicit | `get_entropy_rhs_exp` | ✓ |
| Magnetic explicit | `get_db_rhs_exp`, `get_dj_rhs_exp` | ✓ |

### 12.4 Next Steps

**Phase 3**: Create `radial_loop.py` with `compute_explicit_rhs()` that chains:
1. Spectral → Physical transforms for all fields
2. Nonlinear products in physical space
3. Physical → Spectral transforms
4. Coriolis terms (spectral)
5. Assembly of full explicit RHS

**Phase 4**: Create `simulation.py` with main loop integrating all components.
