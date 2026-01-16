# Phase 2: Spectral Transforms - Detailed Plan

## Overview

Port the spectral transform machinery from Fortran to PyTorch. All implementations must use PyTorch operations only (no scipy/numpy for computation) to enable GPU execution.

**Build flags determine code paths:**
- `USE_SHTNS=no` → Use `sht_native.f90` (not shtns.f90)
- `USE_DCTLIB=JW` → Use `cosine_transform_odd.f90` (JW = John Wahr, not FFTW)
- `USE_FFTLIB=JW` → Use `fft_fac.f90` via `fft.f90` wrapper

**Transform dimensions:**
- n_r_max = 33 (odd, uses Type I DCT)
- n_theta_max = 24
- n_phi_max = 48
- l_max = 16, m_max = 16
- lm_max = 153

**Critical constraint:** All operations must use PyTorch tensors for GPU compatibility.

---

## Step 2.1: FFT in Phi Direction

**Goal:** Port the FFT used for phi-direction transforms.

**Fortran sources:**
- `fft.f90:init_fft(n)` - Initialize factorization and trig tables
- `fft.f90:fft_many(real, complex)` - Forward FFT (physical → spectral)
- `fft.f90:ifft_many(complex, real)` - Inverse FFT (spectral → physical)

**PyTorch implementation:**
- Use `torch.fft.rfft` for forward (real → complex)
- Use `torch.fft.irfft` for inverse (complex → real)
- Must match Fortran normalization exactly

**Testing (one-way, not round-trip):**
1. Create test signal in Fortran
2. Dump input AND output of `fft_many` from Fortran
3. Apply Python `torch.fft.rfft` to same input
4. Compare output element-by-element with Fortran output
5. Repeat separately for `ifft_many` / `torch.fft.irfft`

**Key normalization to verify:**
- Fortran may use different scaling (1/n, 1/sqrt(n), or none)
- Compare a few elements manually to determine the factor

---

## Step 2.2: Legendre Polynomials (Plm)

**Goal:** Compute associated Legendre polynomials at Gauss-Legendre points.

**Fortran sources:**
- `plms_theta.f90:plm_theta()` - Compute Plm for one theta
- `shtransforms.f90:initialize_transforms()` - Precompute Plm array

**Key arrays to compute (all as torch tensors):**
```python
Plm: torch.Tensor   # shape (lm_max, n_theta_max//2), dtype=float64
dPlm: torch.Tensor  # shape (lm_max, n_theta_max//2), dtype=float64
wPlm: torch.Tensor  # Plm * gauss_weight (for quadrature)
wdPlm: torch.Tensor # dPlm * gauss_weight
```

**PyTorch implementation:**
1. Create `src/pydynamo/legendre.py`
2. Implement recurrence relation using torch operations
3. All intermediate computations use torch tensors

**Testing (one-way):**
1. Add Fortran debug output: dump entire Plm array after `initialize_transforms()`
2. Compute Plm in Python
3. Compare every element: `Plm_py[lm, n_theta]` vs `Plm_fortran[lm, n_theta]`
4. Same for dPlm, wPlm, wdPlm

**Recurrence (must match Fortran exactly):**
```
P_l^m computed via:
1. P_m^m = starting value with normalization
2. P_{m+1}^m = recurrence step
3. P_l^m for l > m+1 via three-term recurrence
```

---

## Step 2.3: Chebyshev Transform (DCT-I for odd n)

**Goal:** Port the Type I DCT used for radial transforms using PyTorch only.

**Fortran sources:**
- `cosine_transform_odd.f90:costf_odd_t` - DCT-I implementation

**Why DCT-I for n=33:**
- n_r_max = 33 is odd
- DCT-I is self-inverse (up to scaling)

**PyTorch implementation:**
PyTorch doesn't have built-in DCT, so implement using FFT:

```python
def dct1_torch(x):
    """Type I DCT using FFT.

    DCT-I of length n can be computed via FFT of length 2(n-1).
    """
    n = x.shape[-1]
    # Mirror the input: [x0, x1, ..., x_{n-1}, x_{n-2}, ..., x_1]
    x_extended = torch.cat([x, x.flip(-1)[..., 1:-1]], dim=-1)
    # FFT of mirrored sequence
    X = torch.fft.rfft(x_extended, dim=-1)
    # Take real part (DCT-I coefficients)
    return X[..., :n].real
```

**Testing (one-way):**
1. Create test array on Chebyshev grid in Fortran
2. Dump input to `costf1` AND output from `costf1`
3. Apply Python DCT to same input
4. Compare output element-by-element
5. Test inverse direction separately with different test data

**Normalization:**
- Fortran uses specific scaling factors
- Must determine exact normalization by comparing values

---

## Step 2.4: Scalar SH Transform (Spectral → Physical)

**Goal:** Port `native_sph_to_spat` - convert spherical harmonic coefficients to physical grid.

**Fortran sources:**
- `shtransforms.f90:native_sph_to_spat(Slm, sc, lcut)`

**Algorithm:**
1. Legendre transform: for each m, sum over l weighted by Plm
2. Inverse FFT in phi direction

**PyTorch implementation:**
```python
def sph_to_spat(Slm, Plm, n_theta_max, n_phi_max):
    """
    Slm: complex tensor (lm_max,)
    Returns: real tensor (n_theta_max, n_phi_max)
    """
    # Step 1: Legendre transform (sum over l for each m)
    # Step 2: torch.fft.irfft in phi direction
```

**Testing (one-way):**
1. Create test SH coefficients in Fortran (e.g., set specific modes)
2. Dump Slm input array
3. Call `native_sph_to_spat` in Fortran
4. Dump physical space output array
5. In Python: load Slm, apply transform, compare with Fortran output
6. Test multiple cases:
   - Single mode (l=2, m=0)
   - Single mode (l=5, m=3)
   - Multiple modes
   - Random coefficients

---

## Step 2.5: Scalar SH Transform (Physical → Spectral)

**Goal:** Port `native_spat_to_sph` - convert physical grid to SH coefficients.

**Fortran sources:**
- `shtransforms.f90:native_spat_to_sph(scal, fLM, lcut)`

**Algorithm:**
1. Forward FFT in phi direction
2. Legendre quadrature: weighted sum over theta using wPlm

**Testing (one-way):**
1. Create test physical field in Fortran
2. Dump physical field input
3. Call `native_spat_to_sph` in Fortran
4. Dump Slm output array
5. In Python: load physical field, apply transform, compare with Fortran Slm
6. Test cases:
   - Constant field
   - cos(theta) field (should give l=1, m=0)
   - cos(2*phi) field (should give m=2 modes)
   - Random field

---

## Step 2.6: Scalar SH Round-Trip Verification

**Goal:** Verify transforms are inverses (after one-way tests pass).

**Testing:**
1. Physical → Spectral → Physical: compare with original
2. Spectral → Physical → Spectral: compare with original
3. This should work exactly if one-way tests pass

---

## Step 2.7: Vector SH Transforms (Spectral → Physical)

**Goal:** Port transforms for vector fields.

**Fortran sources:**
- `shtransforms.f90:native_qst_to_spat(Qlm, Slm, Tlm, brc, btc, bpc, lcut)`
- `shtransforms.f90:native_sphtor_to_spat(Slm, Tlm, btc, bpc, lcut)`

**Vector decomposition:**
```
v = ∇×∇×(W r̂) + ∇×(Z r̂)   [poloidal W + toroidal Z]

Components:
v_r = l(l+1)/r² W
v_θ = 1/r ∂W/∂r ∂/∂θ + 1/(r sinθ) ∂Z/∂φ
v_φ = 1/(r sinθ) ∂W/∂r ∂/∂φ - 1/r ∂Z/∂θ
```

**Testing (one-way):**
1. Create test poloidal/toroidal coefficients in Fortran
2. Dump Qlm, Slm, Tlm inputs
3. Call `native_qst_to_spat` in Fortran
4. Dump brc, btc, bpc outputs (3 arrays)
5. In Python: apply transform, compare each component separately
6. If any component differs, that tells us exactly where the bug is

---

## Step 2.8: Vector SH Transforms (Physical → Spectral)

**Goal:** Port inverse vector transforms.

**Fortran sources:**
- `shtransforms.f90:native_spat_to_qst(f, g, h, qLM, sLM, tLM, lcut)`
- `shtransforms.f90:native_spat_to_sph_tor(vt, vp, fLM, gLM, lcut)`

**Testing (one-way):**
1. Create test vector field in Fortran
2. Dump vr, vt, vp inputs
3. Call transform in Fortran
4. Dump spectral outputs
5. Compare Python output with Fortran

---

## Step 2.9: Chebyshev Derivative Matrices

**Goal:** Verify derivative matrices from Phase 1 work correctly with transforms.

**Testing:**
1. Create test function f(r) with known derivative
2. Transform to Chebyshev space
3. Apply derivative matrix
4. Transform back
5. Compare with analytical derivative

---

## Fortran Debug Output to Add

Extend `debug_output.f90` with a new subroutine:

```fortran
subroutine dump_phase2_arrays(output_dir)
    ! Legendre polynomials
    write(funit) Plm(1:lm_max, 1:n_theta_max/2)
    write(funit) dPlm(1:lm_max, 1:n_theta_max/2)

    ! FFT test
    ! ... create test input, call fft_many, dump input and output

    ! DCT test
    ! ... create test input, call costf1, dump input and output

    ! Scalar SH test (spec → phys)
    ! ... create test Slm, call native_sph_to_spat, dump both

    ! Scalar SH test (phys → spec)
    ! ... create test field, call native_spat_to_sph, dump both

    ! Vector SH test
    ! ... create test coefficients, call native_qst_to_spat, dump all
end subroutine
```

---

## Implementation Order

1. **FFT (2.1)** - simplest, use torch.fft directly
2. **Legendre Plm (2.2)** - pure computation, no dependencies
3. **DCT (2.3)** - implement via torch.fft
4. **Scalar SH spec→phys (2.4)** - combines Plm + IFFT
5. **Scalar SH phys→spec (2.5)** - combines FFT + quadrature
6. **Scalar round-trip (2.6)** - verification
7. **Vector SH spec→phys (2.7)** - extends scalar
8. **Vector SH phys→spec (2.8)** - extends scalar
9. **Derivative verification (2.9)** - integration test

**At each step:**
- Write Fortran debug output for that specific transform
- Run Fortran to generate test data
- Implement Python version
- Compare one-way (not round-trip)
- If mismatch: print values, find exact index of first difference
- Do not proceed until exact match achieved

---

## File Structure

```
src/pydynamo/
├── fft.py           # FFT wrappers (torch.fft with Fortran normalization)
├── legendre.py      # Plm, dPlm computation (pure torch)
├── dct.py           # DCT-I via torch.fft
├── sht.py           # Spherical harmonic transforms
│   ├── sph_to_spat()      # Scalar spec → phys
│   ├── spat_to_sph()      # Scalar phys → spec
│   ├── qst_to_spat()      # Vector spec → phys
│   └── spat_to_qst()      # Vector phys → spec
└── transforms.py    # High-level interface combining radial + horizontal

tests/
├── test_fft.py              # One-way FFT tests
├── test_legendre.py         # Plm comparison tests
├── test_dct.py              # One-way DCT tests
├── test_sht_scalar.py       # One-way scalar SH tests
├── test_sht_vector.py       # One-way vector SH tests
└── test_transforms.py       # Combined transform tests
```

---

## Success Criteria

Phase 2 is complete when ALL of these pass:

1. **FFT forward**: Python output matches Fortran output exactly
2. **FFT inverse**: Python output matches Fortran output exactly
3. **Plm arrays**: Every element matches Fortran (within machine epsilon)
4. **dPlm arrays**: Every element matches Fortran
5. **DCT forward**: Python output matches Fortran output exactly
6. **DCT inverse**: Python output matches Fortran output exactly
7. **Scalar SH (spec→phys)**: Python output matches Fortran exactly
8. **Scalar SH (phys→spec)**: Python output matches Fortran exactly
9. **Vector SH (spec→phys)**: All 3 components match Fortran exactly
10. **Vector SH (phys→spec)**: All spectral outputs match Fortran exactly

Every test compares Python vs Fortran directly, not just round-trips.
No fudge factors - trace any discrepancy to source before proceeding.
