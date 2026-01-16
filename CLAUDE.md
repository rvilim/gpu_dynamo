Port the MagIC dynamo simulation (Boussinesq MHD in rotating spherical shell) to PyTorch for GPU execution.

The configuration we want to match is in `magic/samples/dynamo_benchmark/input.nml`

# Fortran Code
You can compile the fortran code by running

cmake .. -DUSE_SHTNS=no -DUSE_OMP=no -DUSE_MPI=no -DUSE_DCTLIB=JW -DUSE_LAPACKLIB=JW -DUSE_FFTLIB=JW

from the magic/build directory assume these are the options we will always use, prune other code paths

You can execute the code by running ./build/magic.exe samples/dynamo_benchmark/input.nml

# Strategy
I want you to do this step by step writing small tests which test for _exact_ numerical equivalence for each field and each variable always.

Don't ever add numerical fudge factors. We want to look at the code and make the python match the operations that the fortran is doing _exactly_ line by line. 

Don't ever move on until the fields agree exactly. If a field doens't agree drill down and find out which component doesn't agree exactly.

Don't run multiple timesteps and hope that equivalence will happen. If numerical equivalence is not happening at a point, always drill down and find out why before moving on.

Again, small tests and drilling down are critical. Testing one timestep as opposed to many is also critical. Test things in as small a unit as possible to derive the source of any disagreement.

I also want you to write a development log called development.md to document your findings as you go

# CRITICAL: Tests Must Test Actual pydynamo Code

**NEVER write tests that implement formulas inline in the test file.**

The goal is to build `pydynamo` - a PyTorch implementation of the Fortran code. Tests must:

1. **Import functions from pydynamo** (e.g., `from pydynamo.entropy import get_entropy_rhs_imp`)
2. **Call those pydynamo functions** with Fortran reference data as input
3. **Compare the pydynamo output** to Fortran reference output

Tests must NOT:
- Implement formulas using numpy/torch directly in the test file
- Just load Fortran data and verify it's "finite" or "reasonable"
- Skip calling actual pydynamo code

**Wrong pattern (DO NOT DO THIS):**
```python
# BAD: Formula implemented in test, not testing pydynamo
def test_dsdt_impl():
    data = load_fortran_data()
    # Computing formula here instead of calling pydynamo!
    computed = opr * hdif_S[l] * kappa * (dds + 2*or1*ds - dL*or2*s)
    assert np.allclose(computed, data['dsdt_impl'])
```

**Correct pattern:**
```python
# GOOD: Testing actual pydynamo function
from pydynamo.entropy import get_entropy_rhs_imp

def test_dsdt_impl():
    data = load_fortran_data()
    # Calling the actual pydynamo implementation
    computed = get_entropy_rhs_imp(s=data['s'], ds=data['ds'], ...)
    assert np.allclose(computed, data['dsdt_impl'])
```

If a function doesn't exist in pydynamo yet, **create it first**, then write the test.

See `PYDYNAMO_AUDIT.md` for the current state of what exists vs what's missing
