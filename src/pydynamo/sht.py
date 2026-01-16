"""Spherical Harmonic Transforms matching Fortran shtransforms.f90.

Implements native SH transforms using Legendre polynomials and FFT.
The transforms exploit equatorial symmetry by separating (l-m) even/odd components.
"""

import torch
from .constants import DTYPE, CDTYPE
from .fft import ifft_many, fft_many


def compute_lm_ranges(l_max: int, m_max: int, minc: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute lStart and lStop arrays for Legendre transform indexing.

    These arrays define the start and end positions of each m-block in the
    lm-indexed spectral arrays.

    Args:
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values

    Returns:
        lStart: Start index (0-based) for each m block
        lStop: Stop index (exclusive, 0-based) for each m block
    """
    n_m_max = m_max // minc + 1
    lStart = torch.zeros(n_m_max, dtype=torch.int64)
    lStop = torch.zeros(n_m_max, dtype=torch.int64)

    # m=0 block
    lStart[0] = 0
    lStop[0] = l_max + 1  # indices 0 to l_max (l=0 to l_max)

    for mc in range(1, n_m_max):
        m = mc * minc
        lStart[mc] = lStop[mc - 1]
        lStop[mc] = lStart[mc] + l_max - m + 1  # indices for l=m to l_max

    return lStart, lStop


def sph_to_spat(Slm: torch.Tensor, Plm: torch.Tensor,
                l_max: int, m_max: int, minc: int,
                n_theta_max: int, n_phi_max: int, lcut: int) -> torch.Tensor:
    """Transform spectral coefficients to spatial grid.

    Implements native_sph_to_spat from shtransforms.f90.

    Args:
        Slm: Spectral coefficients, shape (lm_max,), complex
        Plm: Legendre polynomials, shape (lm_max, n_theta_max/2)
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform

    Returns:
        Spatial field, shape (n_theta_max, n_phi_max), real
    """
    n_m_max = m_max // minc + 1
    n_theta_half = n_theta_max // 2

    # Compute lStart/lStop ranges
    lStart, lStop = compute_lm_ranges(l_max, m_max, minc)

    # Intermediate array in (theta, m) space
    # Shape: (n_theta_max, n_phi_max/2+1)
    tmp = torch.zeros((n_theta_max, n_phi_max // 2 + 1), dtype=CDTYPE)

    # Loop over all m values
    for mc in range(n_m_max):
        m = mc * minc

        # Check if m exceeds cutoff
        if m > lcut:
            # tmp[:, mc] is already zero
            continue

        # Compute lmS - the stopping index adjusted for lcut
        # Fortran: lmS = lStop(mc) - l_max + lcut
        # In 0-based: lmS is the index of the last l to include
        lmS_fortran = (lStop[mc].item() - 1) - l_max + lcut  # Convert to Fortran 1-based logic
        lmS = lmS_fortran  # This is the 0-based index of last l to include

        # Determine if odd number of l values remain
        # Fortran: if mod(lmS-lStart(mc),2) == 0 then l_Odd=.true.
        # In 0-based terms: number of pairs is (lmS - lStart[mc]) // 2
        # l_Odd is true if (lmS - lStart[mc]) is even (meaning lmS is included in ES)
        l_Odd = ((lmS - lStart[mc].item()) % 2) == 0

        # Loop over theta pairs (scrambled: nThetaN=0,2,4,..., nThetaS=1,3,5,...)
        for nThetaNHS in range(n_theta_half):
            nThetaN = 2 * nThetaNHS      # North hemisphere point (scrambled index)
            nThetaS = 2 * nThetaNHS + 1  # South hemisphere point (scrambled index)

            # Sum over l values with equatorial symmetry separation
            sES = torch.tensor(0.0, dtype=CDTYPE)  # Equatorially symmetric
            sEA = torch.tensor(0.0, dtype=CDTYPE)  # Equatorially antisymmetric

            # Loop over l in pairs
            lm_start = lStart[mc].item()
            for lm in range(lm_start, lmS, 2):
                if lm + 1 <= lmS:
                    sES = sES + Slm[lm] * Plm[lm, nThetaNHS]
                    sEA = sEA + Slm[lm + 1] * Plm[lm + 1, nThetaNHS]
                else:
                    sES = sES + Slm[lm] * Plm[lm, nThetaNHS]

            # Handle odd l count
            if l_Odd:
                sES = sES + Slm[lmS] * Plm[lmS, nThetaNHS]

            # Combine symmetric and antisymmetric parts
            tmp[nThetaN, mc] = sES + sEA  # North hemisphere
            tmp[nThetaS, mc] = sES - sEA  # South hemisphere

    # Zero out terms beyond n_m_max (if n_m_max < n_phi_max/2+1)
    # Already zero from initialization

    # Apply inverse FFT to convert from (theta, m) to (theta, phi)
    sc = ifft_many(tmp, n_phi_max)

    return sc


def spat_to_sph(sc: torch.Tensor, wPlm: torch.Tensor,
                l_max: int, m_max: int, minc: int,
                n_theta_max: int, n_phi_max: int, lcut: int,
                lm_max: int) -> torch.Tensor:
    """Transform spatial grid to spectral coefficients.

    Implements native_spat_to_sph from shtransforms.f90.

    Args:
        sc: Spatial field, shape (n_theta_max, n_phi_max), real
        wPlm: Weighted Legendre polynomials (2*pi*gauss*Plm), shape (lm_max, n_theta_max/2)
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform
        lm_max: Total number of spectral coefficients

    Returns:
        Spectral coefficients, shape (lm_max,), complex
    """
    n_m_max = m_max // minc + 1
    n_theta_half = n_theta_max // 2
    n_theta_quarter = n_theta_max // 4

    # Compute lStart/lStop ranges
    lStart, lStop = compute_lm_ranges(l_max, m_max, minc)

    # Forward FFT to convert from (theta, phi) to (theta, m)
    f1TM = fft_many(sc)

    # Initialize output
    f1LM = torch.zeros(lm_max, dtype=CDTYPE)

    # Separate into equatorially symmetric and antisymmetric parts
    f1ES = torch.zeros((n_theta_half, n_m_max), dtype=CDTYPE)
    f1EA = torch.zeros((n_theta_half, n_m_max), dtype=CDTYPE)

    for mc in range(n_m_max):
        m = mc * minc
        if m > min(m_max, lcut):
            continue

        for nThetaNHS in range(n_theta_half):
            nThetaN = 2 * nThetaNHS      # North hemisphere point (scrambled)
            nThetaS = 2 * nThetaNHS + 1  # South hemisphere point (scrambled)

            # Unscramble equatorial symmetry
            f1ES[nThetaNHS, mc] = f1TM[nThetaN, mc] + f1TM[nThetaS, mc]
            f1EA[nThetaNHS, mc] = f1TM[nThetaN, mc] - f1TM[nThetaS, mc]

    # Legendre transform with weighted polynomials
    for mc in range(n_m_max):
        m = mc * minc
        if m > min(m_max, lcut):
            continue

        # Compute lmS - the stopping index adjusted for lcut
        lmS_fortran = (lStop[mc].item() - 1) - l_max + lcut
        lmS = lmS_fortran

        # Determine if odd number of l values
        l_Odd = ((lmS - lStart[mc].item()) % 2) == 0

        lm_start = lStart[mc].item()

        # Sum over theta with step 2 unrolling (matching Fortran)
        for nTheta1 in range(0, n_theta_half, 2):
            nTheta2 = nTheta1 + 1

            if nTheta2 >= n_theta_half:
                # Handle case where n_theta_half is odd
                f1ES1 = f1ES[nTheta1, mc]
                f1EA1 = f1EA[nTheta1, mc]

                for lm in range(lm_start, lmS, 2):
                    if lm + 1 <= lmS:
                        f1LM[lm] = f1LM[lm] + f1ES1 * wPlm[lm, nTheta1]
                        f1LM[lm + 1] = f1LM[lm + 1] + f1EA1 * wPlm[lm + 1, nTheta1]
                    else:
                        f1LM[lm] = f1LM[lm] + f1ES1 * wPlm[lm, nTheta1]

                if l_Odd:
                    f1LM[lmS] = f1LM[lmS] + f1ES1 * wPlm[lmS, nTheta1]
            else:
                f1ES1 = f1ES[nTheta1, mc]
                f1ES2 = f1ES[nTheta2, mc]
                f1EA1 = f1EA[nTheta1, mc]
                f1EA2 = f1EA[nTheta2, mc]

                for lm in range(lm_start, lmS, 2):
                    if lm + 1 <= lmS:
                        f1LM[lm] = f1LM[lm] + f1ES1 * wPlm[lm, nTheta1] + f1ES2 * wPlm[lm, nTheta2]
                        f1LM[lm + 1] = f1LM[lm + 1] + f1EA1 * wPlm[lm + 1, nTheta1] + f1EA2 * wPlm[lm + 1, nTheta2]
                    else:
                        f1LM[lm] = f1LM[lm] + f1ES1 * wPlm[lm, nTheta1] + f1ES2 * wPlm[lm, nTheta2]

                if l_Odd:
                    f1LM[lmS] = f1LM[lmS] + f1ES1 * wPlm[lmS, nTheta1] + f1ES2 * wPlm[lmS, nTheta2]

    return f1LM


def sphtor_to_spat(Slm: torch.Tensor, Tlm: torch.Tensor,
                   Plm: torch.Tensor, dPlm: torch.Tensor,
                   l_max: int, m_max: int, minc: int,
                   n_theta_max: int, n_phi_max: int, lcut: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform spheroidal and toroidal potentials to angular vector components.

    Implements native_sphtor_to_spat from shtransforms.f90.

    Args:
        Slm: Spheroidal spectral coefficients, shape (lm_max,), complex
        Tlm: Toroidal spectral coefficients, shape (lm_max,), complex
        Plm: Legendre polynomials, shape (lm_max, n_theta_max/2)
        dPlm: Theta derivatives of Plm, shape (lm_max, n_theta_max/2)
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform

    Returns:
        btc: Theta component of vector field, shape (n_theta_max, n_phi_max), real
        bpc: Phi component of vector field, shape (n_theta_max, n_phi_max), real
    """
    n_m_max = m_max // minc + 1
    n_theta_half = n_theta_max // 2
    lm_max = Slm.shape[0]

    # Compute lStart/lStop ranges
    lStart, lStop = compute_lm_ranges(l_max, m_max, minc)

    # Combine S and T into helical basis
    ci = torch.tensor(1j, dtype=CDTYPE)
    bhG = Slm - ci * Tlm  # G = S - i*T
    bhC = Slm + ci * Tlm  # C = S + i*T

    # Intermediate arrays in (theta, m) space
    tmpt = torch.zeros((n_theta_max, n_phi_max // 2 + 1), dtype=CDTYPE)
    tmpp = torch.zeros((n_theta_max, n_phi_max // 2 + 1), dtype=CDTYPE)

    # Loop over all m values
    for mc in range(n_m_max):
        m = mc * minc
        dm = float(m)

        if m > lcut:
            continue

        # Compute lmS
        lmS_fortran = (lStop[mc].item() - 1) - l_max + lcut
        lmS = lmS_fortran

        # Determine if odd number of l values
        l_Odd = ((lmS - lStart[mc].item()) % 2) == 0

        # Loop over theta pairs
        for nThetaNHS in range(n_theta_half):
            nThetaN = 2 * nThetaNHS
            nThetaS = 2 * nThetaNHS + 1

            # Compute PlmG and PlmC for this theta
            PlmG = torch.zeros(lm_max, dtype=DTYPE)
            PlmC = torch.zeros(lm_max, dtype=DTYPE)

            lm_start = lStart[mc].item()
            for lm in range(lm_start, lmS + 1):
                PlmG[lm] = dPlm[lm, nThetaNHS] - dm * Plm[lm, nThetaNHS]
                PlmC[lm] = dPlm[lm, nThetaNHS] + dm * Plm[lm, nThetaNHS]

            # Sum over l values
            bhN1 = torch.tensor(0.0, dtype=CDTYPE)
            bhS1 = torch.tensor(0.0, dtype=CDTYPE)
            bhN2 = torch.tensor(0.0, dtype=CDTYPE)
            bhS2 = torch.tensor(0.0, dtype=CDTYPE)

            for lm in range(lm_start, lmS, 2):
                if lm + 1 <= lmS:
                    bhN1 = bhN1 + bhG[lm] * PlmG[lm] + bhG[lm + 1] * PlmG[lm + 1]
                    bhS1 = bhS1 - bhG[lm] * PlmC[lm] + bhG[lm + 1] * PlmC[lm + 1]
                    bhN2 = bhN2 + bhC[lm] * PlmC[lm] + bhC[lm + 1] * PlmC[lm + 1]
                    bhS2 = bhS2 - bhC[lm] * PlmG[lm] + bhC[lm + 1] * PlmG[lm + 1]
                else:
                    bhN1 = bhN1 + bhG[lm] * PlmG[lm]
                    bhS1 = bhS1 - bhG[lm] * PlmC[lm]
                    bhN2 = bhN2 + bhC[lm] * PlmC[lm]
                    bhS2 = bhS2 - bhC[lm] * PlmG[lm]

            if l_Odd:
                bhN1 = bhN1 + bhG[lmS] * PlmG[lmS]
                bhS1 = bhS1 - bhG[lmS] * PlmC[lmS]
                bhN2 = bhN2 + bhC[lmS] * PlmC[lmS]
                bhS2 = bhS2 - bhC[lmS] * PlmG[lmS]

            # Apply half factor
            bhN1M = 0.5 * bhN1
            bhS1M = 0.5 * bhS1
            bhN2M = 0.5 * bhN2
            bhS2M = 0.5 * bhS2

            # Combine into theta and phi components
            tmpt[nThetaN, mc] = bhN1M + bhN2M
            bhN = bhN1M - bhN2M
            tmpt[nThetaS, mc] = bhS1M + bhS2M
            bhS = bhS1M - bhS2M
            tmpp[nThetaN, mc] = -ci * bhN
            tmpp[nThetaS, mc] = -ci * bhS

    # Apply inverse FFT
    btc = ifft_many(tmpt, n_phi_max)
    bpc = ifft_many(tmpp, n_phi_max)

    return btc, bpc


def qst_to_spat(Qlm: torch.Tensor, Slm: torch.Tensor, Tlm: torch.Tensor,
                Plm: torch.Tensor, dPlm: torch.Tensor,
                l_max: int, m_max: int, minc: int,
                n_theta_max: int, n_phi_max: int, lcut: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform Q, S, T potentials to vector field components.

    Implements native_qst_to_spat from shtransforms.f90.
    Q is the radial component coefficient, S is spheroidal, T is toroidal.

    Args:
        Qlm: Radial (poloidal) spectral coefficients, shape (lm_max,), complex
        Slm: Spheroidal spectral coefficients, shape (lm_max,), complex
        Tlm: Toroidal spectral coefficients, shape (lm_max,), complex
        Plm: Legendre polynomials, shape (lm_max, n_theta_max/2)
        dPlm: Theta derivatives of Plm, shape (lm_max, n_theta_max/2)
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform

    Returns:
        brc: Radial component of vector field, shape (n_theta_max, n_phi_max), real
        btc: Theta component of vector field, shape (n_theta_max, n_phi_max), real
        bpc: Phi component of vector field, shape (n_theta_max, n_phi_max), real
    """
    n_m_max = m_max // minc + 1
    n_theta_half = n_theta_max // 2
    lm_max = Slm.shape[0]

    # Compute lStart/lStop ranges
    lStart, lStop = compute_lm_ranges(l_max, m_max, minc)

    # Combine S and T into helical basis
    ci = torch.tensor(1j, dtype=CDTYPE)

    # Initialize bhG and bhC
    bhG = torch.zeros(lm_max, dtype=CDTYPE)
    bhC = torch.zeros(lm_max, dtype=CDTYPE)

    # lm=0 (l=0, m=0) is special: bhG[0]=bhC[0]=0
    bhG[0] = torch.tensor(0.0, dtype=CDTYPE)
    bhC[0] = torch.tensor(0.0, dtype=CDTYPE)
    for lm in range(1, lm_max):
        bhG[lm] = Slm[lm] - ci * Tlm[lm]
        bhC[lm] = Slm[lm] + ci * Tlm[lm]

    # Intermediate arrays
    tmpr = torch.zeros((n_theta_max, n_phi_max // 2 + 1), dtype=CDTYPE)
    tmpt = torch.zeros((n_theta_max, n_phi_max // 2 + 1), dtype=CDTYPE)
    tmpp = torch.zeros((n_theta_max, n_phi_max // 2 + 1), dtype=CDTYPE)

    # Loop over all m values
    for mc in range(n_m_max):
        m = mc * minc
        dm = float(m)

        if m > lcut:
            continue

        # Compute lmS
        lmS_fortran = (lStop[mc].item() - 1) - l_max + lcut
        lmS = lmS_fortran

        # Determine if odd number of l values
        l_Odd = ((lmS - lStart[mc].item()) % 2) == 0

        # Loop over theta pairs
        for nThetaNHS in range(n_theta_half):
            nThetaN = 2 * nThetaNHS
            nThetaS = 2 * nThetaNHS + 1

            # Radial component: scalar SH transform of Qlm
            brES = torch.tensor(0.0, dtype=CDTYPE)
            brEA = torch.tensor(0.0, dtype=CDTYPE)

            # Compute PlmG and PlmC for this theta
            PlmG = torch.zeros(lm_max, dtype=DTYPE)
            PlmC = torch.zeros(lm_max, dtype=DTYPE)

            lm_start = lStart[mc].item()
            for lm in range(lm_start, lmS, 2):
                if lm + 1 <= lmS:
                    brES = brES + Qlm[lm] * Plm[lm, nThetaNHS]
                    brEA = brEA + Qlm[lm + 1] * Plm[lm + 1, nThetaNHS]
                    PlmG[lm] = dPlm[lm, nThetaNHS] - dm * Plm[lm, nThetaNHS]
                    PlmC[lm] = dPlm[lm, nThetaNHS] + dm * Plm[lm, nThetaNHS]
                    PlmG[lm + 1] = dPlm[lm + 1, nThetaNHS] - dm * Plm[lm + 1, nThetaNHS]
                    PlmC[lm + 1] = dPlm[lm + 1, nThetaNHS] + dm * Plm[lm + 1, nThetaNHS]
                else:
                    brES = brES + Qlm[lm] * Plm[lm, nThetaNHS]
                    PlmG[lm] = dPlm[lm, nThetaNHS] - dm * Plm[lm, nThetaNHS]
                    PlmC[lm] = dPlm[lm, nThetaNHS] + dm * Plm[lm, nThetaNHS]

            if l_Odd:
                brES = brES + Qlm[lmS] * Plm[lmS, nThetaNHS]
                PlmG[lmS] = dPlm[lmS, nThetaNHS] - dm * Plm[lmS, nThetaNHS]
                PlmC[lmS] = dPlm[lmS, nThetaNHS] + dm * Plm[lmS, nThetaNHS]

            tmpr[nThetaN, mc] = brES + brEA
            tmpr[nThetaS, mc] = brES - brEA

            # Angular components (same as sphtor_to_spat)
            bhN1 = torch.tensor(0.0, dtype=CDTYPE)
            bhS1 = torch.tensor(0.0, dtype=CDTYPE)
            bhN2 = torch.tensor(0.0, dtype=CDTYPE)
            bhS2 = torch.tensor(0.0, dtype=CDTYPE)

            for lm in range(lm_start, lmS, 2):
                if lm + 1 <= lmS:
                    bhN1 = bhN1 + bhG[lm] * PlmG[lm] + bhG[lm + 1] * PlmG[lm + 1]
                    bhS1 = bhS1 - bhG[lm] * PlmC[lm] + bhG[lm + 1] * PlmC[lm + 1]
                    bhN2 = bhN2 + bhC[lm] * PlmC[lm] + bhC[lm + 1] * PlmC[lm + 1]
                    bhS2 = bhS2 - bhC[lm] * PlmG[lm] + bhC[lm + 1] * PlmG[lm + 1]
                else:
                    bhN1 = bhN1 + bhG[lm] * PlmG[lm]
                    bhS1 = bhS1 - bhG[lm] * PlmC[lm]
                    bhN2 = bhN2 + bhC[lm] * PlmC[lm]
                    bhS2 = bhS2 - bhC[lm] * PlmG[lm]

            if l_Odd:
                bhN1 = bhN1 + bhG[lmS] * PlmG[lmS]
                bhS1 = bhS1 - bhG[lmS] * PlmC[lmS]
                bhN2 = bhN2 + bhC[lmS] * PlmC[lmS]
                bhS2 = bhS2 - bhC[lmS] * PlmG[lmS]

            bhN1M = 0.5 * bhN1
            bhS1M = 0.5 * bhS1
            bhN2M = 0.5 * bhN2
            bhS2M = 0.5 * bhS2

            tmpt[nThetaN, mc] = bhN1M + bhN2M
            bhN = bhN1M - bhN2M
            tmpt[nThetaS, mc] = bhS1M + bhS2M
            bhS = bhS1M - bhS2M
            tmpp[nThetaN, mc] = -ci * bhN
            tmpp[nThetaS, mc] = -ci * bhS

    # Apply inverse FFT
    brc = ifft_many(tmpr, n_phi_max)
    btc = ifft_many(tmpt, n_phi_max)
    bpc = ifft_many(tmpp, n_phi_max)

    return brc, btc, bpc


def torpol_to_spat(Wlm: torch.Tensor, dWlm: torch.Tensor, Zlm: torch.Tensor,
                   dLh: torch.Tensor, lm2l: torch.Tensor,
                   Plm: torch.Tensor, dPlm: torch.Tensor,
                   l_max: int, m_max: int, minc: int,
                   n_theta_max: int, n_phi_max: int, lcut: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform toroidal/poloidal potentials to physical velocity components.

    Implements torpol_to_spat from sht_native.f90.

    This converts the poloidal potential W and toroidal potential Z to the
    physical velocity components (vr, vθ, vφ) via:
    1. Compute Q(lm) = dLh(lm) * W(lm) for l <= lcut, else 0
    2. Call qst_to_spat(Q, dW, Z) -> (vr, vt, vp)

    Args:
        Wlm: Poloidal potential spectral coefficients, shape (lm_max,), complex
        dWlm: Radial derivative of W, shape (lm_max,), complex
        Zlm: Toroidal potential spectral coefficients, shape (lm_max,), complex
        dLh: Horizontal Laplacian factor -l*(l+1), shape (lm_max,), real
        lm2l: Mapping from lm index to l value, shape (lm_max,), int
        Plm: Legendre polynomials, shape (lm_max, n_theta_max/2)
        dPlm: Theta derivatives of Plm, shape (lm_max, n_theta_max/2)
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform

    Returns:
        vrc: Radial velocity component, shape (n_theta_max, n_phi_max), real
        vtc: Theta velocity component, shape (n_theta_max, n_phi_max), real
        vpc: Phi velocity component, shape (n_theta_max, n_phi_max), real
    """
    lm_max = Wlm.shape[0]

    # Compute Q(lm) = dLh(lm) * W(lm) for l <= lcut
    # Matches Fortran: Qlm(lm) = dLh(lm) * Wlm(lm) if l <= lcut else zero
    Qlm = torch.zeros(lm_max, dtype=CDTYPE)
    for lm in range(lm_max):
        l = lm2l[lm].item()
        if l <= lcut:
            Qlm[lm] = dLh[lm] * Wlm[lm]
        # else remains zero

    # Call qst_to_spat with Q, dW, Z
    vrc, vtc, vpc = qst_to_spat(
        Qlm, dWlm, Zlm,
        Plm, dPlm,
        l_max, m_max, minc,
        n_theta_max, n_phi_max, lcut
    )

    return vrc, vtc, vpc


def spat_to_sphertor(vt: torch.Tensor, vp: torch.Tensor,
                     O_sin_theta_E2: torch.Tensor,
                     wPlm: torch.Tensor, wdPlm: torch.Tensor,
                     lm2l: torch.Tensor,
                     l_max: int, m_max: int, minc: int,
                     n_theta_max: int, n_phi_max: int, lcut: int,
                     lm_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform angular velocity components to spheroidal/toroidal spectral coefficients.

    Implements native_spat_to_sph_tor from shtransforms.f90.

    Args:
        vt: Theta component on spatial grid, shape (n_theta_max, n_phi_max), real
        vp: Phi component on spatial grid, shape (n_theta_max, n_phi_max), real
        O_sin_theta_E2: 1/sin²(θ) array, shape (n_theta_max,)
        wPlm: Weighted Legendre polynomials (2*pi*gauss*Plm), shape (lm_max, n_theta_max/2)
        wdPlm: Weighted Legendre derivatives, shape (lm_max, n_theta_max/2)
        lm2l: Mapping from lm index to l value, shape (lm_max,), int
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform
        lm_max: Total number of spectral coefficients

    Returns:
        fLM: Spheroidal spectral coefficients, shape (lm_max,), complex
        gLM: Toroidal spectral coefficients, shape (lm_max,), complex
    """
    n_m_max = m_max // minc + 1
    n_theta_half = n_theta_max // 2

    # Compute lStart/lStop ranges
    lStart, lStop = compute_lm_ranges(l_max, m_max, minc)

    # Forward FFT to Fourier space
    # NOTE: Fortran has a swap here - vt->f2TM, vp->f1TM
    f1TM = fft_many(vp.clone())  # f1TM comes from vp (phi component)
    f2TM = fft_many(vt.clone())  # f2TM comes from vt (theta component)

    # Apply 1/sin²(θ) factor
    for mc in range(n_phi_max // 2 + 1):
        f1TM[:, mc] = f1TM[:, mc] * O_sin_theta_E2
        f2TM[:, mc] = f2TM[:, mc] * O_sin_theta_E2

    # Initialize output
    f1LM = torch.zeros(lm_max, dtype=CDTYPE)
    f2LM = torch.zeros(lm_max, dtype=CDTYPE)

    # Separate into equatorially symmetric and antisymmetric parts
    f1ES = torch.zeros((n_theta_half, n_m_max), dtype=CDTYPE)
    f1EA = torch.zeros((n_theta_half, n_m_max), dtype=CDTYPE)
    f2ES = torch.zeros((n_theta_half, n_m_max), dtype=CDTYPE)
    f2EA = torch.zeros((n_theta_half, n_m_max), dtype=CDTYPE)

    ci = torch.tensor(1j, dtype=CDTYPE)

    for mc in range(n_m_max):
        m = mc * minc
        dm = float(m)

        if m > min(m_max, lcut):
            continue

        # Compute lmS
        lmS_fortran = (lStop[mc].item() - 1) - l_max + lcut
        lmS = lmS_fortran

        # Determine if odd number of l values
        l_Odd = ((lmS - lStart[mc].item()) % 2) == 0

        # Unscramble equatorially symmetric/antisymmetric
        for nThetaNHS in range(n_theta_half):
            nThetaN = 2 * nThetaNHS      # North hemisphere (scrambled)
            nThetaS = 2 * nThetaNHS + 1  # South hemisphere (scrambled)

            f1ES[nThetaNHS, mc] = f1TM[nThetaN, mc] + f1TM[nThetaS, mc]
            f1EA[nThetaNHS, mc] = f1TM[nThetaN, mc] - f1TM[nThetaS, mc]
            f2ES[nThetaNHS, mc] = f2TM[nThetaN, mc] + f2TM[nThetaS, mc]
            f2EA[nThetaNHS, mc] = f2TM[nThetaN, mc] - f2TM[nThetaS, mc]

        # Legendre transform with step 2 unrolling
        lm_start = lStart[mc].item()

        for nTheta1 in range(0, n_theta_half, 2):
            nTheta2 = nTheta1 + 1

            if nTheta2 >= n_theta_half:
                # Handle case where n_theta_half is odd
                f1ES1 = f1ES[nTheta1, mc]
                f1EA1 = f1EA[nTheta1, mc]
                f2ES1 = f2ES[nTheta1, mc]
                f2EA1 = f2EA[nTheta1, mc]

                for lm in range(lm_start, lmS, 2):
                    if lm + 1 <= lmS:
                        # Even parity (l-m even)
                        f1LM[lm] = f1LM[lm] - ci * dm * f1ES1 * wPlm[lm, nTheta1] \
                                           + f2EA1 * wdPlm[lm, nTheta1]
                        # Odd parity (l-m odd)
                        f1LM[lm + 1] = f1LM[lm + 1] - ci * dm * f1EA1 * wPlm[lm + 1, nTheta1] \
                                                    + f2ES1 * wdPlm[lm + 1, nTheta1]
                        f2LM[lm] = f2LM[lm] - f1EA1 * wdPlm[lm, nTheta1] \
                                           - ci * dm * f2ES1 * wPlm[lm, nTheta1]
                        f2LM[lm + 1] = f2LM[lm + 1] - f1ES1 * wdPlm[lm + 1, nTheta1] \
                                                    - ci * dm * f2EA1 * wPlm[lm + 1, nTheta1]
                    else:
                        f1LM[lm] = f1LM[lm] - ci * dm * f1ES1 * wPlm[lm, nTheta1] \
                                           + f2EA1 * wdPlm[lm, nTheta1]
                        f2LM[lm] = f2LM[lm] - f1EA1 * wdPlm[lm, nTheta1] \
                                           - ci * dm * f2ES1 * wPlm[lm, nTheta1]

                if l_Odd:
                    f1LM[lmS] = f1LM[lmS] - ci * dm * f1ES1 * wPlm[lmS, nTheta1] \
                                         + f2EA1 * wdPlm[lmS, nTheta1]
                    f2LM[lmS] = f2LM[lmS] - f1EA1 * wdPlm[lmS, nTheta1] \
                                         - ci * dm * f2ES1 * wPlm[lmS, nTheta1]
            else:
                f1ES1 = f1ES[nTheta1, mc]
                f1ES2 = f1ES[nTheta2, mc]
                f1EA1 = f1EA[nTheta1, mc]
                f1EA2 = f1EA[nTheta2, mc]
                f2ES1 = f2ES[nTheta1, mc]
                f2ES2 = f2ES[nTheta2, mc]
                f2EA1 = f2EA[nTheta1, mc]
                f2EA2 = f2EA[nTheta2, mc]

                for lm in range(lm_start, lmS, 2):
                    if lm + 1 <= lmS:
                        # Even parity
                        f1LM[lm] = f1LM[lm] - ci * dm * f1ES1 * wPlm[lm, nTheta1] \
                                           - ci * dm * f1ES2 * wPlm[lm, nTheta2] \
                                           + f2EA1 * wdPlm[lm, nTheta1] \
                                           + f2EA2 * wdPlm[lm, nTheta2]
                        # Odd parity
                        f1LM[lm + 1] = f1LM[lm + 1] - ci * dm * f1EA1 * wPlm[lm + 1, nTheta1] \
                                                    - ci * dm * f1EA2 * wPlm[lm + 1, nTheta2] \
                                                    + f2ES1 * wdPlm[lm + 1, nTheta1] \
                                                    + f2ES2 * wdPlm[lm + 1, nTheta2]
                        f2LM[lm] = f2LM[lm] - f1EA1 * wdPlm[lm, nTheta1] \
                                           - f1EA2 * wdPlm[lm, nTheta2] \
                                           - ci * dm * f2ES1 * wPlm[lm, nTheta1] \
                                           - ci * dm * f2ES2 * wPlm[lm, nTheta2]
                        f2LM[lm + 1] = f2LM[lm + 1] - f1ES1 * wdPlm[lm + 1, nTheta1] \
                                                    - f1ES2 * wdPlm[lm + 1, nTheta2] \
                                                    - ci * dm * f2EA1 * wPlm[lm + 1, nTheta1] \
                                                    - ci * dm * f2EA2 * wPlm[lm + 1, nTheta2]
                    else:
                        f1LM[lm] = f1LM[lm] - ci * dm * f1ES1 * wPlm[lm, nTheta1] \
                                           - ci * dm * f1ES2 * wPlm[lm, nTheta2] \
                                           + f2EA1 * wdPlm[lm, nTheta1] \
                                           + f2EA2 * wdPlm[lm, nTheta2]
                        f2LM[lm] = f2LM[lm] - f1EA1 * wdPlm[lm, nTheta1] \
                                           - f1EA2 * wdPlm[lm, nTheta2] \
                                           - ci * dm * f2ES1 * wPlm[lm, nTheta1] \
                                           - ci * dm * f2ES2 * wPlm[lm, nTheta2]

                if l_Odd:
                    f1LM[lmS] = f1LM[lmS] - ci * dm * f1ES1 * wPlm[lmS, nTheta1] \
                                         - ci * dm * f1ES2 * wPlm[lmS, nTheta2] \
                                         + f2EA1 * wdPlm[lmS, nTheta1] \
                                         + f2EA2 * wdPlm[lmS, nTheta2]
                    f2LM[lmS] = f2LM[lmS] - f1EA1 * wdPlm[lmS, nTheta1] \
                                         - f1EA2 * wdPlm[lmS, nTheta2] \
                                         - ci * dm * f2ES1 * wPlm[lmS, nTheta1] \
                                         - ci * dm * f2ES2 * wPlm[lmS, nTheta2]

    # Division by l*(l+1) except for lm=0
    for lm in range(1, lm_max):
        l = lm2l[lm].item()
        factor = 1.0 / float(l * (l + 1))
        f1LM[lm] = f1LM[lm] * factor
        f2LM[lm] = f2LM[lm] * factor

    return f1LM, f2LM


def spat_to_qst(vr: torch.Tensor, vt: torch.Tensor, vp: torch.Tensor,
                O_sin_theta_E2: torch.Tensor,
                wPlm: torch.Tensor, wdPlm: torch.Tensor,
                lm2l: torch.Tensor,
                l_max: int, m_max: int, minc: int,
                n_theta_max: int, n_phi_max: int, lcut: int,
                lm_max: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform vector field to Q, S, T spectral coefficients.

    Implements spat_to_qst from sht_native.f90.

    Args:
        vr: Radial component on spatial grid, shape (n_theta_max, n_phi_max), real
        vt: Theta component on spatial grid, shape (n_theta_max, n_phi_max), real
        vp: Phi component on spatial grid, shape (n_theta_max, n_phi_max), real
        O_sin_theta_E2: 1/sin²(θ) array, shape (n_theta_max,)
        wPlm: Weighted Legendre polynomials (2*pi*gauss*Plm), shape (lm_max, n_theta_max/2)
        wdPlm: Weighted Legendre derivatives, shape (lm_max, n_theta_max/2)
        lm2l: Mapping from lm index to l value, shape (lm_max,), int
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform
        lm_max: Total number of spectral coefficients

    Returns:
        qLM: Radial (Q) spectral coefficients, shape (lm_max,), complex
        sLM: Spheroidal (S) spectral coefficients, shape (lm_max,), complex
        tLM: Toroidal (T) spectral coefficients, shape (lm_max,), complex
    """
    # Q component: scalar inverse transform of vr
    qLM = spat_to_sph(vr.clone(), wPlm, l_max, m_max, minc,
                      n_theta_max, n_phi_max, lcut, lm_max)

    # S, T components: vector inverse transform of vt, vp
    sLM, tLM = spat_to_sphertor(vt, vp, O_sin_theta_E2, wPlm, wdPlm, lm2l,
                                l_max, m_max, minc, n_theta_max, n_phi_max,
                                lcut, lm_max)

    return qLM, sLM, tLM


def pol_to_curlr_spat(Qlm: torch.Tensor, dLh: torch.Tensor, lm2l: torch.Tensor,
                       Plm: torch.Tensor,
                       l_max: int, m_max: int, minc: int,
                       n_theta_max: int, n_phi_max: int, lcut: int) -> torch.Tensor:
    """Transform poloidal potential to radial curl component.

    Implements pol_to_curlr_spat from sht_native.f90.

    The radial component of curl of a poloidal field is:
    cvr = SHT(dLh * Q) where dLh = -l*(l+1)

    Args:
        Qlm: Poloidal potential spectral coefficients, shape (lm_max,), complex
        dLh: Horizontal Laplacian factor -l*(l+1), shape (lm_max,), real
        lm2l: Mapping from lm index to l value, shape (lm_max,), int
        Plm: Legendre polynomials, shape (lm_max, n_theta_max/2)
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform

    Returns:
        cvrc: Radial curl component, shape (n_theta_max, n_phi_max), real
    """
    lm_max = Qlm.shape[0]

    # Compute dQlm(lm) = dLh(lm) * Qlm(lm) for l <= lcut, else 0
    dQlm = torch.zeros(lm_max, dtype=CDTYPE)
    for lm in range(lm_max):
        l = lm2l[lm].item()
        if l <= lcut:
            dQlm[lm] = dLh[lm] * Qlm[lm]
        # else remains zero

    # Scalar SHT to spatial domain
    cvrc = sph_to_spat(dQlm, Plm, l_max, m_max, minc,
                       n_theta_max, n_phi_max, lcut)

    return cvrc


def torpol_to_curl_spat(or2: float, Blm: torch.Tensor, ddBlm: torch.Tensor,
                         Jlm: torch.Tensor, dJlm: torch.Tensor,
                         dLh: torch.Tensor, lm2l: torch.Tensor,
                         Plm: torch.Tensor, dPlm: torch.Tensor,
                         l_max: int, m_max: int, minc: int,
                         n_theta_max: int, n_phi_max: int, lcut: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform toroidal/poloidal potentials to curl vector field.

    Implements torpol_to_curl_spat from sht_native.f90.

    Computes the curl of a toroidal/poloidal vector field:
    - Qlm = dLh * Jlm (radial component coefficient)
    - Tlm = or2 * dLh * Blm - ddBlm (toroidal component coefficient)
    - S = dJlm (spheroidal component)
    Then transforms QST to spatial (cvrc, cvtc, cvpc)

    Args:
        or2: 1/r² factor
        Blm: Poloidal potential (like magnetic B), shape (lm_max,), complex
        ddBlm: Second radial derivative of B, shape (lm_max,), complex
        Jlm: Toroidal potential (like current J), shape (lm_max,), complex
        dJlm: Radial derivative of J, shape (lm_max,), complex
        dLh: Horizontal Laplacian factor -l*(l+1), shape (lm_max,), real
        lm2l: Mapping from lm index to l value, shape (lm_max,), int
        Plm: Legendre polynomials, shape (lm_max, n_theta_max/2)
        dPlm: Theta derivatives of Plm, shape (lm_max, n_theta_max/2)
        l_max: Maximum spherical harmonic degree
        m_max: Maximum spherical harmonic order
        minc: Increment between m values
        n_theta_max: Number of theta points (full grid, scrambled)
        n_phi_max: Number of phi points
        lcut: Cutoff degree for transform

    Returns:
        cvrc: Radial curl component, shape (n_theta_max, n_phi_max), real
        cvtc: Theta curl component, shape (n_theta_max, n_phi_max), real
        cvpc: Phi curl component, shape (n_theta_max, n_phi_max), real
    """
    lm_max = Blm.shape[0]

    # Compute Qlm and Tlm
    Qlm = torch.zeros(lm_max, dtype=CDTYPE)
    Tlm = torch.zeros(lm_max, dtype=CDTYPE)

    for lm in range(lm_max):
        l = lm2l[lm].item()
        if l <= lcut:
            Qlm[lm] = dLh[lm] * Jlm[lm]
            Tlm[lm] = or2 * dLh[lm] * Blm[lm] - ddBlm[lm]
        # else remains zero

    # QST transform to spatial domain
    cvrc, cvtc, cvpc = qst_to_spat(
        Qlm, dJlm.clone(), Tlm,
        Plm, dPlm,
        l_max, m_max, minc,
        n_theta_max, n_phi_max, lcut
    )

    return cvrc, cvtc, cvpc
