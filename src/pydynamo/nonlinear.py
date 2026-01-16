"""Nonlinear terms computation for MHD dynamo.

Implements the physical space cross products for:
- V×B (induction/dynamo term)
- Lorentz force (curl(B) × B)
- V·S (entropy advection)
- Curl-based advection (-curl(u) × u)
"""

import torch
from .constants import DTYPE


def compute_vxb(vrc: torch.Tensor, vtc: torch.Tensor, vpc: torch.Tensor,
                brc: torch.Tensor, btc: torch.Tensor, bpc: torch.Tensor,
                O_sin_theta_E2: torch.Tensor,
                or4: float, orho1: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute V×B (induction term) in physical space.

    This is the electromotive force that drives the dynamo.

    Args:
        vrc, vtc, vpc: Velocity components (r, θ, φ), shape (n_theta, n_phi)
        brc, btc, bpc: Magnetic field components (r, θ, φ), shape (n_theta, n_phi)
        O_sin_theta_E2: 1/sin²(θ) array, shape (n_theta,)
        or4: 1/r⁴ at this radial level
        orho1: 1/ρ at this radial level (=1 for Boussinesq)

    Returns:
        VxBr, VxBt, VxBp: Components of V×B, shape (n_theta, n_phi)
    """
    n_theta, n_phi = vrc.shape

    VxBr = torch.zeros_like(vrc)
    VxBt = torch.zeros_like(vrc)
    VxBp = torch.zeros_like(vrc)

    # Loop over phi like Fortran does
    for nPhi in range(n_phi):
        # VxBr = orho1 * (1/sin²θ) * (vt*bp - vp*bt)
        VxBr[:, nPhi] = orho1 * O_sin_theta_E2 * (
            vtc[:, nPhi] * bpc[:, nPhi] - vpc[:, nPhi] * btc[:, nPhi]
        )

        # VxBt = orho1 * (1/r⁴) * (vp*br - vr*bp)
        VxBt[:, nPhi] = orho1 * or4 * (
            vpc[:, nPhi] * brc[:, nPhi] - vrc[:, nPhi] * bpc[:, nPhi]
        )

        # VxBp = orho1 * (1/r⁴) * (vr*bt - vt*br)
        VxBp[:, nPhi] = orho1 * or4 * (
            vrc[:, nPhi] * btc[:, nPhi] - vtc[:, nPhi] * brc[:, nPhi]
        )

    return VxBr, VxBt, VxBp


def compute_lorentz_force(cbrc: torch.Tensor, cbtc: torch.Tensor, cbpc: torch.Tensor,
                          brc: torch.Tensor, btc: torch.Tensor, bpc: torch.Tensor,
                          O_sin_theta_E2: torch.Tensor,
                          or4: float, LFfac: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Lorentz force (curl(B) × B) in physical space.

    This is the force exerted by the magnetic field on the fluid.

    Args:
        cbrc, cbtc, cbpc: Curl of B components (r, θ, φ), shape (n_theta, n_phi)
        brc, btc, bpc: Magnetic field components (r, θ, φ), shape (n_theta, n_phi)
        O_sin_theta_E2: 1/sin²(θ) array, shape (n_theta,)
        or4: 1/r⁴ at this radial level
        LFfac: Lorentz force scaling factor (typically 1/(Pr*Ek))

    Returns:
        LFr, LFt, LFp: Components of Lorentz force, shape (n_theta, n_phi)
    """
    n_theta, n_phi = cbrc.shape

    LFr = torch.zeros_like(cbrc)
    LFt = torch.zeros_like(cbrc)
    LFp = torch.zeros_like(cbrc)

    # Loop over phi like Fortran does
    for nPhi in range(n_phi):
        # LFr = LFfac * (1/sin²θ) * (curlB_t*B_p - curlB_p*B_t)
        LFr[:, nPhi] = LFfac * O_sin_theta_E2 * (
            cbtc[:, nPhi] * bpc[:, nPhi] - cbpc[:, nPhi] * btc[:, nPhi]
        )

        # LFt = LFfac * (1/r⁴) * (curlB_p*B_r - curlB_r*B_p)
        LFt[:, nPhi] = LFfac * or4 * (
            cbpc[:, nPhi] * brc[:, nPhi] - cbrc[:, nPhi] * bpc[:, nPhi]
        )

        # LFp = LFfac * (1/r⁴) * (curlB_r*B_t - curlB_t*B_r)
        LFp[:, nPhi] = LFfac * or4 * (
            cbrc[:, nPhi] * btc[:, nPhi] - cbtc[:, nPhi] * brc[:, nPhi]
        )

    return LFr, LFt, LFp


def compute_vs(vrc: torch.Tensor, vtc: torch.Tensor, vpc: torch.Tensor,
               sc: torch.Tensor, or2: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute V·S (entropy advection) in physical space.

    This is used to compute the divergence of entropy flux in the heat equation.
    The product V·S = (vr*s, vθ*s/r², vφ*s/r²) is later transformed back to
    spectral space and differentiated to get div(V*S).

    Args:
        vrc, vtc, vpc: Velocity components (r, θ, φ), shape (n_theta, n_phi)
        sc: Entropy field, shape (n_theta, n_phi)
        or2: 1/r² at this radial level

    Returns:
        VSr, VSt, VSp: Components of V·S, shape (n_theta, n_phi)
    """
    n_theta, n_phi = vrc.shape

    VSr = torch.zeros_like(vrc)
    VSt = torch.zeros_like(vrc)
    VSp = torch.zeros_like(vrc)

    # Loop over phi like Fortran does
    for nPhi in range(n_phi):
        # VSr = vr * s
        VSr[:, nPhi] = vrc[:, nPhi] * sc[:, nPhi]

        # VSt = (1/r²) * vt * s
        VSt[:, nPhi] = or2 * vtc[:, nPhi] * sc[:, nPhi]

        # VSp = (1/r²) * vp * s
        VSp[:, nPhi] = or2 * vpc[:, nPhi] * sc[:, nPhi]

    return VSr, VSt, VSp


def compute_advection_curl(cvrc: torch.Tensor, cvtc: torch.Tensor, cvpc: torch.Tensor,
                           vrc: torch.Tensor, vtc: torch.Tensor, vpc: torch.Tensor,
                           O_sin_theta_E2: torch.Tensor,
                           or4: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute curl-based advection term (-curl(u) × u) in physical space.

    This is an alternative formulation of advection that uses the vector identity:
    u·∇u = (1/2)∇|u|² - u × (∇ × u)

    The curl formulation -curl(u) × u is used when l_adv_curl is true in Fortran.

    Args:
        cvrc, cvtc, cvpc: Curl of velocity components (r, θ, φ), shape (n_theta, n_phi)
        vrc, vtc, vpc: Velocity components (r, θ, φ), shape (n_theta, n_phi)
        O_sin_theta_E2: 1/sin²(θ) array, shape (n_theta,)
        or4: 1/r⁴ at this radial level

    Returns:
        Advr, Advt, Advp: Components of advection term, shape (n_theta, n_phi)
    """
    n_theta, n_phi = cvrc.shape

    Advr = torch.zeros_like(cvrc)
    Advt = torch.zeros_like(cvrc)
    Advp = torch.zeros_like(cvrc)

    # Loop over phi like Fortran does
    for nPhi in range(n_phi):
        # Advr = -(1/sin²θ) * (curlU_t*u_p - curlU_p*u_t)
        Advr[:, nPhi] = -O_sin_theta_E2 * (
            cvtc[:, nPhi] * vpc[:, nPhi] - cvpc[:, nPhi] * vtc[:, nPhi]
        )

        # Advt = -(1/r⁴) * (curlU_p*u_r - curlU_r*u_p)
        Advt[:, nPhi] = -or4 * (
            cvpc[:, nPhi] * vrc[:, nPhi] - cvrc[:, nPhi] * vpc[:, nPhi]
        )

        # Advp = -(1/r⁴) * (curlU_r*u_t - curlU_t*u_r)
        Advp[:, nPhi] = -or4 * (
            cvrc[:, nPhi] * vtc[:, nPhi] - cvtc[:, nPhi] * vrc[:, nPhi]
        )

    return Advr, Advt, Advp
