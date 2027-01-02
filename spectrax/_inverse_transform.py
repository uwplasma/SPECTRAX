"""Inverse Hermite–Fourier transform utilities.

This module reconstructs the phase-space distribution function ``f(x, v)`` from
Hermite–Fourier coefficients. It evaluates normalized Hermite functions by
recurrence to avoid large intermediate polynomials and factorials.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.numpy.fft import irfftn
from jax import jit, lax
from functools import partial

__all__ = ["inverse_HF_transform"]


def _hermite_functions(N, x):
    """Return exp(-x²/2) H_n(x) / sqrt(2^n n!) for 0 <= n < N."""
    # Keep half of the Gaussian inside the recurrence to bound the basis.
    x = jnp.asarray(x, dtype=jnp.result_type(x, jnp.float64))
    phi0 = jnp.exp(-0.5 * x * x)

    def step(carry, n):
        prev, phi = carry
        next_phi = jnp.sqrt(2 / (n + 1)) * x * phi - jnp.sqrt(n / (n + 1)) * prev
        return (phi, next_phi), phi

    initial = (jnp.zeros_like(phi0), phi0)
    _, values = lax.scan(step, initial, jnp.arange(N))
    return values


@partial(jit, static_argnames=["Nn", "Nm", "Np"])
def _contract_hermite_functions(C, Herm_x, Herm_y, Herm_z, Nn, Nm, Np, xi_x, xi_y, xi_z):
    """Compute the inverse Hermite contribution via array contractions.

    This helper forms the weighted Hermite basis products and contracts them with
    the Hermite coefficients ``C``. It is intended to be used only from 
    :func:`inverse_HF_transform`.

    Parameters
    ----------
    C : jnp.ndarray
        Real-space Hermite coefficients after inverse FFT in space.
    Herm_x, Herm_y, Herm_z : jnp.ndarray
        Normalized Hermite functions from ``_hermite_functions`` for each velocity axis.
    Nn, Nm, Np : int
        Number of Hermite modes along the x/y/z velocity axes.
    xi_x, xi_y, xi_z : jnp.ndarray
        Normalized velocity-space coordinates.

    Returns
    -------
    jnp.ndarray
        Reconstructed distribution function contribution with the same leading
        dimensions as ``C`` and trailing dimensions matching ``xi_*``.
    """
    N_modes = Nn * Nm * Np
    index = jnp.arange(N_modes)

    # Precompute all combinations (n, m, p)
    p = index // (Nn * Nm)
    m = (index % (Nn * Nm)) // Nn
    n = index % Nn

    # The other half of the Gaussian and the common normalization apply once.
    gauss = jnp.exp(-0.5 * (xi_x**2 + xi_y**2 + xi_z**2)) / jnp.pi**1.5

    # Gather Hermite basis values per (n, m, p) mode into arrays of shape:
    #   (N_modes, Nvy, Nvx, Nvz)
    Hx = Herm_x[n]
    Hy = Herm_y[m]
    Hz = Herm_z[p]

    basis = Hx * Hy * Hz

    # Contract over Hermite modes:
    #   C:     (Nt, N_modes, Ny, Nx, Nz)
    #   basis: (N_modes, Nvy, Nvx, Nvz)
    # -> f:    (Nt, Ny, Nx, Nz, Nvy, Nvx, Nvz)
    return jnp.tensordot(C, basis, axes=([1], [0])) * gauss[None, None, None, None, :, :, :]

@partial(jit, static_argnames=['Nn', 'Nm', 'Np', 'Nx', 'Ny', 'Nz'])
def inverse_HF_transform(Ck, Nn, Nm, Np, Nx, Ny, Nz, xi_x, xi_y, xi_z):
    """Reconstruct ``f(x, v)`` from Hermite–Fourier coefficients.

    Parameters
    ----------
    Ck : jnp.ndarray
        Hermite-Fourier coefficients for (one or more) species/moments.
        The inverse FFT is applied along the last three axes.
    Nn, Nm, Np : int
        Number of Hermite modes retained along each velocity-space axis.
    Nx, Ny, Nz : int
        Number of Fourier modes retained along each configuration-space axis.
    xi_x, xi_y, xi_z : jnp.ndarray
        Normalized velocity-space coordinates (typically ``(v - u)/alpha``) used
        to evaluate Hermite polynomials and the Gaussian weight.

    Returns
    -------
    jnp.ndarray
        The reconstructed distribution function evaluated on ``(t, x, y, z, xi_x, xi_y, xi_z)``.
    """
    C = irfftn(Ck, s=(Nz, Ny, Nx), axes=(-1, -3, -2), norm="forward")  # same convention as the solver

    # Precompute Hermite functions up to desired order
    Herm_x = _hermite_functions(Nn, xi_x)  # (Nn, Nvy, Nvx, Nvz)
    Herm_y = _hermite_functions(Nm, xi_y)  # (Nm, Nvy, Nvx, Nvz)
    Herm_z = _hermite_functions(Np, xi_z)  # (Np, Nvy, Nvx, Nvz)

    f = _contract_hermite_functions(C, Herm_x, Herm_y, Herm_z, Nn, Nm, Np, xi_x, xi_y, xi_z)
    return f
