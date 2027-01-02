import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss

from spectrax import inverse_HF_transform

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("Nx, Ny, Nz", [(8, 1, 1), (7, 1, 1), (6, 5, 1), (5, 4, 3)])
def test_inverse_transform_moments_match_the_solver_convention(Nx, Ny, Nz):
    """Random real C_nmp(x, y, z) -> Ck with the solver's rfftn(norm="forward"), then back through
    inverse_HF_transform: the density and first velocity moments of f must return C_000 and C_100/sqrt(2)
    (C_010, C_001) at every grid point, for 1D to 3D grids of odd and even size."""
    Nn, Nm, Np = 3, 2 if Ny > 1 else 1, 2 if Nz > 1 else 1
    C = np.random.default_rng(0).standard_normal((1, Np, Nm, Nn, Ny, Nx, Nz))
    Ck = jnp.fft.rfftn(C, axes=(-1, -3, -2), norm="forward").reshape(1, Np * Nm * Nn, Ny, Nx // 2 + 1, Nz)
    node, weight = hermgauss(4)  # exact for the polynomial degrees involved
    xi_y, xi_x, xi_z = np.meshgrid(node, node, node, indexing="ij")
    f = inverse_HF_transform(Ck, Nn, Nm, Np, Nx, Ny, Nz, xi_x, xi_y, xi_z)[0]  # (Ny, Nx, Nz, 4, 4, 4)
    quadrature = np.einsum("i,j,k->ijk", weight, weight, weight) * np.exp(xi_x**2 + xi_y**2 + xi_z**2)
    moment = lambda g: np.einsum("yxzijk,ijk->yxz", f * g, quadrature)
    grid = lambda n, m, p: C[0, p, m, n]  # (Ny, Nx, Nz)
    np.testing.assert_allclose(moment(1.0), grid(0, 0, 0), atol=1e-12)
    np.testing.assert_allclose(moment(xi_x), grid(1, 0, 0) / np.sqrt(2), atol=1e-12)
    if Ny > 1:
        np.testing.assert_allclose(moment(xi_y), grid(0, 1, 0) / np.sqrt(2), atol=1e-12)
    if Nz > 1:
        np.testing.assert_allclose(moment(xi_z), grid(0, 0, 1) / np.sqrt(2), atol=1e-12)


def test_high_order_inverse_transform():
    """A single high Hermite mode has a finite, nonzero value even when n! overflows."""
    orders = (172, 254, 255)
    Nn = max(orders) + 1
    Ck = np.zeros((len(orders), Nn, 1, 1, 1), dtype=complex)
    Ck[np.arange(len(orders)), orders, 0, 0, 0] = 1.0
    points = (0, 1, 10)
    x = np.asarray(points, dtype=float)[None, :, None]
    f = inverse_HF_transform(Ck, Nn, 1, 1, 1, 1, 1, x, 0 * x, 0 * x)

    def reference(n, xi):
        # Use exact integers for the numerator and denominator before division.
        prev, h = 0, 1
        for j in range(n):
            prev, h = h, 2 * xi * h - 2 * j * prev
        ratio = h * h / (2**n * math.factorial(n))
        return (1 if h >= 0 else -1) * math.sqrt(ratio) * math.exp(-xi**2) / math.pi**1.5

    expected = [[reference(n, xi) for xi in points] for n in orders]
    np.testing.assert_allclose(f[:, 0, 0, 0, 0, :, 0], expected, rtol=1e-12, atol=0)
