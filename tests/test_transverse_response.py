"""Collisionless transverse response of a homogeneous, isotropic Maxwellian."""
import diffrax
import jax.numpy as jnp
import numpy as np

from spectrax import simulation


def test_maxwellian_transverse_current():
    """The linear response to a transverse electric field has Gaussian memory."""
    # One mobile electron species with an immobile neutralizing background.
    # A small Ez perturbation excites the kx=1 Fourier mode and its conjugate.
    Nx, Nn = 5, 24
    alpha, k, omega_c = 0.35, 1.4, 0.8
    amplitude = 1e-6
    shape = (1, Nx // 2 + 1, 1)
    Ck = jnp.zeros((2 * Nn,) + shape, complex).at[0, 0, 0, 0].set(alpha**-3)
    Fk = jnp.zeros((6,) + shape, complex).at[2, 0, 1, 0].set(amplitude)
    params = dict(Ck_0=Ck, Fk_0=Fk, alpha_s=jnp.full(3, alpha), u_s=jnp.zeros(3),
                  qs=-jnp.ones(1), Omega_cs=jnp.array([omega_c]), Lx=2 * np.pi / k,
                  nu=0.0, D=0.0, t_max=4.0)
    dt = 1 / 64
    out = simulation(params, Nx=Nx, Nn=Nn, Nm=1, Np=2, Ns=1, timesteps=257,
                     solver=diffrax.Tsit5(), adaptive_time_step=False, dt=dt)
    ez, by = np.asarray(out["Fk"][:, (2, 4), 0, 1, 0]).T / amplitude
    # The p=1, m=n=0 coefficient is at flattened index Nn.
    jz = -alpha**4 * np.asarray(out["Ck"][:, Nn, 0, 1, 0]) / (np.sqrt(2) * amplitude)

    # An isotropic equilibrium has no magnetic drive at linear order.
    # Free streaming averages exp(-i k vx tau) over exp(-(vx / alpha)^2).
    # Integrate its causal kernel and the two Maxwell equations by Simpson's rule.
    # For dt=1/64, halving the spacing reduces the quadrature residual by ~16.
    for end in (64, 128, 192, 256):
        tau = dt * np.arange(end, -1, -1)
        weights = np.ones(end + 1)
        weights[1:-1:2] = 4
        weights[2:-1:2] = 2
        weights *= dt / 3
        e, b, j = ez[:end + 1], by[:end + 1], jz[:end + 1]
        expected = [
            omega_c * (weights @ (e * np.exp(-(k * alpha * tau)**2 / 4))),
            1 + weights @ (1j * k * b - j / omega_c),
            1j * k * (weights @ e),
        ]
        measured = [j[-1], e[-1], b[-1]]
        np.testing.assert_allclose(measured, expected, atol=5e-8, rtol=0)
