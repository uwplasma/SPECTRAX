"""Tests for optional packed total-degree Hermite truncation."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffrax import Tsit5

from spectrax import (
    Hermite_Fourier_system,
    initialize_simulation_parameters,
    load_parameters,
    pack_total_degree,
    plasma_current,
    plot,
    simulation,
    total_degree_mode_count,
    unpack_total_degree,
)
from spectrax._model import _Hermite_Fourier_system_packed, _plasma_current_packed
from spectrax._simulation import _twothirds_mask

jax.config.update("jax_enable_x64", True)


def test_total_degree_mode_counts_pack_unpack_and_validation():
    assert total_degree_mode_count(5, 1, 1) == 5
    assert total_degree_mode_count(5, 5, 1) == 15
    assert total_degree_mode_count(5, 5, 5) == 35
    assert total_degree_mode_count(6, 6, 6) == 56

    rng = np.random.default_rng(7)
    Ns, Nn, Nm, Np = 2, 4, 4, 4
    M = total_degree_mode_count(Nn, Nm, Np)
    Ck_packed = jnp.asarray(
        rng.standard_normal((3, Ns * M, 2, 3, 2)) + 1j * rng.standard_normal((3, Ns * M, 2, 3, 2))
    )
    Ck_tensor = unpack_total_degree(Ck_packed, Nn, Nm, Np, Ns)
    assert Ck_tensor.shape == (3, Ns * Nn * Nm * Np, 2, 3, 2)
    assert jnp.array_equal(pack_total_degree(Ck_tensor, Nn, Nm, Np, Ns), Ck_packed)

    # Single-snapshot 4D roundtrip
    assert jnp.array_equal(
        pack_total_degree(unpack_total_degree(Ck_packed[0], Nn, Nm, Np, Ns), Nn, Nm, Np, Ns),
        Ck_packed[0],
    )

    with pytest.raises(ValueError, match="same order"):
        total_degree_mode_count(5, 4, 4)
    with pytest.raises(ValueError, match="Unknown truncation"):
        initialize_simulation_parameters(Nn=4, Nm=4, Np=4, truncation="simplex")
    with pytest.raises(ValueError, match="not supported with truncation='tensor'"):
        initialize_simulation_parameters(Nn=4, Nm=4, Np=4, truncation="tensor", hypercollision="total_degree")
    with pytest.raises(ValueError, match="Unknown hypercollision"):
        initialize_simulation_parameters(Nn=4, Nm=4, Np=4, truncation="total_degree", hypercollision="bogus")
    with pytest.raises(ValueError, match="pack_total_degree"):
        bad_ck = jnp.zeros((2 * 4 * 4 * 4, 1, 2, 1), dtype=jnp.complex128)
        initialize_simulation_parameters(
            {"Ck_0": bad_ck}, Nx=3, Ny=1, Nz=1, Nn=4, Nm=4, Np=4, Ns=2, truncation="total_degree"
        )


def test_packed_rhs_and_current_match_masked_dense_tensor():
    """Packed total-degree RHS and current must match masked dense SPECTRAX operators to machine precision."""
    rng = np.random.default_rng(42)
    N = 4
    Nn = Nm = Np = N + 1
    Nx, Ny, Nz, Ns = 5, 5, 5, 2
    M = total_degree_mode_count(Nn, Nm, Np)

    common = {
        "Lx": 3.0,
        "Ly": 2.5,
        "Lz": 2.0,
        "alpha_s": jnp.array([0.2, 0.25, 0.18, 0.05, 0.06, 0.04]),
        "u_s": jnp.array([0.3, -0.2, 0.1, -0.1, 0.15, -0.05]),
        "nu": 1.5,
        "D": 0.02,
    }
    p_tensor = initialize_simulation_parameters(common, Nx=Nx, Ny=Ny, Nz=Nz, Nn=Nn, Nm=Nm, Np=Np, Ns=Ns, timesteps=2)
    p_packed = initialize_simulation_parameters(
        common,
        Nx=Nx,
        Ny=Ny,
        Nz=Nz,
        Nn=Nn,
        Nm=Nm,
        Np=Np,
        Ns=Ns,
        timesteps=2,
        truncation="total_degree",
        hypercollision="axis",
    )

    Ck_packed = jnp.asarray(
        rng.standard_normal((Ns * M, Ny, Nx // 2 + 1, Nz))
        + 1j * rng.standard_normal((Ns * M, Ny, Nx // 2 + 1, Nz))
    )
    Ck_dense = unpack_total_degree(Ck_packed, Nn, Nm, Np, Ns)
    Fk = jnp.asarray(
        rng.standard_normal((6, Ny, Nx // 2 + 1, Nz))
        + 1j * rng.standard_normal((6, Ny, Nx // 2 + 1, Nz))
    )

    mask23 = _twothirds_mask(Ny, Nx, Nz)
    F = jnp.fft.irfftn(Fk * mask23, s=(Nz, Ny, Nx), axes=(-1, -3, -2), norm="forward")
    C_dense = jnp.fft.irfftn(Ck_dense * mask23, s=(Nz, Ny, Nx), axes=(-1, -3, -2), norm="forward")
    C_packed = jnp.fft.irfftn(Ck_packed * mask23, s=(Nz, Ny, Nx), axes=(-1, -3, -2), norm="forward")

    rhs_dense = Hermite_Fourier_system(
        Ck_dense, C_dense, F,
        p_tensor["kx_grid"], p_tensor["ky_grid"], p_tensor["kz_grid"], p_tensor["k2_grid"],
        p_tensor["collision_matrix"],
        p_tensor["sqrt_n_plus"], p_tensor["sqrt_n_minus"],
        p_tensor["sqrt_m_plus"], p_tensor["sqrt_m_minus"],
        p_tensor["sqrt_p_plus"], p_tensor["sqrt_p_minus"],
        p_tensor["Lx"], p_tensor["Ly"], p_tensor["Lz"], p_tensor["nu"], p_tensor["D"],
        p_tensor["alpha_s"], p_tensor["u_s"], p_tensor["qs"], p_tensor["Omega_cs"],
        Nn, Nm, Np, Ns, mask23,
    ).reshape(Ns * Nn * Nm * Np, Ny, Nx // 2 + 1, Nz)
    rhs_dense_masked = pack_total_degree(rhs_dense, Nn, Nm, Np, Ns).reshape(Ns, M, Ny, Nx // 2 + 1, Nz)

    rhs_packed = _Hermite_Fourier_system_packed(
        Ck_packed, C_packed, F,
        p_packed["kx_grid"], p_packed["ky_grid"], p_packed["kz_grid"], p_packed["k2_grid"],
        p_packed["collision_matrix"],
        p_packed["sqrt_n_plus"], p_packed["sqrt_n_minus"],
        p_packed["sqrt_m_plus"], p_packed["sqrt_m_minus"],
        p_packed["sqrt_p_plus"], p_packed["sqrt_p_minus"],
        p_packed["shift_idx"],
        p_packed["Lx"], p_packed["Ly"], p_packed["Lz"], p_packed["nu"], p_packed["D"],
        p_packed["alpha_s"], p_packed["u_s"], p_packed["qs"], p_packed["Omega_cs"],
        M, Ns, mask23,
    )

    J_dense = plasma_current(p_tensor["qs"], p_tensor["alpha_s"], p_tensor["u_s"], Ck_dense, Nn, Nm, Np, Ns)
    J_packed = _plasma_current_packed(
        p_packed["qs"], p_packed["alpha_s"], p_packed["u_s"], Ck_packed, p_packed["moment_indices"], M, Ns
    )

    rel_rhs = float(jnp.linalg.norm(rhs_packed - rhs_dense_masked) / jnp.linalg.norm(rhs_dense_masked))
    rel_J = float(jnp.linalg.norm(J_packed - J_dense) / jnp.linalg.norm(J_dense))
    assert rel_rhs < 1e-13
    assert rel_J < 1e-13


def test_hypercollision_choices_are_explicit_and_distinct_in_3v():
    """Isotropic total-degree and axis-wise hypercollisions match in 1V and differ on mixed 3V modes."""
    p_1v_tot = initialize_simulation_parameters(
        Nx=3, Nn=6, Nm=1, Np=1, truncation="total_degree", hypercollision="total_degree"
    )
    p_1v_ax = initialize_simulation_parameters(
        Nx=3, Nn=6, Nm=1, Np=1, truncation="total_degree", hypercollision="axis"
    )
    assert jnp.allclose(p_1v_tot["collision_matrix"], p_1v_ax["collision_matrix"], rtol=0, atol=1e-15)

    p_3v_tot = initialize_simulation_parameters(
        Nx=3, Nn=6, Nm=6, Np=6, truncation="total_degree", hypercollision="total_degree"
    )
    p_3v_ax = initialize_simulation_parameters(
        Nx=3, Nn=6, Nm=6, Np=6, truncation="total_degree", hypercollision="axis"
    )
    modes = np.asarray(p_3v_tot["hermite_modes"])
    idx_111 = int(np.where((modes[:, 0] == 1) & (modes[:, 1] == 1) & (modes[:, 2] == 1))[0][0])
    assert np.isclose(float(p_3v_tot["collision_matrix"][idx_111]), 0.1, atol=1e-15)
    assert float(p_3v_ax["collision_matrix"][idx_111]) == 0.0


@pytest.mark.parametrize("nu", [0.0, 1.0])
def test_total_degree_is_rotationally_invariant_on_3v_landau(nu):
    """3V oblique Landau damping along (1,1,1)/sqrt(3) matches 1D Nn=N+1 under total-degree truncation."""
    alpha_e, alpha_i, dn = 0.1, 0.0023, 0.001
    N = 4
    N1 = N + 1
    M = total_degree_mode_count(N1, N1, N1)
    t_max, timesteps = 4.0, 41

    Fk_1d = jnp.zeros((6, 1, 2, 1), dtype=jnp.complex128).at[0, 0, 1, 0].set(dn / (4.0 * math.pi))
    Ck_1d = jnp.zeros((2 * N1, 1, 2, 1), dtype=jnp.complex128)
    Ck_1d = Ck_1d.at[0, 0, 0, 0].set(1.0 / alpha_e**3)
    Ck_1d = Ck_1d.at[0, 0, 1, 0].set(-1j * dn / (2.0 * alpha_e**3))
    Ck_1d = Ck_1d.at[N1, 0, 0, 0].set(1.0 / alpha_i**3)
    base_1d = {
        "Lx": 1.0, "Ly": 1.0, "Lz": 1.0, "mi_me": 1836.0, "Ti_Te": 1.0,
        "qs": jnp.array([-1.0, 1.0]),
        "alpha_s": jnp.array([alpha_e, alpha_e, alpha_e, alpha_i, alpha_i, alpha_i]),
        "u_s": jnp.zeros(6), "Omega_cs": jnp.array([1.0, 0.00054]),
        "nu": nu, "D": 0.0, "t_max": t_max, "ode_tolerance": 1e-9,
        "Fk_0": Fk_1d, "Ck_0": Ck_1d,
    }
    res_1d = simulation(base_1d, Nx=3, Ny=1, Nz=1, Nn=N1, Nm=1, Np=1, Ns=2, timesteps=timesteps)
    E_1d = res_1d["Fk"][:, 0, 0, 1, 0]

    L_diag = math.sqrt(3.0)
    e_hat = 1.0 / math.sqrt(3.0)
    E_amp = dn / (4.0 * math.pi)
    Fk_3d = jnp.zeros((6, 3, 2, 3), dtype=jnp.complex128)
    for comp in range(3):
        Fk_3d = Fk_3d.at[comp, 1, 1, 1].set(E_amp * e_hat)
    Ck_3d = jnp.zeros((2 * M, 3, 2, 3), dtype=jnp.complex128)
    Ck_3d = Ck_3d.at[0, 0, 0, 0].set(1.0 / alpha_e**3)
    Ck_3d = Ck_3d.at[0, 1, 1, 1].set(-1j * dn / (2.0 * alpha_e**3))
    Ck_3d = Ck_3d.at[M, 0, 0, 0].set(1.0 / alpha_i**3)
    base_3d = {**base_1d, "Lx": L_diag, "Ly": L_diag, "Lz": L_diag, "Fk_0": Fk_3d, "Ck_0": Ck_3d}

    res_tot = simulation(
        base_3d, Nx=3, Ny=3, Nz=3, Nn=N1, Nm=N1, Np=N1, Ns=2,
        timesteps=timesteps, truncation="total_degree", hypercollision="total_degree",
    )
    E_par_tot = jnp.sum(res_tot["Fk"][:, :3, 1, 1, 1], axis=1) * e_hat
    rel_tot = float(jnp.linalg.norm(E_par_tot - E_1d) / jnp.linalg.norm(E_1d))
    assert rel_tot < 1e-6

    Ck_ten = unpack_total_degree(Ck_3d, N1, N1, N1, 2)
    res_ten = simulation(
        {**base_3d, "Ck_0": Ck_ten}, Nx=3, Ny=3, Nz=3, Nn=N1, Nm=N1, Np=N1, Ns=2,
        timesteps=timesteps, truncation="tensor",
    )
    E_par_ten = jnp.sum(res_ten["Fk"][:, :3, 1, 1, 1], axis=1) * e_hat
    rel_ten = float(jnp.linalg.norm(E_par_ten - E_1d) / jnp.linalg.norm(E_1d))
    assert rel_ten > 3e-3 and rel_ten > 1e3 * rel_tot


def test_total_degree_magnetized_energy_conservation_and_continuation():
    """Collisionless magnetized 1D3V run conserves total energy and supports exact continuation."""
    Nx, N1, Ns = 9, 4, 2
    M = total_degree_mode_count(N1, N1, N1)
    alpha, dn = 0.5, 0.01
    b0_hat = np.array([0.7, 0.5, math.sqrt(1.0 - 0.49 - 0.25)])
    B0 = 0.8 * b0_hat
    Lx = 4.0 * math.pi * float(b0_hat[0])

    Fk_0 = jnp.zeros((6, 1, Nx // 2 + 1, 1), dtype=jnp.complex128)
    Fk_0 = Fk_0.at[0, 0, 1, 0].set(2.0 * dn * Lx / (4.0 * math.pi))
    Fk_0 = Fk_0.at[3, 0, 0, 0].set(B0[0]).at[4, 0, 0, 0].set(B0[1]).at[5, 0, 0, 0].set(B0[2])
    Ck_0 = jnp.zeros((Ns * M, 1, Nx // 2 + 1, 1), dtype=jnp.complex128)
    for s in range(Ns):
        Ck_0 = Ck_0.at[s * M, 0, 0, 0].set(1.0 / alpha**3)
        Ck_0 = Ck_0.at[s * M, 0, 1, 0].set(-1j * dn / (2.0 * alpha**3))

    params = {
        "Lx": Lx, "Ly": 1.0, "Lz": 1.0, "mi_me": 1.0, "Ti_Te": 1.0,
        "qs": jnp.array([-1.0, -1.0]), "alpha_s": jnp.full(6, alpha),
        "u_s": jnp.array([b0_hat[0], b0_hat[1], b0_hat[2], -b0_hat[0], -b0_hat[1], -b0_hat[2]]),
        "Omega_cs": jnp.array([1.0, 1.0]), "nu": 0.0, "D": 0.0, "ode_tolerance": 1e-8,
        "Fk_0": Fk_0, "Ck_0": Ck_0,
    }
    kw = dict(Nx=Nx, Ny=1, Nz=1, Nn=N1, Nm=N1, Np=N1, Ns=Ns, truncation="total_degree", solver=Tsit5())
    full = simulation({**params, "t_max": 0.4}, timesteps=5, dt=0.01, adaptive_time_step=False, **kw)
    wt = jnp.real(full["total_energy"])
    rel_drift = float(jnp.max(jnp.abs(wt - wt[0])) / jnp.abs(wt[0]))
    assert rel_drift < 1e-7

    first = simulation({**params, "t_max": 0.2}, timesteps=3, dt=0.01, adaptive_time_step=False, **kw)
    second = simulation(
        {**params, "t_max": 0.2, "Ck_0": first["Ck"][-1], "Fk_0": first["Fk"][-1]},
        timesteps=3, dt=0.01, adaptive_time_step=False, **kw,
    )
    assert jnp.allclose(second["Ck"][-1], full["Ck"][-1], rtol=0, atol=1e-13)
    assert jnp.allclose(second["Fk"][-1], full["Fk"][-1], rtol=0, atol=1e-13)


def test_total_degree_toml_loader_and_default_state(tmp_path):
    """TOML solver_parameters pass truncation and hypercollision cleanly with no user Ck_0."""
    toml = tmp_path / "total_deg.toml"
    toml.write_text(
        "[input_parameters]\n"
        "t_max = 0.05\n"
        "nu = 1.0\n"
        "[solver_parameters]\n"
        "Nx = 5\nNy = 1\nNz = 1\nNn = 4\nNm = 4\nNp = 4\nNs = 2\n"
        "timesteps = 2\ndt = 0.01\nadaptive_time_step = false\n"
        'truncation = "total_degree"\nhypercollision = "axis"\n'
    )
    inp, solv = load_parameters(toml)
    out = simulation(inp, **solv)
    M = total_degree_mode_count(4, 4, 4)
    assert out["Ck"].shape == (2, 2 * M, 1, 3, 1)
    assert jnp.all(jnp.isfinite(out["total_energy"]))
    assert jnp.all(out["dCk"][:, jnp.array([0, M]), 0, 0, 0] == 0)


def test_total_degree_matches_tensor_in_1v_and_handles_low_order_sentinel_moments():
    """In 1V (Nm=Np=1) total-degree equals tensor; at N=1 missing 2nd moments read zero via sentinel."""
    kw = dict(Nx=5, Ny=1, Nz=1, Nn=5, Nm=1, Np=1, Ns=2, timesteps=3, dt=0.01, adaptive_time_step=False)
    ref = simulation({"t_max": 0.04, "nu": 1.0}, **kw, truncation="tensor")
    tot = simulation({"t_max": 0.04, "nu": 1.0}, **kw, truncation="total_degree", hypercollision="total_degree")
    assert jnp.allclose(tot["Ck"], ref["Ck"], rtol=0, atol=1e-13)
    assert jnp.allclose(tot["Fk"], ref["Fk"], rtol=0, atol=1e-13)
    assert jnp.allclose(tot["total_energy"], ref["total_energy"], rtol=0, atol=1e-13)

    low = simulation(
        {"t_max": 0.02, "nu": 0.0},
        Nx=3, Ny=1, Nz=1, Nn=2, Nm=2, Np=2, Ns=2, timesteps=2, dt=0.01,
        adaptive_time_step=False, truncation="total_degree",
    )
    assert low["Ck"].shape == (2, 2 * 4, 1, 2, 1)
    assert jnp.all(jnp.isfinite(low["total_energy"]))


@pytest.mark.parametrize("truncation", ["tensor", "total_degree"])
def test_shared_length_one_species_scalars_broadcast(truncation):
    """Length-1 qs and Omega_cs broadcast across Ns = 2 for both layouts."""
    kw = dict(
        Nx=5, Ny=1, Nz=1, Nn=3, Nm=3, Np=3, Ns=2,
        timesteps=2, dt=0.01, adaptive_time_step=False, truncation=truncation,
    )
    shared = simulation(
        {"t_max": 0.02, "nu": 0.0, "qs": jnp.array([-1.0]), "Omega_cs": jnp.array([1.0])},
        **kw,
    )
    explicit = simulation(
        {"t_max": 0.02, "nu": 0.0, "qs": jnp.array([-1.0, -1.0]), "Omega_cs": jnp.array([1.0, 1.0])},
        **kw,
    )
    assert jnp.array_equal(shared["Ck"], explicit["Ck"])
    assert jnp.array_equal(shared["Fk"], explicit["Fk"])


@pytest.mark.parametrize("Nn,Nm,Np", [(4, 4, 1), (4, 4, 4)])
def test_plot_total_degree_uses_unpacked_species_density(monkeypatch, Nn, Nm, Np):
    """plot() must index unpacked dCk rather than packed output['dCk'] for 2V/3V total-degree outputs."""
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")

    Ns = 2
    Nx, Ny, Nz = 3, 2, 1
    Nt = 3
    M = total_degree_mode_count(Nn, Nm, Np)
    assert M < Nn * Nm * Np

    alpha_s = jnp.array([0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
    u_s = jnp.zeros(6)
    nx, ny, nz = 1, 1, 0

    # Fill packed dCk with distinct imaginary values across modes so that
    # mis-indexing packed output["dCk"][:, Nn*Nm*Np, ...] (in-bounds wrong mode
    # in 2V or clamped to the last mode Ns*M-1 in 3V) cannot match species 1.
    bg = jnp.arange(1, Ns * M + 1, dtype=jnp.float64)[None, :, None, None, None]
    dCk_packed = jnp.broadcast_to(1j * (10.0 + bg), (Nt, Ns * M, Ny, Nx // 2 + 1, Nz))

    s0_signal = jnp.array([0.11, 0.22, 0.33])
    s1_signal = jnp.array([1.7, 2.3, 3.1])
    last_mode_signal = jnp.array([50.0, 60.0, 70.0])

    dCk_packed = dCk_packed.at[:, 0, ny, nx, nz].set(1j * s0_signal)
    dCk_packed = dCk_packed.at[:, M, ny, nx, nz].set(1j * s1_signal)
    dCk_packed = dCk_packed.at[:, Ns * M - 1, ny, nx, nz].set(1j * last_mode_signal)

    Ck_packed = dCk_packed.at[:, jnp.array([0, M]), 0, 0, 0].set(1.0)
    dCk_unpacked = unpack_total_degree(dCk_packed, Nn, Nm, Np, Ns)

    output = {
        "time": jnp.linspace(0.0, 1.0, Nt),
        "t_max": 1.0,
        "k_norm": 0.5,
        "u_s": u_s,
        "alpha_s": alpha_s,
        "nu": 0.1,
        "Lx": 2.0,
        "Ly": 2.0,
        "Lz": 1.0,
        "Nx": Nx,
        "Ny": Ny,
        "Nz": Nz,
        "Nn": Nn,
        "Nm": Nm,
        "Np": Np,
        "Ns": Ns,
        "dn1": 0.01,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "Ck": Ck_packed,
        "dCk": dCk_packed,
        "moment_indices": jnp.zeros(6, dtype=jnp.int32),
        "EM_energy": jnp.ones(Nt),
        "kinetic_energy": jnp.ones(Nt) * 2.0,
        "kinetic_energy_species1": jnp.ones(Nt),
        "kinetic_energy_species2": jnp.ones(Nt),
        "total_energy": jnp.array([3.0, 3.01, 3.02]),
    }

    plt.close("all")
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        plot(output)
        fig = plt.figure(plt.get_fignums()[0])
        axes_by_title = {ax.get_title(): ax for ax in fig.axes}

        plotted_dnk1 = np.asarray(axes_by_title["Species 1 density fluctuation"].lines[0].get_ydata())
        plotted_dnk2 = np.asarray(axes_by_title["Species 2 density fluctuation"].lines[0].get_ydata())

        expected_dnk1 = np.asarray(
            jnp.abs(dCk_unpacked[:, 0, ny, nx, nz].imag) * alpha_s[0] * alpha_s[1] * alpha_s[2]
        )
        expected_dnk2 = np.asarray(
            jnp.abs(dCk_unpacked[:, Nn * Nm * Np, ny, nx, nz].imag) * alpha_s[3] * alpha_s[4] * alpha_s[5]
        )

        np.testing.assert_allclose(plotted_dnk1, expected_dnk1, rtol=0, atol=1e-14)
        np.testing.assert_allclose(plotted_dnk2, expected_dnk2, rtol=0, atol=1e-14)
    finally:
        plt.close("all")
