import pytest
import jax.numpy as jnp
from spectrax import simulation
import diffrax

# diffrax < 0.7.1 (the newest on Python 3.10) reports a dtmin stop as max_steps_reached.
DIFFRAX_DTMIN = tuple(map(int, diffrax.__version__.split('.')[:3])) >= (0, 7, 1)

@pytest.mark.parametrize("Ns", [1, 2, 3, 4])
def test_perturbation_removes_every_background_density_and_keeps_mean_current(Ns):
    """dCk differs from Ck only in each species' (n=0, k=0) density slot; the k=0 first Hermite
    moment (the physical mean current) and every k != 0 coefficient are kept unchanged."""
    Nn, Nx = 2, 4
    Ck_0 = jnp.zeros((Ns * Nn, 1, Nx // 2 + 1, 1), dtype=jnp.complex128)
    for s in range(Ns):
        Ck_0 = Ck_0.at[s * Nn, 0, 0, 0].set(1.0 + s)             # background density
        Ck_0 = Ck_0.at[s * Nn + 1, 0, 0, 0].set(0.1 * (s + 1))   # uniform drift: mean current
        Ck_0 = Ck_0.at[s * Nn, 0, 1, 0].set(1e-3j * (s + 1))     # density perturbation at kx=1
    parameters = {
        "Ck_0": Ck_0,
        "Fk_0": jnp.zeros((6, 1, Nx // 2 + 1, 1), dtype=jnp.complex128),
        "qs": jnp.array([(-1.0) ** (s + 1) for s in range(Ns)]),
        "alpha_s": jnp.ones(3 * Ns),
        "u_s": jnp.zeros(3 * Ns),
        "Omega_cs": jnp.ones(Ns),
        "t_max": 0.01,
    }
    result = simulation(parameters, Nx=Nx, Nn=Nn, Ns=Ns, timesteps=2, dt=0.001, adaptive_time_step=False)
    Ck, dCk = result["Ck"], result["dCk"]
    density = jnp.arange(Ns) * Nn
    assert jnp.all(dCk[:, density, 0, 0, 0] == 0)
    assert jnp.all(Ck[:, density, 0, 0, 0] != 0)
    keep = jnp.ones(Ck.shape[1:], dtype=bool).at[density, 0, 0, 0].set(False)
    assert jnp.array_equal(jnp.where(keep, dCk, 0), jnp.where(keep, Ck, 0))
    assert jnp.all(dCk[:, density + 1, 0, 0, 0] != 0)  # mean current survives in the perturbation
    assert result["Fk"][-1, 0, 0, 0, 0] != 0  # the net mean current drives the uniform Ex

def test_simulation_runs():
    """Test if the simulation runs without errors with default parameters."""
    result = simulation()
    assert isinstance(result, dict), "Simulation did not return a dictionary."
    assert "Ck" in result, "Missing Ck in output."
    assert "Fk" in result, "Missing Fk in output."
    assert result["solver_stats"]["num_steps"] == (
        result["solver_stats"]["num_accepted_steps"]
        + result["solver_stats"]["num_rejected_steps"]
    )

def test_solver_state_keeps_species_and_hermite_axes(monkeypatch):
    """The integrator sees (Ck, Fk) with their species, Hermite and grid axes, not one flat vector."""
    import spectrax._simulation as sim
    captured = {}
    def stop(term, **kwargs):
        captured.update(kwargs, rhs=term.vector_field(0.0, kwargs["y0"], kwargs["args"]))
        raise RuntimeError("captured")
    monkeypatch.setattr(sim, "diffeqsolve", stop)
    with pytest.raises(RuntimeError, match="captured"):
        simulation(Nx=7, Nn=4, timesteps=3)
    shapes = [(2, 1, 1, 4, 1, 4, 1), (6, 1, 4, 1)]
    assert [y.shape for y in captured["y0"]] == shapes
    assert [y.shape for y in captured["rhs"]] == shapes

def test_electric_field_update():
    """Test that the electric field updates and does not remain zero."""
    result = simulation()
    assert not jnp.all(result["Fk"] == 0), "Electric field did not update."

@pytest.mark.parametrize("limits", [{"dtmin": 10.0}, {"max_steps": 2}])
def test_step_limits_stop_the_solve_with_an_error(limits):
    """A step below dtmin (here: any step) or too many steps stops the solve instead of crawling on."""
    with pytest.raises(Exception, match="minimum step size|maximum number of solver steps"):
        simulation(**limits)

def test_throw_false_reports_the_failure_instead_of_raising():
    """With throw=False a stopped solve returns, says why, and marks which saves hold a solution."""
    from diffrax import RESULTS
    ok = simulation(throw=False)
    assert ok["solver_result"] == RESULTS.successful
    assert int(ok["num_valid_times"]) == ok["time"].size and bool(jnp.all(ok["valid_times"]))
    cases = [({"max_steps": 20}, RESULTS.max_steps_reached, 1)]
    if DIFFRAX_DTMIN:
        cases.append(({"dtmin": 10.0}, RESULTS.dt_min_reached, 0))
    for limits, result, n_min in cases:
        failed = simulation(throw=False, **limits)
        assert failed["solver_result"] == result
        n = int(failed["num_valid_times"])
        assert n_min <= n < failed["time"].size
        assert bool(jnp.all(failed["valid_times"][:n])) and not bool(jnp.any(failed["valid_times"][n:]))
        assert bool(jnp.all(jnp.isfinite(failed["Fk"][:n]))) and not bool(jnp.any(jnp.isfinite(failed["Fk"][n:])))

def test_short_transient_finishes_within_the_step_budget_without_a_default_floor():
    """A transient needing steps ~1e-6 t_max finishes in far fewer than t_max/dt_transient steps.

    y' = -exp(-t/tau)/tau + cos t, y(0) = 1, has the solution exp(-t/tau) + sin t. With tau = 1e-5 and
    t_max = 10 the first steps are ~tau, far below t_max / max_steps; a floor inferred from the budget
    would stop this run, which in fact finishes in well under max_steps steps.
    """
    from diffrax import ODETerm, Dopri8, diffeqsolve, RESULTS
    from spectrax._simulation import _stepsize_controller
    tau, t_max, max_steps = 1e-5, 10.0, 400
    term = ODETerm(lambda t, y, args: -jnp.exp(-t / tau) / tau + jnp.cos(t))
    solve = lambda controller: diffeqsolve(term, Dopri8(), 0.0, t_max, 1e-3, jnp.array(1.0),
                                           stepsize_controller=controller, max_steps=max_steps, throw=False)
    sol = solve(_stepsize_controller(True, 1e-10))
    assert sol.result == RESULTS.successful and int(sol.stats["num_steps"]) < max_steps
    assert abs(float(sol.ys[-1]) - (jnp.exp(-t_max / tau) + jnp.sin(t_max))) < 1e-8
    if DIFFRAX_DTMIN:
        assert solve(_stepsize_controller(True, 1e-10, dtmin=t_max / max_steps)).result == RESULTS.dt_min_reached

if __name__ == "__main__":
    pytest.main()


def _three_species_unequal_orders():
    import numpy as np
    Ns, Nn, Nm, Np, Ny, Nx, Nz = 3, 3, 2, 4, 2, 5, 3
    H = Nn * Nm * Np
    rng = np.random.default_rng(3)
    shape = (Ns * H, Ny, Nx // 2 + 1, Nz)
    Ck_0 = jnp.asarray(1e-2 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)))
    Ck_0 = Ck_0.at[jnp.arange(Ns) * H, 0, 0, 0].set(1.0)
    params = {"Ck_0": Ck_0, "Fk_0": jnp.zeros((6,) + shape[1:], dtype=jnp.complex128),
              "qs": jnp.array([-1.0, 1.0, 2.0]), "alpha_s": jnp.linspace(0.4, 0.9, 3 * Ns),
              "u_s": jnp.linspace(-0.2, 0.2, 3 * Ns), "Omega_cs": jnp.array([1.0, 0.5, 0.25]), "t_max": 0.2}
    grid = dict(Nx=Nx, Ny=Ny, Nz=Nz, Nn=Nn, Nm=Nm, Np=Np, Ns=Ns)
    return params, grid


def test_structured_state_maps_flat_hermite_index_to_species_p_m_n(monkeypatch):
    """With unequal (Nn, Nm, Np) and 3 species, the solver state axis order is (s, p, m, n): flat
    output index s*Nn*Nm*Np + p*Nn*Nm + m*Nn + n lands at state[s, p, m, n]."""
    import spectrax._simulation as sim
    params, g = _three_species_unequal_orders()
    captured = {}
    def stop(term, **kwargs):
        captured["y0"] = kwargs["y0"]
        raise RuntimeError("captured")
    monkeypatch.setattr(sim, "diffeqsolve", stop)
    import jax
    with jax.disable_jit(), pytest.raises(RuntimeError, match="captured"):
        simulation(params, **g, timesteps=2)
    Ck = captured["y0"][0]
    assert Ck.shape == (g["Ns"], g["Np"], g["Nm"], g["Nn"], g["Ny"], g["Nx"] // 2 + 1, g["Nz"])
    Nn, Nm, Np = g["Nn"], g["Nm"], g["Np"]
    for s, p, m, n in [(0, 0, 0, 1), (1, 3, 1, 2), (2, 2, 0, 0)]:
        flat = s * Nn * Nm * Np + p * Nn * Nm + m * Nn + n
        # compare the (always retained) k = 0 coefficient so the check is independent of dealiasing
        assert Ck[s, p, m, n, 0, 0, 0] == params["Ck_0"][flat, 0, 0, 0]


def test_continuation_from_output_matches_single_run():
    """Restarting from a saved (Ck, Fk) snapshot reproduces the uninterrupted fixed-step trajectory."""
    from diffrax import Tsit5
    params, g = _three_species_unequal_orders()
    kw = dict(dt=0.01, solver=Tsit5(), adaptive_time_step=False)
    full = simulation({**params, "t_max": 0.2}, **g, timesteps=3, **kw)        # t = 0, 0.1, 0.2
    first = simulation({**params, "t_max": 0.1}, **g, timesteps=2, **kw)
    second = simulation({**params, "t_max": 0.1, "Ck_0": first["Ck"][-1], "Fk_0": first["Fk"][-1]},
                        **g, timesteps=2, **kw)
    assert jnp.allclose(second["Ck"][-1], full["Ck"][-1], rtol=0, atol=1e-13)
    assert jnp.allclose(second["Fk"][-1], full["Fk"][-1], rtol=0, atol=1e-13)

def _ion_acoustic(Nn, Nx=5):
    """Two-species ion-acoustic run (k=1, cold-ish ions); `Ck` is padded to max(Nn) per species."""
    Hn = max(Nn) if isinstance(Nn, tuple) else Nn
    al_e, mi, Ti = 0.5, 25.0, 0.1
    al_i = al_e * jnp.sqrt(Ti / mi)
    Ck = jnp.zeros((2 * Hn, 1, Nx // 2 + 1, 1), dtype=jnp.complex128)
    Ck = Ck.at[0, 0, 0, 0].set(1 / al_e**3).at[0, 0, 1, 0].set(-0.5e-3j / al_e**3).at[Hn, 0, 0, 0].set(1 / al_i**3)
    parameters = {"Ck_0": Ck, "Fk_0": jnp.zeros((6, 1, Nx // 2 + 1, 1), dtype=jnp.complex128),
                  "qs": jnp.array([-1.0, 1.0]), "alpha_s": jnp.array([al_e] * 3 + [al_i] * 3), "u_s": jnp.zeros(6),
                  "Omega_cs": jnp.array([1.0, 1 / mi]), "Lx": 2 * jnp.pi, "Ly": 1.0, "Lz": 1.0, "nu": 0.5,
                  "t_max": 5.0, "ode_tolerance": 1e-8}
    return simulation(parameters, Nx=Nx, Nn=Nn, Ns=2, timesteps=21, dt=0.01)

def test_per_species_hermite_counts_match_uniform_and_stay_inside_their_size():
    """A tuple of equal counts is the uniform run bit for bit; ions at fewer Hermite modes track the
    all-high run, keep the unused modes exactly zero, and err less as ion modes are added."""
    ref = _ion_acoustic(24)
    same = _ion_acoustic((24, 24))
    assert jnp.array_equal(same["Ck"], ref["Ck"]) and jnp.array_equal(same["Fk"], ref["Fk"])
    scale = jnp.abs(ref["Fk"]).max()
    errors = []
    for Ni in (3, 6):
        out = _ion_acoustic((24, Ni))
        ions = out["Ck"][:, 24:]
        assert jnp.all(ions[:, Ni:] == 0)
        errors.append(jnp.abs(out["Fk"] - ref["Fk"]).max() / scale)
    assert errors[1] < errors[0] and errors[1] < 1e-3

def test_per_species_hermite_counts_validated_and_read_from_toml(tmp_path):
    import numpy as np
    from spectrax._initialization import _per_species, load_parameters
    with pytest.raises(ValueError, match="one entry per species"):
        simulation(Nx=5, Nn=(4, 4, 4), timesteps=2)
    for bad in (0, -1, (4, 0), (4, -1), True, False, (4, True), (4, False),
                np.bool_(True), (4, np.bool_(False)), 2.5, (4, 2.5)):
        with pytest.raises(ValueError, match="positive int"):
            _per_species(bad, 2)
    with pytest.raises(ValueError, match="positive int"):
        simulation(Nx=5, Nn=(4, 0), timesteps=2)
    with pytest.raises(ValueError, match="positive int"):
        simulation(Nx=5, Nn=(4, True), timesteps=2)
    toml = tmp_path / "in.toml"
    toml.write_text("[input_parameters]\node_tolerance = 1e-8\n[solver_parameters]\nNn = [8, 4]\nNs = 2\n")
    assert load_parameters(toml)[1]["Nn"] == (8, 4)

def test_per_species_unused_ck0_modes_are_masked_everywhere():
    """Nonzero garbage in unused padded Ck_0 slots cannot corrupt plasma_current, diagnostics, or evolution."""
    from spectrax import plasma_current, diagnostics
    Nx = 5
    qs = jnp.array([-1.0, 1.0])
    alpha_s = jnp.array([0.6, 0.5, 0.4, 0.3, 0.25, 0.2])
    u_s = jnp.array([0.1, -0.05, 0.02, -0.1, 0.04, -0.03])
    base = {
        "Fk_0": jnp.zeros((6, 1, Nx // 2 + 1, 1), dtype=jnp.complex128),
        "qs": qs, "alpha_s": alpha_s, "u_s": u_s,
        "Omega_cs": jnp.array([1.0, 0.2]), "Lx": 2 * jnp.pi, "Ly": 1.0, "Lz": 1.0,
        "nu": 0.5, "t_max": 0.2, "ode_tolerance": 1e-8,
    }

    # Case 1: species 1 has (n_s=1, m_s=1, p_s=1) so C100/C010/C001 and C200 are all unused.
    Nns, Nms, Nps = (4, 1), (2, 1), (2, 1)
    Nn, Nm, Np = max(Nns), max(Nms), max(Nps)
    clean_7d = jnp.zeros((2, Np, Nm, Nn, 1, Nx // 2 + 1, 1), dtype=jnp.complex128)
    clean_7d = (
        clean_7d.at[0, 0, 0, 0, 0, 0, 0].set(1.0)
        .at[0, 0, 0, 0, 0, 1, 0].set(1e-3j)
        .at[0, 0, 0, 1, 0, 0, 0].set(0.05)
        .at[1, 0, 0, 0, 0, 0, 0].set(1.0)
    )
    dirty_7d = clean_7d.at[1, 0, 0, 1:].set(1e6 + 2e6j)
    dirty_7d = dirty_7d.at[1, 0, 1:, :].set(-3e6 + 4e6j)
    dirty_7d = dirty_7d.at[1, 1:, :, :].set(5e6 - 6e6j)
    clean_ck0 = clean_7d.reshape(2 * Np * Nm * Nn, 1, Nx // 2 + 1, 1)
    dirty_ck0 = dirty_7d.reshape(2 * Np * Nm * Nn, 1, Nx // 2 + 1, 1)

    J_clean = plasma_current(qs, alpha_s, u_s, clean_ck0, Nns, Nms, Nps, 2)
    J_dirty = plasma_current(qs, alpha_s, u_s, dirty_ck0, Nns, Nms, Nps, 2)
    assert jnp.array_equal(J_dirty, J_clean)

    out_clean = simulation({**base, "Ck_0": clean_ck0}, Nx=Nx, Nn=Nns, Nm=Nms, Np=Nps, Ns=2, timesteps=5, dt=0.01)
    out_dirty = simulation({**base, "Ck_0": dirty_ck0}, Nx=Nx, Nn=Nns, Nm=Nms, Np=Nps, Ns=2, timesteps=5, dt=0.01)
    for key in ("Ck_0", "Ck", "dCk", "Fk", "kinetic_energy_species", "kinetic_energy", "EM_energy", "total_energy"):
        assert jnp.array_equal(out_dirty[key], out_clean[key]), f"mismatch in {key}"
    # Re-running diagnostics directly on the output stays identical too.
    diag_dirty = dict(out_dirty)
    diagnostics(diag_dirty)
    assert jnp.array_equal(diag_dirty["kinetic_energy_species"], out_clean["kinetic_energy_species"])
    assert jnp.array_equal(diag_dirty["total_energy"], out_clean["total_energy"])

    # Case 2: species 1 has n_s=2 so C200 (read by diagnostics) is unused.
    Nns2 = (6, 2)
    clean2 = jnp.zeros((2, 1, 1, 6, 1, Nx // 2 + 1, 1), dtype=jnp.complex128)
    clean2 = (
        clean2.at[0, 0, 0, 0, 0, 0, 0].set(1.0)
        .at[0, 0, 0, 0, 0, 1, 0].set(1e-3j)
        .at[1, 0, 0, 0, 0, 0, 0].set(1.0)
        .at[1, 0, 0, 1, 0, 0, 0].set(0.02)
    )
    dirty2 = clean2.at[1, 0, 0, 2:].set(1e7 - 2e7j)
    out_clean2 = simulation({**base, "Ck_0": clean2.reshape(12, 1, Nx // 2 + 1, 1)},
                            Nx=Nx, Nn=Nns2, Ns=2, timesteps=5, dt=0.01)
    out_dirty2 = simulation({**base, "Ck_0": dirty2.reshape(12, 1, Nx // 2 + 1, 1)},
                            Nx=Nx, Nn=Nns2, Ns=2, timesteps=5, dt=0.01)
    for key in ("Ck_0", "Ck", "dCk", "Fk", "kinetic_energy_species", "kinetic_energy", "EM_energy", "total_energy"):
        assert jnp.array_equal(out_dirty2[key], out_clean2[key]), f"mismatch in {key}"
    assert jnp.all(out_dirty2["Ck"][:, 6 + 2:] == 0)

def test_per_species_collision_matrix_zeros_unused_tail():
    """Unused tail entries >= N_s in collision_matrix are exact 0.0 with no division-by-zero NaNs."""
    from spectrax._initialization import initialize_simulation_parameters
    params = initialize_simulation_parameters({}, Nx=5, Nn=(24, 6), Ns=2, timesteps=2)
    col = params["collision_matrix"]
    assert col.shape == (2, 1, 1, 24)
    assert jnp.all(jnp.isfinite(col))
    assert jnp.all(col[1, 0, 0, 6:] == 0.0)
    assert jnp.isclose(col[1, 0, 0, 5], 1.0)
    assert jnp.isclose(col[0, 0, 0, 23], 1.0)

    params_n3 = initialize_simulation_parameters({}, Nx=5, Nn=(24, 3), Ns=2, timesteps=2)
    col_n3 = params_n3["collision_matrix"]
    assert jnp.all(jnp.isfinite(col_n3))
    assert jnp.all(col_n3[1] == 0.0)

    params_3d = initialize_simulation_parameters({}, Nx=5, Nn=(6, 4), Nm=(5, 2), Np=(4, 1), Ns=2, timesteps=2)
    col_3d = params_3d["collision_matrix"]
    assert col_3d.shape == (2, 4, 5, 6)
    assert jnp.all(jnp.isfinite(col_3d))
    assert jnp.all(col_3d[1, 1:, :, :] == 0.0)
    assert jnp.all(col_3d[1, :, 2:, :] == 0.0)
    assert jnp.all(col_3d[1, :, :, 4:] == 0.0)
    assert jnp.isclose(col_3d[1, 0, 0, 3], 1.0)
