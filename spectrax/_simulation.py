"""Time integration driver for the spectral Vlasov–Maxwell system."""

import jax.numpy as jnp
from jax import jit, config
config.update("jax_enable_x64", True)
from functools import partial
from diffrax import (diffeqsolve, Dopri8, ODETerm,
                     SaveAt, PIDController, TqdmProgressMeter, NoProgressMeter, ConstantStepSize)
from ._initialization import initialize_simulation_parameters
from ._hermite_basis import total_degree_mode_count
from ._model import (
    Hermite_Fourier_system,
    _Hermite_Fourier_system_packed,
    plasma_current,
    _plasma_current_packed,
)
from ._diagnostics import diagnostics

__all__ = ["cross_product", "ode_system", "simulation"]

@partial(jit, static_argnames=['Nx', 'Ny', 'Nz'])
def _twothirds_mask(Ny: int, Nx: int, Nz: int):
    """Return a boolean mask that keeps |k|<=N//3 in each dim."""
    # Real-valued fft leaves only the positive-k elements on the last axis given.
    # We choose the x-axis since this gets us the savings in 1D as well as 2D/3D.
    ky = (jnp.fft.fftfreq(Ny) * Ny)[:, None, None]
    kx = (jnp.fft.rfftfreq(Nx) * Nx)[None, :, None]
    kz = (jnp.fft.fftfreq(Nz) * Nz)[None, None, :]

    # cutoffs (keep indices with |k| <= floor(N/3)); if N<3 this naturally keeps only k=0
    cy = Ny // 3
    cx = Nx // 3
    cz = Nz // 3

    return (jnp.abs(ky) <= cy) & (jnp.abs(kx) <= cx) & (jnp.abs(kz) <= cz)

@jit
def cross_product(k_vec, F_vec):
    """
    Compute the cross product `k × F` for length-3 vectors or broadcastable arrays.

    Parameters
    ----------
    k_vec : array-like
        First vector with leading dimension 3.
    F_vec : array-like
        Second vector with leading dimension 3.

    Returns
    -------
    jnp.ndarray
        Array representing the cross product with the same trailing shape as the inputs.
    """
    kx, ky, kz = k_vec
    Fx, Fy, Fz = F_vec
    return jnp.array([ky * Fz - kz * Fy, kz * Fx - kx * Fz, kx * Fy - ky * Fx])

@partial(jit, static_argnames=['Nx', 'Ny', 'Nz', 'Nn', 'Nm', 'Np', 'Ns'])
def ode_system(Nx, Ny, Nz, Nn, Nm, Np, Ns, t, Ck_Fk, args):
    """
    Right-hand side for the coupled Vlasov-Maxwell system expressed in spectral form.

    Parameters
    ----------
    Nx, Ny, Nz : int
        Number of Fourier modes per spatial dimension.
    Nn, Nm, Np : int
        Number of Hermite modes per velocity-space dimension.
    Ns : int
        Number of species.
    t : float
        Integration time (unused but required by Diffrax interface).
    Ck_Fk : tuple[jnp.ndarray, jnp.ndarray]
        Hermite and electromagnetic field coefficients.
    args : tuple
        Cached parameter tuple produced in `simulation` providing physical constants,
        grids, and helper arrays.

    Returns
    -------
    tuple[jnp.ndarray, jnp.ndarray]
        Derivatives matching the Hermite and field coefficient arrays.
    """

    return _vlasov_maxwell_rhs(Nx, Ny, Nz, Ck_Fk, args[7:], (
        lambda Ck, C, F, kx, ky, kz, k2, col, sqrts, Lx, Ly, Lz, nu, D, a, u, q, Oc, mask23: (
            Hermite_Fourier_system(Ck, C, F, kx, ky, kz, k2, col, *sqrts, Lx, Ly, Lz, nu, D, a, u, q, Oc, Nn, Nm, Np, Ns, mask23=mask23)
        ),
        lambda Ck, q, a, u: plasma_current(q, a, u, Ck, Nn, Nm, Np, Ns),
    ))


def _vlasov_maxwell_rhs(Nx, Ny, Nz, Ck_Fk, common, ops):
    (qs, nu, D, Omega_cs, alpha_s, u_s, Lx, Ly, Lz,
     kx_grid, ky_grid, kz_grid, k2_grid, nabla, col, *sqrts) = common
    Ck, Fk = Ck_Fk
    mask23 = _twothirds_mask(Ny, Nx, Nz)
    F = jnp.fft.irfftn(Fk * mask23, s=(Nz, Ny, Nx), axes=(-1, -3, -2), norm="forward")
    C = jnp.fft.irfftn(Ck * mask23, s=(Nz, Ny, Nx), axes=(-1, -3, -2), norm="forward")
    rhs_fn, current_fn = ops
    dCk_s_dt = rhs_fn(Ck, C, F, kx_grid, ky_grid, kz_grid, k2_grid, col, sqrts, Lx, Ly, Lz, nu, D, alpha_s, u_s, qs, Omega_cs, mask23)
    dBk_dt = -1j * cross_product(nabla, Fk[:3])
    dEk_dt = 1j * cross_product(nabla, Fk[3:]) - current_fn(Ck, qs, alpha_s, u_s) / Omega_cs[0]
    return dCk_s_dt, jnp.concatenate([dEk_dt, dBk_dt], axis=0)


@partial(jit, static_argnames=['Nx', 'Ny', 'Nz', 'M', 'Ns'])
def _ode_system_packed(Nx, Ny, Nz, M, Ns, t, Ck_Fk, args):
    common, shift_idx, moment_indices = args[5:-2], args[-2], args[-1]
    return _vlasov_maxwell_rhs(Nx, Ny, Nz, Ck_Fk, common, (
        lambda Ck, C, F, kx, ky, kz, k2, col, sqrts, Lx, Ly, Lz, nu, D, a, u, q, Oc, mask23: (
            _Hermite_Fourier_system_packed(
                Ck, C, F, kx, ky, kz, k2, col, *sqrts, shift_idx, Lx, Ly, Lz, nu, D, a, u, q, Oc, M, Ns, mask23=mask23)
        ),
        lambda Ck, q, a, u: _plasma_current_packed(q, a, u, Ck, moment_indices, M, Ns),
    ))

def _stepsize_controller(adaptive_time_step, tolerance, dtmin=None):
    """PID control at `tolerance` with an optional step floor `dtmin` (None: no floor), or constant steps."""
    if not adaptive_time_step:
        return ConstantStepSize()
    return PIDController(rtol=tolerance, atol=tolerance, dtmin=dtmin, force_dtmin=False)

@partial(jit, static_argnames=['Nx', 'Ny', 'Nz', 'Nn', 'Nm', 'Np', 'Ns', 'timesteps', 'solver', 'adaptive_time_step',
                                'dtmin', 'max_steps', 'throw', 'truncation', 'hypercollision'])
def simulation(input_parameters={}, Nx=33, Ny=1, Nz=1, Nn=20, Nm=1, Np=1, Ns=2,
               timesteps=200, dt=0.01, solver=Dopri8(), adaptive_time_step=True, dtmin=None, max_steps=1000000,
               throw=True, truncation='tensor', hypercollision=None):
    """
    Run a spectral Vlasov-Maxwell simulation and return the solution together with
    the parameter dictionary used to produce it.

    Parameters
    ----------
    input_parameters : dict, optional
        User-specified overrides passed to `initialize_simulation_parameters`.
    Nx, Ny, Nz : int, optional
        Number of retained Fourier modes per spatial direction.
    Nn, Nm, Np : int, optional
        Number of Hermite modes per velocity-space axis.
    Ns : int, optional
        Number of species.
    timesteps : int, optional
        Number of solution snapshots to save between `t=0` and `t_max`.
    dt : float, optional
        Initial integration step size.
    solver : diffrax.AbstractSolver, optional
        Diffrax solver instance controlling the time integration.
    dtmin : float, optional
        Smallest adaptive step. If the step would fall below it the solve stops with an
        error, instead of crawling towards `max_steps`. A collapsing step usually signals an
        under-resolved run (filamentation reaching the Hermite cutoff, or a species whose
        Hermite width is narrower than it becomes). Default `None`:
        no floor. A short physical transient may need steps far below `t_max / max_steps` and
        still finish within the budget, so no floor is inferred from them.
    max_steps : int, optional
        Step budget; exhausting it stops the solve (`RESULTS.max_steps_reached`), reported
        separately from a step below `dtmin` (`RESULTS.dt_min_reached`).
    throw : bool, optional
        Raise on integration failure; with False the failure is reported in `solver_result`,
        and only the first `num_valid_times` saved times (`valid_times`) hold a solution.
    truncation : {'tensor', 'total_degree'}, optional
        Velocity-space Hermite truncation (default ``'tensor'``).
    hypercollision : {'axis', 'total_degree'} or None, optional
        Hypercollision operator passed to `initialize_simulation_parameters`.

    Returns
    -------
    dict
        Dictionary containing the evolved coefficients (`Ck`, `Fk`), time samples,
        solver statistics, perturbation diagnostics, and all simulation parameters.
    """
    
    parameters = initialize_simulation_parameters(
        input_parameters, Nx, Ny, Nz, Nn, Nm, Np, Ns, timesteps, dt,
        truncation=truncation, hypercollision=hypercollision,
    )
    time = jnp.linspace(0, parameters["t_max"], timesteps)
    stepsize_controller = _stepsize_controller(adaptive_time_step, parameters["ode_tolerance"], dtmin)
    common_args = (
        parameters["qs"], parameters["nu"], parameters["D"],
        parameters["Omega_cs"], parameters["alpha_s"], parameters["u_s"],
        parameters["Lx"], parameters["Ly"], parameters["Lz"],
        parameters["kx_grid"], parameters["ky_grid"], parameters["kz_grid"],
        parameters["k2_grid"], parameters["nabla"], parameters["collision_matrix"],
        parameters["sqrt_n_plus"], parameters["sqrt_n_minus"],
        parameters["sqrt_m_plus"], parameters["sqrt_m_minus"],
        parameters["sqrt_p_plus"], parameters["sqrt_p_minus"],
    )
    Fk_0 = parameters["Fk_0"].reshape(6, Ny, Nx//2+1, Nz)
    if truncation == "total_degree":
        modes_per_species = total_degree_mode_count(Nn, Nm, Np)
        initial_conditions = (parameters["Ck_0"].reshape(Ns, modes_per_species, Ny, Nx//2+1, Nz), Fk_0)
        args = (Nx, Ny, Nz, modes_per_species, Ns, *common_args, parameters["shift_idx"], parameters["moment_indices"])
        ode_system_partial = partial(_ode_system_packed, Nx, Ny, Nz, modes_per_species, Ns)
    else:
        modes_per_species = Nn * Nm * Np
        initial_conditions = (parameters["Ck_0"].reshape(Ns, Np, Nm, Nn, Ny, Nx//2+1, Nz), Fk_0)
        args = (Nx, Ny, Nz, Nn, Nm, Np, Ns, *common_args)
        ode_system_partial = partial(ode_system, Nx, Ny, Nz, Nn, Nm, Np, Ns)

    sol = diffeqsolve(
        ODETerm(ode_system_partial), solver=solver,
        stepsize_controller=stepsize_controller,
        t0=0, t1=parameters["t_max"], dt0=dt,
        y0=initial_conditions, args=args, saveat=SaveAt(ts=time),
        max_steps=max_steps, progress_meter=TqdmProgressMeter(), throw=throw)

    Ck = sol.ys[0].reshape(len(sol.ts), Ns * modes_per_species, Ny, Nx//2+1, Nz)
    Fk = sol.ys[1]
    dCk = Ck.at[:, jnp.arange(Ns) * modes_per_species, 0, 0, 0].set(0)
    
    # Output results
    # Diffrax fills saves after a failed solve with inf; flag them so they are never read as data.
    valid_times = jnp.isfinite(sol.ts)
    temporary_output = {"Ck": Ck, "Fk": Fk, "time": time, "dCk": dCk, "solver_stats": sol.stats,
                        "solver_result": sol.result, "valid_times": valid_times,
                        "num_valid_times": jnp.sum(valid_times)}
    output = {**temporary_output, **parameters}
    diagnostics(output)
    return output
