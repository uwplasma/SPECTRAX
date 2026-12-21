"""Simulation parameter initialization and TOML configuration loading."""

import jax.numpy as jnp
from jax import jit
from functools import partial
try: import tomllib
except ModuleNotFoundError: import tomli as tomllib
import diffrax
import inspect
from .midpoint_solver import ImplicitMidpoint
from ._hermite_basis import (
    _axis_hypercollision,
    _build_total_degree_tables,
    _validate_truncation,
    total_degree_mode_count,
)

__all__ = ["load_parameters", "initialize_simulation_parameters"]

@partial(jit, static_argnames=['Nx', 'Ny', 'Nz', 'Nn', 'Nm', 'Np', 'Ns', 'timesteps', 'truncation', 'hypercollision'])
def initialize_simulation_parameters(
    user_parameters={}, Nx=33, Ny=1, Nz=1, Nn=50, Nm=1, Np=1, Ns=2,
    timesteps=500, dt=0.01, truncation='tensor', hypercollision=None,
):
    """
    Assemble the parameter dictionary used to run a Hermite-Fourier Vlasov-Maxwell
    simulation, starting from library defaults and overriding them with user input.
    The defaults include a two-stream perturbation, precomputed spectral grids, and
    helper tables required by the RHS evaluation. Derived quantities are evaluated
    after merging with any user-provided overrides so that dependent fields remain
    consistent.

    Parameters
    ----------
    user_parameters : Mapping, optional
        Optional dictionary of parameter overrides. Any key present here replaces
        the corresponding default before derived quantities are computed.
    Nx, Ny, Nz : int, optional
        Number of Fourier modes along each spatial direction.
    Nn, Nm, Np : int, optional
        Number of Hermite modes along each velocity-space axis.
    Ns : int, optional
        Number of particle species represented in the simulation.
    timesteps : int, optional
        Number of time samples to store in the solution.
    dt : float, optional
        Initial guess for the integrator time step.
    truncation : {'tensor', 'total_degree'}, optional
        Velocity-space Hermite truncation (default ``'tensor'``).
    hypercollision : {'axis', 'total_degree'} or None, optional
        Hypercollision operator. Defaults to ``'axis'`` for ``'tensor'`` and
        ``'total_degree'`` (isotropic shell damping) for ``'total_degree'``.

    Returns
    -------
    dict
        Dictionary containing the merged parameters, derived helper arrays, and
        initial spectral coefficients such as `Ck_0` and `Fk_0`.
    """
    # Define all default parameters in a single dictionary
    default_parameters = {
        "Lx": 4 * jnp.pi,
        "Ly": 1.0,
        "Lz": 1.0,
        "mi_me": 1.0,
        "Ti_Te": 1.0,
        "qs": jnp.array([-1, -1]),
        "alpha_e": jnp.array([0.707107, 0.707107, 0.707107]),
        "alpha_s": lambda p: jnp.concatenate([
            p["alpha_e"],
            p["alpha_e"] * jnp.sqrt(p["Ti_Te"] / p["mi_me"])
        ]),
        "u_s": jnp.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0]),
        "Omega_cs": lambda p: jnp.array([1.0, 1.0 / p["mi_me"]]),
        "nu": 3.0,
        "D": 0.0,
        "t_max": 50.0,
        "nx": 1,
        "ny": 0,
        "nz": 0,
        "dn1": 0.001,
        "dn2": 0.001,
        "ode_tolerance": 1e-12,
        "vte": lambda p: p["alpha_s"][0] / jnp.sqrt(2),
        "vti": lambda p: p["vte"] * jnp.sqrt(1 / p["mi_me"]),
    }
    
    # Initialize distribution function as a two-stream instability
    dn1     = default_parameters["dn1"]
    dn2     = default_parameters["dn2"]
    alpha_e = default_parameters["alpha_e"]
    values  = (dn1 + dn2) * default_parameters["Lx"] / (4 * jnp.pi * default_parameters["nx"] * default_parameters["Omega_cs"](default_parameters)[0])
    Fk_0    = jnp.zeros((6, Ny, Nx//2+1, Nz), dtype=jnp.complex128).at[0, 0, default_parameters["nx"], 0].set(values)
    C10     = jnp.array([1 / (alpha_e[0] ** 3) + 0 * 1j,
            0 - 1j * (1 / (2 * alpha_e[0] ** 3)) * dn1
    ])
    C20     = jnp.array([1 / (alpha_e[0] ** 3) + 0 * 1j,
            0 - 1j * (1 / (2 * alpha_e[0] ** 3)) * dn2
    ])
    indices = jnp.array([0, default_parameters["nx"]])
    hc_mode = _validate_truncation(truncation, hypercollision, Nn, Nm, Np)
    modes_per_species = (
        total_degree_mode_count(Nn, Nm, Np) if truncation == 'total_degree' else Nn * Nm * Np
    )
    Ck_0    = jnp.zeros((Ns * modes_per_species, Ny, Nx//2+1, Nz), dtype=jnp.complex128)
    Ck_0    = Ck_0.at[0,  0, indices, 0].set(C10)
    if Ns >= 2:
        Ck_0    = Ck_0.at[modes_per_species, 0, indices, 0].set(C20)
    
    default_parameters.update({
        "Ck_0": Ck_0, "Fk_0": Fk_0, "Ns": Ns,
        "timesteps": timesteps, "dt": dt, 
        "Nx": Nx, "Ny": Ny, "Nz": Nz,
        "Nn": Nn, "Nm": Nm, "Np": Np,
    })

    # Merge user-provided parameters into the default dictionary
    parameters = {**default_parameters, **user_parameters}

    Lx, Ly, Lz = parameters["Lx"], parameters["Ly"], parameters["Lz"]
    
    # Compute derived parameters based on user-provided or default values
    for key, value in parameters.items():
        if callable(value):  # If the value is a lambda function, compute it
            parameters[key] = value(parameters)
        if isinstance(value, list):
            parameters[key] = jnp.array(value)

    # Real-valued fft leaves only the positive-k elements on the last axis given.
    # We choose the x-axis since this gets us the savings in 1D as well as 2D/3D.
    kx_simulation = jnp.fft.rfftfreq(Nx) * Nx * 2 * jnp.pi
    ky_simulation = jnp.fft.fftfreq(Ny) * Ny * 2 * jnp.pi
    kz_simulation = jnp.fft.fftfreq(Nz) * Nz * 2 * jnp.pi

    ky_grid, kx_grid, kz_grid = jnp.meshgrid(ky_simulation, kx_simulation, kz_simulation, indexing='ij')
    k2_grid = kx_grid**2 + ky_grid**2 + kz_grid**2
    nabla = jnp.array([kx_grid / Lx, ky_grid / Ly, kz_grid / Lz])

    def precompute_collisions(Nn, Nm, Np):
        p = jnp.arange(Np)[:, None, None]
        m = jnp.arange(Nm)[None, :, None]
        n = jnp.arange(Nn)[None, None, :]
        return _axis_hypercollision(Nn, n) + _axis_hypercollision(Nm, m) + _axis_hypercollision(Np, p)
    
    def build_coeff_tables(Nn, Nm, Np):
        p = jnp.arange(Np)[None, :, None, None, None, None, None]
        m = jnp.arange(Nm)[None, None, :, None, None, None, None]
        n = jnp.arange(Nn)[None, None, None, :, None, None, None]

        sqrt_n_plus  = jnp.sqrt(n+1)
        sqrt_n_minus = jnp.sqrt(n) 
        sqrt_m_plus  = jnp.sqrt(m+1)
        sqrt_m_minus = jnp.sqrt(m)
        sqrt_p_plus  = jnp.sqrt(p+1)
        sqrt_p_minus = jnp.sqrt(p)

        return sqrt_n_plus, sqrt_n_minus, sqrt_m_plus, sqrt_m_minus, sqrt_p_plus, sqrt_p_minus
    
    if truncation == "total_degree":
        expected_rows = Ns * modes_per_species
        if parameters["Ck_0"].shape[0] != expected_rows:
            raise ValueError(
                f"Expected packed Ck_0 with leading dimension Ns*M={expected_rows} "
                f"for truncation='total_degree', got {parameters['Ck_0'].shape[0]}. "
                "Use pack_total_degree() to pack a tensor-layout initial state."
            )
        hermite_tables = _build_total_degree_tables(Nn, Nm, Np, hc_mode)
    else:
        sn_p, sn_m, sm_p, sm_m, sp_p, sp_m = build_coeff_tables(Nn, Nm, Np)
        hermite_tables = {
            "collision_matrix": precompute_collisions(Nn, Nm, Np),
            "sqrt_n_plus": sn_p, "sqrt_n_minus": sn_m,
            "sqrt_m_plus": sm_p, "sqrt_m_minus": sm_m,
            "sqrt_p_plus": sp_p, "sqrt_p_minus": sp_m,
        }

    parameters.update({
        "kx_grid": kx_grid, "ky_grid": ky_grid, "kz_grid": kz_grid, "k2_grid": k2_grid,
        "nabla": nabla, **hermite_tables,
    })

    return parameters

def load_parameters(input_file):
    """
    Load simulation input parameters and solver configuration from a TOML file.

    Parameters
    ----------
    input_file : str or pathlib.Path
        Path to the TOML file containing simulation parameters.

    Returns
    -------
    tuple[dict, dict]
        A pair `(input_parameters, solver_parameters)` where `solver_parameters`
        includes an instantiated Diffrax solver ready for `diffeqsolve`.
    """
    parameters = tomllib.load(open(input_file, "rb"))
    input_parameters = parameters['input_parameters']
    solver_parameters = parameters['solver_parameters']

    # Whether to use adaptive time-stepping or constant dt.
    # Default is True.
    adaptive_time_step = solver_parameters.get("adaptive_time_step", True)
    solver_parameters["adaptive_time_step"] = adaptive_time_step


    def get_solver_class(name: str):
        for cls_name, cls in inspect.getmembers(diffrax, inspect.isclass):
            if issubclass(cls, diffrax.AbstractSolver) and cls is not diffrax.AbstractSolver and cls_name == name: return cls()
            elif name == "ImplicitMidpoint": return ImplicitMidpoint(rtol=input_parameters["ode_tolerance"], atol=input_parameters["ode_tolerance"])
        raise ValueError(f"Solver '{name}' is not supported. Choose from Diffrax solvers.")
    solver_parameters["solver"] = get_solver_class(solver_parameters.get("solver", "Dopri8"))
    
    return input_parameters, solver_parameters
