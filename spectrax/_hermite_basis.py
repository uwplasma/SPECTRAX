"""Packed total-degree Hermite basis tables and packing helpers.

A total-degree Hermite basis retains all triples ``(p, m, n)`` satisfying
``p + m + n <= max(Nn, Nm, Np) - 1`` on the active velocity axes instead of the
full tensor cube ``Nn * Nm * Np``. For isotropic 3V runs with
``Nn = Nm = Np = N + 1`` this reduces the per-species mode count from
``(N + 1)**3`` to ``(N + 1) * (N + 2) * (N + 3) // 6``. For isotropic thermal
scales ``alpha_s`` and drifts parallel to ``B`` (``u x B = 0``), the subspace
is closed under velocity-space rotations and the ``v x B`` Lorentz operator.
"""

from __future__ import annotations

import jax.numpy as jnp

__all__ = [
    "total_degree_mode_count",
    "pack_total_degree",
    "unpack_total_degree",
]

# Fixed 15-shift ordering shared between table construction and the packed RHS.
_SHIFTS = (
    (0, 0, 1),
    (0, 0, -1),
    (0, 1, 0),
    (0, -1, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (-1, -1, 0),
    (1, -1, 0),
    (-1, 1, 0),
    (-1, 0, -1),
    (-1, 0, 1),
    (1, 0, -1),
    (0, -1, -1),
    (0, 1, -1),
    (0, -1, 1),
)

_SHIFT_SLOT = {shift: i for i, shift in enumerate(_SHIFTS)}

_MOMENT_TRIPLES = (
    (0, 0, 1),  # C100
    (0, 1, 0),  # C010
    (1, 0, 0),  # C001
    (0, 0, 2),  # C200
    (0, 2, 0),  # C020
    (2, 0, 0),  # C002
)


def _validate_truncation(
    truncation: str,
    hypercollision: str | None,
    Nn: int,
    Nm: int,
    Np: int,
) -> str:
    """Validate truncation/hypercollision options and return the resolved hypercollision mode."""
    if truncation not in ("tensor", "total_degree"):
        raise ValueError(f"Unknown truncation {truncation!r}; expected 'tensor' or 'total_degree'.")
    if truncation == "tensor":
        resolved = "axis" if hypercollision is None else hypercollision
        if resolved != "axis":
            raise ValueError(
                f"hypercollision={resolved!r} is not supported with truncation='tensor'; expected 'axis'."
            )
        return resolved

    _total_degree_modes(Nn, Nm, Np)
    resolved = "total_degree" if hypercollision is None else hypercollision
    if resolved not in ("total_degree", "axis"):
        raise ValueError(f"Unknown hypercollision {resolved!r}; expected 'total_degree' or 'axis'.")
    return resolved


def _total_degree_modes(Nn: int, Nm: int, Np: int) -> tuple[tuple[tuple[int, int, int], ...], int]:
    """Validate active velocity orders and return ordered ``(p, m, n)`` triples and ``N_max``."""
    if Nn < 1 or Nm < 1 or Np < 1:
        raise ValueError(f"Hermite orders must be positive, got (Nn={Nn}, Nm={Nm}, Np={Np}).")
    if len({d for d in (Nn, Nm, Np) if d > 1}) > 1:
        raise ValueError(
            "truncation='total_degree' requires all active Hermite axes (order > 1) to have the "
            f"same order, got (Nn={Nn}, Nm={Nm}, Np={Np})."
        )
    n_max = max(Nn, Nm, Np) - 1
    modes = tuple(
        (p, m, n)
        for p in range(Np)
        for m in range(Nm)
        for n in range(Nn)
        if p + m + n <= n_max
    )
    return modes, n_max


def total_degree_mode_count(Nn: int, Nm: int, Np: int) -> int:
    """Return the per-species Hermite mode count for ``truncation='total_degree'``."""
    modes, _ = _total_degree_modes(Nn, Nm, Np)
    return len(modes)


def _axis_hypercollision(order: int, idx: jnp.ndarray) -> jnp.ndarray:
    term = idx * (idx - 1) * (idx - 2)
    denom = (order - 1) * (order - 2) * (order - 3)
    return jnp.where(order > 3, term / denom, 0.0)


def _build_total_degree_tables(Nn: int, Nm: int, Np: int, hypercollision: str) -> dict:
    """Precompute static gather indices, ladder coefficients, and hypercollision weights."""
    modes, n_max = _total_degree_modes(Nn, Nm, Np)
    M = len(modes)
    mode_to_idx = {mode: i for i, mode in enumerate(modes)}

    shift_idx = tuple(
        jnp.array(
            [mode_to_idx.get((p + dp, m + dm, n + dn), M) for (p, m, n) in modes],
            dtype=jnp.int32,
        )
        for (dp, dm, dn) in _SHIFTS
    )

    modes_arr = jnp.array(modes, dtype=jnp.int32)
    p = modes_arr[:, 0].astype(jnp.float64)
    m = modes_arr[:, 1].astype(jnp.float64)
    n = modes_arr[:, 2].astype(jnp.float64)

    if hypercollision == "total_degree":
        collision_matrix = _axis_hypercollision(n_max + 1, p + m + n)
    else:
        collision_matrix = (
            _axis_hypercollision(Nn, n)
            + _axis_hypercollision(Nm, m)
            + _axis_hypercollision(Np, p)
        )

    moment_indices = jnp.array(
        [mode_to_idx.get(triple, M) for triple in _MOMENT_TRIPLES],
        dtype=jnp.int32,
    )

    def _bcast(arr: jnp.ndarray) -> jnp.ndarray:
        return arr[None, :, None, None, None]

    return {
        "hermite_modes": modes_arr,
        "shift_idx": shift_idx,
        "moment_indices": moment_indices,
        "collision_matrix": collision_matrix,
        "sqrt_n_plus": _bcast(jnp.sqrt(n + 1.0)),
        "sqrt_n_minus": _bcast(jnp.sqrt(n)),
        "sqrt_m_plus": _bcast(jnp.sqrt(m + 1.0)),
        "sqrt_m_minus": _bcast(jnp.sqrt(m)),
        "sqrt_p_plus": _bcast(jnp.sqrt(p + 1.0)),
        "sqrt_p_minus": _bcast(jnp.sqrt(p)),
    }


def _flat_tensor_indices(Nn: int, Nm: int, Np: int) -> jnp.ndarray:
    modes, _ = _total_degree_modes(Nn, Nm, Np)
    return jnp.array([p * Nm * Nn + m * Nn + n for (p, m, n) in modes], dtype=jnp.int32)


def pack_total_degree(Ck: jnp.ndarray, Nn: int, Nm: int, Np: int, Ns: int) -> jnp.ndarray:
    """Pack tensor-layout ``Ck`` ``(..., Ns*Np*Nm*Nn, Ny, Nx//2+1, Nz)`` to total-degree layout."""
    Ck = jnp.asarray(Ck)
    H = Nn * Nm * Np
    if Ck.ndim < 4 or Ck.shape[-4] != Ns * H:
        raise ValueError(f"Expected Ck with shape (..., {Ns * H}, Ny, Nx//2+1, Nz), got {Ck.shape}.")
    idx = _flat_tensor_indices(Nn, Nm, Np)
    lead, spatial = Ck.shape[:-4], Ck.shape[-3:]
    packed = Ck.reshape(*lead, Ns, H, *spatial)[..., idx, :, :, :]
    return packed.reshape(*lead, Ns * int(idx.size), *spatial)


def unpack_total_degree(Ck: jnp.ndarray, Nn: int, Nm: int, Np: int, Ns: int) -> jnp.ndarray:
    """Unpack total-degree ``Ck`` ``(..., Ns*M, Ny, Nx//2+1, Nz)`` into zero-filled tensor layout."""
    Ck = jnp.asarray(Ck)
    idx = _flat_tensor_indices(Nn, Nm, Np)
    M = int(idx.size)
    if Ck.ndim < 4 or Ck.shape[-4] != Ns * M:
        raise ValueError(f"Expected packed Ck with shape (..., {Ns * M}, Ny, Nx//2+1, Nz), got {Ck.shape}.")
    H = Nn * Nm * Np
    lead, spatial = Ck.shape[:-4], Ck.shape[-3:]
    out = jnp.zeros((*lead, Ns, H, *spatial), dtype=Ck.dtype)
    out = out.at[..., idx, :, :, :].set(Ck.reshape(*lead, Ns, M, *spatial))
    return out.reshape(*lead, Ns * H, *spatial)
