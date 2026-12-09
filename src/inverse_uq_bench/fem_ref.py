"""2D P1 triangular Finite Element solver matching the C++20 core to < 1e-12."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

try:
    from inverse_uq_bench import _core as _cpp_core  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - fallback when running without compiled extension
    _cpp_core = None


@dataclass(frozen=True)
class Fem2DSolution:
    grid_n: int
    h: float
    num_dofs: int
    cg_iterations: int
    cg_residual: float
    l2_error: float
    h1_seminorm_error: float
    u: np.ndarray  # shape (grid_n + 1, grid_n + 1)
    backend: str


@dataclass(frozen=True)
class FemConvergenceRow:
    grid_n: int
    h: float
    l2_error: float
    h1_seminorm_error: float
    l2_rate: float
    h1_rate: float
    cg_iterations: int


def exact_u(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def _solve_fem_2d_scipy(
    grid_n: int,
    kappa: float = 1.0,
    reaction: float = 0.0,
    tol: float = 1e-12,
    max_iter: int = 20000,
) -> Fem2DSolution:
    if grid_n < 2:
        raise ValueError("grid_n must be at least 2")
    if kappa <= 0.0 or reaction < 0.0:
        raise ValueError("kappa must be > 0 and reaction must be >= 0")

    m = grid_n - 1
    ndof = m * m
    h = 1.0 / grid_n
    area = 0.5 * h * h

    k_half = 0.5 * kappa
    ke = np.array(
        [[2.0 * k_half, -k_half, -k_half], [-k_half, k_half, 0.0], [-k_half, 0.0, k_half]],
        dtype=np.float64,
    )
    me = (reaction * area / 12.0) * np.array(
        [[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]],
        dtype=np.float64,
    )
    ae = ke + me

    ix_grid, iy_grid = np.meshgrid(np.arange(grid_n), np.arange(grid_n), indexing="xy")
    ix_flat = ix_grid.ravel()
    iy_flat = iy_grid.ravel()

    # Two right triangles per square cell: (0=right-angle vertex, 1, 2)
    tri_ix = np.concatenate(
        [
            np.stack([ix_flat, ix_flat + 1, ix_flat], axis=1),
            np.stack([ix_flat + 1, ix_flat, ix_flat + 1], axis=1),
        ],
        axis=0,
    )
    tri_iy = np.concatenate(
        [
            np.stack([iy_flat, iy_flat, iy_flat + 1], axis=1),
            np.stack([iy_flat + 1, iy_flat + 1, iy_flat], axis=1),
        ],
        axis=0,
    )

    is_int = (tri_ix > 0) & (tri_ix < grid_n) & (tri_iy > 0) & (tri_iy < grid_n)
    dofs = np.where(is_int, (tri_iy - 1) * m + (tri_ix - 1), -1)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    for a in range(3):
        for b in range(3):
            valid = (dofs[:, a] >= 0) & (dofs[:, b] >= 0)
            rows_list.append(dofs[valid, a])
            cols_list.append(dofs[valid, b])
            vals_list.append(np.full(int(np.sum(valid)), ae[a, b], dtype=np.float64))

    mat = sparse.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(ndof, ndof),
    )

    # 3-point edge midpoint quadrature for RHS load vector
    tx = tri_ix * h
    ty = tri_iy * h
    xm0, ym0 = 0.5 * (tx[:, 0] + tx[:, 1]), 0.5 * (ty[:, 0] + ty[:, 1])
    xm1, ym1 = 0.5 * (tx[:, 1] + tx[:, 2]), 0.5 * (ty[:, 1] + ty[:, 2])
    xm2, ym2 = 0.5 * (tx[:, 2] + tx[:, 0]), 0.5 * (ty[:, 2] + ty[:, 0])
    scale = 2.0 * math.pi * math.pi * kappa + reaction
    f0 = scale * exact_u(xm0, ym0)
    f1 = scale * exact_u(xm1, ym1)
    f2 = scale * exact_u(xm2, ym2)

    be = np.stack(
        [
            (area / 3.0) * (0.5 * f0 + 0.5 * f2),
            (area / 3.0) * (0.5 * f0 + 0.5 * f1),
            (area / 3.0) * (0.5 * f1 + 0.5 * f2),
        ],
        axis=1,
    )
    rhs = np.zeros(ndof, dtype=np.float64)
    for a in range(3):
        valid = dofs[:, a] >= 0
        np.add.at(rhs, dofs[valid, a], be[valid, a])

    inv_diag = 1.0 / mat.diagonal()
    precond = sparse.diags(inv_diag)
    iters = 0

    def _count(_xk: np.ndarray) -> None:
        nonlocal iters
        iters += 1

    sol, _ = cg(mat, rhs, rtol=tol, atol=0.0, maxiter=max_iter, M=precond, callback=_count)
    rel_res = float(np.linalg.norm(mat @ sol - rhs) / max(np.linalg.norm(rhs), 1e-30))

    u_full = np.zeros((grid_n + 1, grid_n + 1), dtype=np.float64)
    u_full[1:grid_n, 1:grid_n] = sol.reshape((m, m))

    # Exact L2 and H1 seminorm errors with 3-point midpoint quadrature
    u0 = u_full[tri_iy[:, 0], tri_ix[:, 0]]
    u1 = u_full[tri_iy[:, 1], tri_ix[:, 1]]
    u2 = u_full[tri_iy[:, 2], tri_ix[:, 2]]
    signs = np.concatenate([np.ones(grid_n * grid_n), -np.ones(grid_n * grid_n)])
    gxh = signs * (u1 - u0) / h
    gyh = signs * (u2 - u0) / h

    um = [0.5 * (u0 + u1), 0.5 * (u1 + u2), 0.5 * (u2 + u0)]
    xms = [xm0, xm1, xm2]
    yms = [ym0, ym1, ym2]

    l2_sq = 0.0
    h1_sq = 0.0
    for q in range(3):
        diff = um[q] - exact_u(xms[q], yms[q])
        l2_sq += float(np.sum((area / 3.0) * diff * diff))
        gx_ex = np.pi * np.cos(np.pi * xms[q]) * np.sin(np.pi * yms[q])
        gy_ex = np.pi * np.sin(np.pi * xms[q]) * np.cos(np.pi * yms[q])
        h1_sq += float(np.sum((area / 3.0) * ((gxh - gx_ex) ** 2 + (gyh - gy_ex) ** 2)))

    return Fem2DSolution(
        grid_n=grid_n,
        h=h,
        num_dofs=ndof,
        cg_iterations=iters,
        cg_residual=rel_res,
        l2_error=math.sqrt(l2_sq),
        h1_seminorm_error=math.sqrt(h1_sq),
        u=u_full,
        backend="scipy",
    )


def solve_fem_2d(
    grid_n: int,
    kappa: float = 1.0,
    reaction: float = 0.0,
    tol: float = 1e-12,
    max_iter: int = 20000,
    prefer_cpp: bool = True,
) -> Fem2DSolution:
    if prefer_cpp and _cpp_core is not None:
        res = _cpp_core.solve_fem_2d(grid_n, kappa, reaction, tol, max_iter)
        u_arr = np.asarray(res.u, dtype=np.float64).reshape((grid_n + 1, grid_n + 1))
        return Fem2DSolution(
            grid_n=int(res.grid_n),
            h=float(res.h),
            num_dofs=int(res.num_dofs),
            cg_iterations=int(res.cg_iterations),
            cg_residual=float(res.cg_residual),
            l2_error=float(res.l2_error),
            h1_seminorm_error=float(res.h1_seminorm_error),
            u=u_arr,
            backend="cpp20",
        )
    return _solve_fem_2d_scipy(grid_n, kappa, reaction, tol, max_iter)


def fem_convergence_study(
    grid_sizes: Sequence[int] = (8, 16, 32, 64),
    kappa: float = 1.0,
    reaction: float = 2.5,
    prefer_cpp: bool = True,
) -> list[FemConvergenceRow]:
    rows: list[FemConvergenceRow] = []
    for idx, n in enumerate(grid_sizes):
        sol = solve_fem_2d(int(n), kappa=kappa, reaction=reaction, prefer_cpp=prefer_cpp)
        if idx == 0:
            l2_rate = 0.0
            h1_rate = 0.0
        else:
            prev = rows[idx - 1]
            log_h = math.log(prev.h / sol.h)
            l2_rate = math.log(prev.l2_error / sol.l2_error) / log_h
            h1_rate = math.log(prev.h1_seminorm_error / sol.h1_seminorm_error) / log_h
        rows.append(
            FemConvergenceRow(
                grid_n=sol.grid_n,
                h=sol.h,
                l2_error=sol.l2_error,
                h1_seminorm_error=sol.h1_seminorm_error,
                l2_rate=l2_rate,
                h1_rate=h1_rate,
                cg_iterations=sol.cg_iterations,
            )
        )
    return rows
