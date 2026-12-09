"""Noll Zernike wavefront aberration basis and Levenberg-Marquardt inverse estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

try:
    from inverse_uq_bench import _core as _cpp_core  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    _cpp_core = None


@dataclass(frozen=True)
class ZernikeInverseResult:
    coeffs: np.ndarray
    irradiance: float
    visibility: float
    rmse_intensity: float
    wavefront_rms_error: float
    crlb_rms_bound: float
    iterations: int
    converged: bool
    backend: str


def sample_unit_disk(grid_n: int = 24, radius: float = 0.96) -> tuple[np.ndarray, np.ndarray]:
    lin = np.linspace(-radius, radius, grid_n)
    xx, yy = np.meshgrid(lin, lin, indexing="xy")
    mask = xx * xx + yy * yy <= radius * radius
    return xx[mask].astype(np.float64), yy[mask].astype(np.float64)


def eval_zernike_basis(
    x: np.ndarray, y: np.ndarray, n_modes: int = 11, prefer_cpp: bool = True
) -> np.ndarray:
    if n_modes < 1 or n_modes > 15:
        raise ValueError("n_modes must be between 1 and 15")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if prefer_cpp and _cpp_core is not None:
        raw = _cpp_core.eval_zernike_basis(x.tolist(), y.tolist(), n_modes)
        return np.asarray(raw, dtype=np.float64).reshape((len(x), n_modes))

    r2 = x * x + y * y
    r4 = r2 * r2
    x2 = x * x
    y2 = y * y
    s3, s5, s6, s8, s10 = (
        math.sqrt(3.0),
        math.sqrt(5.0),
        math.sqrt(6.0),
        math.sqrt(8.0),
        math.sqrt(10.0),
    )
    cols = [
        np.ones_like(x),
        2.0 * x,
        2.0 * y,
        s3 * (2.0 * r2 - 1.0),
        s6 * (2.0 * x * y),
        s6 * (x2 - y2),
        s8 * (3.0 * r2 - 2.0) * y,
        s8 * (3.0 * r2 - 2.0) * x,
        s8 * (3.0 * x2 * y - y2 * y),
        s8 * (x2 * x - 3.0 * x * y2),
        s5 * (6.0 * r4 - 6.0 * r2 + 1.0),
        s10 * (4.0 * r2 - 3.0) * (x2 - y2),
        s10 * (4.0 * r2 - 3.0) * (2.0 * x * y),
        s10 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2),
        s10 * (4.0 * x2 * x * y - 4.0 * x * y2 * y),
    ]
    return np.stack(cols[:n_modes], axis=1)


def simulate_interferogram(
    basis: np.ndarray,
    coeffs: Sequence[float],
    phase_shifts: Sequence[float] = (0.0, 0.5 * math.pi, math.pi),
    irradiance: float = 1.2,
    visibility: float = 0.85,
) -> np.ndarray:
    phi = basis @ np.asarray(coeffs, dtype=np.float64)
    shifts = np.asarray(phase_shifts, dtype=np.float64)[:, None]
    return irradiance * (1.0 + visibility * np.cos(phi[None, :] + shifts))


def run_zernike_inverse_benchmark(
    noise_std: float = 0.015,
    seed: int = 42,
    prefer_cpp: bool = True,
) -> ZernikeInverseResult:
    x, y = sample_unit_disk(grid_n=28, radius=0.96)
    true_c = np.array([0.12, -0.28, 0.24, 0.42, -0.19, 0.31, -0.16, 0.21, -0.08, 0.11, 0.14])
    n_modes = len(true_c)
    basis = eval_zernike_basis(x, y, n_modes=n_modes, prefer_cpp=prefer_cpp)
    shifts = [0.0, 0.5 * math.pi, math.pi]
    true_irr = 1.2
    true_vis = 0.85

    clean = simulate_interferogram(basis, true_c, shifts, true_irr, true_vis)
    rng = np.random.default_rng(seed)
    measured = clean + rng.normal(0.0, noise_std, size=clean.shape)

    # Compute exact Cramer-Rao Lower Bound at true parameters (Fisher Information Matrix)
    phi_true = basis @ true_c
    jac_blocks = []
    for dk in shifts:
        ang = phi_true + dk
        dphi = -true_irr * true_vis * np.sin(ang)[:, None] * basis
        da = (1.0 + true_vis * np.cos(ang))[:, None]
        dv = (true_irr * np.cos(ang))[:, None]
        jac_blocks.append(np.hstack([dphi, da, dv]))
    jac_true = np.vstack(jac_blocks)
    cov_crlb = (noise_std**2) * np.linalg.inv(jac_true.T @ jac_true)
    crlb_rms = float(math.sqrt(np.trace(cov_crlb[:n_modes, :n_modes]) / n_modes))

    init_c = np.zeros(n_modes, dtype=np.float64)
    if prefer_cpp and _cpp_core is not None:
        fit = _cpp_core.fit_zernike_lm(
            basis.ravel().tolist(),
            len(x),
            n_modes,
            measured.ravel().tolist(),
            shifts,
            init_c.tolist(),
            1.0,
            0.7,
            80,
            1e-10,
        )
        est_c = np.asarray(fit.coeffs, dtype=np.float64)
        wf_err = float(np.sqrt(np.mean((basis @ (est_c - true_c)) ** 2)))
        return ZernikeInverseResult(
            coeffs=est_c,
            irradiance=float(fit.irradiance),
            visibility=float(fit.visibility),
            rmse_intensity=float(fit.rmse_intensity),
            wavefront_rms_error=wf_err,
            crlb_rms_bound=crlb_rms,
            iterations=int(fit.iterations),
            converged=bool(fit.converged),
            backend="cpp20",
        )

    def _residuals(theta: np.ndarray) -> np.ndarray:
        c_try = theta[:n_modes]
        a_try = max(1e-4, float(theta[n_modes]))
        v_try = min(1.0, max(1e-3, float(theta[n_modes + 1])))
        pred = simulate_interferogram(basis, c_try, shifts, a_try, v_try)
        return (pred - measured).ravel()

    def _jacobian(theta: np.ndarray) -> np.ndarray:
        c_try = theta[:n_modes]
        a_try = max(1e-4, float(theta[n_modes]))
        v_try = min(1.0, max(1e-3, float(theta[n_modes + 1])))
        phi = basis @ c_try
        blocks = []
        for dk in shifts:
            ang = phi + dk
            dphi = -a_try * v_try * np.sin(ang)[:, None] * basis
            da = (1.0 + v_try * np.cos(ang))[:, None]
            dv = (a_try * np.cos(ang))[:, None]
            blocks.append(np.hstack([dphi, da, dv]))
        return np.vstack(blocks)

    x0 = np.concatenate([init_c, [1.0, 0.7]])
    opt = least_squares(_residuals, x0, jac=_jacobian, method="lm", xtol=1e-10, ftol=1e-10)
    est_c = opt.x[:n_modes]
    wf_err = float(np.sqrt(np.mean((basis @ (est_c - true_c)) ** 2)))
    rmse_int = float(np.sqrt(np.mean(opt.fun**2)))
    return ZernikeInverseResult(
        coeffs=est_c,
        irradiance=float(opt.x[n_modes]),
        visibility=float(opt.x[n_modes + 1]),
        rmse_intensity=rmse_int,
        wavefront_rms_error=wf_err,
        crlb_rms_bound=crlb_rms,
        iterations=int(opt.nfev),
        converged=bool(opt.success),
        backend="scipy",
    )
