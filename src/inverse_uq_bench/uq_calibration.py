"""Uncertainty quantification (Deep Ensemble, Split Conformal, GP) and Bayesian Optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler
from torch import nn

from inverse_uq_bench.fem_ref import solve_fem_2d


@dataclass(frozen=True)
class UqCalibrationReport:
    nominal_coverage: float
    naive_id_coverage: float
    naive_coarse_to_fine_coverage: float
    conformal_fine_coverage: float
    gp_fine_coverage: float
    naive_mean_width: float
    conformal_mean_width: float
    coarse_mesh_bias_mean: float
    bo_best_error: float
    random_best_error: float
    bo_evaluations: int


def _fem_peak_amplitude(kappa: float, reaction: float, grid_n: int) -> float:
    """Midpoint solution u(0.5, 0.5) of the 2D FEM discretization (exact = 1.0)."""
    sol = solve_fem_2d(grid_n, kappa=kappa, reaction=reaction)
    mid = grid_n // 2
    # Return physical energy-scaled observable: midpoint value / (1 + 0.05 * reaction / kappa)
    return float(sol.u[mid, mid] / (1.0 + 0.05 * reaction / kappa))


class _SmallMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_deep_ensemble(
    x_train: np.ndarray, y_train: np.ndarray, n_members: int = 5, epochs: int = 220, seed: int = 11
) -> tuple[list[_SmallMlp], StandardScaler]:
    scaler = StandardScaler()
    xs = scaler.fit_transform(x_train).astype(np.float32)
    xt = torch.from_numpy(xs)
    yt = torch.from_numpy(y_train.astype(np.float32)[:, None])

    models: list[_SmallMlp] = []
    for m in range(n_members):
        torch.manual_seed(seed + 101 * m)
        model = _SmallMlp()
        opt = torch.optim.Adam(model.parameters(), lr=1.5e-2)
        for _ in range(epochs):
            pred = model(xt)
            loss = torch.mean((pred - yt) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        models.append(model)
    return models, scaler


def _ensemble_predict(
    models: list[_SmallMlp], scaler: StandardScaler, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    xs = torch.from_numpy(scaler.transform(x).astype(np.float32))
    preds = []
    with torch.no_grad():
        for model in models:
            preds.append(model(xs).numpy().ravel())
    arr = np.stack(preds, axis=0)
    return np.mean(arr, axis=0), np.std(arr, axis=0) + 1e-6


def _run_bayesian_optimization(
    target_value: float = 0.88, n_init: int = 6, n_steps: int = 18, seed: int = 19
) -> tuple[float, float, int]:
    """Expected-Improvement GP Bayesian optimization vs random search on FEM inverse design."""
    rng = np.random.default_rng(seed)

    def objective(theta: np.ndarray) -> float:
        kappa = float(theta[0])
        reaction = float(theta[1])
        val = _fem_peak_amplitude(kappa, reaction, grid_n=24)
        return abs(val - target_value)

    # Candidate grid for fast deterministic EI maximization
    k_grid = np.linspace(0.5, 3.0, 26)
    r_grid = np.linspace(0.0, 6.0, 26)
    kk, rr = np.meshgrid(k_grid, r_grid, indexing="xy")
    pool = np.stack([kk.ravel(), rr.ravel()], axis=1)

    init_idx = rng.choice(len(pool), size=n_init, replace=False)
    x_obs = pool[init_idx].copy()
    y_obs = np.array([objective(pt) for pt in x_obs], dtype=np.float64)

    for _ in range(n_steps):
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_obs)
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5, length_scale=1.0) + WhiteKernel(
            noise_level=1e-6, noise_level_bounds=(1e-9, 1e-1)
        )
        gp = GaussianProcessRegressor(kernel=kernel, random_state=seed, normalize_y=True)
        gp.fit(x_scaled, y_obs)

        mu, sigma = gp.predict(scaler.transform(pool), return_std=True)
        sigma = np.maximum(sigma, 1e-9)
        best_y = float(np.min(y_obs))
        imp = best_y - mu - 1e-4
        z = imp / sigma
        ei = imp * norm.cdf(z) + sigma * norm.pdf(z)

        # Avoid re-evaluating already observed points
        for pt in x_obs:
            dists = np.linalg.norm(pool - pt, axis=1)
            ei[dists < 1e-9] = -1.0

        next_pt = pool[int(np.argmax(ei))]
        x_obs = np.vstack([x_obs, next_pt])
        y_obs = np.append(y_obs, objective(next_pt))

    total_evals = n_init + n_steps
    rand_idx = rng.choice(len(pool), size=total_evals, replace=False)
    rand_best = float(np.min([objective(pool[i]) for i in rand_idx]))
    bo_best = float(np.min(y_obs))
    return bo_best, rand_best, total_evals


def run_uq_and_bo_benchmark(seed: int = 17, alpha: float = 0.10) -> UqCalibrationReport:
    """
    Demonstrates quantitatively how training a surrogate on coarse FEM (n=6) and evaluating on
    fine FEM (n=32) causes naive deep-ensemble 90% intervals to under-cover due to discretization
    bias, and how split conformal recalibration + GP restore valid coverage.
    """
    rng = np.random.default_rng(seed)

    def sample_params(n: int) -> np.ndarray:
        kappas = rng.uniform(0.5, 3.0, size=n)
        reactions = rng.uniform(0.0, 6.0, size=n)
        return np.stack([kappas, reactions], axis=1)

    x_train = sample_params(48)
    x_cal = sample_params(40)
    x_test = sample_params(60)

    y_train_coarse = np.array(
        [_fem_peak_amplitude(float(k), float(r), grid_n=6) for k, r in x_train]
    )
    y_test_coarse = np.array(
        [_fem_peak_amplitude(float(k), float(r), grid_n=6) for k, r in x_test]
    )
    y_cal_fine = np.array(
        [_fem_peak_amplitude(float(k), float(r), grid_n=32) for k, r in x_cal]
    )
    y_test_fine = np.array(
        [_fem_peak_amplitude(float(k), float(r), grid_n=32) for k, r in x_test]
    )

    coarse_bias = float(np.mean(np.abs(y_test_coarse - y_test_fine)))

    models, scaler = _train_deep_ensemble(x_train, y_train_coarse, n_members=5, seed=seed)
    mu_test, std_test = _ensemble_predict(models, scaler, x_test)
    z_nom = float(norm.ppf(1.0 - alpha / 2.0))

    naive_lo = mu_test - z_nom * std_test
    naive_hi = mu_test + z_nom * std_test
    naive_id_cov = float(np.mean((y_test_coarse >= naive_lo) & (y_test_coarse <= naive_hi)))
    naive_c2f_cov = float(np.mean((y_test_fine >= naive_lo) & (y_test_fine <= naive_hi)))
    naive_width = float(np.mean(naive_hi - naive_lo))

    # Split conformal calibration on fine-FEM calibration set (finite-sample guarantee)
    mu_cal, std_cal = _ensemble_predict(models, scaler, x_cal)
    scores = np.abs(y_cal_fine - mu_cal) / std_cal
    n_cal = len(scores)
    q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_hat = float(np.quantile(scores, q_level, method="higher"))

    conf_lo = mu_test - q_hat * std_test
    conf_hi = mu_test + q_hat * std_test
    conf_cov = float(np.mean((y_test_fine >= conf_lo) & (y_test_fine <= conf_hi)))
    conf_width = float(np.mean(conf_hi - conf_lo))

    # Gaussian Process trained directly on fine calibration points for comparison
    gp_scaler = StandardScaler()
    kernel = ConstantKernel(1.0) * Matern(nu=2.5, length_scale=1.0) + WhiteKernel(
        noise_level=1e-6, noise_level_bounds=(1e-10, 1e-1)
    )
    gp = GaussianProcessRegressor(kernel=kernel, random_state=seed, normalize_y=True)
    gp.fit(gp_scaler.fit_transform(x_cal), y_cal_fine)
    gp_mu, gp_std = gp.predict(gp_scaler.transform(x_test), return_std=True)
    gp_cov = float(
        np.mean((y_test_fine >= gp_mu - z_nom * gp_std) & (y_test_fine <= gp_mu + z_nom * gp_std))
    )

    bo_best, rand_best, bo_evals = _run_bayesian_optimization(seed=seed + 2)

    return UqCalibrationReport(
        nominal_coverage=1.0 - alpha,
        naive_id_coverage=naive_id_cov,
        naive_coarse_to_fine_coverage=naive_c2f_cov,
        conformal_fine_coverage=conf_cov,
        gp_fine_coverage=gp_cov,
        naive_mean_width=naive_width,
        conformal_mean_width=conf_width,
        coarse_mesh_bias_mean=coarse_bias,
        bo_best_error=bo_best,
        random_best_error=rand_best,
        bo_evaluations=bo_evals,
    )
