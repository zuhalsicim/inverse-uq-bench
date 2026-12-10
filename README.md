# inverse-uq-bench

[![CI](https://github.com/zuhalsicim/inverse-uq-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/inverse-uq-bench/actions/workflows/ci.yml)

When neural surrogates and physics-informed neural networks (PINNs) replace numerical PDE solvers inside inverse design or active optimization loops, coarse-mesh discretization bias silently breaks naive uncertainty intervals.

This repository measures that failure mode end to end across five coupled modules:

1. **C++20 + OpenMP + GoogleTest + `nanobind` core (`cpp/`):**
   - 2D P1 triangular Finite Element Method (FEM) solver for $-\nabla \cdot (\kappa \nabla u) + c u = f$ on $[0, 1]^2$ with CSR sparse assembly and Jacobi-preconditioned Conjugate Gradient.
   - Orthonormal Noll Zernike wavefront basis ($Z_1 \dots Z_{15}$) and analytical-Jacobian Levenberg-Marquardt nonlinear least-squares interferogram inversion.
   - Verified numerically equivalent against the pure-Python SciPy sparse reference (`< 1e-11` max nodal difference in CI).
2. **PINN vs. FEM & ONNX parity (`src/inverse_uq_bench/pinn_vs_fem.py`):**
   - Hard-Dirichlet PyTorch PINN compared directly against P1 FEM $L^2$ error, exported to ONNX and checked in `onnxruntime`.
3. **Uncertainty Quantification & Bayesian Optimization (`src/inverse_uq_bench/uq_calibration.py`):**
   - 5-member PyTorch Deep Ensemble trained on coarse FEM ($n = 6$) and evaluated on fine FEM ($n = 32$), compared with finite-sample Split Conformal Prediction and a `scikit-learn` Matern-5/2 Gaussian Process, plus Expected-Improvement Bayesian Optimization vs. random search.
4. **CF-1.8 Scientific Data Archive & Ledger (`src/inverse_uq_bench/cf_store.py`):**
   - Bit-exact float64 round-trip checks across `xarray`, `NetCDF4`, `Zarr`, and `HDF5`, paired with a `PyArrow`/`Parquet` + `DuckDB` evaluation ledger.
5. **HPC / Slurm Parameter Sweep (`hpc/`):**
   - Rank-sharded sweep worker (`SLURM_ARRAY_TASK_ID` / `OMPI_COMM_WORLD_RANK`) with a ready Slurm submission script (`hpc/submit_slurm.sh`).

---

## Measured Results (`results/benchmark_summary.json`)

### 1. 2D P1 FEM Mesh Convergence ($\kappa = 1.0$, $c = 2.5$)

| Mesh ($n \times n$) | $h$ | $L^2$ Error | Observed $L^2$ Order | $H^1$ Seminorm Error | Observed $H^1$ Order | CG Iterations |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.125000 | `2.087e-2` | - | `4.320e-1` | - | 15 |
| 16 | 0.062500 | `5.277e-3` | `1.984` | `2.176e-1` | `0.990` | 36 |
| 32 | 0.031250 | `1.323e-3` | `1.996` | `1.090e-1` | `0.997` | 72 |
| 64 | 0.015625 | `3.310e-4` | `1.999` | `5.451e-2` | `0.999` | 139 |

### 2. Coarse-to-Fine Mesh Discretization Bias vs. Conformal & GP Calibration (Nominal 90%)

| Method | Target Evaluation Grid | Empirical Coverage | Mean Interval Width |
| :--- | :--- | ---: | ---: |
| Deep Ensemble (5 MLPs, naive) | Coarse FEM ($n = 6$, ID) | `76.7%` | `0.0169` |
| Deep Ensemble (5 MLPs, naive) | Fine FEM ($n = 32$, shifted) | **`8.3%`** | `0.0169` |
| Split Conformal Recalibration | Fine FEM ($n = 32$) | **`96.7%`** | `0.1018` |
| Gaussian Process (`scikit-learn` Matern-5/2) | Fine FEM ($n = 32$) | **`90.0%`** | calibrated |

- Mean coarse-to-fine discretization bias: `0.0150` (nearly equal to the entire naive ensemble interval width `0.0169`, which explains the drop from `76.7%` to `8.3%` coverage).
- **Expected-Improvement Bayesian Optimization (24 FEM evaluations):** best target error `0.00206` vs. `0.00665` for uniform random search (`3.2x` tighter error at the same solver budget).

### 3. Optical Wavefront Inversion, PINN/ONNX Parity & CF-1.8 Round-Trip

- **Zernike Levenberg-Marquardt (11 modes + irradiance + visibility, $\sigma = 0.015$):** converged in `7` iterations, intensity RMSE `0.01497`, wavefront RMS error `0.00198` rad (Cramer-Rao lower bound `0.000619` rad).
- **PyTorch PINN vs. FEM & ONNX Runtime:** PINN $L^2$ error `0.00164` (vs. FEM-32 `0.00132` and FEM-64 `0.000331`); `onnxruntime` max absolute difference `2.98e-7`.
- **CF-1.8 Archive (`NetCDF4`, `Zarr`, `HDF5`) + `Parquet` / `DuckDB`:** `0.0` max absolute float64 round-trip error across all three array formats.

---

## Reproducing Locally

### C++20 Core, GoogleTest & `nanobind`
```bash
cmake -S . -B build -G Ninja -DINVERSE_UQ_BUILD_TESTS=ON -DINVERSE_UQ_BUILD_PYTHON=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Python Suite & Benchmark
```bash
pip install -e ".[dev]"
ruff check src tests hpc
pytest -v
python -m inverse_uq_bench.run_benchmark
```

### License
Apache-2.0.
