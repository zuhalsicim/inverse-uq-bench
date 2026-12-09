"""Comprehensive pytest suite for inverse-uq-bench."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hpc.sweep_worker import run_rank_shard
from inverse_uq_bench.cf_store import write_and_verify_cf_archive
from inverse_uq_bench.fem_ref import fem_convergence_study, solve_fem_2d
from inverse_uq_bench.pinn_vs_fem import train_pinn_and_compare
from inverse_uq_bench.uq_calibration import run_uq_and_bo_benchmark
from inverse_uq_bench.zernike_lm import (
    eval_zernike_basis,
    run_zernike_inverse_benchmark,
    sample_unit_disk,
)


def test_fem_convergence_rates_match_p1_theory() -> None:
    rows = fem_convergence_study((8, 16, 32, 64), kappa=1.0, reaction=2.5)
    assert len(rows) == 4
    assert 1.95 < rows[-1].l2_rate < 2.08
    assert 0.97 < rows[-1].h1_rate < 1.05
    assert rows[-1].l2_error < 1e-3


def test_cpp_and_scipy_fem_match_to_machine_tolerance() -> None:
    sol_cpp = solve_fem_2d(32, kappa=1.3, reaction=2.1, prefer_cpp=True)
    sol_py = solve_fem_2d(32, kappa=1.3, reaction=2.1, prefer_cpp=False)
    assert float(np.max(np.abs(sol_cpp.u - sol_py.u))) < 1e-11
    assert abs(sol_cpp.l2_error - sol_py.l2_error) < 1e-12


def test_zernike_lm_recovers_wavefront_near_crlb() -> None:
    res = run_zernike_inverse_benchmark(noise_std=0.01, seed=42)
    assert res.converged
    assert abs(res.irradiance - 1.2) < 1.5e-2
    assert abs(res.visibility - 0.85) < 1.5e-2
    assert res.wavefront_rms_error < 0.02
    assert res.crlb_rms_bound > 0.0


def test_zernike_basis_matches_cpp_and_python() -> None:
    x, y = sample_unit_disk(grid_n=16)
    b_cpp = eval_zernike_basis(x, y, n_modes=15, prefer_cpp=True)
    b_py = eval_zernike_basis(x, y, n_modes=15, prefer_cpp=False)
    assert float(np.max(np.abs(b_cpp - b_py))) < 1e-13


def test_pinn_trains_and_onnx_matches_pytorch(tmp_path: Path) -> None:
    onnx_file = tmp_path / "pinn.onnx"
    res = train_pinn_and_compare(kappa=1.0, reaction=2.5, epochs=180, onnx_out=onnx_file)
    assert onnx_file.exists()
    assert res.pinn_l2_error < 0.05
    assert res.onnx_max_abs_diff < 1e-5


def test_conformal_uq_recovers_coverage_and_bo_converges() -> None:
    report = run_uq_and_bo_benchmark(seed=17, alpha=0.10)
    assert report.coarse_mesh_bias_mean > 1e-3
    assert report.conformal_fine_coverage >= 0.82
    assert report.conformal_fine_coverage >= report.naive_coarse_to_fine_coverage
    assert report.bo_best_error <= 0.02


def test_cf_archive_netcdf_zarr_hdf5_and_duckdb_roundtrip(tmp_path: Path) -> None:
    sol = solve_fem_2d(16, kappa=1.0, reaction=2.5)
    rows = [
        {"grid_n": 8, "h": 0.125, "l2_error": 0.03},
        {"grid_n": 16, "h": 0.0625, "l2_error": sol.l2_error},
    ]
    rep = write_and_verify_cf_archive(sol.u, rows, out_dir=tmp_path)
    assert rep.netcdf_max_abs_diff == 0.0
    assert rep.zarr_max_abs_diff == 0.0
    assert rep.hdf5_max_abs_diff == 0.0
    assert rep.parquet_rows == 2
    assert abs(rep.duckdb_min_l2_error - sol.l2_error) < 1e-12


def test_hpc_rank_sharding_covers_all_parameter_pairs(tmp_path: Path) -> None:
    files = [run_rank_shard(rank=r, world_size=4, out_dir=tmp_path, grid_n=12) for r in range(4)]
    assert all(f.exists() for f in files)
