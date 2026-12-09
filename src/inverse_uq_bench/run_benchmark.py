"""Reproducible CLI runner for all inverse-uq-bench benchmarks."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from inverse_uq_bench.cf_store import write_and_verify_cf_archive
from inverse_uq_bench.fem_ref import fem_convergence_study, solve_fem_2d
from inverse_uq_bench.pinn_vs_fem import train_pinn_and_compare
from inverse_uq_bench.uq_calibration import run_uq_and_bo_benchmark
from inverse_uq_bench.zernike_lm import run_zernike_inverse_benchmark


def run_all(out_dir: Path = Path("results")) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)

    conv_rows = [asdict(r) for r in fem_convergence_study((8, 16, 32, 64), kappa=1.0, reaction=2.5)]
    fine_sol = solve_fem_2d(64, kappa=1.0, reaction=2.5)
    zernike = run_zernike_inverse_benchmark(noise_std=0.015, seed=42)
    pinn = train_pinn_and_compare(
        kappa=1.0, reaction=2.5, epochs=350, onnx_out=out_dir / "pinn_surrogate.onnx"
    )
    uq = run_uq_and_bo_benchmark(seed=17, alpha=0.10)
    cf = write_and_verify_cf_archive(fine_sol.u, conv_rows, out_dir=out_dir)

    summary = {
        "fem_backend": fine_sol.backend,
        "fem_convergence": conv_rows,
        "zernike_inverse": {
            "backend": zernike.backend,
            "irradiance": zernike.irradiance,
            "visibility": zernike.visibility,
            "rmse_intensity": zernike.rmse_intensity,
            "wavefront_rms_error": zernike.wavefront_rms_error,
            "crlb_rms_bound": zernike.crlb_rms_bound,
            "iterations": zernike.iterations,
            "converged": zernike.converged,
        },
        "pinn_vs_fem": asdict(pinn),
        "uq_and_bo": asdict(uq),
        "cf_archive": asdict(cf),
    }

    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_all()
    print(json.dumps(result, indent=2))
