"""Rank-sharded HPC parameter sweep worker (compatible with Slurm job arrays and MPI ranks)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from inverse_uq_bench.fem_ref import solve_fem_2d


def run_rank_shard(rank: int, world_size: int, out_dir: Path, grid_n: int = 32) -> Path:
    params = [(k, r) for k in (0.5, 1.0, 2.0, 3.0) for r in (0.0, 2.5, 5.0)]
    shard = [p for idx, p in enumerate(params) if idx % world_size == rank]
    rows = []
    for kappa, reaction in shard:
        sol = solve_fem_2d(grid_n, kappa=kappa, reaction=reaction)
        rows.append(
            {
                "rank": rank,
                "kappa": kappa,
                "reaction": reaction,
                "grid_n": grid_n,
                "l2_error": sol.l2_error,
                "h1_seminorm_error": sol.h1_seminorm_error,
                "cg_iterations": sol.cg_iterations,
                "backend": sol.backend,
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"shard_rank_{rank}_of_{world_size}.json"
    out_file.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="HPC rank-sharded FEM parameter sweep")
    default_rank = int(
        os.environ.get("SLURM_ARRAY_TASK_ID", os.environ.get("OMPI_COMM_WORLD_RANK", 0))
    )
    parser.add_argument("--rank", type=int, default=default_rank)
    parser.add_argument(
        "--world-size",
        type=int,
        default=int(
            os.environ.get("SLURM_ARRAY_TASK_COUNT", os.environ.get("OMPI_COMM_WORLD_SIZE", 1))
        ),
    )
    parser.add_argument("--grid-n", type=int, default=32)
    parser.add_argument("--out-dir", type=Path, default=Path("results/hpc_shards"))
    args = parser.parse_args()
    out_file = run_rank_shard(args.rank, args.world_size, args.out_dir, grid_n=args.grid_n)
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
