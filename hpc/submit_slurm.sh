#!/usr/bin/env bash
#SBATCH --job-name=inverse-uq-sweep
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/sweep_%A_%a.out

set -euo pipefail

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_PROC_BIND=true
export OMP_PLACES=cores

python -m hpc.sweep_worker \
  --rank "${SLURM_ARRAY_TASK_ID:-0}" \
  --world-size "${SLURM_ARRAY_TASK_COUNT:-4}" \
  --grid-n 64 \
  --out-dir results/hpc_shards
