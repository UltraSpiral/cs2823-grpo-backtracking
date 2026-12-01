#!/usr/bin/env bash
#SBATCH --account=kempner_bingbin_lab
#SBATCH --partition=kempner_h100
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
if [[ "$1" == smoke ]]; then
  cohort=retrace
  extra=(--smoke)
else
  cohorts=(retrace prompt)
  cohort="${cohorts[SLURM_ARRAY_TASK_ID]}"
  extra=()
fi
exec "$HOME/.conda/envs/verl/bin/python" -u graph_direction.py \
  --cohort "$cohort" --output "$2/$cohort" "${extra[@]}"
