#!/usr/bin/env bash
#SBATCH --account=kempner_bingbin_lab
#SBATCH --partition=kempner_h100
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00

set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
seed="${SLURM_ARRAY_TASK_ID:-72}"
exec "$HOME/.conda/envs/verl/bin/python" -u graph_reward_direction.py run \
  --manifest "$1" --seed "$seed" --output "$2/seed-$seed"
