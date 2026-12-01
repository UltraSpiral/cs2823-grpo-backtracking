#!/usr/bin/env bash
#SBATCH --account=kempner_bingbin_lab
#SBATCH --partition=kempner_h100
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00

set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
manifest="$1"
run="$2"
index="${SLURM_ARRAY_TASK_ID}"
exec "$HOME/.conda/envs/verl/bin/python" -u graph_sft_repeat.py run \
  --manifest "$manifest" --index "$index" --output "$run/replicate-$index"
