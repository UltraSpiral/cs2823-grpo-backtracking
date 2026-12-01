#!/usr/bin/env bash
#SBATCH --account=kempner_bingbin_lab
#SBATCH --partition=kempner_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Usage: sbatch --array=0-N --output=<dir>/%x-%A_%a.out graph_permutation_job.sh <manifest> <output root>
# Requeue-safe: a policy with PASSED is skipped, and a partial score file is rewritten.
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
exec "$HOME/.conda/envs/verl/bin/python" -u graph_permutation_eval.py run \
  --manifest "$1" --index "$SLURM_ARRAY_TASK_ID" --output "$2"
