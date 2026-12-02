#!/usr/bin/env bash
#SBATCH --account=kempner_bingbin_lab
#SBATCH --partition=kempner_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Run one backtracking module command on a GPU. Submit from the repository root:
#   sbatch [--array=...] [--output=runs/<study>/logs/%x-%A_%a.out] jobs/gpu.sh <module> <command> [options]
# A literal {index} in any option becomes the array task ID, for example
#   sbatch --array=0-13 jobs/gpu.sh permutation run --manifest M --index {index} --output O
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
module="$1"
shift
exec "$HOME/.conda/envs/verl/bin/python" -u -m "backtracking.$module" "${@//\{index\}/${SLURM_ARRAY_TASK_ID:-0}}"
