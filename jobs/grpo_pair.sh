#!/usr/bin/env bash
#SBATCH --account=kempner_bingbin_lab
#SBATCH --partition=kempner_h100
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00


# Standard and masked GRPO from one starting policy, then forced-return scoring and the STOP
# diagnostic. Not requeue-safe: it refuses to overwrite existing outputs.
#   sbatch jobs/grpo_pair.sh <run dir> <starting policy> <checkpoint dir> <seed>
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

run="$1"
starting_policy="$2"
checkpoint_dir="$3"
seed="$4"
python="$HOME/.conda/envs/verl/bin/python"
test -f "$starting_policy/model.safetensors"
test ! -e "$run/standard"
test ! -e "$run/masked"
test ! -e "$checkpoint_dir"
test -d "$(dirname "$checkpoint_dir")"
mkdir -p "$run/logs"

run_stage() {
  local stage="$1"
  shift
  "$python" -u "$@" 2>&1 | tee "$run/logs/$stage-${SLURM_JOB_ID}.out"
}

for mode in standard masked; do
  run_stage "$mode" -m backtracking.pilot train "$mode" --checkpoint "$starting_policy" \
    --output "$run/$mode" --checkpoint-output "$checkpoint_dir/$mode/checkpoint" \
    --seed "$seed" --groups 12 --rollouts 48 --held-out-start 5600000 --temperature 1.7
done
run_stage eval -m backtracking.followups evaluate --pilot "$run" --starting-policy "$starting_policy" \
  --output "$run/return-eval" --seed-offset 500000
run_stage stop -m backtracking.returns --evaluation "$run/return-eval" --output "$run/stop-diagnostic"
