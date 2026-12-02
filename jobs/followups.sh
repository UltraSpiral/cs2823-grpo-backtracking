#!/usr/bin/env bash
#SBATCH --account=kempner_bingbin_lab
#SBATCH --partition=kempner_h100
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00


# Follow-up pipelines: reward-subset GRPO runs, or the matched backward-target SFT ablation
# followed by a GRPO pair. Not requeue-safe: it refuses to overwrite existing outputs.
#   sbatch jobs/followups.sh {subsets|targets-on|targets-off} <run dir> <archive dir> <checkpoint>
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
kind="$1"
run="$2"
archive="$3"
checkpoint="$4"
python="$HOME/.conda/envs/verl/bin/python"
test -f "$checkpoint/model.safetensors"
test ! -e "$archive"
mkdir -p "$run/logs"

stage() {
  local name="$1"
  shift
  "$python" -u "$@" 2>&1 | tee "$run/logs/$name-${SLURM_JOB_ID}.out"
}

case "$kind" in
  subsets)
    for mode in masked-success masked-failure; do
      stage "$mode" -m backtracking.pilot train "$mode" --checkpoint "$checkpoint" \
        --output "$run/$mode" --checkpoint-output "$archive/$mode/checkpoint" \
        --seed 42 --groups 12 --rollouts 48 --held-out-start 5600000 --temperature 1.7
    done
    stage eval -m backtracking.followups evaluate --starting-policy "$checkpoint" --seed-offset 500000 \
      --policy success_terms "$run/masked-success/checkpoint" \
      --policy failure_terms "$run/masked-failure/checkpoint" --output "$run/return-eval"
    stage stop -m backtracking.returns --evaluation "$run/return-eval" --output "$run/stop-diagnostic"
    ;;
  targets-on|targets-off)
    flags=()
    if test "$kind" = targets-on; then flags+=(--backward-loss); fi
    stage sft -m backtracking.pilot sft-ablation --checkpoint "$checkpoint" --output "$run/prep" \
      --archive "$archive/sft/starting_policy" "${flags[@]}"
    test -f "$run/prep/PASSED"
    bash jobs/grpo_pair.sh "$run" "$run/prep/starting_policy" "$archive/grpo" 42
    ;;
  *)
    echo "Unknown follow-up $kind" >&2
    exit 2
    ;;
esac
