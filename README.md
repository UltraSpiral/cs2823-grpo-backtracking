# Masked GRPO and retreat behavior

CS 2823r project by Marc Walden and Shlok Dholakia.

- [Paper](paper/methods-results.pdf) and [original proposal](final_proposal.pdf)
- [Technical critique and point-by-point response](Project_Critique.md)
- [Archived endpoint table](runs/direction-audit/archived-endpoints.csv)
- [Seven-action audit](runs/direction-audit/results/paired.csv)
- [Paired reward replication and fixed-batch controls](runs/reward-direction/results/summary.json)

The saved results can be analyzed on CPU with Python 3.10 or newer, NumPy,
and Matplotlib. The GPU scripts require a local model checkpoint and use
the Kempner `verl` Conda environment. The GitHub copy includes saved
trajectory records and evaluation scores. Checkpoint weights are stored on
Kempner. Paths beginning with `lab-storage/` or `model-cache/` in the
published manifests refer to cluster storage and should be resolved locally
before rerunning inference or training.

## Quick checks

```bash
python graph_checks.py
python graph_stop.py --self-test
```

## Experiment setup

The GPU entry point for the original pilot is `graph_job.sh`.

The pilot uses two branches, three diamond segments per branch, two parallel
edges per segment, and a budget of 14 action attempts. A seed independently
determines the graph layout and hidden goal. All rollouts in a group share
that task. Training, format demonstrations, calibration, and held-out
evaluation use disjoint seed ranges.

The policy samples one Qwen token from A through G. A through F index
incident edges in the observation, and G is STOP. Letters for unused slots
count as invalid attempts. Backward and forward alternatives remain available
at interior return states. The teacher-forced continuation metric uses the
full vocabulary log probability of a fixed correct edge token. The metrics
also report the probability conditional on the action alphabet. The
forced-return metric accepts either parallel backward edge on a valid return.

The smoke job checks initial competence, fits a short graph-format SFT if
needed, saves the shared starting policy, and tests the standard and masked
update paths on separate smoke seeds. Both pilot arms start from that saved
policy with fresh optimizers and use the same seed and raw rollout budget.
The masked arm drops whole trajectories containing executed backward moves
before computing reward statistics. Only sampled action tokens contribute to
the clipped policy objective. The KL coefficient is zero.

Use `runs/<run-name>/logs/` for Slurm output and
`runs/<run-name>/<mode>/` for resolved configuration, metrics, trajectories,
and model artifacts. The smoke directory writes `PASSED` only after both
update paths produce a usable gradient. Pilot jobs should be submitted after
that marker exists and Slurm reports a successful smoke exit.

## Countdown initialization

The source snapshot is
`shlokdho/qwen2.5-0.5b-countdown-progdistill-sftlr1e-6@ce9860121849ab809dfed7e1f8baebf88d9afcc6`.
Its full safetensors weights, model config, and tokenizer match the
Countdown lab checkpoint
`balanced-progdistill-t1p5b-lr3e-6-kl3e-3-s0p5b-n4-sftlr1e-6-seed1/round_1600`.
The weights have SHA-256
`f2257f3a11886a2462fffe406c2c3b759cc18da38cecfbdd4f039be3db59255a`.
The Countdown scripts point to the lab's `Qwen2.5-0.5B` base checkout,
currently at `060db6499f32faf8b98477b0a26969ef7d8b9987`. The exported student
config does not record the historical base commit. Both graph runs load
the shared policy prepared from the full student checkpoint.

## Matched-grid results

`runs/matched-protocol-summary.json` contains the 18 runs at rollout
temperature 1.7. The figure, per-seed table, and masked-subset audit
regenerate from those records.

```bash
python graph_report.py
```

The exports are in `runs/paper-results/`. Effects are paired against each
run's starting checkpoint. The figure's bootstrap intervals resample
held-out graphs for a fixed trained checkpoint. The subset audit applies
the existing filters and advantage calculation to saved masked rollouts.
It measures which groups would contribute under those filters on the
recorded data.

## Follow-up analyses and draft

The unforced estimates, gradient projections, reward-subset runs, and
matched backward-target ablation are under `runs/remaining-analyses/`.
The checkpoint configs identify the source policy and graph suite for each evaluation.

Regenerate the validated follow-up summary and the manuscript table
from the project root with:

~~~bash
python graph_supplement_report.py --tex-output paper/unforced-table.tex
~~~

Compile `paper/methods-results.tex` and `paper/critical-review.tex` from the
project root so LaTeX can resolve the figure and included sections.

## Review experiments

The frozen design in `runs/review-experiments/manifest.json` records the
training graph schedule, independent rollout seeds, fresh held-out suites,
and SHA-256 hashes of the code and starting checkpoints.
The published manifests retain the original manifest hashes under
`cluster_manifest_sha256` when cluster paths have been rewritten.

The primary comparison pairs masked GRPO with standard GRPO for depth-3
exact return after forcing the canonical first backward edge. Both arms
sample the same number of episodes. The dose-matched standard arm makes an
update on the same groups as the masked arm and targets the same number of
action tokens per update. It computes advantages from the full group and
selects whole loss trajectories using only their lengths and a seeded
permutation. The ordinary standard arm provides the raw-budget comparison.
The depth-6, alternate-first-edge, and fixed-STOP results are exploratory.

A separate prompt-only block sets all failed rollouts' rewards to zero
while preserving the move cost on successful rollouts. It measures STOP,
goal success, and retreat events on the fresh depth-3 suite. The step
diagnostic snapshots weights and AdamW state in memory before and after
selected retracing updates. It saves the parameter-displacement projection,
the observed exact-return change, and the same-checkpoint success and
failure term projections.

The separate SFT block uses two additional supervised seeds. Each pair
shares prompts, target slots, and minibatches. One policy receives loss on
backward targets and the other gives those targets zero weight. Both are
evaluated before and after masked GRPO at a fixed rollout seed. The
SFT manifest records the new training graph ranges.

Regenerate the summary and per-seed table from the saved trajectories and
per-graph scores with:

```bash
python graph_confirm_report.py --manifest runs/review-experiments/manifest.json \
  --root runs/review-experiments/results
python graph_sft_repeat.py report --manifest runs/review-experiments/sft-manifest.json \
  --root runs/review-experiments/sft
```

## Seven-action retreat audit

`runs/direction-audit/archived-endpoints.csv` aligns the earlier trace
scores, return scores, and free-search counts by run. Empty fields indicate
that the source did not retain that measure.

The seven-action audit scores every action on the same depth-3 retreat
prefixes for each policy. It balances both goal placements and two
parallel-edge approach histories over the archived core layouts. In addition to
the forced-first-edge scores, it measures joint turn and return on a
scripted arrival with the first edge chosen by the policy.

Each policy comparison separates continuing, choosing a legal action
given continuation, choosing a backward edge among legal actions, and
the mix between equivalent correct edges. The exact-return decomposition
averages over all orders of substituting these components. It uses the
saved core checkpoints and checks their original exact-return scores.

```bash
python graph_direction_report.py runs/direction-audit/results
```

## Critique revisions

Rebuild the archived endpoint CSV and the manuscript tables from the
saved core summaries and frozen per-graph records:

```bash
python graph_critique_tables.py --rebuild-archive
```

The fresh reward comparison in `runs/reward-direction/` pairs original
and tied failure rewards at each rollout seed. Its manifest records the
checkpoint fingerprint, training schedule, and the new paired evaluation
layouts. The same-batch test forks the starting model on the first
qualifying all-failure and mixed groups. It archives the sampled actions,
advantages, the no-step and decay-only comparisons, and all seven
evaluation logits for each policy.

```bash
python graph_reward_direction_report.py runs/reward-direction/results \
  runs/reward-direction/manifest.json
```
