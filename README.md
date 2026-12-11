# Masked GRPO and retreat behavior

CS 2823r project by Shlok Dholakia and Marc Walden.

- [Paper](paper/methods-results.pdf) and [original proposal](docs/proposal.pdf)
- [Project status and plan](STATUS.md)
- [Technical critique and point-by-point response](docs/project_critique.md)
- [Mechanism critique](docs/mechanism_critique.md)
- [Archived endpoint table](runs/direction-audit/archived-endpoints.csv)
- [Seven-action audit](runs/direction-audit/results/paired.csv)
- [Paired reward replication and fixed-batch controls](runs/reward-direction/results/summary.json)

The saved results can be analyzed on CPU with Python 3.10 or newer, NumPy,
and Matplotlib. The GPU experiments require a local model checkpoint and use
the Kempner `verl` Conda environment. The GitHub copy includes saved
trajectory records and evaluation scores. Checkpoint weights are stored on
Kempner. Paths beginning with `lab-storage/` or `model-cache/` in the
published manifests refer to cluster storage and should be resolved locally
before rerunning inference or training.

## Layout

```
backtracking/   Python package; run modules from the repository root with python -m backtracking.<module>
  env.py          single-fork graphs, episodes, tasks, and group-relative advantages
  nested.py       nested-fork geometry and the matched histories
  policy.py       Qwen action policy, rollouts, format SFT, and the clipped GRPO update
  returns.py      exact forced-return trees and STOP substitution
  common.py       JSON output and file hashing
  pilot.py        core grid: SFT starts, matched SFT ablation, GRPO pilot, prompt-only scout   (GPU)
  followups.py    forced-return and free-search scoring, alignment, tabular control             (GPU)
  review.py       dose-matched and tied-failure comparisons, repeated SFT pairs, and their report
  audit.py        seven-action audit and its report
  reward.py       tied-failure reward comparison, crossed schedules, and their reports
  nested_search.py  nested-fork histories: freeze, score, report, tables
  permutation.py  menu-permutation test: freeze, check, score, report
  debiased.py     long supervised runs scored with the permutation test (letter-position phase)   (GPU)
  starts.py       label-reading starts: SFT seeds, start rule, selection                           (GPU)
  transfer.py     transfer test: standard vs masked GRPO from label-reading starts, decision rules (GPU)
  resume.py       fork probe, tied-failure reward grids, resume-recipe starts                       (GPU)
  scale.py        Qwen2.5-1.5B replication: manifests copied from 0.5B, check, pilot               (GPU)
  label_reading.py  tables and figures for Parts II and III                                      (CPU)
  paper_tables.py matched-grid summary, figure, critique and follow-up tables                    (CPU)
  letters.py      letter-position baseline                                                       (CPU)
  critique_checks.py  numbers cited in docs/mechanism_critique.md                                (CPU)
  checks.py       deterministic simulator, masking, and optimizer checks                         (CPU)
jobs/           Slurm scripts: gpu.sh runs any module command; grpo_pair.sh and followups.sh are pipelines
paper/          manuscript sources; *-tables.tex files are generated
runs/           saved manifests, configs, trajectories, scores, and summaries
docs/           proposal, critiques, and the original handoff
```

Each experiment module freezes a manifest with the SHA-256 of its code and
checkpoints before a GPU run, and its `run` command refuses to start if either
has changed. The archived manifests under `runs/` hash the flat scripts that
produced them, before the code moved into this package. To rerun one of those
jobs exactly, check out commit `a804678` and follow that commit's README.

GPU commands are submitted through `jobs/gpu.sh`, which defaults to the
`kempner_requeue` partition with `--requeue`. A literal `{index}` in any option
becomes the array task ID:

```bash
sbatch --array=0-13 --output=runs/permutation-test/logs/%x-%A_%a.out jobs/gpu.sh \
  permutation run --manifest runs/permutation-test/manifest.json --index {index} \
  --output runs/permutation-test/results
```

## Reproduce the analyses (CPU)

Every saved summary and generated table regenerates from the saved records
with the commands below, run from the repository root. They need neither a GPU
nor model weights; `paper_tables rebuild` and `checks optimizer` also need torch.

```bash
python -m backtracking.checks                     # simulator, masking, tabular, and optimizer checks
python -m backtracking.returns --self-test
python -m backtracking.paper_tables rebuild
python -m backtracking.paper_tables export --summary runs/matched-protocol-rebuilt.json
python -m backtracking.paper_tables critique --rebuild-archive
python -m backtracking.paper_tables supplement --tex-output paper/unforced-table.tex
python -m backtracking.review report --manifest runs/review-experiments/manifest.json --root runs/review-experiments/results
python -m backtracking.review sft-report --manifest runs/review-experiments/sft-manifest.json --root runs/review-experiments/sft
python -m backtracking.audit report runs/direction-audit/results
python -m backtracking.reward reward-report runs/reward-direction/results runs/reward-direction/manifest.json
python -m backtracking.reward schedule-report runs/schedule-replication/manifest.json runs/schedule-replication/results
python -m backtracking.nested_search check
python -m backtracking.nested_search report runs/nested-search/manifest.json runs/nested-search/results
python -m backtracking.nested_search tables runs/nested-search/results/summary.json paper/nested-search-tables.tex
python -m backtracking.letters
python -m backtracking.permutation report --manifest runs/permutation-test/manifest.json \
  --root runs/permutation-test/results --tex paper/permutation-tables.tex
python -m backtracking.critique_checks
```

Compile `paper/methods-results.tex` and `paper/critical-review.tex` from the
repository root with pdflatex so LaTeX can resolve the figure and included
sections.

## Experiment setup

The original pilot runs with `jobs/gpu.sh pilot train <mode> ...`; `jobs/grpo_pair.sh` runs
a standard and masked pair with its evaluations.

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

`runs/matched-protocol-summary.json` archives the 18 runs at rollout
temperature 1.7. Rebuild the core results from the training trajectories,
sampled evaluations, and exact-return trees with the project's Python
environment. These commands need neither a GPU nor model weights.

```bash
python -m backtracking.paper_tables rebuild
python -m backtracking.paper_tables export --summary runs/matched-protocol-rebuilt.json
python -m backtracking.paper_tables critique --rebuild-archive --core runs/matched-protocol-rebuilt.json
```

The rebuilt JSON preserves the checkpoint paths recorded in the evaluation
configs, including four paths that now resolve through checkpoint links.
It reproduces the historical point estimates and per-run bootstrap intervals.
Its retracing-minus-shortest-path intervals use the fixed
`CROSS_BOOTSTRAP_SEED` in the assembler. The prompt-only scout appears as
its separately archived calibration summary.

The exports are in `runs/paper-results/`. Effects are paired against each
run's starting checkpoint. The figure's bootstrap intervals resample
held-out graphs for a fixed trained checkpoint. The subset audit applies
the existing filters and advantage calculation to saved masked rollouts.
It measures which groups would contribute under those filters on the
recorded data.

Run the production optimizer checks on CPU with `python -m backtracking.checks optimizer`.
They compare the on-policy gradient against the trajectory-normalized
log-likelihood gradient and verify that changing a discarded rollout's
reward leaves the masked gradient and AdamW state unchanged. The same
change affects the standard update. The checks also cover a flat retained
all-failure group under tied rewards.

## Follow-up analyses and draft

The unforced estimates, gradient projections, reward-subset runs, and
matched backward-target ablation are under `runs/remaining-analyses/`.
The checkpoint configs identify the source policy and graph suite for each evaluation.

Regenerate the validated follow-up summary and the manuscript table
from the project root with:

```bash
python -m backtracking.paper_tables supplement --tex-output paper/unforced-table.tex
```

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
New SFT manifests name the starting-policy on-minus-off contrast as primary,
with the post-GRPO gap and difference in GRPO changes as secondary contrasts.
The archived manifest contains an inherited dose-comparison label. Its
summary can be regenerated with the command below. To rerun the historical
training, check out commit `a804678` and restore `graph_sft_repeat.py` from
`runs/review-experiments/sft/frozen-source/` there so its source hash matches
the archived manifest.

Regenerate the summary and per-seed table from the saved trajectories and
per-graph scores with:

```bash
python -m backtracking.review report --manifest runs/review-experiments/manifest.json \
  --root runs/review-experiments/results
python -m backtracking.review sft-report --manifest runs/review-experiments/sft-manifest.json \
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
python -m backtracking.audit report runs/direction-audit/results
```

## Critique revisions

Rebuild the archived endpoint CSV and the manuscript tables from the
saved core summaries and frozen per-graph records:

```bash
python -m backtracking.paper_tables critique --rebuild-archive
```

The fresh reward comparison in `runs/reward-direction/` pairs original
and tied failure rewards at each rollout seed. Its manifest records the
checkpoint fingerprint, training schedule, and the new paired evaluation
layouts. The same-batch test forks the starting model on the first
qualifying all-failure and mixed groups. It archives the sampled actions,
advantages, the no-step and decay-only comparisons, and all seven
evaluation logits for each policy.

```bash
python -m backtracking.reward reward-report runs/reward-direction/results \
  runs/reward-direction/manifest.json
```

## Independent training schedules

`runs/schedule-replication/manifest.json` freezes two new schedules with
12 layouts each. Each schedule has three layouts in each stratum formed
by the goal branch and whether the first displayed forward edge points
toward it. Rollout seeds 82 and 83 are crossed with the two schedules.
Both masked reward arms share their checkpoint, schedule, and rollout
random draws within each pair. The four pairs use the same fresh set of
128 depth-3 evaluation layouts. Each layout contributes both goal
assignments and both scripted approaches. The primary endpoint is the
matched-prefix probability of a backward move conditional on legal action.

```bash
python -m backtracking.reward schedule-report runs/schedule-replication/manifest.json \
  runs/schedule-replication/results
```

The report regenerates `summary.json` and `per-block.csv`. Graph-bootstrap
intervals describe held-out layout variability conditional on a trained
pair. Schedule means average the two rollout seeds descriptively. Slurm
job IDs and log locations are in `runs/schedule-replication/jobs.txt`.

## Nested-fork recovery evaluation

The final experiment uses the seven saved retracing checkpoints on 128
new two-fork layouts. The two scripted histories arrive at the same
inner fork with the same current observation and budget. Only the earlier
failed branch changes. The primary score measures whether the policy
changes which exit it favors with that earlier evidence. In a separate
test the policy chooses every move from the dead end, and in a third
it chooses every move from the start.

The manifest under runs/nested-search freezes the analysis, model and code
hashes, graph layouts, random draws, and the audit of which episodes were
used in the earlier GRPO updates. The smoke manifest uses distinct layouts.
Each checkpoint directory saves all seven action scores at the matched
states and the sampled action strings. The report replays those strings
in the simulator, reconstructs the outcomes, and estimates paired
uncertainty across graphs for each saved training seed.

```bash
python -m backtracking.nested_search check
python -m backtracking.nested_search report runs/nested-search/smoke.json runs/nested-search/smoke
python -m backtracking.nested_search report runs/nested-search/manifest.json runs/nested-search/results
python -m backtracking.nested_search tables runs/nested-search/results/summary.json paper/nested-search-tables.tex
```

Use the project Python environment on Kempner. The job record at
runs/nested-search/jobs.txt lists Slurm IDs and log paths. The manuscript
and the literature review build from the project root with pdflatex.

## Letter-position baseline

Menu letters name positions in each graph's edge list, so a policy can
prefer some letter positions whatever the menu says. `backtracking/letters.py`
compares the direction, first-turn, and nested-recovery measures with that
possibility, using only saved logits and action strings. It runs on CPU in
about a minute with Python 3.10+ and NumPy and never loads a model.

For each seven-action audit block (retracing and prompt-only core, reward
seeds 72-74, schedule blocks 0-3) and for the nested inner fork, it reports
each policy's average letter preference, the observed probability of the
correct letters, the letter-only prediction from that preference, and the
content residual (observed minus letter-only) with a 10,000-draw layout
bootstrap that refits the preference in each draw. For the nested search it
replays every saved continuation and compares it with a walker that sees
only the number of edges at each node, and with a second walker that also
chooses backward or forward at the policy's own rate. It also attributes the
walker's recovery gain to STOP rates versus letter frequencies with a Shapley
split. The script also reconstructs the retracing start's supervised target
pool, reads its readiness check, and summarizes the tabular control. It checks
its recomputed values against the archived summaries and fails on any mismatch.

```bash
python -m backtracking.letters
```

The script writes `runs/letter-baseline/summary.json` and the generated table
macros in `paper/letter-baseline-tables.tex`. The prose appendix is
`paper/letter-baseline-results.tex`. Repeated runs are byte-identical. The
walker numbers use 200 simulations per layout and history, with common random
numbers, so they differ slightly from the 40-run figures in
`docs/mechanism_critique.md`.

## Menu-permutation test

`backtracking/permutation.py` tests directly whether a saved policy follows menu
content or letter positions. Each state is rebuilt on a copy of its graph whose
edge list is reordered (reversed, and two seeded shuffles). This reassigns the
letters at every node and throughout the history, while the topology, node
names, goal, and executed moves stay the same; the edge numbers shown in the
menu change with the order. For each state and destination, the report fits

    p_reordered(destination) = lam * p_original(destination)
                             + (1 - lam) * p_original(letters that name it after reordering)

so `lam` near 1 means the policy follows the menu content and near 0 means it
follows letter positions. Intervals resample layouts.

The suites are the seven-action audit's post-turn states, the nested inner fork
(neutral prompt, retracing policies), and the retracing SFT construction on 128
fresh layouts (seeds 9,100,000-9,100,127), which includes the post-GOAL return
states the retracing start was trained on. The 14 core checkpoints are scored;
the reward and schedule policies were trained in memory and not saved.

```bash
python -m backtracking.permutation freeze             # CPU, writes runs/permutation-test/manifest.json
python -m backtracking.permutation check --manifest runs/permutation-test/manifest.json
sbatch --array=0-13 --output=runs/permutation-test/logs/%x-%A_%a.out jobs/gpu.sh \
  permutation run --manifest runs/permutation-test/manifest.json --index {index} \
  --output runs/permutation-test/results
python -m backtracking.permutation report --manifest runs/permutation-test/manifest.json \
  --root runs/permutation-test/results --tex paper/permutation-tables.tex
```

`check` replays every state under every order and asserts that it reaches the
same physical state. It also confirms that the estimator returns exactly 0 for a
synthetic letter-only policy and exactly 1 for a synthetic content-only policy.
`run` verifies the frozen source and checkpoint hashes, skips policies already
marked `PASSED`, and rewrites partial output after a requeue. The report
compares the rescored original order with the archived logits. Differences are
bfloat16 rounding of the logits (multiples of 0.0625), which depends on batch
padding.

## Label-reading starts, transfer test, and follow-ups (Parts II and III)

All of these use `jobs/gpu.sh` as above. Each `freeze` writes a manifest with
the code and checkpoint hashes; `run` refuses to start if either changed.

```bash
# Part II: long supervised runs with the permutation test at nine check steps
python -m backtracking.debiased freeze --output runs/debiased-start
sbatch --array=0-5 jobs/gpu.sh debiased run --manifest runs/debiased-start/manifest.json --index {index} --output runs/debiased-start/results
# Label-reading starts (six SFT seeds) and the fixed start rule
python -m backtracking.starts freeze --output runs/transfer-starts
sbatch --array=0-5 jobs/gpu.sh starts run --manifest runs/transfer-starts/manifest.json --index {index} --output runs/transfer-starts/results
python -m backtracking.starts select --manifest runs/transfer-starts/manifest.json --root runs/transfer-starts/results
python -m backtracking.label_reading sft            # paper/label-reading-tables.tex and the figure

# Part III: transfer grid (3 starts x standard/masked x 3 seeds) and its fixed decision rules
python -m backtracking.transfer freeze --output runs/transfer
sbatch --array=0-17 jobs/gpu.sh transfer run --manifest runs/transfer/manifest.json --index {index} --output runs/transfer/results
python -m backtracking.transfer report --manifest runs/transfer/manifest.json --root runs/transfer/results
python -m backtracking.label_reading transfer       # paper/transfer-tables.tex and the curves
python -m backtracking.label_reading outcomes       # what the training rollouts did (post hoc)

# Follow-ups: fork probe, tied-failure reward, resume-recipe starts
python -m backtracking.resume probe --checkpoint LABEL=PATH --output runs/resume/probe-validation
python -m backtracking.resume freeze-grid --name old-tied --starts runs/transfer-starts/results/starts.json --reward tied
python -m backtracking.resume freeze-starts         # resume recipe; run-starts, select-starts
python -m backtracking.resume freeze-grid --name new-starts --starts runs/resume/starts/starts.json --reward original --reward tied
sbatch --array=0-N jobs/gpu.sh resume run-grid --manifest M --index {index} --output OUT
python -m backtracking.resume report-grid --manifest M --root OUT
python -m backtracking.label_reading reward-replay  # original vs tied reward on the logged groups
python -m backtracking.label_reading followup       # paper/followup-tables.tex: every start x reward
python -m backtracking.robustness                   # paper/robustness-tables.tex: updates per run and seed-level verdicts (post hoc)
```

## Qwen2.5-1.5B replication

`backtracking/scale.py` copies each 0.5B manifest and replaces only the model,
SFT seeds, starts, tasks, archive, and code hashes; `check` asserts that every
other key is identical. Jobs request 80 GB GPUs (`--constraint="h100|h200"`).
Progress is tracked in [STATUS.md](STATUS.md).

```bash
python -m backtracking.scale pilot --output runs/scale/pilot     # GPU: memory and timing, 0.5B vs 1.5B
python -m backtracking.scale freeze-starts && python -m backtracking.scale check --manifest runs/scale/starts-full.json
sbatch --constraint="h100|h200" --time=03:00:00 --array=0-11 jobs/gpu.sh starts run \
  --manifest runs/scale/starts-full.json --index {index} --output runs/scale/starts
python -m backtracking.starts select --manifest runs/scale/starts-full.json --root runs/scale/starts
python -m backtracking.scale freeze-grid && python -m backtracking.scale check --manifest runs/scale/grid-full.json
sbatch --constraint="h100|h200" --time=04:00:00 --array=0-35 jobs/gpu.sh resume run-grid \
  --manifest runs/scale/grid-full.json --index {index} --output runs/scale/grid
python -m backtracking.resume report-grid --manifest runs/scale/grid-full.json --root runs/scale/grid
```

