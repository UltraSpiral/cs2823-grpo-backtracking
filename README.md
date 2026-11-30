# Can GRPO Learn What It Never Samples?

CS 2823r final project by Marc Walden and Shlok Dholakia.

- [Methods and results draft](paper/methods-results.pdf)
- [Critical review and proposed improvements](paper/critical-review.pdf)
- [Original proposal](final_proposal.pdf)
- [Matched 18-run grid](runs/matched-protocol-summary.json), [per-seed table](runs/paper-results/per-seed-grid.csv), and [main figure](runs/paper-results/backtracking-effects.pdf)
- [Follow-up analyses](runs/remaining-analyses/combined-summary.json) and [tabular control](runs/tabular-control/results/summary.json)
- [Seed-42 Countdown evaluation](runs/countdown-pd-seed42/return-eval/summary.json) and [per-graph rollout data](runs/countdown-pd-seed42/return-eval/per_graph.jsonl)

This snapshot includes resolved experiment settings, training metrics, and
per-graph synthetic evaluation results. Model weights and optimizer state
remain in Kempner storage. Older references to those checkpoints use the
labels `lab-storage/`, `model-cache/`, or repo-relative paths. Rerunning
model training or inference requires supplying local checkpoints and
adjusting the Slurm account and environment for your cluster.

### Reproduce the reported tables

With Python 3.10 or newer and NumPy and Matplotlib installed, run these
commands from the repository root. The reporting commands use saved result
data and run on CPU without model weights.

```bash
python graph_checks.py
python graph_report.py
python graph_supplement_report.py --tex-output paper/unforced-table.tex
```

## Experiment setup

Run the deterministic simulator, group masking, and tabular control checks with
`python graph_checks.py`. The GPU entry point is `graph_job.sh`, which uses
the existing `verl` Conda environment and the Kempner H100 partition.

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
temperature 1.7. Use the existing `verl` environment to regenerate the
paper figure, per-seed table, and masked-subset audit.

```bash
"$HOME/.conda/envs/verl/bin/python" graph_report.py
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
