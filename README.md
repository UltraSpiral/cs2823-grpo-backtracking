# GRPO Strengthens a Successful Backtracking Step It Never Trains On

CS 2823R final project by Marc Walden and Shlok Dholakia.

- Paper: [paper/paper.pdf](paper/paper.pdf) (source `paper/paper.tex`)
- Poster: [paper/poster.pdf](paper/poster.pdf)
- Proposal: [docs/proposal.pdf](docs/proposal.pdf)

We train Qwen2.5-0.5B with GRPO to search a hidden graph. Recovering from a dead end takes three
steps: turn back, return to the fork, and resume into the untried branch. Before each update we
remove ("mask") every rollout that contains one of these steps and measure what the model still
learns.

## Layout

```
backtracking/   Python package; run modules from the repository root with python -m backtracking.<module>
paper/          the paper, its generated tables and figures, and the poster
runs/           saved run records: configs, evaluations, every training rollout, checks
docs/           the proposal and the experiment log of the final runs (phase9-log.md)
jobs/gpu.sh     Slurm wrapper that runs one module command on a GPU
```

Model weights are not in the repository (they are too large). Every analysis below works from
the saved run records.

## Reproduce the paper's numbers (CPU, a few minutes)

Needs Python 3.10 or newer with NumPy and Matplotlib. No GPU and no model weights.

```bash
python -m backtracking.figures_paper            # Figures 2-4, paper/paper-tables.tex, paper/figures/paper_numbers.json
python -m backtracking.p9_checks runs/runpod/p9 # replays every saved rollout against its mask; shuffle scores
python -m backtracking.tabular --self-test      # lookup-table control: gradient check and both mask effects
python -m backtracking.checks env               # simulator and masking checks
python -m backtracking.label_reading followup   # Appendix F: the replication's comparison table
```

`figures_paper` rewrites the tables and figures in `paper/`. Then build the paper with
`cd paper && tectonic paper.tex` (or `pdflatex` and `bibtex`).

## Where each result comes from

Names in the paper and the starting checkpoints they refer to (under `runs/runpod/fork-starts/`):

| Paper name | Folder |
|---|---|
| Stopper | `canonical-seed45/step-960` |
| Undecided | `p7-canonical-seed43/step-960` |
| Neutral | `neutral-seed47/step-960` |
| Undecided+quit | `patchmix3-seed43/step-128` |
| Stopper+quit (16 and 128 steps) | `patchmix3-seed45/step-16`, `step-128` |

| Result | Run records | Code |
|---|---|---|
| Stopper: unmasked, turn mask, resume mask, random drop (Figure 2, Table 1) | `runs/runpod/p9/{standard,masked,resume-masked,random-drop-resume}-startB-seed*` | `longrun` |
| Undecided and Neutral (Table 1) | `runs/runpod/p7/*-startA-seed*`, `*-startN-seed*` | `longrun` |
| Leaky turn mask (Figure 3 right, Appendix C) | `runs/runpod/p9/leak*-startB-seed*` | `leaky` |
| Give-up starting models (Appendix D) | `runs/runpod/p7/*-startD-seed*`, `runs/runpod/p9/masked-startBD*-seed*` | `fork_start patch`, `longrun` |
| Stopping less versus choosing better (Appendix B) | `runs/runpod/stopsplit/` | `stopsplit` |
| Lookup-table control (Appendix E) | `runs/tabular/` | `tabular` |
| Earlier A40 runs cited in Appendix A | `runs/runpod/exp1/` | `longrun` |
| Independent replication (Appendix F) | `runs/transfer/`, `runs/resume/`, `runs/transfer-starts/` | `starts`, `transfer`, `resume`, `label_reading` |

Each run folder holds `config.json` (the exact settings), `metrics.jsonl` (evaluations every 25
groups and all training rollouts with a flag for whether the update kept them) and a `PASSED`
marker. `docs/phase9-log.md` records the design, predictions and spend of the final runs, written
before they ran.

## Rerun an experiment (GPU)

Needs PyTorch and Hugging Face Transformers with the Qwen2.5-0.5B weights, and about 20 minutes per
run on an A100. First train a starting model, then run GRPO from it.

```bash
# starting model (960 supervised steps on the move format)
python -m backtracking.fork_start run --seed 45 --output runs/runpod/fork-starts/canonical-seed45

# GRPO, 300 groups of 48 rollouts; the arm is standard, masked (turn mask), resume-masked or random-drop-resume
python -m backtracking.longrun train resume-masked \
    --checkpoint runs/runpod/fork-starts/canonical-seed45/step-960/checkpoint \
    --seed 42 --save-checkpoint --output runs/runpod/p9/resume-masked-startB-seed42

# leaky turn mask
python -m backtracking.leaky train --leak 0.05 \
    --checkpoint runs/runpod/fork-starts/canonical-seed45/step-960/checkpoint \
    --seed 42 --output runs/runpod/p9/leak05-startB-seed42

# lookup-table control (CPU)
python -m backtracking.tabular run --task fork --depths 3 --arm resume-masked --groups 2000 \
    --output runs/tabular/fork-resume-resume-masked
```

The defaults of `longrun train` are the paper's settings (temperature 1.7, learning rate 3e-6,
evaluation every 25 groups). On a Slurm cluster, `sbatch jobs/gpu.sh longrun train ...` runs the
same command.

## Earlier work

This repository was trimmed to what the final paper uses. The exploratory experiments, the earlier
30-page report and their run records are kept under the git tag `pre-cleanup`.
