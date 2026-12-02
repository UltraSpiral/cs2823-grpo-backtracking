# Review of marc/elimination-experiments

2 December 2026 · Shlok

## Bottom line

The data and code on the branch hold up: every headline number in Experiment 7a reproduces exactly, and the resume mask is exact. What does not hold up yet is the claim built on them. "GRPO teaches a step it never sees" overstates a mechanism already known from negative-only reinforcement, applied to a start that already did the step 42% of the time.

Three things need fixing before 7a becomes the paper's headline:

1. The framing (Concerns 1, 4 and 5).
2. The story of how 7a was reached (Concern 2).
3. The unfinished controls (Concern 3).

This review covers commit `38e881f` (Experiment 7a, the resume mask on start A′, plus Experiments 4, 4b, 4c, 5 and 7b). It is based on `progress_update.md`, the Phase 7 log in `project_outline.md`, the code under `backtracking/`, and the raw run files under `runs/runpod/p7/` and `runs/runpod/stopsplit/`.

## What holds up

Nothing in the data or code looks wrong. Each check below was rerun from the raw files, not read off the summaries.

- **Numbers reproduce.** The values recomputed from `metrics.jsonl` match the progress note to three decimals. That covers success, success after a dead end, fork probe, active groups, end-of-run shuffle scores, and the stop split's letter part (+0.229 / +0.277 / +0.294).
- **The mask is exact.** All 43,200 sampled training attempts of the three resume-mask runs were replayed in the environment, independently of the logged flags. Kept attempts that entered both branches: 0. Kept attempts that reached the goal after a dead end: 0. Kept attempts back at the fork after the dead end: 1,441 / 876 / 1,383, every one a failure.
- **The code does what the note says.**
  - `resumed()` in `longrun.py` is exact for this graph: the branches meet only at the fork, so a forward move out of the fork is the only way into the untried branch.
  - Evaluation graphs (seeds from 7,000,000) never overlap training graphs (seed × 100,000 + group).
  - `fast.py` applies the same loss, clipping and per-move weights as the reference update.
- **Failures are reported.** Experiment 4 is logged as failing its own success criterion (1 of 3 seeds). Experiment 4c is labelled exploratory because its criterion was written after two seeds were visible. Every candidate start's metrics are kept, and audit corrections were applied to earlier log entries.

Experiment 7a, start A′ with the original prompt, last evaluation at group 300:

| Measure | Start | Resume mask (seeds 42 / 43 / 44) | Standard GRPO (seeds 42 / 43 / 44) | Random-drop (seed 42 only) |
| --- | --- | --- | --- | --- |
| Unaided success | 0.684 | 0.916 / 0.963 / 0.980 | 0.945 / 0.930 / 0.984 | 0.949 |
| Success after a dead end | 0.447 | 0.836 / 0.927 / 0.964 | 0.893 / 0.858 / 0.970 | 0.891 |
| Fork probe, P(untried branch) | 0.417 | 0.904 / 0.963 / 0.968 | 0.938 / 0.945 / 0.999 | 0.761 |
| Active groups (of 300) | – | 223 / 169 / 214 | 261 / 228 / 213 | 159 |

## Concerns, most serious first

### 1. The headline claims more than the experiment shows

The progress note asks whether GRPO can teach a step of search when no attempt containing it is in the update, and answers "yes". Four facts narrow that answer.

- **The start already did the step.** Start A′ chose the untried branch with probability 0.417, its single largest option, and recovered after 0.447 of dead ends. It was selected because it already recovered: the only one of 5 plain starts that did.
- **The prompt asks for it.** The original system prompt says "take backward edges to the fork and try the other branch". The neutral-prompt repeat (7b) is meant to answer this, but it is unfinished (Concern 3).
- **With two branches, eliminating the alternatives is the resume.** Once the searched branch, backward and STOP are pushed down, the untried branch is all that is left. The note lists this as caveat 2, but the headline ignores it.
- **The mechanism is known.** Pushing down failed continuations raises the other options in proportion to their current probability. That is negative-only reinforcement (NSR; Zhu et al., NeurIPS 2025, arXiv 2506.01347), which the branch's own literature notes quote. The lookup-table control shows it holds with no shared weights at all, which makes it a property of the softmax update, not of the model.

A claim the data support: suppressing failed continuations at the fork sharpens a resume the start already preferred, about as far as standard GRPO does. That is NSR applied to a behaviour-defined set of attempts at one state. That is still a reportable result. It is not GRPO teaching a step it never saw.

### 2. 7a was the last of several attempts, designed after the mechanism was known

The Phase 7 heading in `project_outline.md` reads "iterate to a positive result". `original_prompt.txt`, committed on the branch, tells the agent running the project not to accept a null and to change the setup until a run succeeds. The masking experiments went in this order:

| Experiment | What the mask did | Outcome |
| --- | --- | --- |
| 1 (single fork) | Turn mask on starts that already turn | Null: kept groups had no reward differences (16–26 active of 300) |
| 2–3 (tree) | Turn mask | Not interpretable: the random-drop control itself failed |
| 4 (start D) | Turn mask on an engineered give-up start | Failed its success criterion (1 of 3 seeds) |
| 4c (start R) | Same, second start | Passed, but the criterion was written after 2 seeds were visible |
| 7a (start A′) | Resume mask | Passed in 3 of 3 seeds |

7a was designed at 20:05 UTC, after the lookup-table control and Experiment 4 had shown that elimination works whenever the kept failures cover every alternative. Its starting model was the 1 of 5 plain starts that already recovered. 7b's starting model is likewise the 1 of 5 neutral candidates that passed. The criteria for each experiment were logged before its runs, which is good practice. But the whole branch is one commit with partly estimated timestamps, so that ordering rests on the log alone. The headline is the survivor of a sequence, and the paper should present the sequence.

### 3. The result is called before its controls finish

The 21:35 log entry says the result should not be called until the shuffle test, the stop split and both control arms are in. The progress note calls it anyway ("Answer: yes"). At commit time:

- **Random-drop:** 1 of 3 seeds finished. Seeds 43 and 44 stopped at groups 63 and 50.
- **7b, resume mask:** two runs at groups 61 and 49 of 300.
- **7b, standard GRPO:** planned for seed 42 only, for budget reasons.

### 4. "As well as standard GRPO" holds for the end success rate only

Mean final success is 0.953 in both arms, over 3 seeds each. The trained policies still differ:

- **First branch.** Under standard GRPO and random-drop the model commits to one first branch per graph: the majority branch takes 0.95–0.98 of attempts late in training. Under the resume mask it stays mixed, at 0.74–0.77. The note does not report this.
- **Speed.** Speed differs by seed. Standard seed 44 reaches a fork probe of 0.99 at group 150, while the mask's seed 44 is at 0.79 (chart below).
- **Random-drop.** The one finished random-drop seed matches the success rate with a much weaker fork probe (0.761 against 0.904–0.968 under the mask). So random-drop does not track the mask on the measure the claim is about.

### 5. The stop split could not have failed here

Start A′ stops in only 1.6% of attempts, so any gain is bound to land in the letter part (stop part ≤ 0.003). The split is reported as a passed check, but on this start it carries no information. The menu-shuffle scores (0.87–0.98 on return states) are the check that matters, and they pass.

### 6. Experiment 4's "the mask installs the turn" is unlearning an installed habit

Start D was the selected start among 32 give-up candidates. It got its habit from 128 supervised steps of "at the dead leaf, STOP", on top of a parent that turned back 0.995 of the time. At the dead leaf the only on-menu alternative to STOP is a backward letter, so "learned to turn" means "stopped choosing STOP". Under the mask, success after a forced turn eroded from 0.600 to 0.28–0.45, and the masked runs ended 0.13–0.17 below start D with STOP forbidden (0.748). The note says most of this in its caveats. It belongs in a limitations section, not beside the headline.

## Fork probe over training

![P(untried branch) at the fork after a dead end, by training group, one panel per GRPO seed: resume mask, standard GRPO and random-drop on start A′](fork_probe_by_seed.png)

*Source: `runs/runpod/p7/*-startA-seed*/metrics.jsonl` · evaluation every 25 groups on 128 held-out graphs · random-drop seeds 43 and 44 stopped at groups 63 and 50.*

The order of the two arms changes from seed to seed. In seed 44 standard GRPO leads through the middle of training; in seed 42 the mask does. The one finished random-drop run peaks at group 175, then falls back.

## Requests before 7a goes in the paper

1. **Finish the controls.** Random-drop seeds 43 and 44 on start A′. All of 7b with 3 seeds per arm, including standard GRPO.
2. **Reframe the claim.** Present it as negative-only reinforcement at one state, cite NSR, and drop "teaches a step it never sees". State next to the result that the start already chose the untried branch with probability 0.417.
3. **Tell the whole sequence.** Report Experiments 1, 2–3, 4, 4c and 7 in order, with the 1-in-5 start selection, so a reader can judge the search that produced the headline.
4. **Report what differs from standard GRPO.** Learning curves per seed, first-branch commitment, and the fork probe under random-drop, not only the final success rate.
5. **Run a test that could fail.** For example, a start that prefers re-entering the searched branch, or a fork with three branches, so that "the untried branch" and "not the searched branch" come apart.

## How the checks were done

All checks read the run files on the branch. No GPU was used and no training was rerun.

- **Numbers:** the first and last `eval` events of each `runs/runpod/p7/*-startA-seed*/metrics.jsonl`, the `permutation` event at group 300, and the `group` status counts.
- **Replay:** each `trajectories` event was rebuilt with `backtracking.env.task(graph_seed)`, and its letters were stepped through `Episode.step`. Resumes, both-branch entries, dead-leaf visits and returns to the fork were classified from the replayed trace. Success and the logged `resumed` flag matched in every attempt.
- **First branch:** for each training group, the share of attempts whose first move from the fork enters the group's majority branch, averaged over the first and second halves of each run.
- **Stop split:** `runs/runpod/stopsplit/resume-masked-startA-seed{42,43,44}.json`.

Minor notes:

- `original_prompt.txt` and an empty `follow_up_prompt.txt` are committed. They are worth removing before the repository is shared.
- No machine-specific paths were found in the added files.
- The branch merges into `main` without conflicts. Its `paper/final-report.tex` and `poster.tex` are the pre-Phase-7 versions.
