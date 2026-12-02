# Progress update (Marc's side), 2 December 2026

Written for Shlok. It covers everything done on this machine since the last pull (commit `200c9d1`). Nothing here was merged with the 17 commits that are on `origin/main` since then; this work is pushed on its own branch so you can merge it as you see fit.

Status when this was written (about 22:45 UTC): the main experiment (7a) is finished except two control seeds; its repeat with a neutral prompt (7b) is training and should finish around 00:15 UTC. The paper and poster in `paper/` are still the **older** versions (before the experiments of section 4 below). The rewrite around the new result is in progress.

The dated lab log with every design decision, criterion and result is `project_outline.md` (Phase 7 section at the end). If this file and the log disagree, the log is right.

---

## 1. The one-paragraph summary

**Question.** When GRPO improves Qwen2.5-0.5B at hidden-graph search, can it teach a step of the search strategy when no attempt containing that step is ever in the update?

**Answer: yes.** We remove from every GRPO update each attempt that contains a *resume* (back at the fork after a dead end, enter the branch not yet tried), successful or not. The update therefore never sees a recovery. The resume is learned anyway, and as well as under standard GRPO:

| Start A', original prompt, 300 groups | Start | Resume mask (seeds 42 / 43 / 44) | Standard GRPO (42 / 43 / 44) |
|---|---|---|---|
| P(untried branch) at the fork after a return | 0.417 | 0.904 / 0.963 / 0.968 | 0.938 / 0.945 / about 1.00 |
| Success after reaching a dead end | 0.447 | 0.836 / 0.927 / 0.964 | 0.893 / 0.858 / 0.970 |
| Unaided success | 0.684 | 0.916 / 0.963 / 0.980 (mean 0.953) | 0.945 / 0.930 / 0.984 (mean 0.953) |

The mechanism is **elimination**: dropping an attempt gives it advantage zero, but the failed attempts that stay in the update push down every alternative at the fork (searched branch, backward, STOP), and the softmax hands the probability to the move that is never in the update. A lookup-table policy shows the same thing with no shared weights.

---

## 2. Task, model and training setup (unchanged core)

- **Model.** Qwen2.5-0.5B, full-parameter updates.
- **Interface.** At each step the model sees its node, a menu of incident edges (direction and destination) and the remaining budget, and answers one letter A–G. A–F index the menu, G is STOP. An off-menu letter uses up a move. `GOAL` / `DEAD` are shown only on arriving at a leaf.
- **Single-fork task** (`backtracking/env.py`, `env.task`): start → fork → two branches of depth 3, two parallel edges per step, budget 14, reward `1{goal} − 0.01·moves`. A policy that never backtracks reaches 0.50.
- **Three parts of backtracking:** *turn* (go back at the dead leaf), *retreat* (walk back to the fork), *resume* (take the untried branch).
- **Two states that matter.**
  - Dead leaf: the menu holds only the two backward letters and STOP.
  - Fork after a return: two letters into the searched branch, two into the untried branch, one backward letter, STOP. Choosing well needs the history.
- **GRPO.** 300 groups of 48 attempts on one graph each, sampling temperature 1.7, AdamW lr 3e-6, gradient clip 1, clipped-ratio objective without KL, advantages standardised over the retained attempts, evaluation every 25 groups at temperature 1 on 128 held-out graphs × 4 attempts with fixed random draws.

## 3. What is new in the setup and method

### 3.1 New code (all under `backtracking/`, none of the existing tracked files was edited)

| File | What it does |
|---|---|
| `longrun.py` | The 300-group GRPO runner. Arms: `standard`, `masked` (turn mask), `random-drop`, `resume-masked`, `random-drop-resume`. Options: `--step-mask before/after/random`, `--system instructed/neutral`, `--probe-turned`. Logs every sampled attempt (letters, success, backward, resumed, retained). |
| `fast.py` | Faster update: scores each attempt in one pass (each move's prompt is a prefix of the next). |
| `fork_start.py` | Builds starting models by supervised practice. Subcommands `run`, `patch` (adds a give-up habit to an existing start), `probe` (success after a forced turn). |
| `neutral.py` | Policy with a neutral system prompt (no instruction to backtrack). |
| `stopsplit.py` | Stop split: hybrid policy with STOP probability from one checkpoint and letter choice from another. |
| `tree.py`, `tree_start.py`, `tree_run.py` | The hidden binary tree task, its starts and its GRPO runner. |
| `tabular.py` | Lookup-table policy (one independent row per abstract state), all arms. Pure standard library. |
| `figures.py`, `figures_p7.py`, `make_figures.py`, `summary_table.py`, `figure_first_attempt.py` | Figures and number tables. `figures_p7.py` covers Experiments 4, 5 and 7. |

### 3.2 Arms

- **Standard.** All 48 attempts enter the update.
- **Turn mask** (`masked`). Drop every attempt with an executed backward move.
- **Resume mask** (`resume-masked`). Drop every attempt in which the model moves from the fork into a branch after having entered the other branch, whether or not it reached the goal.
- **Random-drop** (`random-drop`, `random-drop-resume`). Drop the same number of attempts as the mask would, chosen at random.
- **Random reward.** Coin-flip rewards (control).
- **Step masks** (on standard GRPO). Only some moves of each attempt give gradient: `before` the first backward move, from the first backward move on (`after`), or `random`.

### 3.3 Measurements and checks

- **Unaided success**; **success after a dead end** (among attempts that reached the dead leaf).
- **Turn probe.** Probability of a backward letter at the dead leaf, at a forced state.
- **Fork probe** (new). Walk to the dead leaf and back to the fork, then read P(untried branch), P(searched branch), P(backward), P(STOP), P(off-menu).
- **Forced-turn probe.** Force one backward move at the dead leaf, then let the model search freely.
- **Menu-shuffle score λ.** Rescore each state after reordering the edge list (letters change, graph and history do not). λ = 1 means the model reads the menu, λ = 0 means it follows letter position. No claim is made below 0.7.
- **Stop split.** Splits a gain into "stops less" and "chooses better letters".
- **Replay check** (new). Every saved training attempt is replayed in the environment to verify what the update kept.
- **Lookup-table control.**

### 3.4 Starting models

Plain starts are the base model after 960 supervised steps of practice on the action format (forward paths, the walk back from the goal, STOP at the end). No example shows a DEAD leaf. They differ a lot by seed.

| Name | Checkpoint (under `runs/runpod/fork-starts/`) | What it does |
|---|---|---|
| A | (first-phase start, seed 43) | Turns and sometimes recovers; unaided success 0.771 |
| B | `canonical-seed45/step-960` | Turns with probability 0.81, returns to the fork, then stops; 0.469 |
| C | (seed 44, original builder) | Turns but never gets back to the fork |
| A' | `p7-canonical-seed43/step-960` | Turn 0.995, shuffle 0.98 / 0.97, success 0.684, after dead end 0.447. Start of Experiment 7a |
| N | `neutral-seed47/step-960` | Trained and run with the neutral prompt. Shuffle 0.97 / 0.97, success 0.697, after dead end 0.373. Start of Experiment 7b |
| D | `patchmix3-seed43/step-128` | A' plus 128 supervised steps with "at the dead leaf, STOP". STOP at dead leaf 0.996, success 0.496, forced-turn probe 0.600 |
| R | `rows-seed43-post1/step-960` | Give-up habit plus demonstrations of the moves after a turn. STOP 0.9999, success 0.523, probe 0.816 |

Checkpoints are not in git (they are ignored); the metrics of every candidate are. Selection rules were fixed before measuring candidates and all candidates are reported (37 for the give-up starts, 5 for the neutral start).

---

## 4. Experiments, in the order they will appear in the report

### Experiment 7a: resume mask, original prompt (the headline)

- Start A', arms resume mask / random-drop / standard, seeds 42–44, 300 groups.
- Criteria fixed before running: under the mask, in at least 2 of 3 seeds, fork-probe P(untried) +0.20 and success after a dead end +0.10; shuffle ≥ 0.7; positive letter part in the stop split; no kept attempt with a resume.
- **Result (resume mask).** See the table in section 1. All criteria met in 3 of 3 seeds.
  - Shuffle at the end: 0.95 / 0.98 / 0.87 (return states), 0.99–1.00 (forward states).
  - Stop split: letter part +0.229 / +0.277 / +0.294, stop part +0.003 or less. The whole gain is in the choice among letters.
  - Turn stayed at 0.99–1.00. Share of dead-end attempts back at the fork: 0.936 / 0.969 / 0.996 (lowest point 0.886, seed 42, step 150).
  - Active groups (groups that gave an update): 223 / 169 / 214 of 300.
- **Replay check.** Of 3 × 14,400 sampled attempts, 9,281 / 8,435 / 8,719 were kept. Kept attempts that entered both branches: 0. Kept attempts that saw the dead leaf and reached the goal: 0. Kept attempts back at the fork after the dead end: 1,441 / 876 / 1,383, every one a failure.
- **First branch choice stays at chance.** Share of attempts whose first move from the fork enters the goal branch: 0.48–0.52 early and late. So direct successes do not teach a side.
- **Controls.** Standard: 0.945 / 0.930 / 0.984 unaided success. Random-drop seed 42: 0.949; seeds 43 and 44 still running.

### Experiment 7b: the same with a neutral prompt (running)

- Answers the objection that the original prompt tells the model to go back and try the other branch. The neutral system prompt is only: "Find the hidden goal leaf. Choose exactly one letter from the current menu. G means STOP."
- Start N; resume mask and random-drop with seeds 42–44, standard with seed 42 only (budget).
- Step 0 on start N: fork probe untried 0.611, searched 0.083, backward 0.266, STOP 0.040.
- Interim, resume mask: seed 42 at step 50 untried 0.685, success 0.795; seed 43 at step 25 untried 0.658, success 0.777. Final numbers will be in `project_outline.md`.
- Side result: start A' behaves the same under the neutral prompt as under the original one (success 0.684, untried 0.416), so on A' the instruction has no measurable effect.

### Lookup-table control for the resume mask (done, CPU)

- `runs/tabular/fork-resume-{standard,resume-masked,random-drop-resume}`, seeds 42–44, 2000 groups.
- Start table: success 0.578; row "fork after a return": untried 0.2, searched 0.2, backward 0.2, STOP 0.4.
- Resume mask: that row ends at untried 1.000 in 3 of 3 seeds; success 1.000 (0.992 by group 100). The row that can only be reached after a resume stays exactly at its start values.

### Experiment 4: turn mask on give-up starts

- Idea: plain starts already turn at the dead leaf, so the turn mask has nothing to install. We trained in the opposite habit (stop at the dead leaf) and asked whether the turn mask restores the turn.
- **Start D, 300 groups, seeds 42–44.**

| Arm | Turn at end | Unaided success | After dead end | Forced-turn probe | Active groups |
|---|---|---|---|---|---|
| start | 0.004 | 0.496 | 0.000 | 0.600 | – |
| turn mask | 1.000 | 0.592 / 0.574 / 0.619 | 0.250 / 0.221 / 0.310 | 0.484 / 0.254 / 0.473 | 19 / 18 / 23 |
| random-drop | 0.988 | 0.842 / 0.824 / 0.834 | 0.673 / 0.631 / 0.657 | 0.816 / 0.795 / 0.785 | 78 / 96 / 130 |
| standard | 0.975 | 0.992 / 0.990 / 0.986 | 0.984 / 0.980 / 0.972 | 0.984 / 0.990 / 0.992 | 120 / 208 / 159 |

- Under the turn mask the turn goes from 0.004 to 1.000 by step 25 in 3 of 3 seeds (between steps 5 and 15 in the close-up runs, Experiment 4b). No retained attempt contains a backward move (0 of 43,200 sampled).
- The pre-set success criterion (+0.10 in 2 of 3 seeds) is met in 1 of 3 only.
- Stop split: stop part +0.20 / +0.13 / +0.20, letter part −0.10 / −0.06 / −0.08. Start D with STOP simply forbidden scores 0.748, so the masked runs end below that.
- The mask switches itself off: once the model always turns, the kept attempts are all direct successes with the same reward.
- **Start R (Experiment 4c, exploratory).** Turn mask: 0.523 → 0.732 / 0.812 / 0.867, turn → 1.00. Standard seed 42: 0.992. The criterion for 4c was written after two seeds were visible, so it is not a confirmatory result.
- **Honest limits of Experiment 4** (from an independent audit): at the dead leaf the only on-menu alternative to STOP is "back", so learning the turn equals unlearning STOP; the original prompt tells the model to go back; start D's parent turned with 0.995. This is why Experiment 7 was designed.

### Experiment 5: step masks on start B (standard GRPO)

- `before`: turn → 1.00 by step 25 in 3 of 3; unaided success 0.607 / 0.553 / 0.502; success after a dead end ≤ 0.09.
- `after`: turn probe falls from 0.81 to 0.00 by step 25 in 3 of 3; the probability goes to off-menu letters (0.99), not STOP; valid letters fall to 0.45. At step 300: 0.889 (turn recovered to 0.87) / 0.447 / 0.74.
- `random`: 0.955 / 0.98 / 0.84.
- Reading: early in training the turn is held up by the attempts that do not backtrack (elimination again); gradient through the backtracking moves themselves pushes the turn down while recoveries still fail.

### Earlier experiments (already in the current `paper/final-report.tex`)

- **First attempt, and why it was uninformative.** 12 groups; masked GRPO raised recovery from 3.86% to 12.52%, but 98–101% of the gain was "stops less" and the menu-shuffle score was −0.02 to +0.03 (letters chosen by position).
- **Experiment 1 (single fork, rebuilt starts, 19 runs).** Standard GRPO: start B 0.469 → 0.952, start A 0.771 → 0.965; success after a dead end 0.008 → 0.903 and 0.520 → 0.920. Start C: no change. Turn mask: 0.496 (B) and 0.756 (A), only 16–26 active groups. Random-drop: 0.758 and 0.865.
- **Experiments 2 and 3 (hidden binary tree, neutral prompt, trained at depths 1 and 2).** Standard GRPO: 0.633 / 0.289 / 0.078 → 0.983 / 0.616 / 0.336 at depths 1 / 2 / 3 (depth 3 never trained); resume probe 0.42 → 0.72; climbing out of an exhausted fork 0.14 → 0.23. Masked and random-drop learned little, so the tree does not isolate the mask. The tree start fails the shuffle gate on forward states (0.23–0.48).
- **Controls.** Random reward collapses the policy (0.771 → 0.186). Lookup table with the turn mask: dead-leaf row moves to "turn back" (0.05 → 1.00), rows reached only after a backward move stay bit-for-bit unchanged.

---

## 5. Where things are

| Path | Content |
|---|---|
| `project_outline.md` | Plan and dated lab log (designs, criteria, results, corrections, spend ledger) |
| `runs/runpod/p7/` | Experiments 4, 4b, 4c, 5, 7a, 7b: `config.json`, `metrics.jsonl` (group, trajectories, eval, permutation events) per run. Names: `<arm>-start<X>[-tag]-seed<S>` |
| `runs/runpod/stopsplit/` | Stop splits (`*.json`) and forced-turn probes (`*.turned.json`) |
| `runs/runpod/fork-starts/` | Metrics of every starting-model candidate |
| `runs/runpod/exp1`, `exp1-pilot`, `tree-exp` | Experiment 1 and the tree |
| `runs/tabular/` | Lookup-table runs |
| `paper/figures/` | Figures and number tables of the current paper (`summary_numbers.md`) |
| `paper/final-report.tex`, `.pdf`, `poster.tex`, `.pdf` | **Older** paper and poster (before Experiments 4, 5, 7) |
| `reports/`, `research_notes/` | Literature review and its notes |

Regenerate the Phase 7 figures and tables: `python -m backtracking.figures_p7 --out paper/figures` (writes `fig_resume`, `fig_resume_updates`, `fig_giveup`, `fig_giveup_closeup`, `fig_giveup_startR`, `fig_stepmask`, `p7_numbers.md`, `table_candidates.tex`).

Reproduce one run: `python -m backtracking.longrun train resume-masked --checkpoint <start> --seed 42 --groups 300 --learning-rate 3e-6 --update fast --permutation runs/permutation-test/manifest.json --permutation-suites post_goal --permutation-end-only --output <dir>` (add `--system neutral` for start N).

## 6. Caveats to carry into the write-up

- One model size, one task family, three seeds per arm, one start per prompt.
- The fork has two branches, so "not the searched branch" and "the untried branch" coincide.
- The untried branch already had the largest single share at the start (0.42 on A', 0.61 on N).
- Arms with the same GRPO seed share training graphs: paired, not independent.
- Random-drop matches the number of dropped attempts, not the number of updates. Comparisons are also shown per update (`fig_resume_updates`).
- Experiment 4c is exploratory. On start D the success criterion was met in 1 of 3 seeds.
- Not run: lower learning rate on start D (4d), random-drop on start R, standard on start R seeds 43 / 44, standard on start N seeds 43 / 44.

## 7. Compute

RunPod, one A100 80 GB (plus an A40 for two hours). Spend for this phase about 16 USD so far, projected about 20 USD of a 22 USD cap. Earlier phases are in the ledger in `project_outline.md`.

## 8. What is left on this side

1. Finish 7a random-drop seeds 43 / 44 and all of 7b; log the final numbers.
2. Rewrite `paper/final-report.tex` around Experiment 7 (7 pages of main text), then the poster.
3. Independent fact check of every number in the paper against the run files.
