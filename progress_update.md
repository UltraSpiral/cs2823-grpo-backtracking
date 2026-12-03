# Progress update (Marc's side), 2–3 December 2026

Written for Shlok. It covers everything done on this machine since the last pull (commit `200c9d1`). Nothing here was merged with the 17 commits that are on `origin/main` since then; this work is pushed on its own branch so you can merge it as you see fit.

Status (00:30 UTC, 3 December): **all runs are finished** and the GPU pod is deleted. `paper/final-report.tex` / `.pdf` and `paper/poster.tex` / `.pdf` are now **rewritten around the new result** (Experiment 7). They are one proposal for the write-up; take what is useful when you merge with your runs and your paper files (yours live in other files under `paper/`, so nothing collides).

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
- **Controls.** Standard: 0.945 / 0.930 / 0.984 unaided success (mean 0.953, the same as the mask). Random-drop: 0.949 / 0.916 / 0.918 (mean 0.928); its fork probe ends at 0.761 / 0.853 / 0.879, below the mask in each seed.

### Experiment 7b: the same with a neutral prompt (done)

- Answers the objection that the original prompt tells the model to go back and try the other branch. The neutral system prompt is only: "Find the hidden goal leaf. Choose exactly one letter from the current menu. G means STOP."
- Start N (built, trained and evaluated with the neutral prompt); resume mask and random-drop with seeds 42–44, standard with seed 42 only (budget).

| Start N, neutral prompt | Start | Resume mask (42 / 43 / 44) | Random-drop (42 / 43 / 44) | Standard (42) |
|---|---|---|---|---|
| P(untried branch) at the fork | 0.611 | 0.747 / 0.894 / 0.939 | 0.943 / 0.770 / 0.946 | 0.834 |
| Success after a dead end | 0.373 | 0.920 / 0.926 / 0.955 | 0.853 / 0.850 / 0.885 | 0.888 |
| Unaided success | 0.697 | 0.961 / 0.967 / 0.980 | 0.926 / 0.926 / 0.922 | 0.945 |

- **Verdict by the pre-set rule (two of three seeds): met.** The probe threshold (+0.20) is met in seeds 43 and 44 and missed in seed 42 (+0.14); the success threshold is met in all three.
- Shuffle 0.98 / 0.99 / 0.96; letter part of the gain +0.25 / +0.26 / +0.27 (stop part about +0.01).
- Replay: kept 9,712 / 8,855 / 8,690 of 14,400; kept attempts that entered both branches: 0; kept attempts back at the fork after the dead end: 1,564 / 1,497 / 1,542, all failures.
- Side effect we had predicted in the log: under the mask the turn at the dead leaf dipped during training (lowest 0.59 / 0.87 / 0.89, mass on off-menu letters) and recovered to 0.96–0.98. In the controls the first answer at the dead leaf ended on off-menu letters in two random-drop seeds (0.78, 0.62) and in the standard run (0.91); in free search those runs still turn in at least 99.6% of dead-end attempts, one wasted move later.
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
- Stop split: stop part +0.20 / +0.13 / +0.20, letter part −0.10 / −0.05 / −0.08. Start D with STOP simply forbidden scores 0.748, so the masked runs end below that.
- The mask switches itself off: once the model always turns, the kept attempts are all direct successes with the same reward.
- **Start R (Experiment 4c, exploratory).** Turn mask: 0.523 → 0.744 / 0.812 / 0.867, turn → 1.00. Standard seed 42: 0.992. The criterion for 4c was written after two seeds were visible, so it is not a confirmatory result.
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
| `paper/final-report.tex`, `.pdf`, `poster.tex`, `.pdf` | Paper and poster rewritten around Experiment 7 (main text 7 pages; appendix keeps the earlier experiments) |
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

RunPod, one A100 80 GB (plus an A40 for two hours). Spend for this phase about 19.6 USD of a 22 USD cap; the pod is deleted. Earlier phases are in the ledger in `project_outline.md`.

## 8. What is left

1. Rewrite the poster and the report as one joint piece of work, using Section 10 below. The current `paper/final-report.*` and `paper/poster.*` are preliminary drafts.
2. Shlok handles the git merge with `main`.
3. Later in the week, if wanted: a 1.5B run from this branch (Section 10.5).

## 9. Response to the review in `reviews/elimination-experiments-review.md` (00:55 UTC, 3 December)

| Review point | What changed |
|---|---|
| 1. Headline overstates | Title is now "GRPO Strengthens a Search Move It Never Updates On". The mechanism paragraph names negative-only reinforcement and cites Zhu et al. (arXiv 2506.01347). Limits say the untried branch was already the largest share (0.42, 0.61), so the mask sharpened a preference. |
| 2. 7a is the last of a sequence | Stated in Limits and on the poster. Section 6 and the appendix report Experiments 1, 2–3, 4, 4c in order, and the candidate table lists every start. |
| 3. Controls unfinished | Finished: random-drop on A′ seeds 42–44; 7b mask and random-drop seeds 42–44. Still one seed: standard GRPO on start N (budget; the start-N checkpoint was on the deleted pod). |
| 4. Differences from standard GRPO | Confirmed and added to Result 1: late in training standard and random-drop send 0.94–0.98 of a group's attempts into the same first branch, the mask 0.74–0.77. Curves do not agree seed by seed (said). On start N random-drop's fork probe is level with or above the mask in 2 of 3 seeds (said in paper and poster). |
| 5. Stop split uninformative on A′ | Said next to the number; the shuffle score is named as the informative check. |
| 6. Experiment 4 is unlearning an installed habit | Result 2 is titled and written that way; Limits repeat it. |
| Request 5, a test that could fail | Not run (a start that prefers the searched branch, or three branches). Listed in Limits. About 2.4 USD of the cap is left, which does not cover it. |

An independent pass also recomputed about 330 numbers in the new paper text; the three errors and the wording it found are fixed (see the 00:35 entry in `project_outline.md`). `original_prompt.txt` and `follow_up_prompt.txt` are still in the repository; removing them is Marc's call.

## 10. Shlok's work on `origin/main`, and how we use it (read 3 December)

Read in full: `STATUS.md`, `README.md`, the 30-page `paper/methods-results.tex` with all its sections and tables, the eight new modules (`starts`, `transfer`, `resume`, `label_reading`, `robustness`, `scale`, `onefile`, `lr_pilot`), and the run summaries under `runs/transfer*`, `runs/resume`, `runs/scale`, `runs/paper-results`. Shlok says nothing more is coming, and that his results rank below ours. Rule for the write-up: our structure and claims stay; his material goes in only where it adds something and agrees with them.

### 10.1 What he ran

All of it uses the **turn mask** (drop every attempt with a backward move), Qwen2.5-0.5B, 192 groups of 48, three GRPO seeds per arm.

| Part | What it is | Result |
|---|---|---|
| I. First attempt | Turn mask from the original starts, 12 groups; two-fork test | Recovery gain was 98–101% less stopping. The start chose by letter position (shuffle score about 0). |
| II. Diagnosis | Long supervised runs, shuffle score at 9 checkpoints, 12 runs | Every run passes through a letter-position stage (shuffle score within 0.05 of 0 at step 40). The validity + success check cannot see it. What the model does after DEAD is not fixed by the supervised examples (0.02% to 99.99%). |
| III. Transfer test | Standard vs turn-masked GRPO from 3 label-reading starts, rules frozen first. Measure: probability that the move right after turning back at DEAD is backward | Table below |
| Follow-up 1 | Same, with every failure scored 0 ("tied") | Rescued the control on one start |
| Follow-up 2 | A start whose supervised retrace ends by entering the untried branch | 1 of 18 supervised seeds qualified |
| 1.5B | Start study and learning-rate pilot only | No GRPO result (10.5) |

Transfer test, change in the main measure in points (his Table `followup`, rechecked):

| Start | Scoring | Standard (seeds) | Turn-masked (seeds) | Updates std / masked | His verdict |
|---|---|---|---|---|---|
| Retrace 43 | original | −16.8 (−28.2, +26.1, −48.2) | −6.6 (+0.4, −6.1, −14.0) | 175–186 / 18–20 | control failed |
| Retrace 44 | original | +65.7 (+64.9, +65.5, +66.7) | +0.0 (+7.9, −9.7, +1.9) | 191–192 / 20–23 | no transfer |
| Retrace 46 | original | +15.7 (+41.4, −29.7, +35.3) | −0.4 (+4.1, +0.6, −5.8) | 136–157 / 17–34 | no transfer |
| Retrace 43 | tied | +13.8 (+46.8, +41.9, −47.2) | −7.5 (−0.8, −7.6, −14.0) | 137–167 / 19–21 | no transfer |
| Retrace 44 | tied | +64.5 (+62.2, +65.8, +65.5) | −2.2 (+6.9, −14.6, +1.0) | 189–192 / 20–25 | no transfer |
| Retrace 46 | tied | −33.1 (−43.7, −45.9, −9.7) | −0.0 (+2.1, +3.4, −5.5) | 47–81 / 16–23 | control failed |
| Resume 46 | original | +23.6 (+23.3, +22.6, +25.0) | −5.0 (−20.4, +11.5, −6.1) | 151–177 / 34–37 | no transfer |
| Resume 46 | tied | +23.9 (+23.9, +23.7, +24.0) | −5.5 (+1.1, +11.2, −28.7) | 160–168 / 33–39 | no transfer |

Other numbers of his that matter to us:

- Standard GRPO from the Retrace-44 start: fresh-game success 0.46 → 0.91–0.95; goal rate on two-fork graphs it never trained on 0.001 → 0.48–0.51. From the Resume-46 start: success 0.77 → 0.95–0.99, two-fork 0.45 → 0.62–0.80.
- Turn-masked runs: fresh-game success stayed 0.48–0.54 on the retrace starts.
- Fork probe at the fork after a walk back (his probe is the same as ours; values at T = 1.7). Starts: STOP 0.988–1.00, untried 0.000–0.005. Turn-masked: STOP 0.83–1.00, untried at most 0.084, and among the legal moves the untried branch gets 0.44–0.52, so no preference for it. Standard runs that learned: untried 0.55–0.90. On the Resume-46 start (untried 0.906) the turn mask left it at 0.84–0.95.
- When every attempt in a group fails, the shortest failure (STOP at DEAD) gets a positive update because each move costs 0.01. Four of six standard runs from two starts learned to stop at DEAD.
- Standard GRPO learned to recover only from starts where some attempts already recovered (1–13% early).

### 10.2 Check against his raw files

Recomputed from the per-run files (`group-0` and `group-192` summaries, `metrics.jsonl`, `probe.json`), not from his summary tables: all 48 per-seed changes, all update counts, the pooled masked change (−3.2, t-interval [−11.4, +5.0], 12 runs), the fork-probe values, fresh-game and two-fork rates, and the 1.5B start list. Every number above matches. Not rechecked: Part I numbers, the bootstrap intervals over test graphs, the reward-replay figures, and the recovery shares in his outcome table. His code was read at the level of module design, not line by line.

### 10.3 Does it agree with ours

Yes. No number of his contradicts one of ours.

| His finding | Ours |
|---|---|
| Turn mask changes nothing after the turn; 16–39 updates in 192 groups | Experiment 1: same null, 16–26 active groups in 300 |
| States reachable only after the masked move do not change | Lookup-table control: those rows stay exactly unchanged |
| Turn-masked runs drift slightly down after the turn (−3.2 pooled) | Give-up starts: the same probe fell from 0.60 to 0.25–0.48 |
| Turn mask mainly changes stopping | Experiment 4: STOP at the dead end pushed down |
| Under the turn mask the fork after a return barely moves, and shows no preference for the untried branch | Expected: no kept attempt reaches that state. Under the resume mask kept attempts do reach it, and untried rises 0.417 → 0.90–0.97 |
| Standard GRPO needs some early recoveries | Standard GRPO learned nothing from a start that never got back to the fork |

The headlines differ ("no" in his paper, "yes" in ours) because the mask and the state measured differ, not the data. Together they give one statement: **a masked update changes a state only if kept attempts still visit that state.** His test covers states no kept attempt visits (no change). Ours covers a state kept attempts do visit, where the masked move is one of the options (it is strengthened).

### 10.4 What goes into the joint poster and report

Take (adds to our story):

1. **The shuffle check's origin.** Supervised training passes through a letter-position stage that validity and success cannot see. This is why every start and every claim of ours carries a shuffle score. One short methods paragraph and his Figure `sft-label-reading` in the appendix.
2. **The contrast for Result 1.** His fork probe under the turn mask next to ours under the resume mask, as one small table or panel: no kept attempt at the fork → no change; kept attempts at the fork → untried branch 0.90–0.97. This is the cleanest evidence that elimination, not a general side effect of masking, does the work.
3. **A second, longer replication of our turn-mask null** (192 groups, four comparisons that hold across seeds), as one paragraph and a compact table in the supporting section.
4. **Standard GRPO does build the strategy when it can update on it**, and the skill carries to two-fork graphs it never saw (0.001 → about 0.50). This is the strongest "new strategy" evidence in the project and sits well beside our start-B result.
5. **When standard GRPO fails:** no early recoveries, and the per-move cost rewards the shortest failure. It supports our give-up-start section; the tied-failure score is a one-line remedy.

Leave out or keep to a sentence:

- His three-part "the answer is no" framing and his title. Ours stays.
- Part I detail (walker simulation, letter-preference fits, the two-fork history score on models that did not read the menu). One sentence of history at most.
- The 1.5B section (no GRPO result).
- The random-letter supervised variant and the long appendices.

Caveats to state when using his numbers (they are why he ranks them lower):

- With three seeds, his frozen rules applied across seeds call every comparison inconclusive; only the pooled 12 masked runs fall below the threshold. Use the four comparisons whose control holds in every seed (Retrace 44 and Resume 46, both scorings) and say so.
- Turn-masked runs made about a tenth of the updates of standard runs.
- His starts were selected for reading the menu on the walk back after GOAL. After DEAD, where the main measure is taken, two of the three retrace starts score only 0.20 and 0.35 on the shuffle check; Retrace 44 scores 0.67 and Resume 46 scores 0.80. By our own gate (0.7) only Resume 46 passes, so his result is supporting evidence, not a headline.
- The analyses of why the control varied, and of dose and seeds, were chosen after the results (he says so).
- Small mismatch not chased: `STATUS.md` says 25 of 26 label-reading 1.5B checkpoints continue the retreat above 80%; a direct count from `runs/scale/starts/starts.json` gives 27 of 32 (0.5B: 18 of 25 against his 17 of 24). The direction is the same.

### 10.5 The 1.5B state

- Start study at learning rate 2e-5, 12 supervised seeds: unstable. Four seeds learned to read the menu and lost it again. Two checkpoints qualified (seeds 48 and 53, step 1600; retreat continuation 0.19 and 0.31).
- Learning-rate pilot on seeds 60–63: 5e-6 gave 4 of 4 stable seeds, 1e-5 gave 3 of 4. 5e-6 was chosen.
- A 24-run GRPO grid is frozen (`runs/scale/grid-full.json`). No GRPO run at 1.5B is in the repository, and Shlok does not expect it to finish.
- Measured cost at 1.5B on an H100: 40.5 GB peak for GRPO (needs an 80 GB card), 1.75× the time per group and 2.33× per evaluation of 0.5B.
- If we run 1.5B later it should be from this branch with the resume mask, a 1.5B start made with the 5e-6 supervised rate, and the single-file save fix (`backtracking/onefile.py`).
