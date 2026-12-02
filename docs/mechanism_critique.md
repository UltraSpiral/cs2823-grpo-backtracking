# Mechanism critique: the policies follow letter positions and STOP, not direction labels or history

> Code links point to commit [`a804678`](https://github.com/UltraSpiral/cs2823-grpo-backtracking/tree/a804678f6db1a9739bf5d8ab497db7059bf604f6), before the scripts moved into the `backtracking` package. The checks described here now run as `python -m backtracking.critique_checks [check ...]`, and the letter-position baseline as `python -m backtracking.letters`.

Written 2026-12-01 against the saved results in this repository.
Companion script: [critique_checks.py](https://github.com/UltraSpiral/cs2823-grpo-backtracking/blob/a804678f6db1a9739bf5d8ab497db7059bf604f6/critique_checks.py). It reproduces every number below from saved logits and trajectories. It uses only the standard library, runs on CPU and takes about 10 s.

---

## 0. Instructions for the agent reading this

Your job has three steps: verify each finding, record a verdict for each, then implement the fixes in §4.

### Verify first

```bash
# from the repository root
python3 critique_checks.py                 # all checks
python3 critique_checks.py nested_replay   # one check
```

Check names: `nested_fork`, `post_turn`, `reward_schedule`, `seed43`, `neutral`, `nested_replay`, `nested_attribution`, `training`, `sft_targets`, `tabular`.

Do not take the expected outputs below on trust:

- Rerun every check.
- Read the code of each check. Each one is 20–40 lines, and a bug in a check invalidates its finding.
- Re-derive F1, F2 and F3 independently if you can. They carry the argument.

Each finding has a **Falsified if** line. Record a verdict of CONFIRMED, PARTLY or REJECTED, with your own numbers, before touching anything.

### Ground rules

- **Hash-frozen source files.**
  - Run manifests record a SHA-256 for each of these files, and their `run` entry points raise `Frozen code has changed` if the file changes. **Do not edit them.** Put new code in new files that import from them.
  - The frozen files are: `graph_confirm.py`, `graph_confirm_eval.py`, `graph_confirm_job.sh`, `graph_direction.py`, `graph_env.py`, `graph_followup.py`, `graph_free_eval.py`, `graph_nested.py`, `graph_nested_eval.py`, `graph_nested_job.sh`, `graph_nested_report.py`, `graph_retrace.py`, `graph_reward_direction.py`, `graph_reward_direction_job.sh`, `graph_schedule_replication.py`, `graph_schedule_replication_job.sh`, `graph_sft_ablation.py`, `graph_sft_repeat.py`, `graph_sft_repeat_job.sh`, `graph_step_probe.py`, `graph_stop.py`, `graph_train.py`.
- **`runs/`**: do not modify existing files. Write new outputs to new directories.
- **Generated LaTeX.** These tables are written by scripts. Do not hand-edit them; put new tables in new `.tex` files and `\input` them.
  - `paper/critique-tables.tex` comes from `graph_critique_tables.py`.
  - `paper/nested-search-tables.tex` comes from `graph_nested_paper.py`.
  - `paper/unforced-table.tex` comes from `graph_supplement_report.py`.
- **Compute.**
  - CPU analysis of saved files is fine anywhere.
  - Anything that loads a model (scoring or training) must run as a GPU job through `sbatch`, never on the login node.
  - The user's defaults are `-A kempner_bingbin_lab -p kempner_requeue --requeue` and the conda env `verl` (`$HOME/.conda/envs/verl/bin/python`).
  - Existing job scripts such as `graph_nested_job.sh` use `kempner_h100`. Copy their environment lines, but use the user's partition unless they say otherwise.
  - Checkpoints under `runs/` are symlinks into lab storage.
- **Get the user's go-ahead before submitting any GPU job** (Tiers C and D). Tiers A and B are CPU and text only.

---

## 1. Summary

The paper reads changes in several measures as evidence about whether masked GRPO improves backtracking: "backward given legal", first-turn probability, exact return, nested recovery, and the nested history score D. The saved logits and actions support a narrower reading.

- **Retracing policies** (start, 3 masked, 3 standard). After the turn, the choice among legal edges is explained by one fixed preference over letter positions (A > B > C ≫ D…) plus a STOP rate. Direction labels, destinations and history add less than 1 pp.
- **Prompt-only policies.** These do read the menu, but after DEAD they *prefer forward* edges, about 6 pp below the letter-blind level. GRPO, including tied-failure masking, removes that preference and stops at roughly 50%. Across 20 trained prompt-only policies, none exceeds the letter-blind level by more than 2.35 pp.

Consequences:

1. **The history score D ≈ 0 says nothing about history.** D = 0 holds exactly for any policy that chooses by letter position, because both histories show identical menus.
2. **The nested recovery gain comes from STOP suppression.**
   - The gain is 3.86% → 12.52%.
   - A walker that sees neither the menu nor the history reproduces each policy's goal rate to within 0.6 pp, and its STOP, budget and reached-fork rates to within 2 pp.
   - Swapping in only the trained STOP rates reproduces 91–106% of the gain.
3. **The "+15 pp turn" result and the seed-43 reversal both come from letter habits.**
   - "Turn" (+15 pp): at the dead leaf, both legal letters (A and B) are backward, so any habit that favors A or B counts as turning back.
   - Seed-43 reversal: the environment's letter layout makes the correct letters at consecutive return steps anti-correlated, and a "press A" policy turns that into a large negative covariance.
4. **The retracing letter prior has a root cause.** SFT targets always use the lower letter of each parallel pair, so SFT teaches A 50 / B 31 / C 18 / D 0 at 4-edge nodes.

| ID | Claim | Severity | Check | Paper text affected |
|---|---|---|---|---|
| F1 | A single letter prior predicts the nested inner-fork choice (R² ≥ 0.991) | critical | `nested_fork` | `nested-search-methods.tex:49`, `nested-search-results.tex:1-2`, abstract, conclusion |
| F2 | Retracing post-turn direction is at chance and letter-driven | critical | `post_turn` | `critique-response.tex:31`, `methods-results.tex:81` |
| F3 | The nested recovery gain is reproduced by a blind walker; STOP accounts for 91–106% of it | critical | `nested_replay`, `nested_attribution` | abstract, `nested-search-results.tex:4-7`, conclusion |
| F4 | Prompt-only "direction gains" remove a forward preference and stop at about 50% | high | `post_turn`, `reward_schedule` | `reward-direction-results.tex:7-8,54`, `review-revisions.tex:8` |
| F5 | The +15 pp masked first-turn gain is letter habits at a state where both legal letters are backward | high | `post_turn` (dead-leaf columns) | `methods-results.tex:81`, `critique-response.tex:31` |
| F6 | Seed-43 reversal = a press-A habit × anti-correlated letter layout | medium | `seed43` | `methods-results.tex:65` |
| F7 | The neutral-prompt control sits at the letter-blind level under both prompts | medium | `neutral` | `nested-search-results.tex:15` |
| F8 | Root cause: SFT targets always pick the lower letter of each parallel pair | medium | `sft_targets` | SFT description; new limitation |
| F9 | The tabular positive control changes probabilities by about 1e-6 | low | `tabular` | `methods-results.tex:54,71` |

---

## 2. Findings

### F1. Choice at the nested inner fork is a fixed letter preference

**Claim.**
- The matched inner fork has 6 legal edges: 2 to the sibling, 2 to the outer fork, 2 back to the exhausted middle node.
- Each policy puts nearly the same distribution over legal letters in every one of its 1,024 fork states (128 layouts × 2 histories × 4 return routes).
- That one global prior predicts P(correct exit | legal) across states with R² ≥ 0.991.

**Method.**
- For each state, take the softmax over the 6 legal logits.
- The prior is the per-policy mean of those distributions.
- A state's prior-only prediction is the prior mass on that state's two correct letters.
- TV is the total-variation distance between a state's distribution and the prior.

**Expected** (`nested_fork`):

```
policy       | legal-letter prior A..F (%)        | actual / prior-only | R2    | mean TV
starting     | [31.5, 42.8, 23.9, 1.3, 0.3, 0.2]  |  35.06 /  34.99     | 0.995 | 0.019
masked_42    | [32.3, 48.3, 18.4, 0.9, 0.1, 0.0]  |  35.33 /  35.22     | 0.995 | 0.020
masked_43    | [31.0, 38.3, 28.2, 2.2, 0.1, 0.0]  |  35.00 /  34.84     | 0.992 | 0.024
masked_44    | [32.0, 43.6, 22.9, 1.3, 0.2, 0.1]  |  35.15 /  35.04     | 0.995 | 0.020
standard_42  | [36.2, 43.3, 20.0, 0.5, 0.0, 0.0]  |  35.32 /  35.12     | 0.991 | 0.025
standard_43  | [24.4, 31.4, 27.1, 16.8, 0.3, 0.1] |  34.74 /  34.90     | 0.995 | 0.016
standard_44  | [25.7, 40.5, 32.5, 1.1, 0.1, 0.0]  |  34.83 /  34.75     | 0.996 | 0.019
```

The exit split in `runs/nested-search/results/summary.json` is about 34 / 36 / 30 (sibling / outer / exhausted). It is the same in both histories and for all seven policies, which is what the letter layout alone produces.

**Why it matters.**
- D compares the same layout and route under two histories. `graph_nested.check_layout` asserts that the fork observations are identical across histories, so the letter positions are identical too.
- A policy that chooses only by letter position therefore has D = 0 exactly.
- [nested-search-methods.tex:49](../paper/nested-search-methods.tex#L49) notes that STOP shifts leave D unchanged. It does not note that ignoring the menu also guarantees D = 0.
- The near-zero D therefore cannot separate "ignores earlier failures" from "ignores the menu entirely", and F2 shows the second is the case.

**Falsified if** any retracing policy has R² < 0.8 or mean TV > 0.1, or the check assigns correct letters wrongly. Compare against `exit_codes` in [graph_nested.py:67-73](https://github.com/UltraSpiral/cs2823-grpo-backtracking/blob/a804678f6db1a9739bf5d8ab497db7059bf604f6/graph_nested.py#L67-L73).

---

### F2. Retracing policies choose direction at chance, by letter position

**Claim.**
- The seven-action audit has 3,072 post-turn prefixes per policy: 128 layouts × 2 goal variants × 2 approach variants × 6 post-turn prefixes. Every one has legal set A–D, with 2 backward and 2 forward edges.
- All seven retracing policies put **49.0–51.0%** of their legal-move probability on backward edges. That is the level a menu-blind policy gets, because backward letters are balanced across layouts.
- The letter prior explains R² = 0.966–0.996 of the variation across states.
- The system prompt in `graph_train.py` explicitly says "After DEAD, keep going backward until the fork even when the current node says OPEN."

**Expected** (`post_turn`, retrace block). "Prior-only" is the letter-prior prediction; the content residual is actual minus prior-only.

```
policy       | P(back|legal) % | prior-only % | R2    | letter prior A..D (%)
starting     |   50.92         |   50.76      | 0.988 | [35.9, 40.7, 22.1, 1.3]
masked_42    |   51.02         |   50.78      | 0.982 | [38.1, 43.4, 17.6, 0.9]
masked_43    |   50.79         |   49.91      | 0.996 | [94.8, 1.1, 3.7, 0.4]
masked_44    |   50.94         |   50.70      | 0.976 | [37.8, 37.8, 22.6, 1.8]
standard_42  |   51.01         |   50.64      | 0.966 | [45.4, 34.6, 19.5, 0.4]
standard_43  |   49.04         |   49.61      | 0.985 | [19.5, 25.8, 14.2, 40.5]
standard_44  |   50.92         |   50.76      | 0.979 | [27.2, 34.9, 36.5, 1.5]
```

The content residual ranges from −0.57 to +0.88 pp, so any direction-label effect is below 1 pp.

**Why it matters.**
- The "direction" term in the exact-return decomposition, for example "−2.19 pp to direction" in [critique-response.tex:31](../paper/critique-response.tex#L31), measures the covariance between letter prior and layout (see F6), not use of the labels.
- Any wording that says a retracing policy "chose backward", "learned to retreat" or improved "direction" needs revising.

**Caveat for the verifier.**
- R² captures variation across states. The content residual captures a uniform shift. Report both.
- R² is uninformative when a policy's letter prior is nearly flat; reward seed-74 tied_failures has prior [28, 25, 26, 22] and R² 0.015. Use the residual there.

**Falsified if** any retracing policy has P(back|legal) outside 45–55% or a residual above 3 pp, or if the permutation test in C1 shows that choices follow edges rather than letters.

---

### F3. A walker that ignores the menu reproduces the nested recovery gain, and STOP accounts for almost all of it

**Claim.**
- Replay each policy's saved continuations from the matched dead ends: `actions[history]` in `runs/nested-search/results/*/per_graph.jsonl`, 2,048 per policy.
- For each policy, build a walker that at every step samples from **that policy's own empirical action frequencies for the current menu size**, including STOP and invalid letters. The walker has no access to directions, destinations or history.
- Its goal rate matches the policy's within 0.6 pp for all seven policies. Its STOP, budget and reached-inner-fork rates match within 2 pp; the largest gap is the starting policy's STOP rate, 74.90 vs 73.01.

**Expected** (`nested_replay`, abridged):

```
policy       | source         | goal %  | stop %  | budget % | reached inner fork % | P(back|legal) 4-edge
starting     | saved actions  |    3.86 |   74.90 |    21.24 |                65.67 | 46.2%
starting     | blind walker   |    4.23 |   73.01 |    22.76 |                65.17 |
masked_42    | saved actions  |   12.79 |    5.37 |    81.84 |                82.96 | 46.9%
masked_42    | blind walker   |   12.75 |    5.33 |    81.91 |                83.17 |
masked_43    | saved actions  |   13.43 |    6.54 |    80.03 |                84.72 | 48.8%
masked_43    | blind walker   |   13.09 |    6.36 |    80.56 |                85.54 |
masked_44    | saved actions  |   11.33 |   18.21 |    70.46 |                81.20 | 47.2%
masked_44    | blind walker   |   11.30 |   17.93 |    70.77 |                81.10 |
standard_4x  | (same pattern; within 0.6 pp on goal)
```

The masked mean, (12.79 + 13.43 + 11.33) / 3 = 12.52%, and the starting rate of 3.86% are exactly the abstract's numbers. In these free continuations, P(back|legal) at 4-edge interior nodes is 46–50% for every policy.

**Attribution** (`nested_attribution`). This is a Shapley split over two parts: STOP rate by menu size, and the non-STOP letter distribution by menu size.

```
masked_42    walker goal 4.08 -> 12.69 | STOP-only swap 12.88 | letters-only swap 4.23 | 100% STOP
masked_43    walker goal 4.08 -> 13.17 | STOP-only swap 12.49 | letters-only swap 4.78 |  92% STOP
masked_44    walker goal 4.08 -> 11.41 | STOP-only swap 11.97 | letters-only swap 3.83 | 106% STOP
standard_42  ...                                                                        | 101% STOP
standard_43  ...                                                                        |  91% STOP
standard_44  ...                                                                        |  99% STOP
```

In the starting policy, the per-step STOP rate is 6.5–7.4% at 1-, 2- and 4-edge menus and 37–38% at the 5- and 6-edge forks. Trained policies are at 0–6%.

**Why it matters.**
- The abstract says "Updates can improve recovery without directly using backward trajectories."
- [nested-search-results.tex:7](../paper/nested-search-results.tex#L7) says "The observed rollout counts alone leave open how much of the recovery gain each policy change contributed."
- This finding answers that question: essentially all of the gain is reduced stopping. The gain is real, but it is not evidence of better backtracking or retreat.

**Caveat.** The walker's frequencies are fit to the same replays. This shows that menu-blind behavior is *sufficient* to explain the outcomes. C1 tests directly whether the menu is used.

**Falsified if**:
- The walker's goal rate differs from the policy's by more than 2 pp for any policy.
- A walker that also conditions on direction labels fits much better. Build one: sample backward or forward using the policy's empirical conditional frequencies, then a letter within that direction.
- STOP's share of the gain is below 70% for any masked policy.

---

### F4. Prompt-only "direction improvements" remove a forward preference and stop at about 50%

**Claim.**
- The prompt-only start reads the menu but prefers **forward** edges after DEAD. Its P(back|legal) is 44.0% (audit), 45.6% (reward suite) and 43.4% (schedule suite), against a letter-prior prediction of about 50%. That is a content residual of −5.5 to −6.1 pp.
- Across the 20 trained prompt-only policies, the residual ranges from −8.8 to +2.35 pp. These are 6 core policies in the audit, 6 in reward-direction (3 masked, 3 tied) and 8 in schedule replication (4 masked, 4 tied).
- The highest P(back|legal) anywhere is 52.85% (core standard_44). The highest in the reward and schedule blocks is 50.86%.
- The tied-failure gain (+1.88 pp mean) moves the residual from −5.48 to −1.13, −1.58 and +0.19 on seeds 72, 73 and 74.

**Expected** (`reward_schedule`, abridged):

```
block           | policy        | P(back|legal) % | prior-only % | residual pp | R2
reward seed-72  | starting      | 45.63 | 51.11 | -5.48 | 0.163
reward seed-72  | masked        | 48.82 | 50.93 | -2.11 | 0.185
reward seed-72  | tied_failures | 50.86 | 51.99 | -1.13 | 0.494
reward seed-74  | tied_failures | 50.41 | 50.23 | +0.19 | 0.015
schedule blk-1  | tied_failures | 50.12 | 49.63 | +0.49 | 0.527
(no row has residual > +0.49 in these blocks)
```

The letter-prior R² rises from 0.16 at the start to 0.45–0.54 in several trained policies. Part of the shift is therefore the policy becoming *more letter-driven and less content-driven*, which mechanically pulls a forward-biased policy toward 50%.

**Why it matters.**
- The heading at [reward-direction-results.tex:7](../paper/reward-direction-results.tex#L7), "Direction improves in the paired reward comparison", reads as learning to retreat. So does [review-revisions.tex:8](../paper/review-revisions.tex#L8): "found a 1.88 pp gain in backward choices".
- What the data show is a smaller forward bias. No trained policy prefers backward edges after DEAD.
- The schedule dependence in [reward-direction-results.tex:54](../paper/reward-direction-results.tex#L54) (A +1.03, B −0.44) fits this: each run happened to form a different letter habit.

**Falsified if** any trained prompt-only policy has a residual above +3 pp, or C1 shows prompt-only trained policies weighting backward edges by content.

---

### F5. The +15 pp masked first-turn gain is letter habits at a state where both legal letters are backward

**Claim.**
- At the dead leaf, only A and B are legal, and both are backward. Verify this: at prefix `''` in `runs/direction-audit/results/retrace/per_graph.jsonl`, `legal == ['A','B']`.
- "Turn" is P(A) + P(B). The masked gain is mass moving out of the invalid letters C–F, and out of STOP, into A and B.

**Expected** (dead-leaf distribution, retracing audit). A, B and STOP come from the `post_turn` check's dead-leaf column; invalid C–F = 100 − A − B − STOP:

```
policy       A     B   | invalid C-F | STOP | turn(A+B)
starting     39.9  35.2 |  22.9      | 2.0  |  75.1
masked_42    51.7  31.6 |  16.6      | 0.0  |  83.4
masked_43   100.0   0.0 |   0.0      | 0.0  | 100.0
masked_44    73.5  13.4 |  13.1      | 0.0  |  86.9
standard_42  59.6  24.9 |  15.5      | 0.0  |  84.5
standard_43  31.4  28.4 |  40.2      | 0.0  |  59.8
standard_44  39.6  27.4 |  32.9      | 0.0  |  67.1
```

- The masked mean is 90.1, which is +15.0 and matches the paper. The standard mean is 70.5, which is −4.6.
- The standard drop comes from habits on letters that are invalid at the leaf: standard_43 favors D (40.5% D after the turn) and standard_44 favors C.
- Whichever letter a run collapses onto decides its "turn" score.

**Why it matters.** [methods-results.tex:81](../paper/methods-results.tex#L81) and [critique-response.tex:31](../paper/critique-response.tex#L31) present "masking increased the initial turn by 15.00 points" as an effect of masking on turning back.

**Falsified if** the dead leaf's legal set is not {A, B}, or most of the gain comes from STOP rather than from invalid-letter mass. Even in the second case it would still not be a direction effect.

---

### F6. The seed-43 reversal is a press-A habit meeting an anti-correlated letter layout

**Claim.**
- Label the canonical depth-3 return path leaf → m2 → m1 → fork. The parallel pair between m1 and m2 is backward at m2 (step 1 after the turn) and forward at m1 (step 2). Its position in the global edge list fixes its letters at both nodes.
- So when the backward letters are low at step 1, they tend to be high at step 2. Across the 128 audit layouts:
  - The correlation between the sums of backward-letter indices at the two steps is −0.352.
  - The pair (step 1 'CD', step 2 'AB') occurs 9 times, ('AB', 'AB') once, and ('CD', 'CD') twice.
- Consider a model with only a global letter prior and a continue rate per policy, with no content and no history. It reproduces:
  - each policy's per-graph exact return, with correlation 0.974–0.996;
  - the paper's covariance terms: starting −0.87 pp (paper −0.88) and masked_43 −7.36 pp (paper −7.39).
- masked_43's post-turn letter prior is [95.3, 1.0, 3.4, 0.3].

**Expected** (`seed43`): see the table printed by the check. The key rows are:

```
starting  | prior-model exact 22.26 | cov -0.87 | actual 22.70 | corr 0.995
masked_43 | prior-model exact 16.78 | cov -7.36 | actual 17.75 | corr 0.996
```

**Why it matters.** [methods-results.tex:65](../paper/methods-results.tex#L65) says "The association between the two steps explains the reversal across aggregates" but does not say where the association comes from. It comes from the environment's letter layout, which a press-A policy turns into a large negative covariance. The "−2.19 pp direction" term in critique-response has the same source.

**Falsified if** corr(actual, model) < 0.9 for masked_43, or the covariance differs from the paper's by more than 1 pp.

---

### F7. The neutral-prompt control sits at the letter-blind level under both prompts

**Claim.**
- [nested-search-results.tex:15](../paper/nested-search-results.tex#L15) reports 50.78% (neutral prompt) against 50.93% (original prompt).
- Both numbers are the mass on the 2 correct letters, averaged over post-turn steps 5 and 6. At those steps 2 of the 4 legal letters are correct, so 50% is the menu-blind level.
- The check shows that the two prompts do not differ. It does not show that "the prompt still supports ordinary backward moves".

**Expected** (`neutral`). Starting policy, steps 5–6: neutral 50.78%, original 50.93%; P(correct|legal) 52.75 / 52.58. Only 16 layouts are used.

**Falsified if** the steps averaged are not 5–6, or the legal set there is not 4 letters with 2 correct.

---

### F8. Root cause for retracing: SFT targets always pick the lower letter of each parallel pair

**Claim.**
- `graph_train.target_trace` uses `Episode.toward(target)`, which returns the *first* matching letter, i.e. the lower letter of each parallel pair.
- So the retracing SFT targets are:
  - 4-edge nodes: A 50 / B 31 / C 18 / **D 0**, the same for forward and backward targets;
  - leaves (2 edges): always A;
  - the fork (5 edges): A 37 / B 29 / C 19 / D 15 / E 0.
- The starting retracing policy's post-turn prior, [35.9, 40.7, 22.1, 1.3], matches this pattern: D is essentially never chosen.
- At the 6-edge nested fork, which never appears in SFT, E and F get 0.2–0.3%.
- By design, retracing SFT never contains DEAD. Nothing in it rewards reading direction labels after DEAD, and its letter targets are uninformative about direction.

**Expected** (`sft_targets`, seed-42 SFT seed range):

```
backward menu size 2: A=100.0%
backward menu size 4: A=49.6% B=31.4% C=18.9% D=0.0%
forward  menu size 4: A=50.4% B=31.8% C=17.8% D=0.0%
forward  menu size 5: A=36.7% B=28.9% C=19.1% D=15.2% E=0.0%
```

**Supporting evidence that the model can learn label-following.**
- The Countdown pilot's format SFT included retreats from DEAD.
- `runs/countdown-pd-seed42/smoke-retry/metrics.jsonl`, event `format_after`, reports `forced_return.returned = 0.917` on its 12-graph check, against 0.167 before SFT.
- So under direct supervision the 0.5B model learns to follow the labels, and the post-GOAL-only retracing SFT did not teach it to.

**Falsified if** `retracing_examples` chooses targets by some other rule. Read [graph_retrace.py:26-46](https://github.com/UltraSpiral/cs2823-grpo-backtracking/blob/a804678f6db1a9739bf5d8ab497db7059bf604f6/graph_retrace.py#L26-L46) and `target_trace` in `graph_train.py`.

---

### F9. The tabular control is not a working positive control

**Claim.**
- In `runs/tabular-control/results/summary.json`, the standard arm's changes on training depth-3 states are tiny:
  - first-correct: 9e-6 to 1.5e-5;
  - continuation: 1.2e-6 to 9.4e-6;
  - returned: 3.7e-7 to 2.9e-6.
- Two things in `graph_tabular.py` cause this:
  - The table key is (graph seed, full observation string including attempts left, backtracked flag), so states rarely recur.
  - `LEARNING_RATE = 0.1` with the 1/(T·N·len) scale gives tiny steps.
- The masked arm's zero change on post-turn keys holds by construction (`assert not state[-1]`).

**Why it matters.**
- [methods-results.tex:71](../paper/methods-results.tex#L71) says "Standard updates reached and changed some post-turn states on the training graphs." That is true, but the changes are about 1e-6.
- So the control does not show that it could detect a meaningful effect.

**Falsified if** the summary values differ from the above.

---

## 3. Context already known (wording only, no new analysis)

These are visible in the `training` check. Mostly the paper already handles them.

- **Prompt-only masking learned mostly from groups with no successes.** 12 of its 17 active updates had zero retained successes, so the move cost was the only signal. The tied-failure block exists because of this.
- **SFT-start runs backtrack in most rollouts.** Shortest-path and retracing runs execute a backward move in 84–94% of training rollouts (`backward_rate`), mostly while wandering. Masked retracing therefore had 8, 5 and 5 active updates, against 12 for standard.
- **Step count, not trajectory count, sets the update size.** Pre-clip gradient norms are 2–114 against a clip of 1. With a fresh AdamW, how far the weights move depends on the number of steps, not the number of trajectories. The dose-matched arm matches steps, so the raw-budget comparison is the only one this affects.

---

## 4. Fix plan

### Tier A: analysis (CPU only, new files)

**A1. Letter-baseline module.** Turn `critique_checks.py` into `graph_letter_baseline.py`, with outputs in `runs/letter-baseline/`.

For each audit (direction-audit retrace and prompt, reward-direction seeds 72–74, schedule blocks 0–3, and the nested fork), report per policy:
- the letter prior;
- P(correct|legal);
- the prior-only prediction;
- the **content residual**, with a graph-bootstrap 95% CI (resample layouts, 10,000 draws, fixed seed; follow the bootstrap convention in `graph_reward_direction_report.py`);
- R².

For the nested search, report per policy:
- the blind walker (goal, STOP, budget, reached fork), seeded, with at least 40 reps per layout and history;
- the two-part STOP / letter Shapley attribution.

Write `runs/letter-baseline/summary.json` and `paper/letter-baseline-tables.tex`.

*Acceptance:* reproduces this document's numbers to rounding, gives identical output on rerun, and the README gets a section with the command.

**A2. Add reference lines to every direction table and figure.** Each place that reports P(back|legal) should also show:
- the 50% letter-blind reference;
- the prior-only prediction;
- the content residual.

This covers the reward-direction table, the schedule table and the critique-response audit. Put the new columns in new table files, or extend generators that are not frozen.

### Tier B: paper text (edit `.tex` directly; these files are not frozen)

The wording is up to you, but each item must convey the content stated. Every new number must trace to `runs/letter-baseline/summary.json`.

| # | Location | Required change |
|---|---|---|
| B1 | [abstract.tex](../paper/abstract.tex) | Say the recovery gain is reproduced by a walker that ignores menu and history, with STOP accounting for about 90–100% of it. Say no policy used direction labels or history. Qualify "Updates can improve recovery without directly using backward trajectories" as "through reduced stopping". |
| B2 | [methods-results.tex:65](../paper/methods-results.tex#L65) | Explain the source of the seed-43 covariance (F6): the anti-correlated letter layout × masked_43's 95% A prior. Cite the prior-only reproduction (−0.87 → −7.36). |
| B3 | [methods-results.tex:81](../paper/methods-results.tex#L81) | Reframe "masking increased the initial turn by 15.00 points" (F5). Only A and B are legal at the dead leaf; the gain is invalid-letter mass moving into A/B, and seed 43 alone contributes 55% of it (+24.9 of the +45.0 pp summed over the three seeds). |
| B4 | [critique-response.tex:31](../paper/critique-response.tex#L31) | Same as B3, and say the "−2.19 pp direction" term is letter-layout covariance, not label use. |
| B5 | [reward-direction-results.tex:7-8, 54](../paper/reward-direction-results.tex#L7) | Retitle and reframe (F4): tied failures shrink a forward preference to about 50%; the content residual goes from −5.5 to between −1.6 and +0.2; no policy exceeds the letter-blind level by more than 0.5 pp in these blocks. |
| B6 | [nested-search-methods.tex:49](../paper/nested-search-methods.tex#L49), [nested-search-results.tex:1-7](../paper/nested-search-results.tex#L1) | State that D = 0 is guaranteed for any position-only policy, so D cannot separate "ignores history" from "ignores the menu". Report the letter-prior R² and the exit split. Replace "leave open how much of the recovery gain…" with the walker attribution. |
| B7 | [nested-search-results.tex:15](../paper/nested-search-results.tex#L15) | Replace "This check shows that the prompt still supports ordinary backward moves" with: both prompts sit at the 50% letter-blind level, so the check shows the prompts do not differ. |
| B8 | [methods-results.tex:54, 71](../paper/methods-results.tex#L71) | Report the tabular control's magnitudes (about 1e-6) and say it does not demonstrate sensitivity, or replace it with a redesigned control (an optional Tier D item). |
| B9 | [methods-results.tex:86-87](../paper/methods-results.tex#L86) (Conclusion) | Add a limitation: SFT targets taught a letter-position prior (F8); the 0.5B retracing policies do not use direction labels after DEAD even when instructed; so this setup cannot yet tell whether masked GRPO improves *direction* on unseen histories. What it shows is that masked updates change STOP and letter habits at those states. |
| B10 | [review-revisions.tex:8](../paper/review-revisions.tex#L8) | Reword "found a 1.88 pp gain in backward choices" in line with B5. |

*Acceptance:* the paper builds with `pdflatex` from the project root (see the README), and no surviving sentence attributes a gain to "direction", "retreat" or "use of earlier failures" without the letter-blind comparison next to it.

### Tier C: GPU scoring of saved checkpoints (ask the user before submitting)

**C1. Menu-permutation test.** This is the direct test of F1, F2 and F5. Put it in a new file, `graph_permutation_eval.py`.

How to permute the menu:
- `Policy.prompt` (graph_train.py:36-50) rebuilds the history with `Episode(graph, …)`, so do not subclass Episode.
- Instead, build a **copy of the graph with a reordered `edges` list**. The topology stays the same, and letters are reassigned consistently at every node and across the whole history.
- Use two orders: `g2 = copy.copy(g); g2.edges = list(reversed(g.edges))`, and one seeded random permutation. The same works for `NestedGraph`.
- Edge indices in the observation text change too, which is fine.

How to reach the matched states:
- Map each historical action letter to its edge in the original graph, then to that edge's letter in the permuted graph.
- Replay those letters to reach the same prefixes.

What to score:
- All 7 logits at the direction-audit post-turn prefixes (same layouts and variants) and at the nested inner fork.

Metric:
- For each state and legal edge e, compute p_orig(e) and p_perm(e), the probability of the letter that names e under each order.
- Fit p_perm(e) = λ·p_orig(e) + (1−λ)·p_orig(letter now naming e in the original).
- λ ≈ 1 means the policy follows the menu content; λ ≈ 0 means it follows letter position.
- Report λ per policy with a graph-bootstrap CI.

Policies:
- Start with the 14 core checkpoints (7 retracing, 7 prompt-only).
- Then the 9 reward-direction checkpoints and the 12 schedule-replication checkpoints, if available.
- Also score the retracing start on its **own SFT distribution** (post-GOAL retrace prefixes, from the `graph_retrace` seed ranges). This shows whether SFT taught label-reading even in-distribution.

*Prediction, if this critique is right:* λ ≲ 0.1 for retracing policies, and clearly above 0 for prompt-only policies (with a forward preference).

*Acceptance:* save logits, a manifest with source hashes (follow the existing manifest pattern), and a report script.

### Tier D: redesign (new training; only if the user wants to continue the study)

- **D1. Debias the SFT targets.** In a new file (for example `graph_retrace_v2.py`), choose which parallel edge is the target uniformly with a fixed seed, or use a soft target over both correct letters. *Acceptance:* an adapted `sft_targets` check shows target positions spread evenly within each pair.
- **D2. Readiness gate before GRPO.**
  - The start must use direction labels *in its trained context*: λ ≥ 0.5 by C1 on post-GOAL retrace prefixes. Its post-DEAD behavior should be measured, not trained.
  - Without this, masked versus standard GRPO can only move STOP and letter habits, which is what the current grid shows.
  - Keep the Countdown-pilot lesson: SFT must not contain retreats from DEAD.
- **D3. Optional: assign letters per node.** Assign letters at random per node (seeded by graph seed and node) to remove the F6 cross-step anti-correlation. This needs a new Episode or Policy pair, because `Policy.prompt` hard-codes `Episode`.
- **D4. Rerun.** Run the retracing masked and standard grid (3 seeds) from the D1/D2 start, with A1 and C1 as standard outputs. Use `sbatch` with `--requeue` on `kempner_requeue`, set the output and checkpoint directories explicitly, and put checkpoints under `lab-storage/rl-checkpoints/`.

---

## 5. What still holds (do not over-correct)

- **Masking is implemented correctly.**
  - `python graph_optimizer_checks.py` passes: a discarded trajectory's reward cannot change gradients, weights or AdamW state.
  - The nested manifest's `mask_audit` records zero backward trajectories in the masked losses.
- **Masked updates do change behavior at post-DEAD states that never enter their loss.** They do it through shared STOP and letter-habit parameters. In that weak sense, "no change" is ruled out.
- **The paper's own hedges were right.** STOP explained much of the frozen gain, and D stayed near zero. This critique explains *why*, and finds that the remaining "direction" effects are letter habits.
- **The reported numbers reproduce.** These checks recover 3.86%, 12.52%, −0.88 / −7.39, 50.78 / 50.93 and +15.00 from the saved files.

## 6. Limits of this critique

- All evidence comes from saved logits and actions; no new model calls were made. C1 is the direct confirmation.
- The blind walker is fit to the same replays, so it shows sufficiency, not necessity.
- R² and the content residual measure different things; see the F2 caveat.
- The core grid covers seeds 42–44 only. The reward and schedule blocks were checked separately, with the same conclusion.
