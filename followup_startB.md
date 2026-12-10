# Follow-up after office hours: everything on start B (Phase 9)

Started 10 December 2026, 20:19 UTC. Run by the "experiment executor" session on Marc's instruction. This file holds the design (written before any run was launched), the spend ledger, the log and the results.

## Why

Office hours (4 December) and a re-reading of the poster showed a confound: Results 1 and 2 start from model B (`fork-starts/canonical-seed45/step-960`), Result 3 from model A′, Result 4 from model D (A′ plus a give-up habit). So "the turn mask fails where the resume mask works" changes the mask and the starting model at once, and "Result 4 gains more than Result 2" compares two different starts. Lily Zhang also asked for a leaky mask and for a look at what the supervised start does before GRPO.

Start B is the only start whose weights are still on disk (laptop). All runs below start from it.

## Design, fixed before any run (20:19 UTC, 10 December)

Common settings, identical to the existing fork runs: `longrun train`, 300 groups of 48, temperature 1.7, learning rate 3e-6, fast update, evaluation every 25 groups at temperature 1, original ("instructed") prompt, menu-shuffle test at the end (post-goal suite), checkpoint saved, GRPO seeds 42, 43, 44. Output under `runs/runpod/p9/`. GPU: A100 SXM 80 GB (the card of Phase 7; the existing start-B runs of Experiment 1 ran on A40s, so step-0 values can differ in the last digit).

**Experiment 9a: resume mask on start B (6 runs).** Arms `resume-masked` and `random-drop-resume`, same code and flags as the `*-startA-*` runs. Compared with the existing `standard` and `masked` (turn mask) runs on B.
- Primary measures: P(untried branch) at the fork after a return, and success after a dead end, at the last evaluation.
- Pass criterion (as Experiment 7/8): in at least two of three seeds, (a) P(untried) ends at least 0.20 above its start value, (b) success after a dead end ends at least 0.20 above its start value (0.008), (c) the end-of-run shuffle score is at least 0.7 on return and forward states. Mask check: the replay of the saved attempts must find zero kept attempts that contain a resume.
- Expectation, written now: B returns to the fork and then stops (stop after a dead end 0.96). Under the resume mask those stops are kept and all fail, so STOP at the fork should fall. I do not know whether the freed probability goes to the untried branch, to the searched branch, or to walking back to the start. This test can fail; both outcomes are reported.

**Experiment 9b: leaky turn mask on start B (12 runs).** New module `backtracking/leaky.py` (no existing file changed): the turn mask, but each attempt with a backward move is kept with probability `leak`, by an independent coin (own random stream). leak 0 is the turn mask and leak 1 is standard GRPO; both exist already. Levels 0.01, 0.05, 0.20, 0.50, three seeds each.
- Measures: unaided success and success after a dead end at the last evaluation, per level and seed.
- No pass criterion: this is a dose-response measurement. Expectation: success rises with the leak; I do not know where it starts to rise. 0.001 (Lily's example) is not run: about 6,000 of a run's 14,400 attempts contain a backward move, so it would let through about 6 attempts.
- If time runs short, the third seed of each level is dropped first, then level 0.50.

**Experiment 9c: give-up version of B, then the turn mask (3 runs).** Start "BD": the recipe of start D applied to B: `fork_start patch --init <B> --seed 45 --mix --repeat 3 --check-at 8,16,32,64,128`. Selection rule, fixed now: step 128 (D's step) if it passes the gates (shuffle at least 0.7 on return and forward states, valid letters at least 0.85, P(backward at the dead leaf) at most 0.30); otherwise the candidate with the most steps that passes. All candidates are reported. D's saturation rule (STOP below 0.999) is not applied, because it proved too strict (Phase 7 log, 19:55 UTC). Then `masked` (turn mask), seeds 42 to 44.
- Prediction: the turn comes back (P(backward at the dead leaf) rises by at least 0.5 in three of three seeds) and unaided success ends below 0.55, because B has nothing behind the turn. If success rises as on D (0.57 to 0.62), the explanation "D's gain came from A′'s recovery skill" is wrong and the report says so.

**Checks on every run:** PASSED marker and summary event; shuffle score at the end; stop split (start B or BD against the trained checkpoint); replay of all saved attempts against the mask.

**Item 4 (no GPU run):** the stopped pod `grpo-bt-p8` (`l91s1fnpmwf8da`) could not be started at 20:15 UTC ("not enough free GPUs on the host machine"). Retried later; see the log.

## Spend ledger (limit 15 USD, set by Marc on 10 December; raised to 18 USD by Marc at about 21:15 UTC)

| Pod | Type and price | From (UTC) | To (UTC) | Hours | USD |
|---|---|---|---|---|---|
| `lild7ujpm3jflw` `grpo-bt-b1` | A100 SXM 80 GB secure, US-MD-1, 2.19/h | 20:18 | 21:45 | at most 1.45 | at most 3.2 |
| `ss44usb72fdnou` `grpo-bt-b2` | A100 SXM 80 GB secure, US-MO-1, 2.19/h | 20:18 | 21:44 | at most 1.43 | at most 3.2 |
| `5cqvhs8inm3dz2` `grpo-bt-b3` | A100 SXM 80 GB secure, 2.19/h | 20:18 | 21:45 | at most 1.45 | at most 3.2 |
| `7wbfzzf14qg57b` `grpo-bt-b4` | A100 SXM 80 GB secure, US-KS-2, 2.19/h | 20:18 | 21:46 | at most 1.47 | at most 3.3 |
| Total | | | | | **at most 12.9** (limit 18) |

The USD column is an upper bound from creation to deletion times. RunPod's billing records at 21:47 UTC only covered the hour 20:00 to 21:00 (1.11 to 1.12 USD per pod, about 30.4 billed minutes each, so billing began about 11 minutes after creation); the real total is therefore near 11.5 to 12.9 USD. All four pods were deleted and the pod list at 21:46 UTC shows no `grpo-bt-b*` pod.

A40 and A6000 (cheaper, and the card of Experiment 1) had no stock at 20:18 UTC; community A100s had none either.

## Log

- **20:19 UTC.** Four pods created (8.76 USD/h together). Design above written before any run.
- **20:28–20:29 UTC. 18 runs launched** (9a and 9b) plus the give-up build, five jobs per card: b1 resume-masked 42/43/44 and random-drop-resume 42/43; b2 random-drop-resume 44, leak 0.05 x3, leak 0.20 seed 42; b3 leak 0.20 seeds 43/44, leak 0.01 x3; b4 leak 0.50 x3 and the give-up build. Before launch: base model hash `88c14255…` matches the manifest on all four pods; start-B weights hash `c420bbe4…` matches the laptop copy on all four; `longrun.py`, `env.py`, `leaky.py` hashes match the laptop; libraries torch 2.8.0+cu128 and transformers 5.25.0 (as in Phase 7); dead-man timer 4 h on each pod. Leaky-mask test on a pod (random play, 400 groups): leak 0 returns exactly the turn mask's kept set, weights and status, leak 1 exactly standard GRPO's; attempts without a backward move are always kept; keep rates 0.0094 / 0.0474 / 0.1991 / 0.5027 for leak 0.01 / 0.05 / 0.20 / 0.50; same seed gives the same coins.
- **20:30 UTC. Step-0 evaluation of start B on the A100 (all 18 runs agree):** unaided success 0.469; success after a dead end 0.011 (3 of 261; the A40 runs of Experiment 1 had 2, 0.008); turn at the dead leaf 0.811. **Fork probe after a return, measured on B for the first time: STOP 0.999, untried branch 0.000, searched branch 0.000, backward 0.000.** So B is saturated on STOP at the fork: a much harder case for the resume mask than A′ (untried 0.417).
- **20:38 UTC. Give-up candidates from B** (`fork-starts/patchmix3-seed45`; return shuffle / forward shuffle, valid, unaided success, P(backward) / P(STOP) at the dead leaf, success after a forced turn): step 8: 0.998 / 0.992, 1.000, 0.463, 0.00008 / 0.99992, 0.000. Step 16: 0.993 / 0.985, 0.997, 0.455, 0.00198 / 0.99802, 0.002. Step 32: 0.277 / 0.636 (fails the shuffle gate), 0.955, 0.307, 0.00003 / 0.99998, 0.000. Step 64: 0.998 / 0.967, 0.996, 0.486, 0.000003 / 0.999997, 0.000. Step 128: 0.981 / 0.992, 0.998, 0.531, below 0.0000005 / 1.000000, 0.000. By the logged rule **start BD128 = step 128** (passes the gates). Every candidate has success after a forced turn of about 0: B has nothing behind the turn, give-up habit or not.
- **20:39 UTC. Secondary start added before any 9c run was launched: BD16 = step 16.** Reason: at step 128 STOP at the dead leaf is 1.0 to six digits, so the turn mask may get no gradient there and a missing turn would say nothing about B. D's own rule (STOP below 0.999) would have excluded step 128. Step 16 is the only passing candidate with STOP below 0.999 (0.998; start D had 0.9964). Both starts are run with the turn mask, seeds 42 to 44, and both are reported. The 20:19 prediction applies to each.
- **20:38 UTC.** `masked-startBD128` seeds 42 and 43 launched on b4. The two give-up checkpoints (steps 16 and 128) were copied from b4 to b3 pod-to-pod; hashes equal on both pods (`0f530f1c…`, `91c93090…`).
- **20:47 UTC, interim (nothing final).** Resume mask on B at step 50: success 0.729 / 0.758 / 0.816, P(untried) 0.567 / 0.622 / 0.528 from 0.000. BD128 under the turn mask at step 75: turn still 0.000 in both seeds (the saturation feared at 20:39).
- **21:00 UTC.** A queue script on each pod (`/workspace/queue_remote.sh`) launches waiting jobs when a slot is free and, when no training job is left, runs the stop split of every finished run. Queued on b3: `masked-startBD16` seeds 42 / 43 / 44, then `masked-startBD128` seed 44. A monitor on the laptop reads all pods every 15 minutes. `grpo-bt-p8` start retried at 20:33 UTC: refused again (no free GPU on its host).

- **21:44–21:46 UTC. All 24 runs finished (300 groups, PASSED marker, summary event, stop split each).** Each pod was copied to the laptop twice and every result file (metrics, shuffle file, PASSED, stop split, logs; 20 + 37 + 45 + 49 files) was compared by SHA-256 with the pod: all equal. Then the four pods were deleted (b2 21:44, b1 and b3 21:45, b4 21:46) and the pod list confirmed it. Model weights of the 24 trained runs and of the give-up starts (steps 16 and 128) were **not** copied: the laptop had 2.4 GB free and each checkpoint is 1.9 GB. Their hashes are in the 20:38 entry; the give-up build is deterministic from start B (seed 45).
- **21:46 UTC.** `grpo-bt-p8` start tried a third time: refused again ("not enough free GPUs on the host machine"). Item 4 is not done.
- **21:47 UTC.** `python -m backtracking.p9_checks runs/runpod/p9 --json runs/runpod/p9-checks.json` over all 24 runs. Flag mismatches between the saved keep-flags and the replayed mask: 0 in every run.
- **22:40 UTC. 9d (see "Addition 9d" below): two pods created**, `7wkybdlv72ntt5` `grpo-bt-c1` (US-KS-2) and `d92qg148520szy` `grpo-bt-c2` (US-MD-1), A100 SXM 80 GB secure, 2.19 USD/h each. Billing records now show 11.79 USD for the four earlier pods (2.95 each), replacing the "at most 12.9" bound in the ledger.
- **22:48 UTC. Six 9d runs launched**, three per card: c1 `standard` 42, `standard` 43, `masked` 42; c2 `standard` 44, `masked` 43, `masked` 44. Before launch on both pods: base model hash `88c14255…`, start-B weights `c420bbe4…`, `longrun.py` `6fa5d5d1…`, `env.py` `13a14f19…` equal to the laptop; torch 2.8.0+cu128, transformers 5.25.0; dead-man timer 80 minutes. The queue script runs the stop splits when training ends.
- **23:28 UTC. 9d finished.** Training ended 23:20 (c2) and 23:22 (c1), stop splits after. Both pods copied twice and compared by SHA-256 with the pod (132 files each, all equal), then deleted at 23:28; the pod list shows no `grpo-bt-c*` pod. Pod time 22:40:45 to about 23:28:15, so at most 0.79 h x 2 x 2.19 = 3.47 USD; total with the 11.79 USD billed earlier: **at most 15.3 USD of 18**. `p9_checks` rerun over all 30 runs into `runs/runpod/p9-checks.json`; flag mismatches 0.

## Addition 9d: standard GRPO and the turn mask on start B again, with the fork probe (design written 22:40 UTC, 10 December, before launch)

Requested by the main session on Marc's go-ahead. The Experiment 1 runs of these two arms on B (A40 cards) predate the fork probe, so the paper has no fork-probe values for them. Six runs: arms `standard` and `masked` (turn mask), seeds 42 / 43 / 44, start B, every setting and flag identical to the 9a runs (300 groups of 48, temperature 1.7, learning rate 3e-6, evaluation every 25 groups with the fork probe, shuffle test at the end, checkpoint saved for the stop split), A100 SXM 80 GB, three runs per card on two cards (`grpo-bt-c1`, `grpo-bt-c2`). Outputs `runs/runpod/p9/standard-startB-seed{42,43,44}` and `runs/runpod/p9/masked-startB-seed{42,43,44}`. Checks as for the other Phase 9 runs; the replay must find zero kept attempts with a backward move under the turn mask. No pass criterion: this is a repeat for a missing measurement. Expectation: success ends near the Experiment 1 values (standard 0.91 to 0.98, turn mask 0.48 to 0.51) and under the turn mask P(untried) at the fork stays near its start value. Both outcomes are reported, and so is any difference from the A40 runs. Spend so far 11.79 USD (billing records); these two cards cost 4.38 USD/h together and carry an 80-minute dead-man timer so the total stays under 18.

## Results

All numbers are the last evaluation (group 300, temperature 1, 512 attempts) unless stated; seeds in the order 42 / 43 / 44. Source: `runs/runpod/p9-checks.json` (per-evaluation curves, fork probe, replay counts, counts per 25 groups) and `runs/runpod/stopsplit/*startB*.json`, `*startBD*.json`.

Start B at step 0 (A100): unaided success 0.469; success after a dead end 0.011 (3 of 261); P(backward) at the dead leaf 0.811; fork probe after a return: STOP 0.99942, searched branch 0.00026, backward 0.00025, untried branch 0.00007.

Reference, existing runs from the same start B (Experiment 1, A40): standard GRPO ends at 0.967 / 0.908 / 0.980 (success after a dead end 0.928 / 0.817 / 0.965); the turn mask ends at 0.510 / 0.504 / 0.475 (after a dead end 0.009 / 0.004 / 0.000).

### 9a. Resume mask on start B: passes in 3 of 3 seeds

| Arm | Success | After a dead end | P(untried) at the fork | Shuffle return / forward | Kept attempts with a resume |
|---|---|---|---|---|---|
| resume mask | 0.898 / 0.975 / 0.951 | 0.800 / 0.948 / 0.908 | 0.701 / 0.991 / 0.845 | 1.00/1.00, 0.95/0.98, 0.98/1.00 | 0 / 0 / 0 |
| random drop, same number | 0.850 / 0.971 / 0.955 | 0.688 / 0.938 / 0.912 | 0.841 / 0.994 / 0.941 | 0.98/0.99, 0.96/1.00, 0.99/1.00 | 1126 / 1568 / 1842 |

- Criterion (a) P(untried) +0.20: met in 3/3 (from 0.00007). (b) success after a dead end +0.20: met in 3/3 (from 0.011). (c) shuffle at least 0.7: met in 3/3. Mask check: zero kept resumes in all three runs. **Pass.**
- So the result of Experiment 3 holds from the same start as Experiments 1 and 2. On start B, with the same settings: standard 0.95 mean, resume mask 0.94, turn mask 0.50. The mask is the only thing that differs between those rows (the turn-mask and standard rows ran on A40 cards).
- The resume mask does about as well as dropping the same number of attempts at random (0.94 against 0.93 mean), and nearly as well as standard GRPO.
- What the kept attempts show (replay): attempts that were back at the fork and kept: 2225 / 1061 / 1715, of which **0 succeeded**. Their next move: walk back toward the start 1638 / 481 / 1102, STOP 416 / 230 / 174, re-enter the searched branch 165 / 341 / 430, untried branch 0 (by construction). Every one of these options is seen and fails; the untried branch is the only option at the fork that is never punished.
- Dropped per 25 groups (equal to the attempts with a resume): seed 42: 68, 272, 316, 387, 357, 517, 446, 457, 323, 407, 440, 522; seed 43: 169, 304, 439, 504, 614, 499, 541, 527, 665, 559, 635, 591; seed 44: 179, 380, 406, 496, 462, 440, 410, 546, 378, 427, 315, 545 (of 1200 each). In groups 1 to 25 the mask therefore removes only 6 to 15 percent of attempts, and 331 to 357 kept attempts were back at the fork. At temperature 1.7 the model already resumes in 68 to 179 of the first 1200 attempts although the probe at temperature 1 gives the untried branch 0.00007.
- Stop split (success with STOP removed at the start is 0.664): gain 0.430 / 0.506 / 0.482, of which STOP use 0.281 / 0.324 / 0.334 and letter choice 0.148 / 0.182 / 0.148. About two thirds of the gain is "no longer stops early".
- P(backward) at the dead leaf moves a lot during these runs (for example seed 43: 0.81, 0.12, 0.87, 0.99) and ends at 0.63 / 0.89 / 0.85; the rest at the end is mostly invalid or forward letters, not STOP.

### 9b. Leaky turn mask on start B: a few percent of leak is enough

| Leak | Success | Mean | After a dead end | P(untried) | Kept attempts with a backward move (of 7,250 to 7,710 sampled per run) | Shuffle return (min) |
|---|---|---|---|---|---|---|
| 0 (turn mask, existing) | 0.510 / 0.504 / 0.475 | 0.496 | 0.009 / 0.004 / 0.000 | not measured | 0 | |
| 0.01 | 0.752 / 0.514 / 0.576 | 0.614 | 0.485 / 0.028 / 0.188 | 0.563 / 0.001 / 0.356 | 78 / 92 / 79 | **0.44 (seed 44 fails the gate)** |
| 0.05 | 0.848 / 0.811 / 0.801 | 0.820 | 0.705 / 0.628 / 0.608 | 0.573 / 0.559 / 0.560 | 368 / 412 / 408 | 0.98 |
| 0.20 | 0.955 / 0.945 / 0.834 | 0.911 | 0.911 / 0.882 / 0.676 | 0.885 / 0.897 / 0.695 | 1438 / 1550 / 1467 | 0.89 |
| 0.50 | 0.932 / 0.914 / 0.832 | 0.893 | 0.858 / 0.819 / 0.698 | 0.954 / 0.918 / 0.743 | 3770 / 3831 / 3668 | 0.91 |
| 1 (standard, existing) | 0.967 / 0.908 / 0.980 | 0.952 | 0.928 / 0.817 / 0.965 | not measured | all | |

- Kept fractions of backward attempts match the nominal leak (78 of 7693 = 0.010, and so on).
- **Leak 0.01 is at the edge.** Seed 42 learns it (0.752, P(untried) 0.563) from 78 leaked attempts, 17 of them successful. Seed 43 does not move (0.514; P(untried) 0.001; STOP at the fork 0.994), the same end state as the turn mask. Seed 44 rose to 0.76 by group 250 to 275 and fell to 0.576 at group 300, and its shuffle score on return states is 0.44, below the 0.7 gate: its policy depends on letter identity and it must not be used for a positive claim.
- **Leak 0.05 is enough in all three seeds** (0.80 to 0.85), and 0.20 reaches standard GRPO's level in two of three seeds. 0.20 and 0.50 are not distinguishable with three seeds (seed 44 is the lowest at both).
- Reading: the turn mask's failure on B is not robust to a small leak. Seeing about 400 backward attempts in a run of 14,400 (and far fewer successful ones) is enough to build the full strategy. The strict mask matters; an almost-strict one is a different treatment.
- Stop split, letter part of the gain: 0.063 / 0.023 / −0.042 (leak 0.01), 0.117 / 0.094 / 0.089 (0.05), 0.160 / 0.183 / 0.094 (0.20), 0.173 / 0.165 / 0.097 (0.50).

### 9c. Give-up version of B, then the turn mask

| Start | Success start → end | P(backward) at the dead leaf start → end | After a dead end (end) | Fork probe at the end: untried / STOP | Shuffle return / forward |
|---|---|---|---|---|---|
| BD128 (by rule) | 0.531 → 0.537 / 0.525 / 0.457 | 0.000 → 0.978 / 0.862 / 0.967 | 0.027 / 0.065 / 0.005 | 0.007 / 0.990, 0.049 / 0.919, 0.000 / 1.000 | 0.91/0.95, 0.88/0.91, 0.90/0.95 |
| BD16 (secondary) | 0.455 → 0.553 / 0.559 / 0.490 | 0.002 → 1.000 / 0.982 / 0.992 | 0.102 / 0.165 / 0.054 | 0.268 / 0.381, 0.354 / 0.213, 0.238 / 0.480 | 0.78/0.94, 0.91/0.95, 0.87/0.95 |

- **BD128: both parts of the prediction hold.** The turn comes back in 3/3 (late: around group 200, 125 and 100, after a long stretch at 0.000), and unaided success ends below 0.55 in 3/3 with no gain (+0.006 / −0.006 / −0.074). The model turns, returns to the fork and stops there, as B did.
- **BD16: the turn part holds (3/3, within 25 groups); the success part fails narrowly in 2 of 3 seeds** (0.553 and 0.559 against the 0.55 line; 0.490). Success rises by 0.098 / 0.104 / 0.035. The stop split puts all of that gain on STOP use (0.104 / 0.135 / 0.096) and none on letter choice (−0.007 / −0.031 / −0.061). Success after a dead end ends at 0.05 to 0.17 and P(untried) at 0.24 to 0.35, so some resuming does appear under the turn mask from this start, although every attempt with a backward move was dropped (0 kept in all six runs).
- Reading: from a give-up version of B the turn mask restores the turn, as on D, and what follows the turn is close to what B already had (stop at the fork), not D's level (0.57 to 0.62). This supports "D's gain rested on what A′ already did after a turn". BD16 shows it is not all-or-nothing: both starts begin with STOP at the fork at 0.9999 or above and success after a dead end at 0.000, but during the turn-mask run from BD16 STOP at the fork falls to 0.21 to 0.48 and a small recovery (0.05 to 0.17 after a dead end) appears, while from BD128 STOP stays at 0.92 to 1.00. D's own start-to-end numbers are in the Phase 7 files for the side-by-side.

### 9d. Standard GRPO and the turn mask on start B again, with the fork probe (A100)

| Arm | Success | After a dead end | Fork probe at the end: untried / STOP | P(backward) at the dead leaf | Shuffle return / forward | Kept attempts with a backward move |
|---|---|---|---|---|---|---|
| standard | 0.975 / 0.957 / 0.955 | 0.949 / 0.912 / 0.911 | 0.972 / 0.005, 0.926 / 0.000, 0.940 / 0.000 | 0.178 / 1.000 / 0.485 | 1.00/1.00, 0.92/0.96, 0.96/0.99 | all (7336 / 7423 / 7309) |
| turn mask | 0.512 / 0.490 / 0.475 | 0.021 / 0.009 / 0.008 | 0.0155 / 0.973, 0.0052 / 0.989, 0.0089 / 0.979 | 1.000 / 1.000 / 1.000 | 0.95/0.97, 0.95/0.97, 0.96/0.97 | 0 / 0 / 0 |

- Both arms reproduce the Experiment 1 values from A40 cards (standard 0.967 / 0.908 / 0.980; turn mask 0.510 / 0.504 / 0.475).
- **Under the turn mask the fork decision barely moves:** P(untried) goes from 0.00007 to 0.005 to 0.016 and STOP at the fork from 0.9994 to 0.973 to 0.989 over 300 groups. It is not exactly frozen: STOP falls by 0.01 to 0.03 and the untried branch gains most of that. Under standard GRPO P(untried) passes 0.5 by group 50 to 75 and ends at 0.93 to 0.97.
- Under the turn mask the model still resumes in 355 to 427 of 14,400 sampled attempts (about 30 per 25 groups, flat over the run); all are dropped.
- Stop split: turn mask gain 0.043 / 0.021 / 0.006 (STOP part 0.023 / 0.021 / 0.021); standard gain 0.506 / 0.488 / 0.486 = STOP part 0.271 / 0.320 / 0.303 + letter part 0.234 / 0.168 / 0.184.
- **The dead-leaf probe is not a good turn measure on trained models.** Under standard GRPO it ends at 0.18 / 1.00 / 0.49 with the remainder on invalid letters (0.82 for seed 42), while in free play the model turns after every dead end (`turn_after_dead` 1.0) and success is 0.96 to 0.98. The same applies to the mid-run swings of this probe noted in 9a and 9b: turn claims should use `turn_after_dead`.

### Not done / limits

- Item 4 (`grpo-bt-p8`) could not be started (three attempts).
- Trained weights of Phase 9 were not kept (disk space); behaviour files and all metrics are.
- The 9a/9b/9c runs are on A100 cards; the Experiment 1 reference rows on A40 cards. Step-0 values differ in one count (3 against 2 of 261).
- Three seeds per cell; differences between neighbouring leak levels above 0.05 are within seed spread.
