# Project status (2026-12-02)

## Question
Can GRPO improve backtracking when every rollout containing a backward move is dropped from the update ("masked GRPO")? Task: graph search with Qwen2.5-0.5B. The paper is `paper/methods-results.tex` (PDF: `paper/methods-results.pdf`).

## Where the paper stands (three parts)
1. **First attempt (core results, nested search).** Masked GRPO raised recovery from dead ends, but reduced STOP explains 98–101% of the gain. The starting policy chose edges by letter position, not by the direction labels (menu-permutation test, λ ≈ 0), so it could not test direction.
2. **Diagnosis (`paper/label-reading.tex`).** Supervised training passes through a letter-position phase before it reads the menu. The original readiness check (validity + success) cannot see it; the permutation test can. Starts are now selected with a permutation gate (`runs/debiased-start`, `runs/transfer-starts`).
3. **Transfer test (`paper/transfer-results.tex`).** Standard GRPO (positive control) vs masked GRPO from label-reading starts, with decision rules frozen before any run.
   - Main grid (`runs/transfer`). One start: standard +65.7 pp in continuing a retreat after DEAD, masked +0.0 [−1.4, +1.5]. A second start: also no meaningful transfer. A third: the control failed.
   - Follow-ups (`runs/resume`, module `backtracking/resume.py`):
     - fork probe;
     - tied-failure reward (every failure scores 0);
     - a start whose supervised retraces enter the untried branch instead of stopping.

     The tied reward rescued the control on one start. Only 1 of 18 resume SFT seeds met the start rule.
   - **Result.** In all 6 comparisons whose control passed, masked GRPO changed the endpoint by −7.5 to +0.0 pp; standard GRPO raised it by 14 to 66 pp. All verdicts: no meaningful transfer (`paper/followup-tables.tex`).

## In progress: 1.5B replication (`backtracking/scale.py`)
The paper's main remaining limit is model size. The replication repeats the start study and the transfer grid with Qwen2.5-1.5B base (already in lab storage, revision `8faed761`, weights hash verified), changing nothing but the model.
- **Manifests.** Each is a copy of its 0.5B counterpart with only the model, seeds, starts, tasks, archive, and code hashes replaced. `scale check` asserts that every other key is identical (this passes on the smoke manifests).
- **Starts.** 12 SFT seeds (42–53) frozen up front, so no extension is chosen after seeing results. The starts are the first 3 qualifying seeds in seed order, under the same rule as 0.5B.
- **Grid.** Each start × {original, tied} reward × {standard, masked} × 3 GRPO seeds = 36 runs, with the same evaluation, fork probe, and decision rules.
- **GPUs.** H100/H200 only (80 GB). fp32 AdamW at 1.5B needs ~25 GB before activations, and the partition's A100s have 40 GB.

### Next steps
1. GPU pilot (`scale pilot`): memory and time per SFT step, GRPO group, and evaluation at 0.5B vs 1.5B; sets job time limits.
2. Freeze the start manifests, run the CPU checks, then a smoke run; queue the 12-seed study behind it.
3. Select starts → freeze the grid → check → 36 runs.
4. Report with the same rules; add a "does it hold at 1.5B?" subsection; update the abstract and conclusion.

Expected wall time: about half a day to a day, mostly cluster time. Risk: too few 1.5B seeds qualify. All 12 seeds are pre-registered to limit this.
