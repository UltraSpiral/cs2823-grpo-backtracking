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

## Paper (rewritten for readability, 2026-12-02)
`paper/methods-results.pdf`, 30 pages. Authors: Shlok Dholakia and Marc Walden.
- **Front matter.** Plain-language abstract and introduction. §2 has a picture of the game, an example of exactly what the model sees, and a glossary table of every term the paper uses.
- **Section shape.** Each results section opens with its question and closes with its answer. Command names are in the README only; table captions use the glossary terms.
- **Part I, First Attempt (§3–5).** Single-fork results; two-fork test; "Why the First Attempt Could Not Test Retreat Direction". Side analyses moved to Appendix B.
- **Part II, Diagnosis (§6).**
- **Part III, Transfer Test (§7–9).** Transfer test; follow-ups; the 1.5B section with placeholders.
- **Conclusion (§10).** Three lessons, limitations, and reproducibility.
- **Appendices A–F**, with a guide at the start.

1.5B results are marked in red as `[Pending: ...]` (macro `\pending`).

## In progress: 1.5B replication (`backtracking/scale.py`)
The paper's main remaining limit is model size. The replication repeats the start study and the transfer grid with Qwen2.5-1.5B base (already in lab storage, revision `8faed761`, weights hash verified), changing nothing but the model.
- **Manifests.** Each is a copy of its 0.5B counterpart with only the model, seeds, starts, tasks, archive, and code hashes replaced. `scale check` asserts that every other key is identical (this passes on the smoke manifests).
- **Starts.** 12 SFT seeds (42–53) frozen up front, so no extension is chosen after seeing results. The starts are the first 3 qualifying seeds in seed order, under the same rule as 0.5B.
- **Grid.** Each start × {original, tied} reward × {standard, masked} × 3 GRPO seeds = 36 runs, with the same evaluation, fork probe, and decision rules.
- **GPUs.** H100/H200 only (80 GB). fp32 AdamW at 1.5B needs ~25 GB before activations, and the partition's A100s have 40 GB.

### Update (2026-12-02, evening): fortifying the 1.5B replication
The 12-seed start study at the 0.5B learning rate (2e-5) finished with two problems.
1. **Save bug.** Seeds 48 and 53, the only seeds with a checkpoint meeting the start rule (at step 1600), crashed while saving it.
   - At 1.5B, fp32 weights (6.2 GB) exceed transformers' 5 GB default shard size, so they were split into two files, but the code expects one `model.safetensors`.
   - Fix: `backtracking/onefile.py` raises the limit (file layout only) and runs the frozen modules unchanged.
   - Both seeds are rerun from scratch under the same manifest. The grid also runs through `onefile`.
2. **Instability.** 4 of 12 seeds learned to read the labels (λ ≥ 0.8) and then lost it (λ < 0.3); 0 of 6 did at 0.5B.
   - Separately, 25 of 26 label-reading 1.5B checkpoints continue the retreat after DEAD more than 80% of the time (0.5B: 17 of 24). The 1.5B models seem to follow the prompt's instruction, which leaves little room on the main measure.

**Plan: robustness, no extensions.** Measures, start rule, and decision rules stay identical at both sizes.
- **Original run completed as pre-registered.** Reruns of seeds 48 and 53 (job `65640696`), then selection and the 2e-5 grid, chained automatically.
- **Learning-rate pilot** (`runs/scale/lr-pilot.json`, job `65640700`): 1e-5 and 5e-6 × seeds 60–63. Choice rule fixed before running, supervised results only: the rate with the most seeds that reach λ ≥ 0.8 and never drop below 0.5 afterward; ties to the larger rate.
  - If a rate is chosen, a 12-seed 1.5B study at that rate follows, with everything else unchanged and the change stated.
- **Same secondary measure at both sizes.** The fork probe is run on the 18 final checkpoints of the first 0.5B grid (job `65640715`), so every 0.5B and 1.5B grid reports the fork choice.

### Progress
- [x] **Model.** Weights hash matches the download record (revision `8faed761`); tokenizer identical to 0.5B.
- [x] **CPU checks.** `runs/scale/starts-full.json` differs from the 0.5B manifest only in the allowed keys, and all 12 seeds' 3,200 SFT examples equal the original recipe (`runs/scale/checks/check-starts-full.txt`).
- [x] **GPU pilot** (`runs/scale/pilot/pilot.json`, H100).
  - Peak memory at 1.5B: 28.9 GB for SFT and 40.5 GB for GRPO. That exceeds the 40 GB A100s, which confirms the H100/H200 restriction.
  - Slowdown vs 0.5B: 1.33× per SFT step, 1.75× per GRPO group, 2.33× per evaluation (7.4 min each).
  - Projected run times: about 45–50 min per SFT seed and 70–90 min per GRPO run. Job limits are set to 3 h and 4 h.
  - Untrained 1.5B base: 89% valid moves, 25% free success.
- [x] **Smoke run** of the start study (1 seed, 8 steps): completed end to end.
- [ ] **Start study:** 12 SFT seeds, job `65627222`, running.
  - Preliminary, first check only (step 40): 5 of 12 runs already partly or fully read the labels (λ 0.28–0.98). At 0.5B, every run had |λ| ≤ 0.05 at step 40.
- [ ] **Selection.** The pre-registered rule (`starts select`) picks the first 3 qualifying seeds. Then the grid is frozen and checked, and the 36 runs are submitted with a 4 h limit (chained automatically in the working session).
- [ ] **Report** with `resume report-grid`. Add a "Does it hold at 1.5B?" subsection to Part 3; update the abstract and conclusion.

Expected: start study about 1 h; grid about 1.5–2 h once GPUs are free. Risk: fewer than 3 of the 12 seeds qualify (at 0.5B, 3 of 6 did).
