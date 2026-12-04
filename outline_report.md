# Report outline (draft for review)

Main text 7 pages, then references and appendices. Sources are marked **[M]** (our branch, first tier) and **[S]** (Shlok's `main`, supporting tier, numbers rechecked against his raw files).

## 0. The story in five sentences

1. Theory says outcome reward alone can teach a model to backtrack, and GRPO analyses say a behaviour that is missing from the update gets no direct reward signal. Neither has been measured on a pretrained language model for a useful search move.
2. We train Qwen2.5-0.5B with GRPO on hidden-graph search and remove from the update every attempt that contains a chosen move.
3. When attempts with the move are kept, GRPO does build the backtracking strategy, and it carries over to graphs never trained on.
4. When they are removed, nothing transfers to situations that only arise after the move. But at a situation the kept attempts still visit, the move is strengthened anyway, because the kept failures push down every alternative (elimination).
5. One rule covers all results: **a masked update changes a decision only where kept attempts still make that decision.**

**Title:** *GRPO Strengthens a Successful Backtracking Step It Never Trains On*
**Subtitle:** Learning by elimination in hidden-graph search with Qwen2.5-0.5B

Wording used throughout: "the step" is the backtracking step a mask removes. For the resume mask it is the resume (back at the fork after a dead end, entering a branch). For the turn mask it is any backward move.

Authors: Marc Walden and Shlok Dholakia.

## Page budget

| Section | Pages |
|---|---|
| Abstract | 0.2 |
| 1 Introduction | 0.7 |
| 2 Related work and the gap | 0.6 |
| 3 Task and methods | 1.1 |
| 4 Result 1: with the move in the update | 0.7 |
| 5 Result 2: removed and never visited | 0.6 |
| 6 Result 3: removed but still visited (headline) | 1.4 |
| 7 Result 4: where elimination stops | 0.8 |
| 8 Discussion, limits, conclusion | 0.9 |

---

## Abstract

One paragraph: question, setup, the three outcomes (builds it / no transfer / elimination), headline numbers (untried branch 0.42 → 0.90–0.97, success 0.68 → 0.92–0.98, equal to standard GRPO), the rule, one sentence of limits.

## 1. Introduction

- **Motivation.** RL with checkable rewards makes models more reliable, but the evidence that it teaches new strategies is thin. Search is the natural test: recovering from a dead end needs several distinct decisions.
- **The specific question.** If a move never appears in any attempt GRPO updates on, can GRPO still change how the model uses that move?
- **Why the answer is not obvious.** Two published positions disagree (details in Section 2): "no reward term, so about zero change" against "a screened-out behaviour still broke out in 4 of 10 seeds".
- **What we do.** One paragraph: the task, the masks, exact probabilities at fixed test positions.
- **Contributions** (four bullets):
  1. Standard GRPO builds a backtracking strategy in a pretrained model on a hidden graph, and it generalises to unseen graph shapes. The first such test of the theory we could find.
  2. Removing the move's attempts gives no transfer to positions reached only after the move.
  3. The move is still strengthened at positions kept attempts visit, by elimination; shown with a lookup-table policy too, so shared weights are not needed.
  4. Two checks that any such claim should pass (menu-shuffle score; split of gains into "stops less" and "chooses better"), built after our own first result failed them.
- **Table 1 (small, end of intro): the four cases.**

| Is the move in the update? | Do kept attempts visit the decision? | What happens | Section |
|---|---|---|---|
| Yes | Yes | Strategy is built | 4 |
| No | No | No change | 5 |
| No | Yes | Move strengthened by elimination | 6 |
| No | Yes, briefly | One decision changes, then training goes silent | 7 |

## 2. Related work and the gap

Short, four paragraphs, each ending in what is missing. Only quotations already verified in our literature review are used.

- **Sharpening or new strategies.** Yue et al.; Wu et al.; Yang ("finishing, reliability, rarely reach"). Expansion appears only with scaffolding: Yuan et al.; Prakash and Buvanesh; Abdulsalam et al. ("the base model provides the ingredients; RL builds the procedures").
- **Learning to backtrack.** Theory: Wei and Kim (the fork graph we adapt; lookup-table policy), Yang et al. (hidden tree, staged emergence). In practice backtracking is installed first by supervision or the harness: Beresnev et al., Qin et al., BODHI. *Missing:* a pretrained language model trained by RL on a hidden graph. Beresnev et al. ask for the parts of a recovery to be measured separately; we do.
- **What GRPO does to behaviour outside the update.** Yu et al.: no direct reward term for an unsampled trajectory. Wong, Engels and Nanda: dropped a flagged behaviour's rollouts, it still broke out in 4 of 10 seeds. Ward et al. similar. *Missing:* a wanted strategy; every attempt containing the move removed; measurement of quality at fixed positions, not only rate.
- **Negative-only reinforcement.** Zhu et al.: training on failures alone raises correct answers by pushing down wrong ones; NOPO's warning that it does not say where the mass goes. *Missing:* this effect shown at one decision of a multi-step strategy, with the favoured move absent from the update.
- **Closing sentence: the gap.** Nobody has measured what GRPO does to a useful strategy step that is excluded from its updates. We do, and we find the route (elimination) and its boundary.

Not cited as an RL analysis: Ren and Sutherland (their framework excludes RL; our review flagged this).

## 3. Task and methods

- **Figure 1 (schematic, full width, new drawing).**
  - (a) The single-fork graph with the three decisions of a recovery marked on it: **turn** at the dead end, **return** to the fork, **resume** into the untried branch.
  - (b) What the model sees at one step (the menu prompt) and what each letter means.
  - (c) What each mask removes: four example attempts as rows, with a tick or cross under standard, turn mask, resume mask, random-drop.
  - (d) Small insets of the two graphs used only to test generalisation: the two-fork graph [S] and the hidden binary tree [M].
- **Task.** Hidden graph, the model sees only its current node; letters A–F in shuffled order, G = STOP; 14 moves; reward 1 at the goal minus 0.01 per move. Without backtracking, success cannot exceed 0.50.
- **Model and starting models.** Qwen2.5-0.5B. A short supervised round teaches the answer format. One paragraph on how starts are chosen (rule fixed in advance), and on the letter-position stage: early in supervised training models pick letters by position, and validity and success cannot see it [S]. Hence the shuffle gate.
- **GRPO and the arms.** Groups of 48, 300 steps [M] or 192 steps [S], three seeds. Standard; turn mask; resume mask; random-drop (same number dropped, chosen at random). Masking happens before group statistics.
- **Measurements.** Exact move probabilities at forced positions: turn probe, retreat-continuation, fork probe (untried / searched / back / STOP). Unaided success and success after a dead end.
- **Checks behind every positive claim.** Menu-shuffle score at least 0.7; stop split; replay of every kept attempt to confirm the mask; lookup-table control.

## 4. Result 1. With the move in the update, GRPO builds the strategy

Purpose: the baseline. It shows the task is learnable and that what is learned is real search, and it is the comparison point for everything after. Kept short because it is the expected outcome.

- Standard GRPO from a start that turns back but almost never recovers: success 0.47 → 0.95, success after a dead end 0.01 → 0.90, shuffle score 0.98 [M, start B].
- Same from a second, independently trained start: 0.46 → 0.91–0.95; 83–95% of recoveries take the shortest route [S].
- **It generalises.** Goal rate on two-fork graphs never trained on: about 0 → 0.48–0.51 [S]. On a hidden tree: resume at the untrained depth 0.32 → 0.77, but climbing out of an exhausted subtree barely improves (0.14 → 0.23) [M].
- **It needs occasional successes.** From starts that never recover in early groups, standard GRPO learns nothing or learns to stop at the dead end, because with a per-move cost the shortest failure scores best [M start C; S four of six runs].
- **Figure 2:** success and success-after-dead-end curves for standard GRPO (start B), with a small bar panel for the two unseen graph shapes.

## 5. Result 2. Removed and never visited: nothing transfers

- Turn mask: every attempt with a backward move is dropped. Positions after a turn never appear in an update.
- **Ours [M]:** 300 groups, three starts. Success flat (0.77 → 0.76; 0.47 → 0.50), 16–26 groups of 300 give an update.
- **Longer replication [S]:** 192 groups, frozen decision rules. In the four comparisons whose control holds in every seed, standard GRPO +23 to +66 points in retreat-continuation, turn-masked −5.5 to +0.0. Pooled 12 masked runs −3.2 [−11.4, +5.0]. Every masked run ends below every standard run.
- **Lookup-table control [M]:** rows reached only after the masked move stay exactly unchanged. So "no change" is what the algorithm predicts without shared weights, and shared weights added nothing we could detect.
- Caveats stated in the text: masked runs make about a tenth of the updates; with three seeds the seed-level intervals are wide [S says so himself].
- **Hidden tree [M], one line:** the turn mask learned neither resume nor climb there either, but random-drop also learned nothing, so the mask's effect could not be isolated on the tree.
- **Table 2:** compact, one row per comparison: standard change, masked change, updates.

## 6. Result 3 (headline). Removed but still visited: strengthened by elimination

- **Design.** Resume mask: drop every attempt that re-enters a branch from the fork after the other was entered, successful or not. Kept attempts still reach the fork after a dead end, but all of them then fail.
- **What the update contains.** 0 kept attempts enter both branches; 3,700 kept attempts are back at the fork, all failures (replay check).
- **Result.** Untried branch at the fork 0.42 → 0.90 / 0.96 / 0.97. Unaided success 0.68 → 0.92 / 0.96 / 0.98; mean 0.953, the same as standard GRPO (0.953); random-drop 0.928.
- **Mechanism.** Every alternative at the fork (searched branch, back, STOP) appears in kept failures and is pushed down; the softmax moves the mass to the one move never sampled into the update. Negative-only reinforcement (Zhu et al.) at a single decision.
- **Figure 3 (main figure):** fork-probe and success curves, three seeds per arm.
- **Figure 4 (new, small schematic):** bars for the four options at the fork before and after, with arrows showing which are pushed down.
- **No shared weights needed.** The lookup-table policy shows the same effect.
- **Contrast with Result 2.** Under the turn mask the fork after a return barely moves and shows no preference for the untried branch (at most 0.08; 0.44–0.52 among the moves) [S]. Different starting models, so this is shown side by side, not as a controlled comparison.
- **Neutral prompt.** No hint to backtrack: untried 0.61 → 0.75 / 0.89 / 0.94; success 0.70 → 0.96–0.98. Stated plainly: random-drop's fork probe is level with or above the mask in two of three seeds.
- **Difference from standard GRPO.** Standard and random-drop commit a group to one first branch (0.94–0.98 of attempts), the mask less (0.74–0.77).
- **Why the model does not learn to stop instead.** Stopping at the dead end is always a kept failure. Turning back is sometimes a kept failure and sometimes ends in a removed attempt, so it is punished less on average. This is our reading of the update rule, not a separately tested claim. The pressure on the turn is visible: with the neutral prompt it dipped mid-run in one seed (to 0.59) before recovering.
- **Two things the simple account does not cover.** Re-entering the dead branch is never punished directly (those attempts are removed too), yet it falls. And in a neural network nothing guarantees the removed option is left untouched; the lookup-table policy is where the account is exact.
- **Scope of the claim.** The untried branch was already the most likely single option (0.42, 0.61). The mask sharpened a preference; it did not create one.

## 7. Result 4. Where elimination stops

- **A suppressed turn comes back.** On a start we trained to give up at the dead end, the turn mask restores the turn in 10–14 updates with no backtracking attempt in any update [M, start D].
- **Then it stops.** Only the STOP decision changes. After 18–23 active groups the kept attempts no longer differ in score and training goes silent; the moves after the turn are not improved and are somewhat worse (probe 0.60 → 0.25–0.48).
- **Why the resume mask kept going and this did not:** it kept a worse alternative in the update at the decision for the whole run.
- **Which moves carry the turn (one paragraph, figure in appendix).** With the gradient restricted to moves before the first backward move, the turn goes to 1.00; restricted to moves after it, the turn collapses to 0.00. Early on, the turn is held up by the attempts that do not backtrack.
- **Figure 5:** give-up start, turn probe and success, three seeds.

## 8. Discussion

- **One rule.** A masked update changes a decision only where kept attempts still make that decision; there it works by ruling out the alternatives.
- **For the sharpening debate.** Elimination chooses among moves the model can already make. That fits "the base model provides the ingredients" and explains how a strategy step can grow without one rewarded example.
- **For filtering unwanted behaviour.** A concrete route for the breakouts Wong et al. saw: filtering attempts controls what is reinforced, not what is learned. Filtering is safe only for decisions the kept attempts never reach.
- **Limits.** One model size; one task family; two-branch fork; three seeds; elimination relies on failures scoring below the group average, which a two-branch fork guarantees through first-try wins and a graph with many branches would not; the headline was not tested on the tree; starts already leaned to the untried branch; the resume mask was the last of a sequence of designs; neutral-prompt standard arm has one seed; Shlok's comparisons are inconclusive across seeds on their own; update counts differ between arms.
- **Next.** A start that prefers the searched branch (in progress, for the final version); three branches; a 1.5B model; arms matched for updates.
- **Conclusion.** Two sentences.

## References

About 16 entries: Yue; Wu; Yang (outcome RL); Yuan; Prakash and Buvanesh; Abdulsalam; Wei and Kim; Yang et al. (tree); Beresnev; Qin; BODHI; Shao (GRPO); Yu; Wong; Ward; Zhu; NOPO; Qwen.

## Appendices

| | Content | Source |
|---|---|---|
| A | Full training and evaluation settings; prompts (original and neutral) | M |
| B | Starting models: the candidate table, the selection rules, and the letter-position stage with its figure | M + S |
| C | Resume mask: per-update curves, neutral-prompt figure, kept-attempt replay table, first-branch commitment, secondary measures | M |
| D | Turn mask in full: our Experiment 1 table and curves; Shlok's transfer test table, outcome table, dose and seed table | M + S |
| E | Give-up starts: close-up of the first 60 steps, second start (exploratory), step-mask figure | M |
| F | Hidden tree: task schematic, results table, skill curves, depth-1-only instability | M |
| G | Controls: lookup table, random reward, stop-split table, shuffle scores | M |
| H | The first attempt and why it was uninformative (stops less, letter position); two-fork history test in one paragraph | M + S |
| I | Deviations from the plan, what was not run, the 1.5B start study and learning-rate pilot, compute | M + S |

## Decisions for you

1. **Title.** I used "GRPO Strengthens a Successful Backtracking Step It Never Trains On". Your wording was "…a Search Move It Never Updates On"; say if you want it back.
2. **Order of results.** The outline goes builds → no transfer → elimination → limit, with the headline third and flagged in the abstract and Table 1. The alternative is headline first, as in the current draft.
3. **Step masks.** One paragraph in Section 7 with the figure in the appendix (proposed), or a full result as now?
4. **Related work.** Its own Section 2 (proposed), or folded into the introduction to save half a page?
5. **Tree and two-fork graphs.** Small insets in Figure 1 and a short paragraph in Result 1 (proposed), or appendix only?
