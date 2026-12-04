# Poster outline (draft for review)

One landscape page, three columns. Result numbers match the report. The headline (Result 3) sits in the centre and is the largest box.

Sources: **[M]** our branch (first tier), **[S]** Shlok's `main` (supporting tier, numbers rechecked).

## Header band

- **Title:** *GRPO Strengthens a Successful Backtracking Step It Never Trains On*
- **Subtitle:** Learning by elimination in hidden-graph search with Qwen2.5-0.5B
- Marc Walden and Shlok Dholakia · Harvard University
- **One-sentence takeaway in large type under the title:** "Remove every attempt that contains a backtracking step from GRPO's training, and the step still gets stronger, as long as the remaining attempts show its alternatives failing."

## Layout

```
+----------------------+---------------------+------------------+--------------------+
|  Title · authors · one-sentence takeaway                                           |
+----------------------+---------------------+------------------+--------------------+
| Motivation and gap   | Result 1: trained   | Result 2: remove | Result 4: where    |
|                      | on it, GRPO learns  | it, and nothing  | elimination stops  |
| Task (schematic)     | to backtrack        | transfers        |                    |
|                      +---------------------+------------------+ Takeaways          |
| Method: the masks    | Result 3 HEADLINE: strengthened        |                    |
|   + checks           |   without ever being trained on        | Limits · references|
|                      |   [large figure, three big numbers]    |                    |
|                      |                                        |                    |
|                      | Why: elimination   [bar schematic]     |                    |
+----------------------+----------------------------------------+--------------------+
```

Column widths about 26% / 46% / 28%. In the middle column the top strip (Results 1 and 2) takes about a fifth of the height and must not grow; the headline box takes about half; the mechanism box takes the rest.

---

## Left column: why and how

### Motivation and the gap

- RL with checkable rewards mostly makes models more reliable at what they could already do. New strategies appear only with help (Yue et al.; Yang; Abdulsalam et al.).
- Theory says outcome reward alone can teach backtracking (Wei and Kim; Yang et al.). It has not been tested on a pretrained language model.
- Two views of behaviour that is absent from training:
  - "No reward term, so about zero change" (Yu et al.)
  - "A screened-out behaviour still broke out in 4 of 10 seeds" (Wong et al.)
- **Gap (highlighted line):** nobody has measured what GRPO does to a *useful* strategy step that is excluded from its training.
- **Question (highlighted line):** if a backtracking step is never in the training attempts, can GRPO still change how the model uses it?

### The task

- **Schematic (new drawing, the visual anchor of this column):** start → fork → two branches of three steps; one ends in GOAL, the other in DEAD. The three steps of a recovery are drawn as numbered arrows: ① turn back, ② return to the fork, ③ resume into the untried branch.
- Small box beside it: the menu the model sees at one step, and its one-letter answer. Connections are drawn as single lines, with a note that each is doubled.
- Three facts in one line each: the model sees only its current node; letters are shuffled per graph; without backtracking, success cannot pass 50%.
- Reward in one line: 1 at the goal, minus 0.01 per move.

### Method

- Qwen2.5-0.5B. GRPO: 48 attempts per graph, 300 steps, three seeds per arm. Each attempt is scored against its group; moves in above-average attempts go up, moves in below-average attempts go down.
- **Mask table:** five example attempts as rows; kept or removed under Standard / Turn mask / Resume mask.

| Attempt | Standard | Turn mask | Resume mask |
|---|---|---|---|
| Right branch first, wins | kept | kept | kept |
| Dead end, stops | kept | kept | kept |
| Dead end, walks back to fork, stops | kept | removed | kept |
| Dead end, back to fork, enters untried branch | kept | removed | removed |
| Dead end, back to fork, re-enters dead branch | kept | removed | removed |

- Random-drop control: the same number removed, chosen at random.
- **Checks behind every claim** (four icons with one line each):
  - shuffle the menu: does the model follow content or letter position?
  - split each gain into "stops less" and "chooses better"
  - replay every kept attempt to confirm the mask
  - repeat with a lookup-table policy (no shared weights)

---

## Middle column, top strip: what you would expect

Two small boxes side by side. Each has one small chart or two numbers, and at most three lines of text.

### Result 1. Trained on it, GRPO learns to backtrack

- Standard GRPO, nothing removed: success 0.47 → 0.95; success after a dead end 0.01 → 0.90 [M].
- Carries to graphs never trained on: two-fork graphs about 0 → 0.50 [S]; hidden tree, resume at an untrained depth 0.32 → 0.77 [M].
- It needs some early successes; with none, it learns to stop.

### Result 2. Remove every backward move, and nothing transfers

- Turn mask: positions after a turn are never in training.
- Success flat (0.77 → 0.76) [M]. "Keeps retreating after the turn": standard +23 to +66 points, turn-masked −5.5 to +0.0 [S].
- A lookup-table policy agrees: those entries do not change at all.

---

## Middle column, centre: the headline

### Result 3. The resume is strengthened without ever being trained on

- **Setup in two lines.** Resume mask: remove every attempt that, back at the fork after a dead end, enters a branch. Kept attempts still come back to the fork, and all of those fail (3,700 of 3,700).
- **Large figure (existing `fig_resume_poster`, restyled):** left panel, probability of the untried branch at the fork; right panel, success. Three seeds per arm: resume mask, standard, random-drop.
- **Three big numbers in a row:**
  - untried branch **0.42 → 0.90–0.97**
  - success **0.68 → 0.92–0.98**
  - mean success **0.953 = standard GRPO 0.953**
- One line: no recovery in any training step, three of three seeds.
- Small tag: with a prompt that never mentions backtracking, success 0.70 → 0.96–0.98 (random-drop does as well at the fork in two of three seeds).

### Why: elimination

- **Schematic (new):** bars for the options at the fork (untried branch, dead branch, back to start, STOP) before and after. Red arrows push down the options that appear in kept failures; the removed option gets no push and grows because the total must be 1.
- Three labels on the schematic: wins are pushed up (about +1), kept failures are pushed down (about −1), removed attempts get no push.
- One line: this is negative-only reinforcement (Zhu et al., 2025) acting on one step of a search.
- Small tag: a lookup-table policy shows the same effect, so shared weights are not needed.

---

## Right column: the boundary and the message

### Result 4. Where elimination stops

- A model we had trained to give up at the dead end turns back again within 10–14 updates, with no backtracking attempt in training.
- Then training goes silent: once it turns back, those attempts are removed and nothing is left to compare. Only that one decision changed.
- Small figure (existing `fig_giveup_poster`).
- One line: elimination works only while the kept attempts still show the alternatives failing.

### Takeaways (highlighted box)

1. **One rule:** removing a step from training changes a decision only where the kept attempts still face that decision.
2. GRPO can strengthen a strategy step from failures alone, with no rewarded example of it.
3. Filtering a behaviour out of training controls what is reinforced, not what is learned.
4. It sharpens steps the model can already take; it does not invent them.

### Limits and references (small type)

- Limits: one model size, one task family, three seeds; the start already leaned to the untried branch; a two-branch fork gives many first-try wins, which elimination relies on; the resume mask was the last of several designs.
- References: Wei and Kim 2026; Yang et al. 2026; Yu et al. 2026; Wong et al. 2026; Zhu et al. 2025; Yue et al. 2025; Shao et al. 2024.
- Optional: QR code to the repository. No appendix on the poster.

---

## Visual plan

- **Colour:** one colour per arm, the same in every figure and in the mask table (resume mask, standard, random-drop, turn mask). One accent colour for the headline box and the takeaway box. Everything else neutral.
- **Hierarchy:** box titles are findings written as sentences. The three headline numbers are the largest text after the title.
- **Text budget:** about 450 words in total. No paragraph longer than three lines.
- **Figures:** two schematics drawn new (task; elimination bars), two small charts for the top strip, two existing plots restyled to the shared colours.

## Decisions for you

1. **Title.** I used "GRPO Strengthens a Successful Backtracking Step It Never Trains On". Your wording was "…a Search Move It Never Updates On"; say if you want it back.
2. **Step masks** ("which moves hold up the turn") are left off the poster to make room. Keep them out?
3. **Shlok's numbers** appear in the top strip only, marked as a second set of runs. Is that the right weight?
4. **Size and orientation.** Assumed landscape 48 × 36 in, as the current poster. Say if the course wants something else.
