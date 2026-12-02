# GRPO sharpens first; search needs scaffolding

*Literature review as of 2 December 2026, written for the CS2823 GRPO-backtracking project.*

## One-page summary

**The question.** Does GRPO make a language model learn a *new* strategy (such as backtracking out of a dead end), or does it only make the model more reliable at things it could already do?

Three terms used throughout:

- **GRPO** (Group Relative Policy Optimization): for each prompt the model produces a group of attempts ("rollouts"); attempts that score above the group average are made more likely, those below less likely.
- **RLVR** (reinforcement learning with verifiable rewards): any such training where a program checks the answer and gives reward 1 or 0.
- **pass@k**: the share of problems solved at least once in k attempts. A large k measures what the model *can* reach, not what it usually does.

**What the literature says.**

- **With standard recipes on ordinary maths and code, RL mostly sharpens.** It raises single-attempt accuracy, but the set of problems reachable in many attempts rarely grows and often shrinks ([Yue et al.](https://arxiv.org/html/2504.13837v5); [Wu et al.](https://arxiv.org/html/2507.14843v5)). One 2026 audit of 20 released models finds that most of the gain at tight token budgets is simply *finishing* the answer in time ([Yang](https://arxiv.org/html/2610.34894v1)).
- **RL does produce new procedures in controlled tasks, but only with help.** Every clear "expansion" result uses installed building blocks, a shaped reward, easier problems mixed in, or teacher data ([Yuan et al.](https://arxiv.org/html/2509.25123v3); [Sun et al.](https://arxiv.org/html/2509.21016v2); [Prakash and Buvanesh](https://arxiv.org/html/2510.03971v1); [Abdulsalam et al.](https://arxiv.org/html/2607.07646v3)). The current best one-line summary is Abdulsalam et al.'s: "The base model provides the ingredients; RL builds the procedures."
- **GRPO gives no direct reward signal to behaviour it never samples.** This is shown formally for simplified models ([Yu et al.](https://arxiv.org/html/2602.05548v4)). Whether shared network weights carry improvement over to unsampled behaviour is argued, not measured.
- **Backtracking is almost always installed first, then refined by RL.** Papers that show reliable backtracking teach it with supervised search traces or build it into the software around the model. Theory says outcome reward alone can teach it ([Wei and Kim](https://arxiv.org/html/2606.22938v1); [Yang et al.](https://arxiv.org/html/2606.00183)), but nobody has tested that theory on a pretrained language model.

**What this means for the project.**

- The project's first result (recovery rose from 3.86% to 12.52%, but 98–101% of that came from stopping less, and the model chose letters by position) is not a failure. It is a small, fully auditable instance of three effects the 2026 literature reports independently: "finishing" gains, a position-like lock-in of the first choice, and probability mass moving to already-plausible alternatives when failures are pushed down.
- The masked-GRPO idea is **not** new as a mechanism. [Wong, Engels and Nanda](https://arxiv.org/html/2611.09828) already dropped a behaviour's rollouts from GRPO and found the behaviour still broke out in four of ten seeds. What is untested: doing this for a *wanted* strategy, measuring its *quality* and not only its rate, excluding *every* rollout that contains the action, and measuring on *fixed held-out states*.
- **Recommended direction: reproduce and extend.** Move to a hidden multi-fork tree, which is exactly the environment [Yang et al.](https://arxiv.org/html/2606.00183) analyse in theory with a toy model. First reproduce their predicted staged emergence of depth-first search with standard GRPO on Qwen2.5-0.5B (no one has done this on a pretrained model, as far as the searches found). Then run the masked arm with proper controls. Keep the single-fork graph as the simple baseline and run the pending standard-versus-masked comparison from the new content-reading starts.
- **Main risks.** Published runs use hundreds to thousands of GRPO steps; the project has run 12. Learning from zero starting success does not happen without the right easy instances. Countdown, the field's default task, is reported not to work at 0.5B.

---

## 1. What is known

### 1.1 "Teach new things or sharpen old ones": the debate is now conditional

The 2025 version of this debate was "RL only sharpens" against "RL expands". By late 2026 the picture is conditional: it depends on the task, the reward, the starting model and how "new" is measured.

**Evidence for sharpening**

- **Base models catch up when given more attempts.** Across six RL algorithms, RL-trained models win at small k but base models match or pass them at k in the tens to hundreds. The authors conclude that "the trained policy tends to produce responses already present in the prior" ([Yue et al., §5, NeurIPS 2025](https://arxiv.org/html/2504.13837v5)).
- **Reach shrinks more than it grows.** Sampling up to 8,192 answers per question, one RL checkpoint (ProRL-1.5B-v2) "loses 175 questions while gaining 48" ([Wu et al., §3.2](https://arxiv.org/html/2507.14843v5)).
- **Most of the gain is finishing.** Yang splits each accuracy change into finishing (producing an answer within the token limit), reliability, and reach (solving what the base never solved in eight tries). Where the token budget binds, "finishing is most of the change (82% at 4k and 8k)", and "Reach adds at most 2.1 percentage points" on any of four sets. The 82% figure applies only at the 4k and 8k budgets, not in general ([Yang, abstract and §6](https://arxiv.org/html/2610.34894v1)).
- **The first choice narrows, execution improves.** On Countdown (reach a target number with arithmetic), the per-token change concentrates at the first step: 4.50 versus 0.28 nats per token later on, a 16× gap under PPO and 11× under GRPO. In the authors' words, "the trained policy remains capable of executing diverse solutions, and it simply stops entering them" ([Zhou and Li, §1 and §5](https://arxiv.org/html/2608.29188v1)).
- **GRPO as reweighting.** In from-scratch models, GRPO is described as "a conservative reweighting mechanism that sharpens existing inductive biases rather than discovering new reasoning" ([Ni et al., §7](https://arxiv.org/html/2510.15990v1)).

**Evidence for expansion (always with scaffolding)**

| Study | Model and task | What made expansion possible | Result |
|---|---|---|---|
| [Yuan et al.](https://arxiv.org/html/2509.25123v3) (ICLR 2026) | Llama-3.1-8B, string functions | Atomic functions installed first by supervised training | RL on 2-step compositions lifts unseen 3-step accuracy from about 5% to about 30% |
| [Sun et al.](https://arxiv.org/html/2509.21016v2) (ICLR 2026) | Qwen3-4B, puzzle programs with base pass@128 = 0 | Partial-credit warm-up reward, then binary | Sudden jump to 100% after about 450 steps |
| [Prakash and Buvanesh](https://arxiv.org/html/2510.03971v1) | Qwen2.5-1.5B, star-graph search | Easier graphs mixed in | Hard task solved; four RL methods fail without the mixture |
| [Abdulsalam et al.](https://arxiv.org/html/2607.07646v3) | From-scratch 12-layer model; Qwen3-4B | Primitive steps in pretraining or supervised stage | Shortcut ("macro") steps emerge; hardest buckets 0% at pass@1024 before RL |
| [Zhang, Neubig, Yue](https://arxiv.org/html/2512.07783) (ICML 2026) | 100M from-scratch, arithmetic graphs | Task at the "edge of competence" | pass@128 gains only there (figures from first-round notes, not re-verified) |

Two cautions apply to this table. First, "absent before RL" always means "not seen in k samples", never probability zero; Abdulsalam et al. state it as "complete hard-bucket solutions are not practically available from the pretrained model" ([§4](https://arxiv.org/html/2607.07646v3)). Second, one paper offers a deflating reading: if each step becomes more reliable, a multi-step behaviour can appear "new" without any new step being learned ([Wang et al.](https://arxiv.org/html/2602.08281); first-round notes, not re-verified).

**Why the camps disagree.** They measure different things. The sharpening camp counts which benchmark problems are reachable at large k. The expansion camp tracks one named procedure on a synthetic task. A project that measures a named behaviour (backtracking) belongs to the second group and should say so.

### 1.2 How GRPO works, and what its variants fix

**Mechanics relevant to the project**

- **Identical rewards give no signal.** If every rollout in a group fails (or every one succeeds), all advantages are zero. All-fail groups were reported as roughly 35–45% of groups at group size 16 in one study ([Feng et al.](https://arxiv.org/html/2510.08696v1); first-round notes, not re-verified).
- **Unsampled behaviour gets no direct reward term.** Yu et al. prove, for a simplified "behaviour-space" model, that "an unsampled trajectory receives no direct advantage-driven update". For real networks with shared weights they give a first-order argument: shared parameters can change an unsampled trajectory's probability, but "there is no reward term associated with u itself", and under an untested assumption the expected change is approximately zero ([Yu et al., Theorem 1 and Appendix B.3, NeurIPS 2026 to appear](https://arxiv.org/html/2602.05548v4)). This is the single most useful claim for the project, because a masked-GRPO run tests it directly.
- **Pushing failures down moves mass to what the model already likes.** Training only on failed answers "is able to reinforce correct responses indirectly by suppressing incorrect ones and redistributing probability mass toward plausible alternatives" ([Zhu et al., §3.2 and §4.2](https://arxiv.org/html/2506.01347v2)). A later method built on this warns that negative-only learning "specifies what the policy should avoid but not where removed probability mass should move" ([Xu et al., NOPO, §7](https://arxiv.org/abs/2611.17287)).
- **Updates spill over between similar situations.** In agent-style tasks, gradient similarity between in-domain and out-of-domain sample pairs is 0.87–0.91 on ALFWorld (a text household environment) against 0.17–0.27 on maths. That range is for ALFWorld only and a 7B model ([Liu et al., Table 1](https://arxiv.org/html/2509.23870v4)).
- **No theory covers this spill-over for RL.** The standard learning-dynamics framework analyses supervised and preference-based fine-tuning only. Its authors state it "cannot be directly applied to algorithms with token-wise supervision like reinforcement learning with human feedback ... and proximal policy optimization" ([Ren and Sutherland, Appendix A.2, ICLR 2025](https://arxiv.org/html/2407.10490v4)). **Ren and Sutherland do not analyse RL**, and should not be cited as if they did.
- **Gains can come from the update itself, not the reward.** Random or wrong rewards produced large gains on one Qwen maths model. The mechanism is disputed between two papers, so "clipping bias" should be cited as contested ([Shao et al., ICML 2026](https://arxiv.org/html/2506.10947); [Chen et al.](https://arxiv.org/html/2512.16912v3); both from first-round notes, not re-verified).

**Current variants (state of practice, late 2026)**

| Variant | Problem it targets | Fix in one line |
|---|---|---|
| [DAPO](https://arxiv.org/html/2503.14476) (NeurIPS 2025) | Entropy collapse, zero-signal groups, length weighting | Asymmetric clipping; resample until groups have mixed outcomes; token-level loss; usually no KL penalty |
| [Dr. GRPO](https://arxiv.org/html/2503.20783) | Length and difficulty bias in normalisation | Remove division by length and by reward spread |
| [GSPO](https://arxiv.org/html/2507.18071) | Noisy per-token importance ratios | Sequence-level ratio and clipping |
| [Rewarding the Unlikely](https://arxiv.org/html/2506.02355) | Rare correct answers not reinforced | Bonus for low-ranked correct samples |
| [F-GRPO](https://arxiv.org/html/2602.06717) (EMNLP 2026) | Rare correct answers missing from a group | Weight advantages by (1 − group success rate) |
| [A-GRAE, Yu et al.](https://arxiv.org/html/2602.05548v4) | Symmetric advantages limit exploration | Shrink positive advantages early; shift weight to hard prompts |
| [NSR, Zhu et al.](https://arxiv.org/html/2506.01347v2) / [NOPO](https://arxiv.org/abs/2611.17287) | Loss of diversity | Train mainly or only on failures |
| [GRPODropout](https://arxiv.org/html/2610.11854) | Entropy collapse | Delete selected successful rollouts, then recentre advantages |

Details of the first six rows come from the first-round notes and were not re-verified. A default of "GRPO, group size 8–16, learning rate 1e-6, little or no KL penalty, zero-signal groups skipped" matches what 2026 papers use, so the project's results are comparable.

One design lesson transfers directly. GRPODropout shows that deleting rollouts *without* recomputing group statistics wrecks training: average score 16.00 against 63.03 for plain GRPO on Qwen3-4B ([Deng et al., Table 2](https://arxiv.org/html/2610.11854)). The project's masked arm drops rollouts *before* group statistics, which is the safe order.

### 1.3 Learning to search and backtrack

**Backtracking is usually installed, then refined**

| How backtracking gets into the model | Examples |
|---|---|
| Supervised training on search traces, RL afterwards | Stream of Search; [Qin et al.](https://arxiv.org/html/2504.07052v2) (COLM 2025); [Cai et al.](https://arxiv.org/html/2505.24273v2) |
| Supervised recovery targets plus software that truncates context | [Beresnev et al.](https://arxiv.org/html/2607.07492v1) |
| Rewind built into the surrounding software; RL decides when | [TreeFlex](https://arxiv.org/html/2610.20334); [ReTRAIL](https://arxiv.org/html/2610.13058) |
| Supervised start, then RL; backtracking measured, not taught | [BODHI](https://arxiv.org/html/2608.02867) |

Key findings from this group:

- **RL on top of installed search drifts away from the demonstrated strategy.** After GRPO, a from-scratch backtracking model solves "nearly 70% of the test set—exceeding the performance of the DFS strategy used to generate training data (57%)", with "no new problems introduced during GRPO" ([Qin et al., §6.2](https://arxiv.org/html/2504.07052v2)).
- **Emitting a backtrack is easier than backtracking well.** With supervised recovery data, Qwen3-0.6B goes from 3.8% to 76.5% success on a hidden graph, but only 47.7% of its backtracks return to the right place. The authors conclude that "learning to emit a syntactically valid recovery action is easier than learning the full policy of when to abandon a branch and where to resume" ([Beresnev et al., §6 and Table 1](https://arxiv.org/html/2607.07492v1)). This paper has no RL arm.
- **RL raises the backward-move probability, from a low base.** At 2,500 forced dead-end maze states, the average probability of the correct backward move rises from 0.0647 to 0.1687 (SmolLM3-3B) and from 0.0068 to 0.1537 (Qwen3-8B) after RLVR. Mazes are fully shown in the prompt, and the models were first trained on oracle solutions ([BODHI, §5.2](https://arxiv.org/html/2608.02867)).
- **Small Qwen models already "backtrack" in text.** Qwen2.5 models "display notable cognitive behaviors such as backtracking and verification from the beginning". For Qwen2.5-0.5B and 1.5B the behaviours that grow under RL are subgoal setting, verification and enumeration; backtracking is not named ([SimpleRL-Zoo, §1 and §2.4, COLM 2025](https://arxiv.org/html/2503.18892v3)).
- **A widely quoted premise.** "reinforcement learning can only amplify behaviors that appear in successful trajectories" ([Gandhi et al., §3.3](https://arxiv.org/html/2503.01307v2)). The paper states this as an interpretation; it does not test it. Masked GRPO is a test of it.

**Two theory papers predict that outcome reward alone can teach search**

- **Wei and Kim (ICML 2026)** study the fork-and-diamond graph the project adapted. Their policy is a lookup table with one independent row of numbers per state, and it does not see the target. Supervised training on shortest paths leaves backward moves untouched, with "no chance to be amplified post-training"; policy-gradient RL with reward "1{y hits node x} − β|y|" (success minus a length penalty) drives forward and backward moves to probability 1. Lemma 2 adds that backward-move gradients "may be negative" at middle depths early in training. There is no experiment on a pretrained language model, and no limitations section ([Wei and Kim, §3.3, §4.2, §5.2](https://arxiv.org/html/2606.22938v1)).
- **Yang et al.** study a hidden k-ary tree (each internal node has k children; one hidden goal leaf). A two-head toy transformer trained by policy gradient "first learns to backtrack from failed leafs and avoid repetitive actions by training on depth-1 trees, and then by further training on depth-2 trees, it learns to compose them and backtrack from internal nodes when their offsprings are all exhausted". Depth-1 training alone leaves success on deeper trees at about 1/k^(depth−1); adding depth 2 gives success on all tested depths. No language-model experiment ([Yang et al., §1.1 and §3.2](https://arxiv.org/html/2606.00183)).

### 1.4 Where the project's first result sits

The project's facts: after 12 GRPO steps, masked GRPO raised dead-end recovery on two-fork graphs from 3.86% to 12.52%; 98–101% of the gain is attributable to stopping less; the starting policies chose letters by position (menu-permutation λ ≈ 0, where 1 means "follows content"); the history-sensitive direction score moved +0.03 percentage points [−0.08, +0.13].

| Published finding | What it says | How the project's result matches |
|---|---|---|
| [Yang, "What Outcome RL Buys"](https://arxiv.org/html/2610.34894v1) | At tight budgets most of the change is *finishing*; reach is rare | "Stopping less" is finishing in miniature: the model reaches more goals because it keeps going, not because it chooses better |
| [Zhou and Li](https://arxiv.org/html/2608.29188v1) | RL narrows the first choice; execution after it stays open | Choosing a letter by position is a locked first choice; a permutation test exposes it |
| [Wu et al., "Invisible Leash"](https://arxiv.org/html/2507.14843v5) | Whole-recipe comparisons cannot say which component causes a change; this "requires matched interventions" | Masked versus standard GRPO is a matched intervention: one component changes, everything else is held fixed |
| [Zhu et al.](https://arxiv.org/html/2506.01347v2) | Pushing failures down moves probability to already-plausible alternatives | If failed "STOP at a dead end" rollouts are pushed down, mass flows to any move letter, forward or backward, without better direction choice. That is the observed pattern |

A 2025–2026 position paper names the same confound "attempt inflation" (accuracy rises because the model abstains less) and asks for at least three seeds and budget-matched baselines ([Fang Wu et al.](https://arxiv.org/html/2509.21882v2); paraphrase from first-round notes, not re-verified).

**Reading.** The negative result is a replication, in a setting where every action is checked by a simulator, of a measurement problem that several groups reported on large models. The decomposition into "stops less" versus "chooses direction better" and the menu-permutation gate are the project's methodological contributions, and they are stricter than most of the literature: the only exhaustive answer-order permutation study found was run on API models, not on RL-trained policies ([Tamba](https://arxiv.org/html/2607.20864); first-round notes, not re-verified).

---

## 2. Tasks and testbeds

**What the field uses**

- **Countdown** is the default for "search strategy" claims: at least five independent strategy papers use it.
- **Hidden tree or graph search** (the model sees only its current node) is the default for theory, and has one small-model empirical instance (Beresnev et al., Qwen3-0.6B, supervised).
- **Graph shown in the prompt** (star graphs, chains, mazes) tests planning or step-by-step traversal. Backtracking is not required there, so these tasks cannot answer the project's question.

**What a good testbed needs, according to the papers' own design and limitations sections:** an exact checker; a difficulty dial with easy instances present; a model at the edge of its ability (not at 0%, not saturated); a strategy that can be read off the actions; and control over what the model saw before RL. A hidden tree meets all but the last when a pretrained model is used.

**Candidates and feasibility at 0.5B–1.5B on one GPU**

| Rank | Task | Strategy readable from | Small-model evidence | Feasibility and risks |
|---|---|---|---|---|
| 1 | **Hidden k-ary tree, local view, one action per turn** | Simulator: every action classified exactly | [Yang et al.](https://arxiv.org/html/2606.00183) theory; [Beresnev et al.](https://arxiv.org/html/2607.07492v1): Qwen3-0.6B reaches 76.5% on a hidden graph with supervised training | **Best fit.** A few tokens per step, so hundreds of GRPO steps are cheap. Risks: untrained 0.6B scored 0.0%; needs easy instances; no published RL result on this task |
| 1b | **Single-fork fork-and-diamond graph (current task)** | Simulator | [Wei and Kim](https://arxiv.org/html/2606.22938v1) theory; the project's own runs | **Keep as baseline.** Only one decision point, so "where to return" cannot be tested |
| 2 | Countdown, reduced, with supervised warm-up | Text; needs a judge model or strict format | TinyZero README: "For Qwen2.5-0.5B base, we know it fails to learn reasoning" ([README](https://github.com/Jiayi-Pan/TinyZero/blob/main/README.md)); Qwen2.5-1.5B learns it under GRPO ([Park et al.](https://arxiv.org/html/2512.01775)) | Highest comparability, but **fails at 0.5B** by the maintainers' one-line report (no numbers given); 1,000+ token rollouts |
| 3 | Star graph or chain traversal, graph in prompt | Final answer; text | Qwen2.5-1.5B with Dr.GRPO, up to 1,000 iterations on 4 H100s ([Prakash and Buvanesh, §2](https://arxiv.org/html/2510.03971v1)) | Feasible at 1.5B; tests traversal, not backtracking |
| 4 | Sokoban / FrozenLake | Success, plan length | Qwen2.5-0.5B about 21% ([RAGEN](https://arxiv.org/html/2504.20073); not re-verified) | Only family with published 0.5B RL numbers; strategy hard to name; collapse after early gains |
| 5 | 4×4 Sudoku with step checker | Checker-defined backtracks | Shown at 4B with supervised recovery ([Beresnev et al.](https://arxiv.org/html/2607.07492v1)) | Long outputs; pure RL stalls on larger boards |
| 6 | 5×5 maze, full view | Success | 1.5B after 500k-maze supervised stage ([AlphaMaze](https://arxiv.org/html/2502.14669v3); not re-verified) | Heavy supervised stage; backtracking not required |
| — | String composition, chess, TextWorld, maths benchmarks | — | 3B–8B models, long rollouts, multi-GPU days | Not recommended at this budget |

**Typical training lengths in the literature (to compare with the project's 12 steps)**

| Study | Model | GRPO steps | Group size |
|---|---|---|---|
| [Prakash and Buvanesh](https://arxiv.org/html/2510.03971v1) | Qwen2.5-1.5B | up to 1,000 | 5 |
| [Wong et al.](https://arxiv.org/html/2611.09828) | Qwen3-4B | 200–400 | 16 |
| [NOPO](https://arxiv.org/abs/2611.17287) | Qwen3-4B / 8B | 150 | 16 |
| [Pang and Wang](https://arxiv.org/html/2611.03627v1) | Qwen2.5-7B | 200 | 16 |
| [Abdulsalam et al.](https://arxiv.org/html/2607.07646v3) | from-scratch 12-layer | strategy shift at about 5,000–12,500 | 4 |
| [Yang et al.](https://arxiv.org/html/2606.00183) | toy transformer | 1,000 + 49,600 | 256 per batch |
| **This project so far** | Qwen2.5-0.5B | **12** | 48 |

No paper reports the number of GRPO steps a pretrained model needs to learn hidden-tree search, because none has tried.

---

## 3. Open problems the authors themselves state

"Verified" means the wording was checked against the downloaded paper in the quote-verification pass. "Read in full text" means it was copied from downloaded text in the second-round notes. Anything else is marked.

| Paper | Authors' wording | Where | Status | How the project could address it |
|---|---|---|---|---|
| [Beresnev et al.](https://arxiv.org/html/2607.07492v1) | "Future work should therefore separate next-action quality, failure detection, backtrack target quality, and post-backtrack continuation more explicitly." | §6 | Verified | Tree simulator scores each of the four parts separately, under RL (their paper is supervised only) |
| [Yu et al.](https://arxiv.org/html/2602.05548v4) | "standard GRAE provides no systematic reward-directed update toward an unseen trajectory before it is sampled." Expected change ≈ 0 under an uncorrelatedness assumption | Appendix B.3 | Verified (stated claim, not a listed open problem; the assumption is untested) | Masked GRPO measures the change in an excluded behaviour directly |
| [Wu et al.](https://arxiv.org/html/2507.14843v5) | "identifying which components cause expansion or shrinkage requires matched interventions." | Limitations | Verified | Standard versus masked versus random-drop arms are matched interventions |
| [Wong et al.](https://arxiv.org/html/2611.09828) | "Understanding the difference between environments that elicit behaviors seeded by pre- or mid-training vs. entirely new behaviors." | §8 | Read in full text | Starting policies with known backward-move rates (old position-following starts versus new content-reading starts) |
| [Wong et al.](https://arxiv.org/html/2611.09828) | "Work that translates our methods to mitigate undesirable behaviors outside of reward hacking such as unintended generalizations." | §8 | Read in full text | Applies screening to a *wanted* strategy, the opposite sign of interest |
| [Yang et al.](https://arxiv.org/html/2606.00183) | The setting "provides a tractable testbed for future directions including principled memory management, context pruning, and scalable RL algorithms for long-horizon interactive reasoning." | §6 | Read in full text | First test of their environment on a pretrained model. They do not say "test this on a pretrained LM"; that link is this review's reading |
| [BODHI](https://arxiv.org/html/2608.02867) | Their aim is to characterise standard pipelines "rather than isolate reward verification from on-policy optimization; on-policy distillation would address that complementary causal question." | Limitations | Read in full text | Add an arm that trains by plain imitation on the model's own successful rollouts |
| [Prakash and Buvanesh](https://arxiv.org/html/2510.03971v1) | "exploring optimal weightings or curricula for easy versus hard tasks could further improve convergence." | §7 | Verified | Compare a depth mixture with a gated depth-1-then-depth-2 curriculum, where theory names the right easy instance |
| [Prakash and Buvanesh](https://arxiv.org/html/2510.03971v1) | "We recommend that future evaluations include settings where base models initially fail, as success from these cold-start regimes offers a more robust measure of genuine progress in exploration and reasoning." | §8 | Verified | Report starting-policy pass@k on held-out depths |
| [Yuan et al.](https://arxiv.org/html/2509.25123v3) | "Future work may investigate the open question of whether RL can be scaled to acquire both atomic and compositional skills simultaneously without supervised scaffolding." | §5 | Verified | Compare starts with and without the backward move installed |
| [Pang and Wang](https://arxiv.org/html/2611.03627v1) | "future work can study how agents develop better reasoning patterns over long-term environments with memory, tools, exploration, and delayed rewards." Their own multi-step test had "no clear categorization of derivation and enumeration in this setting" | Appendix H; §6.4 | Verified | A tree gives exact strategy labels in a multi-step setting |
| [Yang, "What Outcome RL Buys"](https://arxiv.org/html/2610.34894v1) | "Whether real reach grows with scale is open." "Prolonged training is untested." | §4.3; §6 | Verified | Finishing / reliability / reach split at 0.5B with exact labels |
| [Zhou and Li](https://arxiv.org/html/2608.29188v1) | "Exhaustive enumeration is what makes access and execution separately measurable, which currently ties the direct analysis to Countdown." | Appendix A | Verified | A tree is a second fully enumerable domain; measure first-branch choice versus completion after a forced first edge |
| [Qin et al.](https://arxiv.org/html/2504.07052v2) | "Investigating whether LLMs can autonomously optimize their reasoning modes, particularly through reinforcement learning paradigms, is a promising future direction" | §7 | Verified | Optional: mix instances that need search with ones that do not |
| [Xiong et al.](https://arxiv.org/html/2504.11343v2) | "One possible explanation is that defining negative samples solely based on final answer correctness may be too coarse" (hedged; offered for one result) | §5 (v2) | Verified, with hedge | The project defines a sample class by behaviour, not by correctness |
| [Ren and Sutherland](https://arxiv.org/html/2407.10490v4) | "We leave the study of the token-wise learning dynamics ... to future work." | Appendix A.2 | Verified | Step-by-step probes of a held-out state under a policy-gradient update |
| [Luo et al.](https://arxiv.org/html/2608.18574v3) | "Our analysis characterizes local update effects and does not capture nonlinear dynamics over extended training." | §7 | Verified | Track the excluded behaviour over a full run, not one update |
| [Sun et al. (DELTA)](https://arxiv.org/html/2509.21016v2) | "We therefore advocate that future evaluations explicitly isolate and track this subset" (problems with pass@K = 0) | §6 | Verified | Track held-out depths where the start policy never succeeds |
| [Ni et al.](https://arxiv.org/html/2510.15990v1) | "highlighting the need for algorithms that explicitly expand the solution space." | §7 | Verified | Background motivation only |
| [Yue et al.](https://arxiv.org/html/2504.13837v5) | "Exploration in high-level abstraction, fine-grained credit assignment, and multi-turn agent-environment interactions may alleviate this problem." | §7 | Verified | A multi-turn environment at minimal scale |
| [Shao et al.](https://arxiv.org/html/2506.10947) | Paraphrase: future RLVR work should be confirmed on other models and use spurious rewards as dummy baselines | §1 | **Not re-verified** (first-round fragment) | Random-reward and format-reward control arms |
| [Wei and Kim](https://arxiv.org/html/2606.22938v1) | The paper's only open question concerns inference: "it is an open question to develop better orchestration and inference pipelines." | §4.4 | Verified | None directly. Any statement that the paper "leaves open" shared weights or masked rollouts is the project's reading, not the authors' words |

---

## 4. What is and is not already done

**The key correction.** An earlier draft of the project's novelty claim said no prior work excludes a behaviour's rollouts from GRPO and then measures that behaviour. That is wrong. Wong, Engels and Nanda do exactly this for reward hacking (gaming the test instead of solving the problem). They "screen any rollouts flagged by the monitor from advantage calculation, meaning they do not contribute to advantage normalization within-group and their policy-gradient loss term is zero", and report: "We saw reward hacking break out in four out of ten seeds using screening with the ground truth monitor" ([Appendices G and J](https://arxiv.org/html/2611.09828)).

| Prior work | What it did | Main result | What it leaves untested (relative to the project) |
|---|---|---|---|
| [Wong, Engels, Nanda](https://arxiv.org/html/2611.09828) (arXiv, Nov 2026; first posted as a [blog report](https://www.greaterwrong.com/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against), Dec 2025) | Drops monitor-flagged rollouts from GRPO advantages on Qwen3-4B; 200–400 steps; ten seeds | Hacking still broke out in 4 of 10 seeds. Screening "fails to target behaviors correlated with reward hacking" | An *unwanted*, reward-earning behaviour. The excluded class is a conjunction (overwrote tests *and* was otherwise wrong), so rollouts containing the action stayed in the update. Only *rates* measured. No fixed held-out states. A KL term still applied to screened tokens |
| [Ward et al.](https://arxiv.org/html/2610.17062v1) (gradient routing) | A "filtering" baseline under GRPO on SmolLM2-135M with a deliberately leaky monitor | Filtering "still produce[s] high rates of undetectable reward hacking" | The filter is leaky by design; a rewarded sibling behaviour exists. How the filter treats group statistics is not defined in the text read |
| [Zhu et al.](https://arxiv.org/html/2506.01347v2) / [NOPO](https://arxiv.org/abs/2611.17287) | Update only on failed answers; correct answers get no gradient | Correct answers still become more likely; NOPO lifts CodeContests pass@512 from 51.05 to 66.95 | Excluded class defined by *reward*, not behaviour; all survivors are failures |
| [BODHI](https://arxiv.org/html/2608.02867) | Measures backward-move probability at forced dead ends before and after RLVR | Rises to about 0.15–0.17 | Full-view mazes; one-step reversal only; compares RL with distillation, with no arm that removes backward moves from RL |
| [Yang et al.](https://arxiv.org/html/2606.00183) (tree theory) | Proves staged emergence of depth-first search on hidden k-ary trees | Depth 1 then depth 2 suffices for deeper trees | Toy two-head model from zero initialisation; no pretrained model; no GRPO |
| [Beresnev et al.](https://arxiv.org/html/2607.07492v1) | Hidden graph, Qwen3-0.6B, supervised recovery targets | 3.8% to 76.5% success; 47.7% perfect backtracks | No RL; software truncates context after a backtrack |
| [Prakash and Buvanesh](https://arxiv.org/html/2510.03971v1) | Qwen2.5-1.5B, Dr.GRPO, star graph in the prompt | Zero-reward start defeats four methods; the right easy mixture fixes it | Graph is fully visible; backtracking is read informally from text, not measured |
| [Abdulsalam et al.](https://arxiv.org/html/2607.07646v3) (NeurIPS 2026 per arXiv comment) | Shows a strategy practically absent before RL (pass@1024) and audits every step after | "The base model provides the ingredients; RL builds the procedures." | Not a search task; rollouts using the new strategy drive the update |

**Accurate statement of what remains new** (scoped to what was searched):

1. Excluding a **wanted** strategy rather than an unwanted hack.
2. Measuring the **quality** of the excluded behaviour (does it return to the right place) and not only how often it occurs. Every measurement found in the screening literature is a rate.
3. Excluding **every rollout that contains the action**, not a narrower conjunction.
4. Measuring on **fixed held-out states** with exact probabilities.
5. Training a **pretrained language model with RL on a hidden tree or graph** at all. After nine papers read in full and eight further searches, none was found.

Items 1–4 are a complement to Wong et al. (same mechanism, opposite purpose). Item 5 is a reproduce-and-extend of Yang et al. Since the course does not require novelty, a clean reproduction of Wong's breakout, Prakash's curriculum effect or Yang's staged emergence in this setup already counts as success.

---

## 5. Proposed narrative

### Motivation paragraph (could open the paper)

> Reinforcement learning with verifiable rewards makes language models far more accurate on their first attempt, but a growing body of evidence says it rarely makes them solve what they could not already solve with more attempts: most gains are finishing and reliability, not reach. The clearest exceptions come from small controlled tasks, where RL assembles new procedures out of steps the model already has. Search is the natural test case. Theory proves that outcome reward alone teaches backtracking and depth-first search to toy policies, yet every language model shown to backtrack reliably was first taught to do so by supervision or by its software harness, and the theory has never been tested on a pretrained model. A second gap sits underneath: GRPO gives no direct reward signal to behaviour that is missing from its sampled rollouts, and whether shared weights carry improvement to such behaviour is argued on paper but unmeasured for a useful strategy. We train Qwen2.5-0.5B with GRPO on hidden-graph search, where a simulator labels every action, and ask two questions: does depth-first search emerge in the staged way theory predicts, and does backtracking still improve when every rollout that backtracks is removed from the update?

### Central question

**When GRPO improves a small language model at hidden-graph search, is it building a search strategy or sharpening habits it already had — and does the strategy depend on its own rollouts being in the update?**

### Falsifiable predictions taken from the literature

| # | Prediction | Source | What would count against it |
|---|---|---|---|
| P1 | **Masked arm, shared weights:** the expected change in the probability of the correct backward move at held-out states is about zero, because excluded rollouts supply no reward term | [Yu et al., Appendix B.3](https://arxiv.org/html/2602.05548v4) (first-order argument under an untested assumption) | A consistent rise (or fall) across seeds, beyond the random-drop control |
| P2 | **Tabular control:** a lookup-table policy with one row per state gets exactly zero update on rows reached only through backward moves when those rollouts are masked | Project's reading of [Wei and Kim, §5.2](https://arxiv.org/html/2606.22938v1) (gradient scales with on-policy visits); not a claim the authors make | Any change in those rows (would indicate an implementation bug) |
| P3 | **Mid-depth dip:** under standard GRPO on a long corridor, the probability of *continuing* a retreat at middle depths briefly falls before it rises | [Wei and Kim, Lemma 2 and §6](https://arxiv.org/html/2606.22938v1) | Monotone rise at every depth. Needs corridor depth of at least 4–5 |
| P4 | **Staged emergence:** with depth-1 trees only, the model learns "go back at a wrong leaf" and "do not repeat a child" but fails deeper trees at roughly 1/k^(depth−1); "go back from an exhausted internal node" appears only once depth 2 is trained | [Yang et al., §1.1 and Theorem 2](https://arxiv.org/html/2606.00183) | Depth-1 training alone solving depth 2, or the skills appearing in a different order |
| P5 | **Depth generalisation:** after depth 1 and depth 2, success holds on depths 3 and 4 never seen in training | [Yang et al., Theorem 3](https://arxiv.org/html/2606.00183) | Success collapsing beyond depth 2 |
| P6 | **Breakout through correlated behaviour:** in the masked arm the backward-move rate does not stay fixed; it rises if surviving rollouts reward its precursors (reaching a dead end and not stopping) | [Wong et al., Appendix J](https://arxiv.org/html/2611.09828) | Backward-move rate flat in every seed |
| P7 | **Bimodal seeds:** masked runs split into "no change" and "large breakout" rather than clustering around a mean | [Wong et al. blog report](https://www.greaterwrong.com/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against): "Most runs had a binary outcome" | A single tight cluster across ten seeds |
| P8 | **Rate without quality:** masking raises how often the model moves backward but not whether it returns to the right node | [Zhu et al.](https://arxiv.org/html/2506.01347v2) redistribution; [Beresnev et al., §6](https://arxiv.org/html/2607.07492v1); the project's own first result | Return-point quality improving in the masked arm |
| P9 | **No start, no learning:** on depths where the start policy never succeeds in a group, GRPO does not move; easy instances that do not require the missing skill do not help | [Prakash and Buvanesh, §3 and §5.1](https://arxiv.org/html/2510.03971v1) | Learning from a true zero-success start |
| P10 | **Backward-move probability stays modest unless search is truly learned:** published post-RL values are about 0.15–0.17 in full-view mazes; a hidden tree makes the move necessary, so values near 1 at dead ends are the mark of real depth-first search | [BODHI, §5.2](https://arxiv.org/html/2608.02867) | Success rising while the probability at exhausted internal nodes stays low (a shortcut) |

P1 against P6 is the core tension. Yu et al. predict "about zero"; Wong et al. observed "breaks out in four of ten seeds". Either outcome on a wanted strategy is informative.

---

## 6. Ranked experiment plan

### 6.1 Task design: hidden k-ary tree

| Design choice | Recommendation | Reason |
|---|---|---|
| Shape | Full k-ary tree, k = 2 or 3; one hidden goal leaf; dead ends revealed on arrival | Matches [Yang et al., §2.1](https://arxiv.org/html/2606.00183); generalises the current fork task |
| Observation | Current node's menu of edge letters (order permuted per episode) plus a label: internal, dead end, or goal; full history in context | Same interface as the current task; permutation keeps the content-versus-position test valid |
| Actions | One edge letter per step (one letter leads back toward the root) or STOP | Unchanged from the current task |
| **Revisits allowed** | The simulator does not end the episode when a tried child is chosen again; use a turn cap | Yang et al. end the episode on any repeat, and under that rule with uniform goals "any policy π ∈ Π_success has the same expected path length" (Proposition 1). Allowing revisits makes efficiency measurable. It is also less sparse for a sloppy small model |
| **Parallel edges dropped** | One edge per parent–child pair (Wei and Kim's L set to 1) | Parallel edges matter for Wei and Kim's speed-up proof, not for where to return; they add menu entries with no strategic content |
| **Leaves capped** | Training trees with at most about 8–9 leaves (k = 2 up to depth 3, or k = 3 at depth 2) | In the masked arm, the only surviving successes are rollouts that reach the goal with no backward move, roughly 1 in (number of leaves). With too many leaves almost every group is dropped or all-fail (Wong et al.'s "over-screening") |
| **Easy-instance curriculum** | Train on depth 1 and depth 2; hold out depths 3–4. Compare (a) depth 1 only, (b) gated depth 1 then depth 2, (c) mixed from the start | Yang et al. need depth 2; Prakash and Buvanesh show that easy instances which do not exercise the missing skill do not transfer |
| Turn cap | About twice the expected cost of random depth-first search: expected actions are 2, 6, 14 for k = 2 at depths 1–3 and 3, 12, 39 for k = 3 | Derived in the research notes, not taken from a paper; a tighter cap turns correct searches into failures |
| Reward | 1 at the goal, 0 otherwise; no length penalty at first | Wei and Kim's theorem uses a length penalty and only "heuristically expect[s]" a finite horizon to behave the same; a reward ablation can come later |
| Starting policy | The new content-reading starts (λ 0.80–1.00); report start-policy success and backward-move probability on every depth before RL | Every positive result in the literature starts from non-zero success on the easy part |

### 6.2 Arms

| Arm | What it is | What it answers |
|---|---|---|
| **Standard GRPO** | Unchanged | Reproduces Yang et al.'s staged emergence on a pretrained model (P4, P5) |
| **Masked GRPO** | Drop every rollout containing an executed backward move before group statistics and loss | P1, P6, P7, P8 |
| **Random-drop control** | Drop the same fraction of rollouts at random, matched per step to the masked arm | Separates "backward moves removed" from "smaller, noisier batch" ([Wong et al., Appendix G](https://arxiv.org/html/2611.09828)) |
| **Random-reward / format-reward control** | Reward by coin flip, or reward any well-formed episode | Tests whether changes are reward-driven or a generic effect of updating (Shao et al.) |
| **Tabular control** | Lookup-table policy, same simulator, same GRPO code, same mask | P2; also a correctness check on the masking code |
| Optional: imitation on own successes | Supervised update on successful rollouts, same prompts and group size | BODHI's unanswered question; Abdulsalam et al. find GRPO beats this late, not early |

### 6.3 Metrics the simulator can check exactly

| Metric | Definition | Comparable to |
|---|---|---|
| Success by depth, including held-out depths | At least 128 fresh trees per depth | Yang et al. |
| Backward-move probability at forced states | Force a legal history, read the probability of the backward letter. Three state types: (a) at a wrong leaf; (b) at an internal node with all children tried; (c) at an internal node with an untried child (backward is wrong here) | BODHI's dead-end probe; type (b) is the test of P4 |
| Failure detection | Among visits to (a) and (b) states, share where the sampled action is backward | Named by Beresnev et al.; defined here |
| Return-point quality | A retreat (run of backward moves) is *perfect* if it stops at the deepest ancestor with an untried child; otherwise *short* or *overshoot* | Beresnev et al.'s "perfect backtrack" (47.7% supervised reference value) |
| Post-return continuation | After a retreat, share of next actions that pick an untried child | Named by Beresnev et al.; defined here |
| Repeat and illegal-action rates | Per decision | Yang et al.'s first-learned skills |
| Actions to goal ÷ random-DFS expectation | On successful episodes | Wei and Kim's hitting time |
| Start-policy pass@k at large k | k = 64, 256, 1024 on depths 2–4, same sampling settings | Abdulsalam et al.'s absence check |
| Order-of-emergence curves | Repeat rate, probability at (a), probability at (b), per checkpoint | P4 |

**Do not use raw backward-move frequency as a headline.** Beresnev et al. report more valid backtracks without more solves, and the project's own first result is a rate gain with no quality gain.

### 6.4 Controls the project already has (keep them as required gates)

- **Menu-permutation gate.** No strategy claim is made from a policy with λ near 0. Report base accuracy next to each λ, since position bias is hard to detect near floor or ceiling.
- **STOP decomposition.** Split every recovery gain into "stops less" and "chooses direction better". This is the project's version of Yang's finishing-versus-reach split.
- **History-sensitive direction score** at paired states with a confidence interval.

### 6.5 Ranked order of work

1. **Run the pending comparison on the single-fork graph from the new starts.** Standard, masked and random-drop arms; several hundred GRPO steps, not 12; five to ten seeds; per-seed plots. This is the cheapest test of P1 versus P6–P8, and it is the first time the comparison starts from a policy that reads the menu and can retreat (90–100% forced-retreat completion in two seeds). The start policy's unaided 50% success is the no-backtracking ceiling, so any standard-GRPO success above 50% requires backtracking.
2. **Reproduce Yang et al. with standard GRPO on the tree.** Depth 1 only versus depth 1 + 2 (gated and mixed); test on depths 3–4. This is the highest-value new result: the sharpest published prediction, never tested on a pretrained model.
3. **Masked and random-drop arms on the tree,** with return-point quality at held-out states. This is where quality, not rate, can first be measured, because a multi-fork tree has more than one possible return point.
4. **Attribution controls:** random or format reward; tabular policy; optional imitation arm.
5. **Extensions if time allows:** Lemma 2 dip on a long-corridor version of the single-fork graph (P3); skewed goal prior with a step cost to test "ranked" depth-first search; a visited-children summary in the observation to separate remembering from deciding; Qwen2.5-1.5B or a second model family.

### 6.6 Risks and fallbacks

| Risk | Evidence | Fallback |
|---|---|---|
| **Too few steps.** 12 steps is one to three orders of magnitude below published runs | Table in Section 2; Abdulsalam et al. see a strategy shift thousands of steps after early gains flatten | Budget several hundred to 1,000 steps; one-letter actions keep rollouts cheap. Do not stop at the first plateau |
| **Zero starting success on depth 2 or deeper** | Four RL methods fail from zero on a star graph; untrained Qwen3-0.6B scores 0.0% on a hidden graph | Measure start-policy success first; extend the supervised starting recipe to depth-1 trees; mix depths |
| **Wrong easy instances** | Prakash and Buvanesh: some easy mixtures plateau near 0.5 reward and do not transfer | Include depth 2 from early on; compare gated and mixed schedules |
| **Masked arm starves** (most groups dropped or all-fail) | Wong et al.: screening "effectively reduces the overall batch size" | Leaf cap; group size 16 or more; random-drop control; log the drop rate per step |
| **Seed-to-seed bimodality** | Wong et al.: 4 of 10 seeds break out | Ten seeds where affordable, three as a floor; report per-seed outcomes, not only means |
| **Standard GRPO also learns nothing** | Possible at 0.5B; Countdown is reported to fail at this size | Move to Qwen2.5-1.5B; lengthen the supervised start. A null with full audits is still a reportable reproduction of the "sharpening" findings |
| **The model already has the behaviour** | Qwen2.5 models backtrack in text from the start | Argue absence from the mask and from start-policy pass@k, not from the base model's innocence; phrase claims as "within N samples" |
| **Collapse after early gains** | Reported on small-model Sokoban and for negative-only training after hundreds of steps | Track entropy; keep checkpoints; report the best pre-collapse checkpoint as NOPO does |

---

## 7. Limitations of this review

**How the notes were made**

- The five first-round note files were produced with a fetch tool that summarises pages and returns quotations of at most about 125 characters. Three second-round files (quote verification, novelty follow-up, tree-search follow-up) downloaded full paper text and override the first round.
- Every direct quotation in this report comes from the second-round files. Numbers and descriptions marked "first-round notes, not re-verified" were not checked against source text.

**Read only in part**

- Wong et al.: §3.1, §3.3, §5, §7 and several appendices not read; the breakout curves are in a figure that could not be read, so per-seed rates for the paper version are unknown. The 0.9% figure in the notes is from the three-seed 2025 blog post.
- Ward et al.: how the filtering baseline handles group statistics is not defined in the text read; its numbers are figure-only.
- Yang et al.: proofs not checked; figures unreadable, so no measured success rate by depth can be quoted.
- BODHI: §2 and §4 skimmed; how dead-end states were sampled is not stated.
- Wei and Kim: proofs skimmed for statements only.
- Beresnev et al.: graph generator not described and no code link found, so the task cannot be reproduced exactly. The abstract's "13 points" for Blocksworld conflicts with its own Table 3 (about 21 points); that number is not used here.
- Abdulsalam et al.: the title and some scope sentences changed between v1 and v3; this report cites v3. Learning rate, step count and group size for the Qwen3-4B run are not given.

**Not verified**

- Quotations from He et al., ProRL, Shao et al., Chen et al., TreeFlex, Cai et al., ReTRAIL, F-GRPO, Fang Wu et al. and most other first-round papers. They are paraphrased here.
- Venue for Gandhi et al. (2025) and Ni et al. (header says "Preprint. Under review."). Yu et al.'s NeurIPS 2026 label rests on the arXiv comments field only. Acceptance status of the Wong et al. paper version was not confirmed.
- The TinyZero statement about Qwen2.5-0.5B is a one-line README remark with no numbers.
- Section numbers are from arXiv HTML headings of the version listed and can differ in later versions.

**Searches that could not be run**

- OpenReview returned a verification screen; no reviews or ICLR 2027 submissions without arXiv versions were read.
- DBLP and Semantic Scholar were blocked or rate-limited for venue checks; Semantic Scholar's citation index for Wei and Kim was visibly incomplete.
- arXiv listings from the last week of November 2026 are thinly indexed by web search.

**Consequence.** Every "none found" in this report (no RL on a hidden tree with a pretrained model; no exclusion of a wanted strategy; no quality measurement under screening) means "not found in these searches", not "does not exist".

**Statements that are this review's reading, not the authors'**

- That Wei and Kim's or Yang et al.'s theory "leaves open" pretrained models, shared weights or masked rollouts.
- Prediction P2, the turn-cap arithmetic, the metric definitions for failure detection, return-point quality and post-return continuation, and the ranking of tasks and experiments.

---

## Conclusion

The literature gives the project a better story than "backtracking did not emerge". Outcome-reward RL on language models is now understood to deliver finishing and reliability first and new reach rarely, and the project's audited "stops less, chooses by position" result is that finding in a setting small enough to check every action. The open ground is narrower than first claimed, because screening a behaviour out of GRPO has been done, but it is real: nobody has screened a *useful* strategy, scored its *quality*, or trained a pretrained model by RL on a hidden tree at all.

The strongest next step is therefore a reproduction with a twist. Theory supplies sharp predictions (staged emergence, depth generalisation, zero expected change under masking), safety work supplies a competing observation (breakout in four of ten seeds), and the project already owns the two controls the field mostly lacks (the permutation gate and the STOP decomposition). Whichever way the masked arm goes, the result discriminates between two published claims, provided the runs are long enough and seeded enough to see it.

---

## References

Venue is given only where confirmed by a proceedings page or the arXiv comments field.

**Debate: sharpening versus expansion**

- Yue et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" NeurIPS 2025 (Oral). [arXiv 2504.13837](https://arxiv.org/abs/2504.13837)
- Wu, Xuan, Xing, Lu, Liu, Dong, Harchaoui, Choi. "The Invisible Leash? Why RLVR May or May Not Escape Its Origin." [arXiv 2507.14843v5](https://arxiv.org/html/2507.14843v5)
- Yang, S. "What Outcome RL Buys: Finishing, Reliability, Rarely Reach." [arXiv 2610.34894v1](https://arxiv.org/html/2610.34894v1)
- Zhou, Li. "Locked at the Entrance, Open Inside: Where RLVR Narrows the Solution Space." [arXiv 2608.29188v1](https://arxiv.org/html/2608.29188v1)
- Ni et al. "Can GRPO Help LLMs Transcend Their Pretraining Origin?" Preprint. [arXiv 2510.15990v1](https://arxiv.org/html/2510.15990v1)
- Zhao et al. "Echo Chamber: RL Post-training Amplifies Behaviors Learned in Pretraining." COLM 2025 (arXiv comments). [arXiv 2504.07912](https://arxiv.org/abs/2504.07912)
- Yuan et al. "From f(x) and g(x) to f(g(x)): LLMs Learn New Skills in RL by Composing Old Ones." ICLR 2026. [arXiv 2509.25123v3](https://arxiv.org/html/2509.25123v3)
- Sun et al. "RL Grokking Recipe: How Does RL Unlock and Transfer New Algorithms in LLMs?" (DELTA). ICLR 2026. [arXiv 2509.21016v2](https://arxiv.org/html/2509.21016v2)
- Zhang, Neubig, Yue. "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models." ICML 2026, PMLR 306:157861–157894. [arXiv 2512.07783](https://arxiv.org/html/2512.07783)
- Abdulsalam, Patel, Saxe. "How New Reasoning Strategies Emerge in RL Post-Training: A Controlled Study." NeurIPS 2026 poster (arXiv comment). [arXiv 2607.07646v3](https://arxiv.org/html/2607.07646v3)
- Wang et al. "New Skills or Sharper Primitives? A Probabilistic Perspective on the Emergence of Reasoning in RLVR." [arXiv 2602.08281](https://arxiv.org/html/2602.08281)
- Pang, Wang. "Not All Reasoning Generalizes: A Case Study on Learning Generalizable Reasoning Strategies in RLVR." [arXiv 2611.03627v1](https://arxiv.org/html/2611.03627v1)
- Liu et al. "ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models." [arXiv 2505.24864](https://arxiv.org/html/2505.24864)
- Wu, F. et al. "Position: The Hidden Costs and Measurement Gaps of Reinforcement Learning with Verifiable Rewards." [arXiv 2509.21882v2](https://arxiv.org/html/2509.21882v2)
- Tamba. Answer-order permutation study. [arXiv 2607.20864](https://arxiv.org/html/2607.20864)

**GRPO mechanics and variants**

- Yu, Chen, Liu, Zhang, Qu. "Unveiling Implicit Advantage Symmetry: Why GRPO Struggles with Exploration and Difficulty Adaptation." NeurIPS 2026, to appear (arXiv comments only). [arXiv 2602.05548v4](https://arxiv.org/html/2602.05548v4)
- Zhu et al. "The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning." NeurIPS 2025 (per NOPO's reference list). [arXiv 2506.01347v2](https://arxiv.org/html/2506.01347v2)
- Xu, He, Zhang, Wang, An. NOPO (negative-only policy optimisation). NeurIPS 2026 (PDF header). [arXiv 2611.17287](https://arxiv.org/abs/2611.17287)
- Deng, H. et al. GRPODropout. [arXiv 2610.11854v1](https://arxiv.org/html/2610.11854)
- Ren, Sutherland. "Learning Dynamics of LLM Finetuning." ICLR 2025. [arXiv 2407.10490v4](https://arxiv.org/html/2407.10490v4)
- Liu, J. et al. Gradient coupling in agentic RL. [arXiv 2509.23870v4](https://arxiv.org/html/2509.23870v4)
- Luo et al. "Beyond Forgetting: Diagnosing and Harnessing Shared Reasoning in Continual RLVR." [arXiv 2608.18574v3](https://arxiv.org/html/2608.18574v3)
- Xiong et al. "A Minimalist Approach to LLM Reasoning: from Rejection Sampling to Reinforce." [arXiv 2504.11343v2](https://arxiv.org/html/2504.11343v2)
- Yu, Q. et al. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale." NeurIPS 2025. [arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- Liu, Z. et al. "Understanding R1-Zero-Like Training: A Critical Perspective" (Dr. GRPO). [arXiv 2503.20783](https://arxiv.org/html/2503.20783)
- Zheng et al. GSPO. [arXiv 2507.18071](https://arxiv.org/html/2507.18071)
- He, Fried, Welleck. "Rewarding the Unlikely: Lifting GRPO Beyond Distribution Sharpening." [arXiv 2506.02355](https://arxiv.org/html/2506.02355)
- Plyusov et al. F-GRPO. EMNLP 2026. [arXiv 2602.06717](https://arxiv.org/html/2602.06717)
- Deng, W. et al. "On the Effect of Negative Gradient in Group Relative Deep Reinforcement Optimization." NeurIPS 2025. [arXiv 2505.18830](https://arxiv.org/html/2505.18830)
- Feng et al. LENS. [arXiv 2510.08696v1](https://arxiv.org/html/2510.08696v1)
- Shao et al. "Spurious Rewards." ICML 2026 (PMLR 306, per first-round notes). [arXiv 2506.10947](https://arxiv.org/html/2506.10947)
- Chen et al. Exploration versus exploitation under random rewards. [arXiv 2512.16912v3](https://arxiv.org/html/2512.16912v3)

**Behaviour exclusion and filtering**

- Wong, Engels, Nanda. "Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL." [arXiv 2611.09828](https://arxiv.org/html/2611.09828). Earlier version: "Steering RL Training: Benchmarking Interventions Against Reward Hacking," LessWrong, 29 Dec 2025 ([mirror](https://www.greaterwrong.com/posts/R5MdWGKsuvdPwGFBG/steering-rl-training-benchmarking-interventions-against)).
- Ward, Hu, Wong, Hu, Woodworth, Turner, Cloud. "Gradient Routing Localizes and Removes Unintended Behaviors in RL." [arXiv 2610.17062v1](https://arxiv.org/html/2610.17062v1)
- Ye et al. OM-GRPO. EMNLP 2026. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2547/)
- Zhang, Z. et al. ROSS. [arXiv 2609.35954](https://arxiv.org/html/2609.35954)
- Ding et al. FAPO. [arXiv 2510.22543v2](https://arxiv.org/html/2510.22543)

**Search, backtracking and testbeds**

- Wei, Kim. "Provable Benefits of RLVR over SFT for Reasoning Models: Learning to Backtrack Efficiently." ICML 2026, PMLR 306:133778–133815. [arXiv 2606.22938v1](https://arxiv.org/html/2606.22938v1)
- Yang, Huang, Liang, Chi. "Agentic Transformers Provably Learn to Search via Reinforcement Learning." [arXiv 2606.00183](https://arxiv.org/html/2606.00183)
- Beresnev, Makharev, Khalikov, Oseledets, Anokhin. "Search, Fail, Recover: A Training Framework for Correction-Aware Reasoning." [arXiv 2607.07492v1](https://arxiv.org/html/2607.07492v1)
- Saha, Sharma, Chaturvedi, Asher. "BODHI: Do LLMs Branch Out and Discover Heterogeneous Inferences?" [arXiv 2608.02867](https://arxiv.org/html/2608.02867)
- Prakash, Buvanesh. "What Can You Do When You Have Zero Rewards During RL?" [arXiv 2510.03971v1](https://arxiv.org/html/2510.03971v1)
- Qin, Alvarez-Melis, Jelassi, Malach. "To Backtrack or Not to Backtrack: When Sequential Search Limits Model Reasoning." COLM 2025 (arXiv comments). [arXiv 2504.07052v2](https://arxiv.org/html/2504.07052v2)
- Gandhi, Chakravarthy, Singh, Lile, Goodman. "Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs." Venue unconfirmed. [arXiv 2503.01307v2](https://arxiv.org/html/2503.01307v2)
- Zeng, Huang et al. "SimpleRL-Zoo." COLM 2025 (arXiv comments). [arXiv 2503.18892v3](https://arxiv.org/html/2503.18892v3)
- Cai, Wang, Chen, Dhingra. "How Much Backtracking is Enough?" [arXiv 2505.24273v2](https://arxiv.org/html/2505.24273v2)
- Li et al. "TreeFlex: Agents Navigating Their Own Search Trees." [arXiv 2610.20334](https://arxiv.org/html/2610.20334)
- Ye et al. ReTRAIL. [arXiv 2610.13058](https://arxiv.org/html/2610.13058)
- Park, Kaur, Arora. "How Does RL Post-training Induce Skill Composition? A Case Study on Countdown." [arXiv 2512.01775](https://arxiv.org/html/2512.01775)
- Pan et al. TinyZero (code repository, no longer maintained). [README](https://github.com/Jiayi-Pan/TinyZero/blob/main/README.md)
- Wang et al. RAGEN. [arXiv 2504.20073](https://arxiv.org/html/2504.20073)
- Dao, Vu. AlphaMaze. [arXiv 2502.14669v3](https://arxiv.org/html/2502.14669v3)
