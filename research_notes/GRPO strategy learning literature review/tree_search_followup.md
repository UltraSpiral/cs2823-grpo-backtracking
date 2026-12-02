# Hidden multi-fork tree search with GRPO on a small pretrained LLM: full-text follow-up on nine listed papers (as of 2 December 2026)

Scope: full-text notes on the listed papers plus one more search round, written to support an experiment in which Qwen2.5-0.5B to 1.5B is trained with GRPO on a hidden multi-fork tree (local view, one action per turn, one hidden goal leaf, dead ends revealed on arrival). This file does not repeat `tasks_and_testbeds.md` or `backtracking_and_search.md`; where it overlaps, it adds detail those files marked as "not reached" or corrects them.

**How papers were read.** Each arXiv HTML page was downloaded with `curl` and converted to plain text locally, so nothing was truncated by a summarising fetch tool. Quotations are copied from that text. Figures are not readable this way, so any number that exists only in a plot is reported as "figure only".

| Paper | Version read | Read status |
|---|---|---|
| Yang, Huang, Liang, Chi, "Agentic Transformers Provably Learn to Search via Reinforcement Learning", arXiv 2606.00183 | v1 (submitted 29 May 2026; only version listed). The HTML header prints "August 24, 2026", which does not match the submission history | Main text §1–§6 read in full; Appendix A.1 (formal theorem) and the phase descriptions in A.2 read; the proofs (A.2–C, about 6,900 lines) not read line by line |
| Saha, Sharma, Chaturvedi, Asher, "BODHI", arXiv 2608.02867 | v2 (20 Nov 2026) | Abstract, §3.1, §3.3, §5, §6, Limitations, Appendix B and C read in full; §2, §3.2, §3.4, §4 and Appendix A (maths part) skimmed only |
| Prakash and Buvanesh, "What Can You Do When You Have Zero Rewards During RL?", arXiv 2510.03971 | v1 (4 Oct 2025) | Full text including Appendices A–D |
| Abdulsalam, Patel, Saxe, "How New Reasoning Strategies Emerge in RL Post-Training: A Controlled Study", arXiv 2607.07646 | v3 (27 Nov 2026; arXiv comment: accepted at NeurIPS 2026, poster) | Main text §1–§9, NeurIPS checklist, Appendices A, B, F read in full; Appendices C, D, E skimmed |
| Beresnev, Makharev, Khalikov, Oseledets, Anokhin, "Search, Fail, Recover", arXiv 2607.07492 | v1 (8 Jul 2026) | §3, §4.1, §5 intro, §5.1, §6, §7, Appendix Table 4, §8.1–§8.5 read in full; Sudoku and Blocksworld sections not re-read |
| Yu et al., SFT survey, arXiv 2610.37681 | v1 (13 Oct 2026) | Abstract, outline, and every passage mentioning Wei and Kim or backtracking |
| Uemura and Suzuki, arXiv 2610.05200 | v2 (14 Nov 2026) | Abstract, §4, §5, related-work passage citing Wei and Kim; theory sections not read |
| Liu et al., "Verify–Backtrack Loop", arXiv 2610.41564 | v1 (30 Oct 2026) | Abstract, outline, keyword scan of full text |
| Sheng et al., "Reinforcement Learning Can Be Recovered From Its Own Rollouts", arXiv 2611.33102 | v2 (25 Nov 2026) | Abstract, §1, §6, Appendix A (settings), Appendix B.4; §3–§5 not read |

All IDs resolved to the expected papers. None resolved to something else.

---

## 1. Has anyone already run GRPO on a pretrained small LLM for hidden multi-fork tree search? If so, what did they find?

### Takeaway
No. After reading the nine listed papers in full text and running eight further searches, I found no paper that trains a pretrained LLM with GRPO (or any RL) on a hidden tree or hidden graph with local observations and one action per turn. The exact environment exists only as theory with a two-head toy transformer (Yang et al.); the nearest small-LLM result uses supervised recovery targets, not RL (Beresnev et al.); the nearest GRPO results on small Qwen models show the whole graph in the prompt (Prakash and Buvanesh; BODHI; LinTree).

### Cited Findings

#### 1.1 Yang et al., arXiv 2606.00183 — the exact environment, theory only

**Tree and observation (§2.1).**
- Trees are "full k-ary (k ≥ 2) trees T of depth l(T) ∈ [L] (L ≥ 2) with distinct nodes, i.e., each node in the tree has either k children or no children." Node identities are sampled without replacement from [N], with N ≥ (k^(L+1) − 1)/(k − 1). One leaf is the goal. — [§2.1](https://arxiv.org/html/2606.00183)
- Actions: `up` or `down_i` for i ∈ [k]. "Actions are illegal if: (i) up at the root, (ii) down_i at a leaf, or (iii) the action that has already been queried at n_h." — [§2.1](https://arxiv.org/html/2606.00183)
- Observation at step h is o_h = (n_h, c_h): the current node ID and a label c_h ∈ {0, ×, ✓} meaning internal node, non-goal leaf, goal. — [§2.1, Eq. 2](https://arxiv.org/html/2606.00183)
- "The episode terminates when c_h = ✓ or an illegal action is taken." Maximum episode length is H = 2N, justified by the footnote "each edge can be visited at most twice (down/up)". — [§2.1](https://arxiv.org/html/2606.00183)
- The state given to the policy is the whole history s_h = (o_1, a_1, …, o_{h−1}, a_{h−1}, o_h). Reward is r_{h+1} = 1{s_{h+1} is a success state}; return is undiscounted in the main analysis, so maximising return equals maximising success rate. — [§2.1, Eq. 3–5](https://arxiv.org/html/2606.00183)

**Policy class (§2.2, §3.1).**
- A "two-head transformer model" with merged key-query matrices and most blocks zeroed: f_θ(E) = P·E_a·softmax(E_n^T B E_n') + Q·E_c·softmax(E_c^T C E_c), with θ = {P, Q, B, C}. Each history column embeds the tuple (previous node, previous action, current node, current label). The authors call this "standard simplification in theoretical analyses". — [§2.2, Eq. 7–11](https://arxiv.org/html/2606.00183)
- Head 1 (B, P) "retrieves action history and suppresses tried children from being selected again." Head 2 (C, Q) "uses label history to promote action up at non-goal leaves and suppress up at internal nodes." When all children are tried, every `down_i` logit is suppressed so `up` becomes largest. — [§2.3](https://arxiv.org/html/2606.00183)
- Training: all matrices initialised to zero; the last row of P is fixed at 0; vanilla policy gradient on the population objective with reward-to-go, no baseline (Eq. 22). — [§3.1](https://arxiv.org/html/2606.00183)

**What "randomized DFS" means.** Verbatim: "Under our construction, the agent performs random DFS: it selects randomly among unvisited children, and goes up only at a wrong leaf or after all children of the current node have been explored." — [§2.3, after Theorem 1](https://arxiv.org/html/2606.00183)

**Curriculum (§3.2).**
- Stage (i): train on depth-1 trees until success R(π; P_1) reaches 1 − δ_1. Stage (ii): "as soon as the success rate R(π; P_1) reaches 1 − δ_1, we start training on depth-2 trees T ∼ P_2 until R(π; P_2) reaches 1 − δ_2." The switch is performance-gated, not step-gated. — [§3.2](https://arxiv.org/html/2606.00183)
- In the theory the depth-2 stage freezes B, C, Q and trains only the first k rows of P. — [§3.2](https://arxiv.org/html/2606.00183)
- Training trees are perfect k-ary trees with a uniformly distributed goal ("balanced goal"). — [§3.1, Eq. 17–19](https://arxiv.org/html/2606.00183)
- Theorem 2 (informal): depth-1 training reaches 1 − δ_1 in T_1 = O(1/(η ε^1.1)) iterations, after which success on depth l is only O(1/k^(l−1)) for 2 ≤ l ≤ L. — [§3.2, Eq. 23](https://arxiv.org/html/2606.00183)
- Why depth 1 is not enough: "generalization still fails because A_Q remains inadequately trained: after exhausting the children of a non-root internal node, the agent does not move up with high probability." — [§3.2](https://arxiv.org/html/2606.00183)
- Theorem 3 (informal): depth-2 training reaches 1 − δ_2 with δ_2 = ε^1.02/k^L in T_2 − T_1 = O(k^L/(η ε^1.1)) iterations, and then success is ≥ 1 − ε on "any full k-ary tree T with depth l ∈ [L] and any goal node". — [§3.2, Eq. 24](https://arxiv.org/html/2606.00183)
- Order of learning stated in the contributions: "the transformer first learns to backtrack from failed leafs and avoid repetitive actions by training on depth-1 trees, and then by further training on depth-2 trees, it learns to compose them and backtrack from internal nodes when their offsprings are all exhausted." — [§1.1](https://arxiv.org/html/2606.00183)

**Every assumption I found stated.**
- Balanced goal distribution (Eq. 19) for the main theorems. — [§3.1](https://arxiv.org/html/2606.00183)
- Assumption 1: "The matrices U, V, Z each have orthonormal columns" (node, action and label embeddings). — [§3.2](https://arxiv.org/html/2606.00183)
- Formal Theorem 5: k "larger than some absolute constant"; N = poly(k) ≥ max{k^5, (k^(L+1) − 1)/(k − 1)}; "L is treated as a constant"; η "smaller than some absolute constant"; ln(1/ε) ≥ e^k, which the authors call "the hardest and the most extreme case" and say is without loss of generality. — [Appendix A.1](https://arxiv.org/html/2606.00183)
- Informal theorems require "k, N ∈ N+ are sufficiently large". — [§3.2](https://arxiv.org/html/2606.00183)
- Population (expected) gradient in the theory; zero initialisation; simplified two-head parameterisation; last row of P fixed; B, C, Q frozen in stage (ii); training on perfect trees only "to exploit symmetry". — [§2.2, §3.1, §3.2](https://arxiv.org/html/2606.00183)
- Illegal actions, including repeating an already-tried action at a node, end the episode with zero reward. — [§2.1](https://arxiv.org/html/2606.00183)

**Imbalanced goals and discounting (§4).**
- Proposition 1: "Under balanced goal distribution (19), any policy π ∈ Π_success has the same expected path length". So with uniform goals, path length cannot separate one always-successful policy from another in this environment. — [§4](https://arxiv.org/html/2606.00183)
- Definition 1 (ranked DFS): "at any reachable, non-terminal state, if the current node has unvisited children, the ranked DFS policy explores them in decreasing order of p^a_j; otherwise, it takes action up." — [§4](https://arxiv.org/html/2606.00183)
- Proposition 2: ranked DFS has strictly the shortest expected path among successful policies, and is the maximiser of discounted return for γ in (1 − C·(p^a_k)^L, 1). The training-dynamics theorems do not cover this case; the paper offers a construction (Theorem 4) and experiments. — [§4](https://arxiv.org/html/2606.00183)

**Experiments and sample counts (§5).**
- k = 3; N = (k^(L+1) − 1)/(k − 1) + 10; one-hot embeddings; zero init; stochastic policy gradient with batch size b = 256 trajectories; learning rate η = 10. — [§5](https://arxiv.org/html/2606.00183)
- Balanced: L = 4, γ = 1; depth-1 stage 1,000 iterations training {B, C, P̄, Q}; depth-2 stage 49,600 iterations training {B, P̄}. Footnote: "For faster convergence, we also train B at depth-2 stage in the experiments." — [§5](https://arxiv.org/html/2606.00183)
- Imbalanced: L = 3, γ = 0.9, p^a_{i+1} = 0.9·p^a_i; 1,100 and 50,000 iterations with all parameters trained at both depths. — [§5](https://arxiv.org/html/2606.00183)
- Evaluation every 50 iterations on L test sets of 128 "i.i.d. random full k-ary trees with depth l = 1, …, L". — [§5](https://arxiv.org/html/2606.00183)
- How depth generalisation is shown: by Theorem 3, and by Figure 3 (train and test success on random full 3-ary trees of depth 1–4 after training on perfect trees of depth 1 and 2). The text gives no numeric success rates; it says only "the experiment results overall agree with our theoretical analysis." Evidence that the policy is DFS is the match between learned matrices and the construction (Figures 5–7), not a behavioural audit of trajectories. — [§5](https://arxiv.org/html/2606.00183)

**Open problems and pretrained LMs.**
- There is no Limitations section. The only forward-looking sentence is in the conclusion: "Our work is a first step toward understanding complex agentic behavior in stochastic RL environments, and provides a tractable testbed for future directions including principled memory management, context pruning, and scalable RL algorithms for long-horizon interactive reasoning." — [§6](https://arxiv.org/html/2606.00183)
- On pretrained language models the paper says only that its setting works by "abstracting away the burden of opaque representation learning faced by practical LLM agents." There is no LLM experiment, no GRPO, no natural-language prompt. — [§1.1](https://arxiv.org/html/2606.00183)
- Semantic Scholar listed no citing papers for 2606.00183 when queried on 2 December 2026. — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2606.00183/citations?fields=title,externalIds,year&limit=100)

#### 1.2 Beresnev et al., arXiv 2607.07492 — hidden directed graph, Qwen3-0.6B, supervised (no RL)

**Task definition (§4.1).**
- "Each instance is a directed graph with distinguished nodes START, GOAL, and FAIL. The model must find a path from START to GOAL while avoiding FAIL, but it only observes the outgoing moves from its current node. After the model chooses a legal non-terminal move, the environment reveals the outgoing moves from the newly reached node as the next observation." — [§4.1](https://arxiv.org/html/2607.07492)
- Formal: graph G = (V, E), start s, goal g, failure node d; the environment state is the explored path p_t; the observation is O(v_t) = {u : (v_t, u) ∈ E}. "The solver must choose a visible neighbor, terminate when the goal is visible, or backtrack when the current branch is invalid or revealed to be unsolvable." — [§4.1](https://arxiv.org/html/2607.07492)
- Actions: `<node>MOVE X</node>`, `<done>START -> ... -> GOAL</done>`, `<backtrack>ID REASON</backtrack>`. A backtrack names any earlier node ID; the runtime then "truncates the context to that node". So the model jumps to a chosen ancestor in one action and the failed branch is removed from its context. — [§3.1, §3.3, §4.1](https://arxiv.org/html/2607.07492)
- Validator rules: a move must target a visible node; it "rejects moves to FAIL, rejects moving to GOAL instead of emitting <done>, and requires <done> when GOAL is already visible." A dead end is an observation "X -> FAIL or X -> (none)". — [§8.5](https://arxiv.org/html/2607.07492)
- Size: "All hidden directed graph experiments use Qwen3-0.6B and 300 training examples". Evaluation uses 200 examples (the text refers to backtracks "across 200 examples") and a 30-step budget. Average gold path length is 5.0. The graph generator (node count, branching, depth) is not described anywhere in the text. — [§4.1, §5.1, §8.5](https://arxiv.org/html/2607.07492)

**Recovery metrics: exact definitions (§5, Table 4).**
- Success: "a chain succeeds when its terminal <done> action parses as a complete valid answer for the given problem." Also tracked: generated steps and number of backtracks. — [§5](https://arxiv.org/html/2607.07492)
- Every emitted backtrack is put in one of four nested categories. Invalid: "Target is missing, points to the current last node, or is emitted after <done>." Valid: "Target exists and is earlier than the current node, but it is not confirmed as the best correction point." Correct: "Chosen target is a correct state, while the previous node is not correct." Perfect: "Target is correct, previous node is incorrect, and the next node after the target is not correct." — [Appendix Table 4](https://arxiv.org/html/2607.07492)
- "The categories are nested in quality: perfect backtracks are also correct, correct backtracks are also valid, and valid backtracks are also non-invalid." The reported "Perfect BT (%)" is "the percentage of all generated backtracks that are perfect". — [Table 4 caption; Table 1 caption](https://arxiv.org/html/2607.07492)
- The authors gloss a perfect backtrack as one where "the model often returns to the immediate choice point responsible for the failed branch rather than merely jumping to some earlier valid node." — [§5.1](https://arxiv.org/html/2607.07492)
- **The paper does not define metrics called "failure detection" or "post-return continuation".** Those phrases appear only in the future-work sentence: "Future work should therefore separate next-action quality, failure detection, backtrack target quality, and post-backtrack continuation more explicitly." The only backtrack-quality measurement is the four-way category above. — [§6](https://arxiv.org/html/2607.07492)

**Qwen3-0.6B numbers (Table 1, mean ± s.d. over three runs).**

| Checkpoint | Success (%) | Avg. steps | Avg. backtracks | Perfect BT (%) |
|---|---|---|---|---|
| Base model | 0.0 ± 0.0 | 29.85 ± 0.05 | 0.00 ± 0.00 | – |
| Base model + thinking | 0.2 ± 0.3 | 14.69 ± 0.26 | 0.00 ± 0.00 | – |
| Gold-only SFT | 3.8 ± 1.2 | 24.21 ± 1.22 | 0.47 ± 0.03 | 23.2 |
| Pyligent | 76.5 ± 2.3 | 10.96 ± 0.43 | 2.14 ± 0.16 | 47.7 |

Source: [Table 1](https://arxiv.org/html/2607.07492).
- Pyligent "emits 427.7 ± 31.1 backtracks across 200 examples"; "11.0 ± 5.8% of runs containing at least one valid-only backtrack still finish successfully". — [§5.1](https://arxiv.org/html/2607.07492)
- Hyperparameters are given for the default setup, which the text says is Qwen3-4B: QLoRA in bfloat16, learning rate 5·10^-5, LoRA rank 32, alpha 64, batch 16, cosine schedule, warmup 0.03, weight decay 0.01, dropout 0.05, one epoch per SFT phase (three for the gold-only and FT baselines), one A100 80 GB. No separate hyperparameter list is given for the 0.6B graph runs. — [§8.5](https://arxiv.org/html/2607.07492)
- Position on emergence: "Reliable backtracking is not a behavior that should be expected to emerge automatically from gold solutions alone; it needs to be represented in the action space, generated during exploration, validated in hindsight, and trained as an explicit target." This is a claim about gold-only SFT; the paper has no RL arm. — [§6](https://arxiv.org/html/2607.07492)

#### 1.3 Prakash and Buvanesh, arXiv 2510.03971 — Qwen2.5-1.5B, star graph in the prompt, Dr.GRPO

- Task: the path-star task of Bachmann and Nagarajan (2024). "the input is an adjacency list representing a star graph, along with a source and destination node. The task is to output the path from the source to the destination, where the source is always the center of the star and the destination is one of its leaf nodes." The whole graph is in the prompt; there is no interaction. — [§2](https://arxiv.org/html/2510.03971)
- Prompt (Appendix C): "Given a bi-directional graph in the form of space separated edges, output a path from source node to the destination node in the form of comma separated integers. For this question the graph is 81,252 97,124 285,182 97,285 97,81 124,199 / The source node is 97 / The destination node is 252 / Please reason step by step, and put your final answer within \boxed{}." — [Appendix C](https://arxiv.org/html/2510.03971)
- Reward: "the reward function simply extracts the string in \boxed{} and compares it to the true path." Binary, outcome only. — [Appendix A.1](https://arxiv.org/html/2510.03971)
- Result relevant here: the base model never samples a correct answer on Degree-10-Path-10, and Dr.GRPO, VinePPO, Progress Rewards and Best-of-N-aware fine-tuning all stay at zero. Mixing in Degree-5-Path-5 in equal proportion makes Degree-10-Path-10 solvable. Details are in Question 2. — [§3, §5](https://arxiv.org/html/2510.03971)
- "Backtracking" in this paper is a description of chain-of-thought text, read by the authors from traces; it is not measured. — [§5.1, §5.3](https://arxiv.org/html/2510.03971)

#### 1.4 BODHI, arXiv 2608.02867 — full-view mazes, 3B and 8B, SFT then GRPO

- Task: mazes from the Maze Dataset library (Ivanitskiy et al., 2023), sizes 5×5, 7×7, 9×9, written out in the prompt as an adjacency list; the model outputs a path with four added move tokens `<left>`, `<right>`, `<up>`, `<down>`; a fifth added token `<-->` denotes an edge. — [§3.1; Appendix B.1](https://arxiv.org/html/2608.02867)
- Models: "matched SFT → RLVR lineages using SmolLM3-3B-Base and Qwen3-8B-Base: SFT uses 30K oracle-generated solutions, followed by RLVR on 12K mazes." — [§3.3](https://arxiv.org/html/2608.02867)
- This is not hidden search: the maze is fully described in the prompt and the model emits the whole path in one generation. Detailed metric notes are in Question 3. — [§3.1; Appendix B.1](https://arxiv.org/html/2608.02867)

#### 1.5 Abdulsalam, Patel, Saxe, arXiv 2607.07646 — no search task
- Tasks are a rewrite-grammar contraction task (12-layer transformer from scratch) and Boolean circuit simplification (Qwen3-4B). Neither is a tree or graph search, and the problem is fully observed. The paper matters here for its method of showing that a strategy was absent before RL (see Question 3). — [§3, §8](https://arxiv.org/html/2607.07646)

#### 1.6 The four "found but not read" papers

| arXiv ID | What it is | Cites Wei and Kim? | Tests the Wei–Kim graph or any hidden-tree search on a pretrained LLM? |
|---|---|---|---|
| 2610.37681 | Yu, Guo, Liang, He, Wang, He, "Supervised Fine-Tuning for Reasoning Large Language Models: A Survey" (arXiv comment: accepted to EMNLP 2026) | Yes, one sentence in §4.3: "models trained on golden shortest paths fail to acquire backtracking capabilities, in contrast to those trained with RLVR (Wei and Kim, 2026; Wen et al., 2026)." | No. A survey with no experiments on this. — [source](https://arxiv.org/html/2610.37681) |
| 2610.05200 | Uemura and Suzuki, "Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning". Theory of on-policy self-distillation versus SFT on a layered DAG of reasoning states | Yes, in additional related work: "Wei and Kim (2026) study backtracking in graph pathfinding and prove an exponential inference-time advantage of RLVR over SFT when SFT is trained only on golden shortest paths without negative examples." | No. Experiment (A) trains a "softmax predictor" on a synthetic layered DAG with K = 13 clusters for 2×10^6 iterations per task. Experiment (B) uses Qwen3-1.7B on a graph built from its own algebra and probability trajectories, comparing self-distillation with hints against SFT. No RL, no hidden-tree task, not the Wei–Kim graph. — [source](https://arxiv.org/html/2610.05200) |
| 2610.41564 | Liu et al. (CityU Hong Kong; Huawei Noah's Ark), "Verify–Backtrack Loop: Structured Precondition Recovery for Long-Horizon Language Agents". "a training-free extension of ReAct" that keeps a goal stack with Push, Pop, retry and BacktrackTo operations; evaluated with Qwen3.5-9B, GPT-4o and DeepSeek-V3.2 on AppWorld, ALFWorld, ScienceWorld | No mention found in the full text | No. No training at all; "backtrack" means popping a goal stack. — [source](https://arxiv.org/html/2610.41564) |
| 2611.33102 | Sheng, Gu, Zeng, Zhou, Viel, Wang, Tajwar, Zanette et al., "Reinforcement Learning Can Be Recovered From Its Own Rollouts". Maximum-likelihood replay of archived RL rollouts, in order, recovers online RL performance | No mention found in the full text | No. Settings are Qwen3-1.7B-Base and Qwen3-4B-Base on Polaris-53K, Qwen3-1.7B-Base on Knights and Knaves, SmolLM2-360M-Instruct on GSM8K, a 17×17 maze task of Tajwar et al. (2026), and ResNet-50 on ImageNet. The maze policy starts from "a warm-started checkpoint after SFT on demonstrations for 1500 steps"; the passages I read do not say what model it is or whether the maze is fully observed. — [source](https://arxiv.org/html/2611.33102) |

- Semantic Scholar's citation list for Wei and Kim (queried 2 December 2026) returned two papers: the survey above and "Compatibility Matters: A Framework for Token-Level Teacher Selection in On-Policy Distillation" (arXiv 2610.21234), which I did not open. It did not list 2610.05200, so that index is incomplete. — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2606.22938/citations?fields=title,externalIds,year&limit=100)

#### 1.7 Extra search round (eight distinct queries)
Queries covered: GRPO + hidden tree + backtracking; citations of Yang et al.; RL fine-tuning on partially observable graph exploration; RLVR + small model + DFS + unknown maze; follow-ups to Wei and Kim; "hidden tree" / "hidden graph" / "unknown graph" + policy gradient; k-ary tree + hidden goal leaf + Qwen 0.5B/0.6B; November 2026 outcome-reward exploration under partial observability. Nothing matched the target design. The nearest items, all checked against downloaded full text unless marked:

- **LinTree** (Kang, Teh, Lee, arXiv 2605.31492, 29 May 2026). Qwen3-0.6B trained by "supervised fine-tuning (SFT) on best-first search traces, followed by reinforcement learning with GRPO" on Blocks World, grid Navigation and Sokoban. The instance is fully given in the prompt and the search tree lives in the model's own trace. GRPO uses 8 rollouts per instance, one epoch, learning rate 1e-5, one H100, and a reward R(τ) = 1[valid ∧ correct]·(1 − λ·Σ_{t<N_exp} γ^t) with λ = 0.005, γ = 0.99. After GRPO the explicit-parent-pointer model reaches 100.0%, 100.0% and 89.6% versus 97.3%, 94.9% and 85.9% for the implicit model. Read status: abstract, §4.1, one results paragraph. Not hidden, and search is installed by SFT first. — [source](https://arxiv.org/html/2605.31492)
- **Kim, Zeng, Lin, Lee et al., "Transformers in the Dark: Navigating Unknown Search Spaces via Bandit Feedback"** (arXiv 2603.24780, 25 Mar 2026). "unknown tree search with bandit feedback": transformers trained from scratch to imitate search algorithms, and Qwen3-8B fine-tuned on search trajectories "generated by Gemini-2.5-Flash and policy-guided path sampling with UCT" for an Academic Paper Search problem. Supervised imitation, not RL; 8B, not small. Read status: abstract and §6 opening. — [source](https://arxiv.org/html/2603.24780)
- **JafariRaviz et al., "Failing to Explore: Language Models on Interactive Tasks"** (arXiv 2601.22345, 29 Jan 2026). Evaluation-only benchmark; its TreeSearch task is "a rooted tree where each node has a hidden reward, and the oracle reveals rewards upon query", with trap chains and good chains. Models evaluated include Qwen2.5-7B-Instruct, Qwen3-4B-Instruct and Qwen3-8B. No training. Read status: abstract and task definition. — [source](https://arxiv.org/html/2601.22345)
- **Zhao et al., "Hindsight Credit Assignment over Trees for Agentic RL" (TriGRPO)** (arXiv 2611.02706, 2 Nov 2026). A GRPO variant using rollout trees on ALFWorld and similar tasks with Qwen2.5-1.5B/3B/7B-Instruct. The "tree" is a tree of rollouts, not a hidden environment. Read status: header and keyword scan. — [source](https://arxiv.org/html/2611.02706)
- Search-snippet only, not opened: GraphDancer (arXiv 2602.02518; RL for knowledge-graph exploration by function calls with a 3B model), Explore-on-Graph (arXiv 2602.21728), and a NeurIPS 2026 poster titled "Transformers Provably Learn Graph Search: Training Dynamics and the Exponential Power of Depth". — [search listing for GraphDancer](https://arxiv.org/html/2602.02518); [NeurIPS listing](https://neurips.cc/virtual/2026/poster/155595)

### Inferences
- The proposed experiment is the first empirical test, on a pretrained LLM, of the environment Yang et al. analyse. That claim is as strong as my search coverage: nine papers read, eight queries, two citation-index lookups, none of which is exhaustive for the last two weeks of November 2026.
- Three differences between the Yang et al. environment and the proposed one will change what can be claimed, and each should be chosen deliberately: (a) Yang et al. end the episode on any illegal or repeated action, which makes revisits impossible by construction and makes every successful policy equally long under uniform goals (Proposition 1); (b) their `up` moves one level, while Beresnev et al. let the model jump to any ancestor and wipe the failed branch from context; (c) their label tells the agent whether a node is internal or a leaf on arrival, which matches "dead ends revealed on arrival".
- Because a pretrained LLM is not zero-initialised and has shared weights, none of Yang et al.'s convergence rates transfer. What transfers is the qualitative prediction: depth-1 training teaches "go up at a wrong leaf" and "do not repeat a child"; it does not teach "go up from an exhausted internal node", which first becomes necessary at depth 2.

### Gaps
- Not having found a paper is not proof that none exists. arXiv listings from the final week of November 2026 are thinly indexed by web search.
- I did not open arXiv 2610.21234, GraphDancer, Explore-on-Graph or the NeurIPS 2026 graph-search theory poster.
- Yang et al.'s proofs were not checked, and their Figures 3–7 could not be read, so I cannot state the measured success rate at any depth.
- Beresnev et al. give no graph-generator parameters and I found no code link, so their task cannot be reproduced exactly.

---

## 2. What tree sizes, curricula, reward shapes and step counts do these papers suggest are needed for learning to occur at all?

### Takeaway
The papers agree on one condition: a non-trivial share of training instances must be solvable by the starting policy, and those easy instances must still require the target behaviour. Yang et al. need depth 1 then depth 2 (not depth 1 alone); Prakash and Buvanesh find that easy graphs with too few branches or too short arms do not transfer. Reward is binary outcome reward everywhere; step budgets range from 1,000 iterations for a 1.5B LLM to tens of thousands for toy models.

### Cited Findings

**Sizes that were actually trained.**
- Yang et al.: k = 3; training depths 1 and 2 only; tested to depth 4 (balanced) or 3 (imbalanced). A perfect 3-ary tree of depth 2 has 9 leaves; depth 4 has 81. — [§5](https://arxiv.org/html/2606.00183)
- Prakash and Buvanesh: Degree-3-Path-3 (base success "∼20%"), Degree-5-Path-5, Degree-2-Path-5, Degree-5-Path-2 and the target Degree-10-Path-10 (base success zero). — [§4, §5.1](https://arxiv.org/html/2510.03971)
- Beresnev et al.: average gold path length 5.0, 30-step budget; base Qwen3-0.6B scores 0.0% and uses 29.85 of 30 steps. — [Table 1; §8.5](https://arxiv.org/html/2607.07492)
- BODHI: mazes of 5×5, 7×7 and 9×9. — [Appendix B.1](https://arxiv.org/html/2608.02867)

**Curricula and mixtures.**
- Yang et al.: performance-gated two-stage curriculum, depth 1 until success ≥ 1 − δ_1, then depth 2. Depth 1 alone leaves success at O(1/k^(l−1)) on depth l. — [§3.2](https://arxiv.org/html/2606.00183)
- Prakash and Buvanesh, what worked: an equal mixture of Degree-5-Path-5 and Degree-10-Path-10 under unchanged Dr.GRPO; and an equal four-way mixture of Degree-2-Path-5, Degree-5-Path-2, Degree-5-Path-5 and Degree-10-Path-10, for which "the model learns to solve all elements in the mixture, with rewards reaching 1.0". — [Fig. 1; §5.2; Fig. 6](https://arxiv.org/html/2510.03971)
- What did not work: Degree-2-Path-5 + Degree-10-Path-10, and Degree-5-Path-2 + Degree-10-Path-10. "the training rewards saturate around 0.5" and "neither of the easier datasets helps in solving the original Degree-10-Path-10 task." — [§5.1](https://arxiv.org/html/2510.03971)
- Their explanation, from reading traces: with Degree-2-Path-5 "the model often explores only two branches before committing to a final answer"; with Degree-5-Path-2 "instances are solved using a simple adjacency-list lookup, and the model shows no evidence of backtracking on harder graphs." — [§5.1](https://arxiv.org/html/2510.03971)
- Transfer without the hard task in training: a model "trained using Dr.GRPO on the Degree-5-Path-5 task ... achieves around 65% accuracy on Degree-10-Path-10"; trained on the equal mixture it "reaches around 85%". — [§4.1](https://arxiv.org/html/2510.03971)
- Their recipe: "Instead of making a choice for what's the right difficulty, add all samples of varying difficulty that you have." — [§5.3 takeaways](https://arxiv.org/html/2510.03971)
- Abdulsalam et al.: RL training mixture "contains 60% Difficulty 1, 20% Difficulty 2, and 20% Difficulty 3 examples", where Difficulty 1 is solvable by the starting policy within budget. — [§3.2](https://arxiv.org/html/2607.07646)
- Beresnev et al. use a reverse curriculum over prefixes (start near the end of a gold chain, move toward the root), but for supervised data generation, not RL. — [§3.2; §8.2](https://arxiv.org/html/2607.07492)

**Reward shapes.**
- Yang et al.: terminal reward 1 at the goal, 0 otherwise; illegal action ends the episode. Discount γ = 0.9 is used only for imbalanced goals, where it is what selects ranked DFS. — [§2.1; §4; §5](https://arxiv.org/html/2606.00183)
- Prakash and Buvanesh: exact match of the boxed path, binary, γ = 1, KL coefficient 1×10^-3. Denser alternatives did not help at zero reward: "Dense rewards are not really dense in VinePPO and Progress Rewards" because "neither the current policy nor the [prover] policy generates a successful rollout. Thus step-level advantages offer no learning signal." — [Appendix B; §4.1](https://arxiv.org/html/2510.03971)
- Abdulsalam et al.: reward 1 "if the trajectory is well-formed and ends with c*", 0 otherwise; the check "is syntactic and does not require each intermediate rewrite to be grammar-valid." — [Appendix B](https://arxiv.org/html/2607.07646)
- BODHI mazes: "a custom verifier to check correctness, and a format reward to ensure that the predicted moves were parsable"; "Length-based rewards are not employed" (stated for the maths setup, which the maze setup says it mirrors). — [Appendix B.1](https://arxiv.org/html/2608.02867)
- LinTree: correctness times a bounded efficiency penalty on the number of search expansions (formula in §1.7). — [§4.1](https://arxiv.org/html/2605.31492)

**Exact training setups, step counts and compute.**

| Paper | Model | Algorithm and group size | Learning rate / batch | Length limits | Steps | Compute |
|---|---|---|---|---|---|---|
| Prakash and Buvanesh | Qwen2.5-1.5B-Instruct | Dr.GRPO, on-policy (no clipping, no PPO epochs), G = 5 rollouts per data point; temperature 0.6, top-p 0.999 | 1×10^-6; effective batch 32; micro batch 4; KL 1×10^-3 | prompt 1,024; response 4,096 | "a maximum of 24 hours or 1,000 RL iterations, whichever occurred first" | 4× H100 |
| BODHI (mazes) | SmolLM3-3B-Base, Qwen3-8B-Base | SFT on 30K mazes (Q-LoRA r = 64, α = 128, 1 epoch, lr 5e-4, batch 64), then RL on 12K mazes with Dr. GRPO loss in TRL, group size 16 | RL "similar settings as described above": lr 1e-6, batch 48, ε_low 0.2, ε_high 0.28, β = 0 | max_tokens 2K (SFT), 1.5K (RL) | 1K steps is stated for the maths RL run; the maze run is described only as "similar settings" | RL on "4×4 H100 93GB GPUs" |
| Abdulsalam et al. (grammar) | 12 layers, hidden 512, 8 heads, from scratch | GRPO, G = 4, clip ε = 0.2, reverse-KL β = 10^-3, temperature 0.8, top-k 5 | post-training lr and batch size not stated | 256 generated tokens | macro contractions rise "around iteration 5,000" and overtake primitive ones "by roughly iteration 12,500"; total length not stated in text | 4× H100 |
| Abdulsalam et al. (Boolean) | Qwen3-4B | SFT on single-gate eliminations, then GRPO with final-answer reward | not stated | 128 generated tokens | not stated | 4× H100 |
| Yang et al. | two-head toy transformer | vanilla policy gradient, 256 trajectories per iteration | η = 10 | H = 2N | 1,000 + 49,600 iterations (balanced); 1,100 + 50,000 (imbalanced) | not stated |
| Beresnev et al. | Qwen3-0.6B (graph) | supervised (QLoRA), no RL | 5·10^-5; batch 16 | 30-step evaluation budget | 1 epoch per SFT phase; 300 training examples | A100 80 GB |

Sources: [Prakash and Buvanesh §2, Appendix A.2, Appendix B](https://arxiv.org/html/2510.03971); [BODHI Appendix B.1](https://arxiv.org/html/2608.02867); [Abdulsalam et al. §5.1, Appendix A, B, F](https://arxiv.org/html/2607.07646); [Yang et al. §5](https://arxiv.org/html/2606.00183); [Beresnev et al. §8.5](https://arxiv.org/html/2607.07492).

- Prakash and Buvanesh give no iteration count at which the mixture run first succeeds on Degree-10-Path-10; that is in Figures 1 and 6 only. — [§5](https://arxiv.org/html/2510.03971)
- Slower methods were run "approximately five times longer" than Dr.GRPO and still failed at zero reward. — [§4](https://arxiv.org/html/2510.03971)
- Failure mode to watch at small scale: with Progress Rewards and with Best-of-N fine-tuning at KL 0.001, "model responses often become degenerate, repeating characters or words to fill the context window." — [§4.1](https://arxiv.org/html/2510.03971)
- Abdulsalam et al. on timing: RFT "improves rapidly early in training but plateaus, while RL improves more gradually and continues climbing through the end of training." — [§4, Fig. 2 caption](https://arxiv.org/html/2607.07646)

**Limitations stated by Prakash and Buvanesh (§7, verbatim).** "Our analysis focuses on the graph search problem, and it remains an open question to what extent these findings generalize to more complex reasoning domains such as mathematical problem solving or code generation. While we employed a uniform mixture of task difficulties (see Fig. 6), exploring optimal weightings or curricula for easy versus hard tasks could further improve convergence. In addition, our approach relies on a non-zero success rate on simple problems to bootstrap learning. Addressing this cold-start challenge through self-play data generation or more robust pretraining is a promising direction for future work." — [§7](https://arxiv.org/html/2510.03971)
- They also state "While we used a single model across all experiments, we expect our findings to generalize to other models", which is an expectation, not a result. — [§2](https://arxiv.org/html/2510.03971)

### Inferences
(All of the following are my design suggestions, not statements from the papers.)

- **Expected cost of the reference policy.** For a perfect k-ary tree of depth L with a uniformly random goal leaf, randomized DFS with one-level `up` moves takes an expected Σ_{l=1..L} k^l = (k^(L+1) − k)/(k − 1) actions to reach the goal. This is my derivation (each wrong sibling subtree costs twice its node count; on average (k − 1)/2 of them are explored per level), not a number from Yang et al. It gives 2, 6, 14 for k = 2 at depths 1–3; 3, 12, 39, 120 for k = 3 at depths 1–4. Worst case is roughly double. This sets the turn cap: a cap below about twice these values turns DFS successes into failures.
- **Starting sizes.** k = 2 or 3 with depths 1 and 2 as the training distribution matches Yang et al. and keeps episodes at or under about 25 actions. Depth 3 and 4 should be held out for the generalisation test, since that is the paper's central claim.
- **The "right easy task" lesson maps directly onto depth.** Depth-1 trees are the analogue of Degree-5-Path-2: they can be solved without ever leaving an exhausted internal node. Yang et al. prove, and Prakash and Buvanesh observe on a different task, that such instances teach a policy that fails on the hard case. Depth 2 is the smallest tree that requires the missing skill. A mixture that includes depth 2 from the start (Prakash-style) and a gated depth-1 → depth-2 curriculum (Yang-style) are the two published options; comparing them is itself a result.
- **Check the starting success rate before training.** Every positive result above starts from non-zero success on the easy part of the mixture (about 20% on Degree-3-Path-3; in-budget problems for Abdulsalam et al.). A random policy on a depth-1 k-ary tree under Yang-style termination succeeds with probability well above zero, but a pretrained 0.5B model that emits malformed actions may not. Measure pass@1 and pass@many on depth 1 and depth 2 before spending GPU time; if depth-2 success is zero at G rollouts, expect zero gradient.
- **Termination rule is the main reward-sparsity knob.** Ending the episode on an illegal or repeated action (Yang et al.) makes the "no repeats" skill a precondition for any reward. Letting the simulator reject the move and continue (as Beresnev et al.'s validator does) keeps reward reachable for a sloppy policy but then needs a turn cap or step cost to make efficiency matter. Wei and Kim's length penalty and LinTree's bounded efficiency term are the two published shapes for that.
- **Step budget.** The only LLM-scale number for a search-like task from zero reward is 1,000 iterations at 32 prompts × 5 rollouts on 4× H100 for a 1.5B model with 4,096-token responses. One-action-per-turn episodes of 10–40 short turns are far cheaper per rollout, so a few hundred to 1,000 GRPO steps at lr 1e-6, group size 5–16, is a defensible first budget. Abdulsalam et al.'s late crossover is a warning that a strategy shift can appear well after early reward gains flatten, so do not stop at the first plateau.
- **Group size.** Published values here are 4, 5, 8 and 16. With binary reward and low starting success, small groups give many zero-variance groups; 8 or 16 is the safer choice at 0.5B where rollouts are cheap.

### Gaps
- No paper reports the number of GRPO steps needed for a pretrained LLM to learn hidden-tree search, because none has tried.
- Prakash and Buvanesh's step counts to success and Abdulsalam et al.'s total training length exist only in figures.
- BODHI's maze RL step count is not stated separately from the maths setup.
- No paper here tests a 0.5B model on any graph task with RL; the smallest RL-trained models are Qwen3-0.6B (LinTree, after SFT, full-view tasks) and Qwen2.5-1.5B.

---

## 3. What exact, simulator-checkable metrics should be adopted so the results are comparable to these papers?

### Takeaway
Four published measurements can be computed exactly from a tree simulator: success by depth including held-out depths (Yang et al.), the probability of the backward move at prefix-forced dead-end states (BODHI), a per-action audit that classifies each backward move by where it returns (Beresnev et al.), and base-policy pass@k at a large k to show the strategy was practically absent before RL (Abdulsalam et al.). None of the papers defines "failure detection" or "post-return continuation" as a metric; those must be defined by the project.

### Cited Findings

**BODHI's dead-end probe, exactly.**
- Dead-end states: "states from which the goal is only reachable if the last move is reversed, e.g., <up> followed by <down>". The text does not say how the 2.5K states were sampled from mazes or whether they lie on trajectories the model itself would produce. — [§5.2](https://arxiv.org/html/2608.02867)
- Procedure: "We evaluate models at 2.5K dead-end states ... with prefix-steering, and measure the probability of the backtracking move (p_b)." The prefix is forced; p_b is read from the model's next-token distribution over the move tokens. — [§5.2](https://arxiv.org/html/2608.02867)
- Numbers: SmolLM3-3B E[p_b] = 0.0647 ± 0.0008 (distilled) → 0.1687 ± 0.0035 (RLVR), Δ = 0.1040 [0.0978, 0.1101], p < 0.0001. Qwen3-8B 0.0068 ± 0.0010 → 0.1537 ± 0.0062, Δ = 0.1469 [0.1348, 0.1589], p < 0.0001. Count of states with p_b = 0: 2422 → 1824 (Qwen3-8B), 476 → 357 (SmolLM3-3B). — [§5.2](https://arxiv.org/html/2608.02867)
- So after RLVR the correct move still has average probability about 0.15–0.17 at these states, and for Qwen3-8B it is exactly zero at 1,824 of roughly 2,500 states. — [§5.2](https://arxiv.org/html/2608.02867)
- Controls in the same section: (i) entropy at 5K "hall" nodes of degree 2 on solution paths, where there is no real choice; RL-trained models show "statistically significant entropy collapse in halls". (ii) Decoding interventions on Qwen3-8B, 500 mazes, T = 1.0 (Table 2): baseline 7.6 ± 1.2 (distilled) vs 13.0 ± 1.5 (RLVR); "Legal Only" (wall-collision moves masked) 62.6 ± 2.2 vs 39.2 ± 2.2; "Avoid Short Path" (optimal next move masked) 3.8 ± 0.9 vs 4.6 ± 0.9. (iii) Visit-distribution entropy over 1K rollouts per maze on 50 mazes: 2.3380 → 1.8138 for Qwen3-8B, 1.9288 → 1.6092 for SmolLM3-3B. — [§5.1; Table 2; Appendix B.2](https://arxiv.org/html/2608.02867)
- The comparison is always SFT-distilled checkpoint versus the same checkpoint after RLVR; there is no untrained-base row for mazes and no arm that removes backward moves from RL. — [§3.3; §5](https://arxiv.org/html/2608.02867)
- Limitations (verbatim): "The presented empirical evidence is limited to deterministic environments (mazes) and mathematical reasoning (AIME)." "Our aim is to characterize changes under standard (off-policy/strong-to-weak) distillation and RLVR pipelines, rather than isolate reward verification from on-policy optimization; on-policy distillation would address that complementary causal question." — [Limitations](https://arxiv.org/html/2608.02867)

**Beresnev et al.'s backtrack audit.** Definitions are quoted in §1.2 above: invalid / valid / correct / perfect, nested, reported as a share of all emitted backtracks, plus success, average steps and average backtracks per episode. — [§5; Table 4](https://arxiv.org/html/2607.07492)

**Abdulsalam et al.: how absence and emergence are verified.**
- Absence before RL is shown by sampling the starting policy at much larger budgets than the trained policy needs. Grammar task, base-model pass@k on 80 held-out problems (16 per difficulty): at k = 1024, overall 17.50%, Difficulty 1 62.50%, Difficulty 2 18.75%, Difficulty 3 6.25%, Difficulty 4 0.00%, Difficulty 5 0.00%. — [Table 1](https://arxiv.org/html/2607.07646)
- The claim is deliberately finite-budget: "under the tested finite budgets, complete hard-bucket solutions are not practically available from the pretrained model, whereas RL makes them reliably accessible at pass@16." — [§4](https://arxiv.org/html/2607.07646)
- Qwen3-4B Boolean task: 40 held-out circuits per bucket (200 total), "identical sampling settings for both policies", "pass@1024 for the SFT policy and pass@16 for GRPO". The SFT policy solves 39/40 in-budget (D0) problems; "GRPO solves 27, 20, 6, and 4 of 40 over-budget problems at pass@16, a 64× smaller sampling budget, and every over-budget success uses at least one valid macro." The figure's embedded data read 39, 3, 1, 1, 0 (SFT, pass@1024, D0–D4) and 37, 27, 20, 6, 4 (GRPO, pass@16); the SFT over-budget counts come from the figure data, not the prose. — [§8; Fig. 7b; Appendix F](https://arxiv.org/html/2607.07646)
- Step-level audit, grammar: every rewrite in a successful trajectory is compared with the known rule set and classed as primitive, macro ("a non-primitive rewrite equivalent to a sequence of primitive contractions"), parallel ("applies independent primitive contractions simultaneously"), or spurious ("Any non-primitive rewrite that is neither macro nor parallel"). — [§5](https://arxiv.org/html/2607.07646)
- Step-level audit, Boolean: "Every intermediate assignment in a generated trace is checked independently with exact Boolean algebra, and a solution counts only if all steps are valid and the final form is correct. For GRPO, the number of audited successes equals the number of final-answer-only successes in every bucket, so no success relies on an invalid step." — [Appendix F](https://arxiv.org/html/2607.07646)
- Emergence over training is tracked as counts of each action class per checkpoint, plus "discovery as the first appearance of a macro rule, and consolidation as the later reuse of previously discovered macro rules." — [§5.1–5.2](https://arxiv.org/html/2607.07646)
- Generalisation of the strategy is tested by resampled variable names and by an undemonstrated schema: two required schemas applied correctly on 20/20 and 22/22 circuits; an unrequired schema on 7/9; a structurally different one (absorption) on 0/11, which "bounds the transfer reported in the main text." — [§8; Table 2](https://arxiv.org/html/2607.07646)
- Control arm: rejection fine-tuning (RFT) with "the same prompt distribution, group size G = 4, batch size, optimizer, and KL anchor as GRPO", differing only in discarding failed rollouts and using a supervised update. — [Appendix B](https://arxiv.org/html/2607.07646)
- Finite-group account of why GRPO is selective: for a binary trajectory feature F, with n successes in a group of G, k+ successes containing F and k− failures containing F, the feature-level update is proportional to k+/n − k−/(G − n). The checklist describes this as "a directional argument ... not a model of the full GRPO training dynamics", derived "ignoring token-level constants, clipping, and the KL term". — [§6; Appendix C; checklist item 3](https://arxiv.org/html/2607.07646)
- Seeds: grammar curves are means over three seeds; the Boolean experiment reports solve counts only. — [Fig. 2 caption; checklist item 7](https://arxiv.org/html/2607.07646)
- Limitations: there is no dedicated limitations section. The checklist answer is "The paper presents the grammar as a deliberately synthetic, controlled setting, and Section 8 tests how far its central result extends to a pretrained LLM; the results are not claimed to universally characterize large language models." Code is not released ("the code release is planned after acceptance"). GRPO learning rate, step count and group size for Qwen3-4B are not given. — [checklist items 2 and 5; Appendix F](https://arxiv.org/html/2607.07646)

**Yang et al.'s measurements.** Success rate per depth on 128 random full k-ary trees per depth, every 50 iterations; DFS is inferred from weights matching the construction. No trajectory-level audit. — [§5](https://arxiv.org/html/2606.00183)

### Inferences
(My proposed metric set. Each item names the paper it is comparable to. Definitions for items 5–7 are mine, because no paper defines them.)

1. **Success by depth, with held-out depths** (Yang et al.). Train on depths 1–2; report success on depths 1 through 4 on freshly sampled trees, at least 128 per depth to match, more for tight intervals. Report perfect and non-perfect full trees separately if both are used.
2. **Actions to goal against the randomized-DFS expectation** (Yang et al. Proposition 1; Wei and Kim hitting time). Report mean actions on successful episodes divided by (k^(L+1) − k)/(k − 1). Under Yang-style termination and uniform goals this ratio is uninformative among successful policies, so it only matters if revisits are allowed or goals are skewed.
3. **Illegal-action and repeated-child rates per decision** (Yang et al.'s three illegality conditions). These are the two skills the paper says are learned first.
4. **Exact backward-move probability at forced states, p_b** (BODHI). Build states by forcing a legal prefix in the simulator and read the model's probability of `up` from the logits. Use three state classes, which BODHI does not separate: (a) at a wrong leaf; (b) at an internal node whose children are all exhausted; (c) at an internal node with an untried child, where `up` is wrong. Report mean p_b, the full distribution, and the count of states with p_b ≈ 0, as BODHI does. Class (b) at depth ≥ 2 is the direct test of Yang et al.'s Theorem 2 versus Theorem 3.
5. **Failure detection** (named by Beresnev et al., defined here): among visits to class (a) and (b) states, the fraction where the sampled action is a backward move. This is the sampled counterpart of item 4.
6. **Return-point quality** (comparable to Beresnev et al.'s "perfect backtrack"). With one-level `up`, define a retreat sequence as a maximal run of consecutive `up` moves; call it perfect if it stops at the deepest ancestor that still has an untried child, short if it stops lower (impossible to continue legally) and overshoot if it climbs past that ancestor. Report perfect / all retreat sequences. If the action space allows jumping to a named ancestor, Beresnev's four categories apply directly.
7. **Post-return continuation** (named by Beresnev et al., defined here): after a retreat sequence ends, the fraction of next actions that choose an untried child, versus re-entering an exhausted child, versus an illegal action.
8. **Absence before RL** (Abdulsalam et al.). Report starting-policy pass@k for a large k (they use 64, 256 and 1024) on depth-2 and depth-3 trees with identical sampling settings, next to trained-policy pass@1 or pass@16. Also report how many of the starting policy's sampled episodes contain at least one perfect retreat. Phrase the claim as finite-budget, as they do.
9. **Step-level audit of every success** (Abdulsalam et al.). Classify each action in successful episodes as: descend to untried child, correct `up`, premature `up`, repeat, illegal. Report whether audited successes equal reward-counted successes.
10. **Order-of-emergence curves** (Abdulsalam et al. §5.1; Yang et al. §1.1). Plot items 3, 4a and 4b per checkpoint. Yang et al. predict 3 and 4a rise during depth-1 training and 4b only once depth 2 is present.
11. **Controls.** An RFT arm on the same prompts and group size (Abdulsalam et al.); a legal-action-masked decoding evaluation to separate "knows the rules" from "searches well" (BODHI's Legal Only); child-order entropy at fresh internal nodes to detect collapse onto one branch order (BODHI's visit-entropy result); and label or menu permutation, which the project already runs.
12. **Seeds.** Three seeds per condition matches Abdulsalam et al. and Beresnev et al.

- Do not use raw backward-move frequency as a headline. Beresnev et al. report more non-invalid backtracks without more solves, and BODHI's p_b rises while most states still have low probability.
- The finite-group expression k+/n − k−/(G − n) gives a concrete diagnostic: per GRPO step, log for the feature "contains a correct retreat from an exhausted internal node" how often it appears among successes versus failures in the same group. If the feature is equally common in both, GRPO has no pressure to amplify it, whatever the reward curve looks like.

### Gaps
- BODHI does not describe how dead-end states were selected or whether p_b was computed over all tokens or renormalised over the four move tokens.
- Beresnev et al.'s "correct state" is defined by example in Table 4, not formally for the graph task; I assume it means a node on a path that can still reach GOAL.
- No paper reports any of these metrics for an RL-trained LLM on a hidden tree, so there are no reference values to compare against except Beresnev's supervised 47.7% perfect-backtrack rate and BODHI's p_b ≈ 0.15–0.17 on full-view mazes.

---

## 4. What do these authors name as open that such an experiment would answer?

### Takeaway
Three stated gaps line up with the experiment: Yang et al. leave "the burden of opaque representation learning faced by practical LLM agents" outside their analysis and call for scalable RL on long-horizon interactive reasoning; Beresnev et al. ask future work to separate failure detection, backtrack-target quality and post-backtrack continuation; BODHI declines to separate reward verification from on-policy optimisation. Prakash and Buvanesh add the curriculum-weighting and cold-start questions. Several of the most relevant gaps are not stated by any author and are my reading.

### Cited Findings

**Stated by the authors (verbatim, with section).**
- Yang et al. §6: the environment "provides a tractable testbed for future directions including principled memory management, context pruning, and scalable RL algorithms for long-horizon interactive reasoning." — [§6](https://arxiv.org/html/2606.00183)
- Yang et al. §1.1: "This stylized setting preserves the core of interactive search while abstracting away the burden of opaque representation learning faced by practical LLM agents." — [§1.1](https://arxiv.org/html/2606.00183)
- Yang et al. §3.2: "While the training distribution is confined to perfect k-ary trees to exploit symmetry, the learned policy is applicable to any full k-ary trees." — [§3.2](https://arxiv.org/html/2606.00183)
- Beresnev et al. §6: "learning to emit a syntactically valid recovery action is easier than learning the full policy of when to abandon a branch and where to resume. Future work should therefore separate next-action quality, failure detection, backtrack target quality, and post-backtrack continuation more explicitly." — [§6](https://arxiv.org/html/2607.07492)
- Beresnev et al. §7: "The present experiments also use relatively small solver models and focus on domains where the action format can be constrained tightly. It remains unclear how much of the observed recovery behavior would persist with open-ended natural-language actions." and "failed-branch supervision introduces a weighting choice that can improve backtrack quality without improving final solve rate. Future work should measure this accuracy-cost tradeoff more systematically." — [§7](https://arxiv.org/html/2607.07492)
- BODHI, Limitations: "rather than isolate reward verification from on-policy optimization; on-policy distillation would address that complementary causal question." — [Limitations](https://arxiv.org/html/2608.02867)
- BODHI §6: "The resulting challenge is to preserve semantically diverse trajectories while retaining RLVR's improvements in validity and recovery." — [§6](https://arxiv.org/html/2608.02867)
- Prakash and Buvanesh §7: "exploring optimal weightings or curricula for easy versus hard tasks could further improve convergence" and "our approach relies on a non-zero success rate on simple problems to bootstrap learning. Addressing this cold-start challenge through self-play data generation or more robust pretraining is a promising direction for future work." — [§7](https://arxiv.org/html/2510.03971)
- Prakash and Buvanesh §8: "We recommend that future evaluations include settings where base models initially fail, as success from these cold-start regimes offers a more robust measure of genuine progress in exploration and reasoning." — [§8](https://arxiv.org/html/2510.03971)
- Prakash and Buvanesh §5.2: "it is not obvious in advance what a model will learn from a given dataset." — [§5.2](https://arxiv.org/html/2510.03971)
- Abdulsalam et al. §9, on a competing study: "It also leaves open which pretraining structures make composition reachable." Their own answer is for a from-scratch model only: "What matters is not how often the model sees contractions, but whether they appear as sustained reduction procedures." — [§9; §7](https://arxiv.org/html/2607.07646)
- Abdulsalam et al. §8, on why they added an SFT stage for the pretrained LLM: "Because a pretrained model may already know such simplifications, gates are opaque tokens whose meaning is taught only by an initial SFT stage". — [§8](https://arxiv.org/html/2607.07646)
- Uemura and Suzuki §5 (future work): "The major improvement is to extend the analysis from the current outcome reward format ... to that of the process reward." Not about search behaviour. — [§5](https://arxiv.org/html/2610.05200)

**Not stated by the authors.** Yang et al. list no limitations and no open problems beyond the one conclusion sentence. Abdulsalam et al. have no limitations section. Neither Sheng et al. (in the sections read) nor the VBL paper names an open question about hidden-tree search. — [Yang et al. §6](https://arxiv.org/html/2606.00183); [Abdulsalam et al. checklist](https://arxiv.org/html/2607.07646)

### Inferences
**Design brief: what these papers predict for the proposed experiment.** (My synthesis; each prediction is tied to a source but none has been tested on a pretrained LLM.)

1. *Depth 1 alone will not produce DFS.* A model trained only on depth-1 trees should learn to leave wrong leaves and avoid repeats, yet fail on depth ≥ 2 at roughly the rate of a policy that never leaves an exhausted internal node (Yang et al., Theorem 2). Prakash and Buvanesh's Degree-5-Path-2 result is the LLM-scale analogue.
2. *Adding depth 2 should be sufficient for deeper trees.* After training on depths 1 and 2, success should hold on depths 3 and 4 never seen in training (Yang et al., Theorem 3). This is the single sharpest prediction and the most valuable thing to test; a pretrained LLM has no architectural guarantee of it.
3. *Skills should appear in a fixed order.* First "up at a wrong leaf" and "no repeated child"; later "up from an exhausted internal node" (Yang et al. §1.1). Abdulsalam et al. also see primitives strengthen before composed behaviour appears, with a delayed crossover.
4. *If the starting policy never succeeds on a depth, GRPO will not move.* Zero reward gives zero gradient, and dense-reward variants do not rescue it (Prakash and Buvanesh §3–4). Mixed difficulty with the right easy instances is the published remedy.
5. *RL should raise the backward-move probability at dead ends, but not to near 1 by default.* BODHI's post-RL p_b averages 0.15–0.17 in full-view mazes after 12K-maze RLVR. A hidden tree makes backward moves necessary for reward, so the proposed experiment should see far higher values if DFS is truly learned; if p_b at exhausted internal nodes stays low while success rises, the model has found a shortcut.
6. *RL should narrow the order in which children are tried.* BODHI finds visit entropy falls after RLVR. Under uniform goals Yang et al. show randomised and fixed-order DFS are equally good, so reward does not protect randomisation; with a skewed goal prior and a discount or step cost, the order should follow the prior (ranked DFS).
7. *GRPO should beat rejection fine-tuning late, not early* (Abdulsalam et al. §4, §6).

**What they leave open that the experiment would answer.**
- Whether Yang et al.'s staged emergence and depth generalisation hold for a pretrained LLM with shared weights, text observations and GRPO's finite-group baseline. Not stated as an open problem by Yang et al. beyond "scalable RL algorithms for long-horizon interactive reasoning"; this framing is mine.
- Beresnev et al.'s requested decomposition, measured under RL rather than supervised recovery targets, and without a harness that truncates context.
- Whether backtracking needs "to be represented in the action space ... and trained as an explicit target" (Beresnev et al. §6) or can arise from outcome reward when the action space merely permits `up`. Their claim is about gold-only SFT, so an RL result would complement it, not contradict it.
- BODHI's unseparated question: with an RFT or maximum-likelihood-replay arm (Abdulsalam et al.; Sheng et al.), how much of the rise in p_b comes from the reward contrast and how much from training on one's own rollouts.
- Prakash and Buvanesh's open curriculum question, in a setting where theory names the right easy instance in advance (depth 2).
- Whether the full-history requirement is the bottleneck for a 0.5B model. Yang et al. flag "memory management" and "context pruning" as future directions; an ablation that adds a visited-children summary to the observation would show whether failures are about remembering or about deciding. This ablation is my suggestion.

**Cautions for the write-up.**
- A pretrained Qwen model is not behaviour-free. Abdulsalam et al. handled this with opaque tokens plus an SFT stage; the proposed experiment should at least report starting-policy pass@k and p_b before RL, and state claims as finite-budget.
- Decide and state the termination rule, the form of `up` (one level versus jump), and whether tried children are shown in the observation. Each one changes which of the papers above the result is comparable to.
- If goals are uniform and repeats terminate the episode, do not claim an efficiency result: Proposition 1 says all successful policies tie.

### Gaps
- None of the authors states "test this on a pretrained LLM" as future work in so many words; the link between their stated gaps and this experiment is my reading.
- I did not read BODHI §2 or §4 closely, so a relevant caveat about RLVR setup there could have been missed.
- Sheng et al. §3–§5 were not read; their replay control is cited here from the abstract, introduction and appendix settings only.
