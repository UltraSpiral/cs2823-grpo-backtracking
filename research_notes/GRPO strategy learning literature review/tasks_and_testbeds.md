# Tasks and experimental testbeds used in controlled studies of what RL (GRPO / RLVR / policy gradient) teaches language models

Research date: 2 December 2026. Scope: tasks where a reasoning or search strategy can be identified, measured, withheld or shown to emerge, and their feasibility for 0.5B–1.5B models.

**How to read the "read status" labels.** Papers were read through an automated full-text fetch of the arXiv HTML page, which returns at most the first ~100k characters per call. "Full text (main + appendix)" means the whole page or the relevant appendix was reached. "Main text; late appendices not reached" means the body and early appendices were read but the fetch was cut off before the end. "Abstract only" and "search snippet only" are flagged as such. Numbers below are as reported by that extraction; where a paper is internally inconsistent, this is noted.

---

## 1. What tasks do the mechanism-focused RLVR papers use? (catalogue)

### Takeaway
The field's controlled testbeds cluster into nine families: Countdown, Sudoku, hidden/local-view graph or tree search, full-graph path-finding and mazes, string-function composition/inversion, synthetic arithmetic-graph and group-composition tasks, parity, chess, and interactive environments (bandits, Sokoban/FrozenLake, TextWorld/ALFWorld/BabyAI). Countdown is the de facto standard for "search strategy" claims with LLMs; hidden-tree/graph search is the standard for theory, and since mid-2026 has one small-LLM empirical instance (Qwen3-0.6B).

### Cited Findings

#### Sources and read status

| # | Paper | Venue / date | Read status |
|---|---|---|---|
| S1 | Gandhi et al., "Stream of Search (SoS): Learning to Search in Language" | COLM 2024 (per the existing review); arXiv 2404.03683 | Full text (main + appendix) — [link](https://arxiv.org/html/2404.03683) |
| S2 | Qin et al., "To Backtrack or Not to Backtrack: When Sequential Search Limits Model Reasoning" | arXiv 2504.07052v2, 2025 | Full text incl. appendices; GRPO hyperparameters not found anywhere in it — [link](https://arxiv.org/html/2504.07052) |
| S3 | Cai et al., "How Much Backtracking is Enough? Exploring the Interplay of SFT and RL in Enhancing LLM Reasoning" | arXiv 2505.24273v2 (revised 2026) | Full text — [link](https://arxiv.org/html/2505.24273v2) |
| S4 | Gandhi, Chakravarthy, Singh, Lile, Goodman, "Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs" | arXiv 2503.01307v2, Aug 2025 | Full text — [link](https://arxiv.org/html/2503.01307) |
| S5 | Yang et al. (Nanjing), "Step Back to Leap Forward: Self-Backtracking for Boosting Reasoning of Language Models" | arXiv 2502.04404v1, Feb 2025 | Full text — [link](https://arxiv.org/html/2502.04404) |
| S6 | Pan et al., TinyZero (code repository, no paper) | GitHub, Jan 2025 | README read in full — [link](https://github.com/Jiayi-Pan/TinyZero) |
| S7 | Wei and Kim, "Provable Benefits of RLVR over SFT for Reasoning Models: Learning to Backtrack Efficiently" | ICML 2026 (PMLR 306); arXiv 2606.22938 | Main text + proofs appendix; last part of appendix D not reached — [arXiv](https://arxiv.org/html/2606.22938), [PMLR](https://proceedings.mlr.press/v306/wei26o.html) |
| S8 | Yang, Huang, Liang, Chi, "Agentic Transformers Provably Learn to Search via Reinforcement Learning" | arXiv 2606.00183v1, 29 May 2026 | Main text; late appendices not reached — [link](https://arxiv.org/html/2606.00183) |
| S9 | Beresnev et al., "Search, Fail, Recover: A Training Framework for Correction-Aware Reasoning" (Pyligent) | arXiv 2607.07492v1, 2026 | Full text — [link](https://arxiv.org/html/2607.07492) |
| S10 | Ran-Milo, Alexander, Mendel, Cohen, "Outcome-Based RL Provably Leads Transformers to Reason, but Only With the Right Data" | arXiv 2601.15158v3, 2 Feb 2026 | Main text; appendices (incl. LLM hyperparameters) not reached — [link](https://arxiv.org/html/2601.15158v3) |
| S11 | Saparov et al., "Transformers Struggle to Learn to Search" | arXiv 2412.04703v2, Mar 2025 | Main text; last appendix part not reached — [link](https://arxiv.org/html/2412.04703) |
| S12 | Ni, Tan, Liu, Li, Chen, "Can GRPO Help LLMs Transcend Their Pretraining Origin?" | arXiv 2510.15990v1, Oct 2025 | Full text — [link](https://arxiv.org/html/2510.15990v1) |
| S13 | Dao and Vu, "AlphaMaze: Enhancing Large Language Models' Spatial Intelligence via GRPO" | arXiv 2502.14669v3, 2025 | Full text — [link](https://arxiv.org/html/2502.14669v3) |
| S14 | Yuan et al., "From f(x) and g(x) to f(g(x)): LLMs Learn New Skills in RL by Composing Old Ones" | ICLR 2026 (per the existing review); arXiv 2509.25123 | Main text + appendices A–D; tail not reached — [link](https://arxiv.org/html/2509.25123) |
| S15 | Pang and Wang, "Not All Reasoning Generalizes: A Case Study on Learning Generalizable Reasoning Strategies in RLVR" | arXiv 2611.03627v1, 2 Nov 2026 | Main text + appendices G, H; some middle appendices not reached — [link](https://arxiv.org/html/2611.03627) |
| S16 | Zhang, Neubig, Yue, "On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models" | ICML 2026 (per the existing review); arXiv 2512.07783 | Main text; late appendices not reached — [link](https://arxiv.org/html/2512.07783) |
| S17 | Zhao et al., "Echo Chamber: RL Post-training Amplifies Behaviors Learned in Pretraining" | COLM 2025 (per the existing review); arXiv 2504.07912v2 | Main text + most appendices — [link](https://arxiv.org/html/2504.07912) |
| S18 | Huang, Wen, Chi, Wei, Singh, Liang, Chen, "On the Emergence of Implicit Curriculum in RLVR Learning Dynamics" | arXiv 2602.14872v3, 2026 | Main text; limitations section and LLM experiment details not reached — [link](https://arxiv.org/html/2602.14872) |
| S19 | Amani et al., "RL for Reasoning by Adaptively Revealing Rationales" (AdaBack) | arXiv 2506.18110v2, rev. Mar 2026 | Main text; Appendix D hyperparameters not reached — [link](https://arxiv.org/html/2506.18110v2) |
| S20 | Lyu, Jia, Cai, Zhu, "Transformers with RL or SFT Provably Learn Sparse Boolean Functions, But Differently" | ICML 2026 poster; arXiv 2511.17852 | **Search snippet only** — [link](https://arxiv.org/html/2511.17852) |
| S21 | Shen, Li, Rahman, Sun, Goldblum, Telgarsky, Izmailov, "Understanding Reasoning from Pretraining to Post-Training" | arXiv 2607.16097 (v3 4 Nov 2026) | v2 main text read (v3 HTML returned 404); Appendix C hyperparameters not reached — [v2](https://arxiv.org/html/2607.16097v2), [abs](https://arxiv.org/abs/2607.16097) |
| S22 | Hwang, Lee, Choo, Park, Park, "Can Large Language Models Develop Strategic Reasoning? Post-training Insights from Learning Chess" | arXiv 2507.00726v3, Aug 2025 (search result lists a COLM 2025 workshop) | Full text — [link](https://arxiv.org/html/2507.00726v3) |
| S23 | Schmied et al., "LLMs are Greedy Agents: Effects of RL Fine-tuning on Decision-Making Abilities" | arXiv 2504.16078v1, Apr 2025 | Main text; hyperparameter appendix not reached — [link](https://arxiv.org/html/2504.16078v1) |
| S24 | Chen, Chen, Huang, Xie, Dhingra, "When Greedy Wins: Emergent Exploitation Bias in Meta-Bandit LLM Training" | arXiv 2509.24923v1, Sep 2025 | Full text — [link](https://arxiv.org/html/2509.24923v1) |
| S25 | Wang et al., "RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning" | arXiv 2504.20073v2, May 2025 | Main text + appendices to G — [link](https://arxiv.org/html/2504.20073) |
| S26 | Wang and Ammanabrolu, "A Practitioner's Guide to Multi-turn Agentic Reinforcement Learning" | arXiv 2510.01132v2 | Full text — [link](https://arxiv.org/html/2510.01132v2) |
| S27 | Xi et al., "Can RL Improve Generalization of LLM Agents? An Empirical Study" | arXiv 2603.12011v1, Mar 2026 | Main text; last ~10% not reached — [link](https://arxiv.org/html/2603.12011) |
| S28 | Stojanovski et al., "Reasoning Gym: Reasoning Environments for Reinforcement Learning with Verifiable Rewards" | arXiv 2505.24760v2, Oct 2025 | Main text; late appendices not reached — [link](https://arxiv.org/html/2505.24760) |
| S29 | Li et al., "TreeFlex: Agents Navigating Their Own Search Trees" | arXiv 2610.20334v1, 2026 | Main text; late appendices not reached — [link](https://arxiv.org/html/2610.20334) |
| S30 | Kim et al., "ASTRO: Teaching Language Models to Reason by Reflecting and Backtracking In-Context" | arXiv 2507.00417v1, 2025 | Main text; appendices not reached — [link](https://arxiv.org/html/2507.00417v1) |
| S31 | Wang et al., "Think Longer to Explore Deeper: Learn to Explore In-Context via Length-Incentivized Reinforcement Learning" | arXiv 2602.11748, Feb 2026 | Main text; conclusion/limitations not reached — [link](https://arxiv.org/html/2602.11748) |
| S32 | "e3: Learning to Explore Enables ..." (ICLR 2026) | ICLR 2026 | **Search snippet only**; PDF could not be parsed — [link](https://proceedings.iclr.cc/paper_files/paper/2026/file/ced46a50befedcb884ccf0cbe8c3ad23-Paper-Conference.pdf) |
| S33 | Stanford CS224R student reports on Countdown with Qwen2.5-0.5B | course reports, 2025 | **Search snippets only** (PDF URLs returned 404) — [search-listed URL](https://cs224r.stanford.edu/projects/pdfs/cs224r_project_final_report__1_.pdf) |

#### A. Countdown (and Game of 24)

- **Stream of Search (S1).** 4 input numbers, target 10–100, 10% of targets held out; 500,000 problems with search trajectories from 12 BFS/DFS variants with two heuristics; 57.1% of training trajectories reach the solution. Model: GPT-Neo ~250M from scratch, context 4096, on 4×A100-80GB. SoS pretraining 51.27% vs optimal-path-only 25.73% on held-out inputs; policy improvement by STaR (55.59%) and APA actor-critic (56.52%). Code: github.com/kanishkg/stream-of-search — [S1](https://arxiv.org/html/2404.03683)
- **Qin et al. (S2).** 4 candidate integers; full search tree 1,152 nodes, depth 3; 500,000 training questions, DFS solves 57%. A 17M Qwen2.5-style model from scratch with a 74-token custom vocabulary (scaling study 3M/17M/38M/144M). After GRPO (verl), the backtracking model solves "nearly 70%" at a 4,096-token budget vs 57% for DFS, and its solved-set overlap with DFS (Jaccard) drops; the direct-solution model reaches 42.5% pass@1 but "loses its ability to generate diverse solutions" — [S2](https://arxiv.org/html/2504.07052)
- **Cai et al. (S3).** Reasoning Gym Countdown with 4–6 numbers; SFT warm-up with 0/1/2/3 backtracks then PPO/GRPO. Qwen2.5-3B pass@1: 38.9 (0 backtracks), 69.7 (1), 60.8 (2), 32.4 (3). Qwen3.5-2B: 35.2 / 47.6 / 32.1 / 29.3. Self-sampled-data ablation on Qwen2.5-7B: 37.5 (correct SFT data) vs 40.5 (incorrect SFT data) — [S3](https://arxiv.org/html/2505.24273v2)
- **Cognitive Behaviors (S4).** Countdown, 50/50 mix of 3- and 4-number games; chosen because it "requires search and planning with a restricted search space" and depends little on domain knowledge. Qwen2.5-3B reaches ~60% after RL, Llama-3.2-3B ~30%; priming Llama with 1,000 synthetic traces exhibiting backtracking/verification/etc. lets it match or exceed Qwen; priming with incorrect solutions but correct behaviours works comparably; empty-CoT controls stay at ~30–35%. Code: github.com/kanishkg/cognitive-behaviors — [S4](https://arxiv.org/html/2503.01307)
- **Self-Backtracking (S5).** 4 numbers, target ≤100, 500,000 samples; a `<backtrack>` token after an erroneous step; Llama3.2-1B: SFT+greedy 28.60% → self-backtracking (b=1, N=32) 73.54% on seen targets; Llama3.2-3B 64.12%. Not RL (expert iteration only). Code: github.com/LAMDASZ-ML/Self-Backtracking — [S5](https://arxiv.org/html/2502.04404)
- **TinyZero (S6).** Countdown reproduction of R1-Zero on veRL; the README states "For Qwen2.5-0.5B base, we know it fails to learn reasoning", the single-GPU setup "Works for model <= 1.5B", and a 3B+ base model "is able to develop sophisticated reasoning skills". Apache-2.0; no longer maintained — [S6](https://github.com/Jiayi-Pan/TinyZero)
- **Countdown as a transfer probe (S14).** Yuan et al. evaluate (without RL on it) Countdown levels 3–5, 128 problems per level, Avg@32; best model reaches 35% at level 3 and ~6% at level 4 — [S14](https://arxiv.org/html/2509.25123)
- **Game of 24.** No RLVR mechanism study using Game of 24 itself was found; search results surfaced only prompting-based or in-context methods on larger models. Reasoning Gym ships a `puzzle24` generator — [S28](https://arxiv.org/html/2505.24760). S5 describes Countdown as an extension of the 24 Game — [S5](https://arxiv.org/html/2502.04404)

#### B. Sudoku

- **Qin et al. (S2).** Hard 9×9 boards (~20 of 81 cells filled), 3M Kaggle puzzles, 38M-parameter model from scratch with a 110-token vocabulary. Backtracking beats direct solution on Sudoku while the opposite holds on Countdown — [S2](https://arxiv.org/html/2504.07052)
- **Cai et al. (S3).** 9×9 with 30–60 empty cells; warm-up with 0/1/5/10 backtracks. Qwen2.5-3B: 14.4 / 0.0 / 28.9 / 0.0; Qwen2.5-7B: 11.8 / 20.8 / 32.1 / 28.0. Pure RL without warm-up: reward "stagnating at 0.1" (format reward only) — [S3](https://arxiv.org/html/2505.24273v2)
- **Pyligent (S9).** 4×4 Sudoku, one cell filled per `<node>`, exact validator; 1,200 training chains; Qwen3-4B with QLoRA. Mixed difficulty: Pyligent 82% vs gold-only SFT 65% vs base 11%; expert (6 clues): 66% vs 48% vs 0% — [S9](https://arxiv.org/html/2607.07492)

#### C. Hidden graph / hidden tree search with local observations

- **Wei and Kim (S7).** Multigraph: source → single fork node → W branches, each a chain of K "diamonds" with L parallel edges, ending in a leaf; W leaves are the targets. Theory only (single-layer softmax bigram over directed edge states); synthetic experiment W=15, K=15, L=5, sign gradient descent lr 0.01, expected hitting time converges to 4WK = 900. Reward 1{hit} − β|y|. No transformer or LLM experiment — [S7](https://arxiv.org/html/2606.22938)
- **Yang et al. (S8).** Full k-ary trees of depth ≤ L with a hidden goal leaf; the agent sees only the current node ID and a label (internal / wrong leaf / goal); actions `up` or `down_i`; illegal actions (up at root, down at leaf, repeating a tried action) terminate the episode; sparse terminal reward. A two-head attention model trained by vanilla policy gradient learns randomized DFS in stages under a depth-1 → depth-2 curriculum and generalizes to deeper trees; with imbalanced goal priors and discount γ=0.9 it learns "ranked DFS". Experiments: k=3, L=4, batch 256, 1,000 + 49,600 iterations. No LLM experiments, no code link found — [S8](https://arxiv.org/html/2606.00183)
- **Pyligent hidden directed graph (S9).** START/GOAL/FAIL nodes; the model sees only outgoing neighbours of the current node; actions `<node>MOVE X</node>`, `<backtrack>ID REASON</backtrack>`, `<done>path</done>`; 300 training examples; **Qwen3-0.6B**. Base 0.0%, gold-only SFT 3.8%, Pyligent 76.5% success; perfect-backtrack rate 23.2% → 47.7%. Graph family and sizes are not specified in the text. Not RL (validator-supervised SFT) — [S9](https://arxiv.org/html/2607.07492)

#### D. Full-graph-in-prompt path-finding, chain traversal and mazes

- **Ran-Milo et al. (S10).** Chain identification: two disjoint directed chains of n vertices each, edges listed in arbitrary order, a start vertex; reward 1 only if the output is the terminal vertex of the start's chain. Single-layer linear transformer (REINFORCE) and **Qwen2.5-3B with GRPO**: trained on 15-Uniform it reaches 98.91% with 100% of correct solutions showing step-by-step traversal; trained only on short (5-Uniform) data it reaches 1.20% on 15-Complex — [S10](https://arxiv.org/html/2601.15158v3)
- **Ni et al. (S12).** Graph traversal and cyclic shift over fixed-length strings; from-scratch ~45M Llama-style decoder (plus a 0.5B check); GRPO does not extrapolate to unseen depth, length, token set or composition unless pretraining contained them (e.g. ~2.5% composite exposure yields ~75% exact match, GRPO then adds up to +6–10%) — [S12](https://arxiv.org/html/2510.15990v1)
- **Saparov et al. (S11).** DAG as an edge list plus start and goal; output the next vertex; difficulty = "lookahead". Three graph distributions (naïve Erdős–Rényi-style, balanced, star). Supervised only, tiny transformers; shows the training distribution must be balanced to remove shortcuts, and that learning degrades with graph size regardless of model scale. Code: github.com/asaparov/learning_to_search — [S11](https://arxiv.org/html/2412.04703)
- **AlphaMaze (S13).** Fixed 5×5 mazes, whole grid tokenized in the prompt (coordinate and wall tokens), outputs movement tokens; DeepSeek-R1-Distill-Qwen-1.5B; SFT 86% → +GRPO (LoRA, 1,600 steps) 93% on a 100-maze benchmark; baselines 0% — [S13](https://arxiv.org/html/2502.14669v3)
- **Reasoning Gym graph tasks (S28).** Generators include `maze`, `shortest_path`, `course_schedule`, `graph_color`, `largest_island`, `rotten_oranges` — [S28](https://arxiv.org/html/2505.24760)

#### E. String-transformation, function composition and inversion

- **Yuan et al. (S14).** 25 atomic string functions with meaningless names (`func_16`); level n = n-fold composition; held-out function split; evaluation 256 problems per level for levels 1–8. Llama-3.1-8B-Instruct. Failure taxonomy by Gemini-2.5-Pro: Correct / Ignores Composition / Incomplete Trace / Incorrect Composition / Atomic Error — [S14](https://arxiv.org/html/2509.25123)
- **Pang and Wang (S15).** Inversion of synthetic string functions: given source code and an output y, return k distinct inputs; 24 non-bijective functions (18 train / 6 held out), 24 bijective auxiliaries, OOD shifts (more answers, longer outputs, both, length-changing functions); 50k training tasks; Qwen2.5-7B-Instruct. Strategy = derivation vs enumeration. Code: github.com/ziqipang/rl_meta_thinking — [S15](https://arxiv.org/html/2611.03627)

#### F. Synthetic arithmetic graphs, group composition, modular tasks, parity

- **Zhang, Neubig, Yue (S16).** GSM-Infinite-style arithmetic DAGs rendered through templates; difficulty = number of operations (ID op 2–10, OOD-edge 11–14, OOD-hard 15–20); 100M Qwen2.5-style decoder from scratch; GRPO. Code: github.com/Interplay-LM-Reasoning/Interplay-LM-Reasoning — [S16](https://arxiv.org/html/2512.07783)
- **Zhao et al. (S17).** GSM8K-style problems with three identifiable solution formats in the pretraining mix (TinyGSM Python, OpenMathInstruct1 code blocks, OpenMathInstruct2 text); 150M and 1B decoders from scratch; PPO/GRPO/expert iteration. Code: github.com/rosieyzh/openrlhf-pretrain — [S17](https://arxiv.org/html/2504.07912)
- **Huang et al. (S18).** L-step state tracking under a finite group action (experiments over the cyclic group Z₉₆), terminal 0/1 reward, REINFORCE on a one-layer transformer; outcome-only RL learns short horizons but the gradient is exponentially small beyond a critical horizon; mixing horizons gives an implicit curriculum. Real-model experiments use N-digit multiplication (model names not reached) — [S18](https://arxiv.org/html/2602.14872)
- **AdaBack chain-of-parities (S19).** Input X ∈ {0,1}^L, output the running parity chain; L=16, 1,024 training samples; random success probability 2^-L. Llama 3.2 1B/3B. SFT+RL plateaus at reward 0.1 (format only); AdaBack solves it in under 700 iterations — [S19](https://arxiv.org/html/2506.18110v2)
- **Lyu et al. (S20), k-parity, theory.** Reported (search snippet only, unverified against full text) to show one-layer transformers learn k-sparse parity with process-reward policy gradient "all at once" while SFT learns step by step — [S20](https://arxiv.org/html/2511.17852)

#### G. Chess

- **Shen et al. (S21).** Lichess puzzles as a multi-step interactive task (wrong move ends the episode); 81-token vocabulary, 4 tokens per move; 10 model scales from 5M to 1B pretrained from scratch on up to 54B tokens of human games; SFT on synthetic depth-first-serialized search trees; GRPO with binary reward; 156K training puzzles in five difficulty bins. Code: github.com/pavelslab-nyu/pre2post-chess — [S21](https://arxiv.org/html/2607.16097v2)
- **Chess-R1 (S22).** Best-move prediction from FEN with legal moves listed in the prompt; Qwen2.5-3B/7B, Llama3.1-8B; GRPO with sparse vs dense (critic-derived) reward; all runs plateau at ~25–30% puzzle accuracy; sparse reward fails completely for Qwen2.5-3B and Llama3.1-8B. Code: github.com/krafton-ai/Chess-R1 — [S22](https://arxiv.org/html/2507.00726v3)

#### H. Bandits and in-context exploration

- **Schmied et al. (S23).** Multi-armed bandits (5/10/20 arms, Gaussian/Bernoulli, horizon 50), contextual bandits, tic-tac-toe; Gemma2 2B/9B/27B; PPO-style RL fine-tuning — [S23](https://arxiv.org/html/2504.16078v1)
- **Chen et al. (S24).** 5-armed bandits, horizon 50 (eval to 300); Qwen2.5-3B/7B-Instruct; PPO vs SFT on UCB traces. Code: github.com/sanxing-chen/meta-bandit-llm — [S24](https://arxiv.org/html/2509.24923v1)
- **RAGEN (S25).** A two-arm single-turn bandit (safe arm 0.15 vs Bernoulli(0.25)) alongside Sokoban and FrozenLake — [S25](https://arxiv.org/html/2504.20073)
- **Length-incentivized exploration (S31).** Math benchmarks, Qwen3-4B; measures "in-context distinct state count" rather than a discrete strategy — [S31](https://arxiv.org/html/2602.11748)

#### I. Text games and interactive agent environments

- **RAGEN (S25).** Sokoban (deterministic), FrozenLake (stochastic slips), WebShop; **Qwen2.5-0.5B-Instruct** for the symbolic tasks — [S25](https://arxiv.org/html/2504.20073)
- **Practitioner's Guide (S26).** TextWorld with knobs world size w, objects o, quest length q (base w2-o3-q4); ALFWorld; SWE-Gym. Qwen2.5-1.5B/7B, Qwen3-8B — [S26](https://arxiv.org/html/2510.01132v2)
- **Xi et al. (S27).** BabyAI, ALFWorld, WebShop, SearchQA, TextCraft (AgentGym); Qwen2.5-3B/7B-Instruct with GRPO — [S27](https://arxiv.org/html/2603.12011)
- **Sokoban as an agentic extension (S15).** Qwen2.5-3B-Instruct, following RAGEN, with a stricter "optimal_steps + 2" variant — [S15](https://arxiv.org/html/2611.03627)
- **TreeFlex (S29).** BrowseComp-Plus and SWE-bench Verified; search is an explicit tool action (`navigate`, `checkpoint`, `commit`); Qwen3-4B and Qwen3.5-9B — [S29](https://arxiv.org/html/2610.20334)

#### J. Multi-task suites

- **Reasoning Gym (S28).** 102 procedural generators in 10 categories with difficulty parameters; games include countdown, sudoku, mini_sudoku, n_queens, puzzle24, rush_hour, sokoban, tower_of_hanoi, knight_swap, zebra_puzzles. Code: github.com/open-thought/reasoning-gym — [S28](https://arxiv.org/html/2505.24760)
- **Cai et al. (S3)** use eight Reasoning Gym tasks: Countdown, Sudoku, Arc 1D, Advanced Geometry, Color Cube Rotation, List Functions, Zebra Puzzles, Self Reference — [S3](https://arxiv.org/html/2505.24273v2)

### Inferences
- Countdown is the only task used by five or more independent strategy-focused papers (S1–S6, S14), so it is the strongest choice for comparability; hidden-tree/graph search is the only family where theory papers (S7, S8) make sharp, testable predictions about *which* strategy RL should induce.
- The project's current single-fork task is the W=2, K≈1 corner of the Wei–Kim graph. A multi-fork tree is exactly the Yang et al. environment (k-ary, depth L), so moving to it keeps the project inside an accepted family rather than inventing a new one.
- No paper found combines (a) a pretrained small LLM, (b) GRPO, and (c) a hidden multi-fork tree with simulator-read strategy metrics. S8 is theory with a two-head toy model; S9 uses a small LLM but supervised recovery targets; S7 is a bigram model.

### Gaps
- Game of 24: no RL mechanism study found; treat it as subsumed by Countdown.
- BabyAI-text with a small model under GRPO: only a student course report surfaced (search snippet; not read), plus S27 at 3B/7B.
- S20 (parity theory) and S32 (e3) were not read in full.

---

## 2. How do authors identify a "strategy", and from what evidence?

### Takeaway
Three evidence sources are used: actions checked by a simulator or validator (cleanest, used for graph, tree, Sudoku, chess, bandits), structured or free text classified by rules or an LLM judge (Countdown, string tasks), and probes or weight inspection (rare; only toy models and one 7B study). Simulator-read strategies are the only ones that come with exact, judge-free definitions.

### Cited Findings

**Read from actions in a simulator / validator**
- Pyligent classifies each backtrack as invalid, valid, correct or "perfect", where perfect means "the target is correct, the previous node is incorrect, and the next node after the target is also incorrect"; it also reports average steps and average backtracks per episode — [S9](https://arxiv.org/html/2607.07492)
- Yang et al. define randomized DFS behaviourally (choose randomly among untried children; go up only at a wrong leaf or when children are exhausted) and verify it by matching learned attention matrices to a constructed solution; behavioural evidence in the read portion is success rate on trees of each depth — [S8](https://arxiv.org/html/2606.00183)
- Wei and Kim characterize the policy by four transition probabilities per diamond (forward a_j, c_j; backward b_j, d_j) and by expected hitting time: Θ(WK) for RLVR vs Θ(W·L^K) for shortest-path SFT — [S7](https://arxiv.org/html/2606.22938)
- Ran-Milo et al. count a rollout as a "chain traversal" if every generated step is a forward step along an edge from the start vertex; for the LLM they used LLM annotation of 100 correct solutions — [S10](https://arxiv.org/html/2601.15158v3)
- Chess (Shen et al.): the move policy is marginalized over 128 sampled reasoning traces per puzzle, then each state is categorized as ground-truth amplification, "tail discovery" (correct move rises from probability <0.05 into the top-3) or wrong-mode amplification; a power-sharpening fit π_RL ∝ π_SFT^α tests whether RL is mere sharpening — [S21](https://arxiv.org/html/2607.16097v2)
- Bandits: action coverage, frequency-bias probes with controlled prefix histories, and a knowing-doing gap (87% correct rationales, but 58% greedy actions among them) — [S23](https://arxiv.org/html/2504.16078v1); SuffixFail@t, GreedyFreq@t and match rate against a UCB oracle — [S24](https://arxiv.org/html/2509.24923v1)

**Read from generated text**
- SoS compares the model with 12 symbolic strategies by correlation of solved sets and by overlap of states visited; the model correlates most with DFS-sum (0.57) and matches no single strategy; errors are typed as arithmetic, formatting, exploration (jumping to a node with no parent) or other — [S1](https://arxiv.org/html/2404.03683)
- Qin et al. count "mistakes" as incorrect terminal nodes explored before the solution and compare solved sets with DFS by Jaccard index at a fixed mistake budget — [S2](https://arxiv.org/html/2504.07052)
- Cai et al. define a k-backtrack trajectory as containing k recovery events where reasoning "enters an incorrect branch, returns to the most recent valid decision point, and then resumes along the correct solution path" — [S3](https://arxiv.org/html/2505.24273v2)
- Cognitive Behaviors uses GPT-4o-mini to count verification, backtracking, subgoal setting and backward chaining per trace; agreement (ICC3) with humans is 0.67 for backtracking and only 0.40–0.55 for backward chaining — [S4](https://arxiv.org/html/2503.01307)
- Pang and Wang label traces as derivation vs enumeration with a Gemini-3.0-Flash judge (96% agreement with 100 manual labels) — [S15](https://arxiv.org/html/2611.03627)
- Echo Chamber identifies the "strategy" by regex on output format (e.g. presence of `def simple_math_problem():`) — [S17](https://arxiv.org/html/2504.07912)
- Zhang et al. parse the solution into a predicted dependency graph and score each gold node on presence, parents and value ("process-verified" accuracy) — [S16](https://arxiv.org/html/2512.07783)
- ASTRO reports Pearson correlations of 0.816–0.854 between test-time backtrack count and benchmark score across RL checkpoints, explicitly as correlation — [S30](https://arxiv.org/html/2507.00417v1)

**Read from probes / weights**
- Pang and Wang train linear probes on hidden states at token offsets after `<think>`; the strategy is decodable at offset 0 for the single-task model — [S15](https://arxiv.org/html/2611.03627)
- Saparov et al. reconstruct computation graphs and find an "exponential path-merging" algorithm — [S11](https://arxiv.org/html/2412.04703)

**Withholding / installing a strategy**
- Withholding by data design: SoS optimal-path-only vs search traces (S1); Qin direct vs backtracking data (S2); Cai 0..k backtracks (S3); Cognitive Behaviors empty-CoT and placeholder-CoT controls and behaviour-minimized pretraining (S4); Ni et al. 0% vs small-% exposure in pretraining (S12); Zhang et al. 0% / 0.1% / 1% context exposure (S16) — [S4](https://arxiv.org/html/2503.01307), [S12](https://arxiv.org/html/2510.15990v1), [S16](https://arxiv.org/html/2512.07783)

### Inferences
- Among the papers read, none withholds a strategy at the level of *RL update membership* (excluding sampled episodes that execute the behaviour); withholding is always done in the pretraining or SFT data. This supports the existing review's narrow novelty claim.
- The Pyligent "perfect backtrack" definition is the closest published operationalization of return-point accuracy and can be adopted directly for a multi-fork tree, where the simulator knows the deepest ancestor with an untried child.
- A simulator-defined strategy avoids the judge-reliability caveat (ICC 0.4–0.7 in S4; 4% disagreement in S15) that reviewers raise for text-based behaviour counts.

### Gaps
- No paper read reports number-of-backtracks or revisit counts for an RL-trained LLM on a hidden tree; S8's read portion reports only success rates and weight patterns.
- The term "return-point accuracy" is not used verbatim in any paper read; S9's perfect-backtrack percentage is the nearest measure.

---

## 3. Which tasks have been used with 0.5B–3B models, and what compute and training lengths were needed?

### Takeaway
Published RL results at ≤1.5B exist for Sokoban/FrozenLake/bandit (Qwen2.5-0.5B), TextWorld (Qwen2.5-1.5B), 5×5 mazes (1.5B distill), parity and GSM8K (Llama 3.2 1B), and from-scratch models of 17M–1B on Countdown, Sudoku, arithmetic graphs and chess; Countdown under RL is otherwise a 3B task, and the 0.5B base model is reported not to learn it. Typical recipes are lr 1e-6, 4–16 rollouts per prompt and 100–250 update steps, but reported hardware is almost always multi-GPU A100/H100.

### Cited Findings

| Task | Model(s) | Algorithm | Steps / group size / lr | Compute reported | Source |
|---|---|---|---|---|---|
| Sokoban, FrozenLake, 2-arm bandit | Qwen2.5-0.5B-Instruct | StarPO (PPO/GRPO) | 100–200 iterations; 8 prompts × 16 rollouts (4 responses per prompt in the 0.5B comparison table); update batch 32; KL 0.001; entropy 0.001; lr not found | H100/A100, hours not stated | [S25](https://arxiv.org/html/2504.20073) |
| TextWorld | Qwen2.5-1.5B-Instruct | PPO, GRPO, RLOO | 150 epochs on 5,000 episodes; GRPO lr 1e-6, group size 4; PPO actor lr 5e-7 | 8×H100, hours not stated | [S26](https://arxiv.org/html/2510.01132v2) |
| 5×5 maze | DeepSeek-R1-Distill-Qwen-1.5B | SFT (500k mazes, 10 epochs) then GRPO with LoRA | 1,600 GRPO steps; group size and lr not stated | not stated | [S13](https://arxiv.org/html/2502.14669v3) |
| Chain-of-parities; GSM8K variants | Llama 3.2 1B and 3B | GRPO (+AdaBack) | parity solved in <700 iterations; other hyperparameters not reached | not found | [S19](https://arxiv.org/html/2506.18110v2) |
| Hidden directed graph | Qwen3-0.6B | Validator-supervised SFT (QLoRA), not RL | 300 examples; lr 5e-5, LoRA rank 32, batch 16; 1 epoch per phase | A100 80GB | [S9](https://arxiv.org/html/2607.07492) |
| Countdown (self-backtracking) | Llama3.2-1B, 3B | SFT + expert iteration, not RL | lr 1e-5, 3 epochs, batch 16 | 4×A800 | [S5](https://arxiv.org/html/2502.04404) |
| MATH with 1-backtrack warm-up | Qwen2.5-0.5B-Instruct | SFT then RL | 20.78 → 25.74 (0 vs 1 backtrack); RL lr 1e-6, KL 0, entropy 0.001; steps and group size not stated | "All experiments are done on 4 A100s" | [S3](https://arxiv.org/html/2505.24273v2) |
| Countdown | Qwen2.5-3B, Llama-3.2-3B | PPO (verl/TinyZero) | 250 steps; 4 rollouts per prompt; train batch 256; actor lr 1e-6, critic 1e-5; KL 0.001; 256 prompt + 1,024 response tokens | not reported | [S4](https://arxiv.org/html/2503.01307) |
| Countdown | Qwen2.5-0.5B / ≤1.5B / 3B base | TinyZero (veRL) | Hyperparameters not in README | 1 GPU for ≤1.5B, 2 GPUs for 3B+ | [S6](https://github.com/Jiayi-Pan/TinyZero) |
| Countdown, Sudoku (Reasoning Gym) | Qwen2.5-3B/7B-Instruct, Llama3.2-3B, Qwen3.5-2B | PPO and GRPO | lr 1e-6; rollouts 4k–8k tokens (long-CoT init) or 1k–2k (short); steps/group size not stated | 4×A100 | [S3](https://arxiv.org/html/2505.24273v2) |
| Chain identification | Qwen2.5-3B | GRPO | not reached in the text read | not found | [S10](https://arxiv.org/html/2601.15158v3) |
| Sokoban (strict variant) | Qwen2.5-3B-Instruct | DAPO-style GRPO | baseline peaks ~24% by step 60 then collapses below 10%; mixed run reaches ~30% | not stated | [S15](https://arxiv.org/html/2611.03627) |
| 5-armed bandits | Qwen2.5-3B/7B-Instruct | PPO | 500 steps; 64 envs × 50 steps; actor lr 1e-6 | 4 GPUs | [S24](https://arxiv.org/html/2509.24923v1) |
| Chess best move | Qwen2.5-3B/7B, Llama3.1-8B | GRPO | 150 steps; 8 rollouts per prompt; batch 128; lr 1e-6; KL 1e-3 | 4×A100-80GB, about 14 hours per run | [S22](https://arxiv.org/html/2507.00726v3) |
| Reasoning Gym categories | Qwen2.5-3B-Instruct | GRPO | 800 steps for the math mix; other hyperparameters deferred to the repo | about 1,500 A6000 GPU-hours total | [S28](https://arxiv.org/html/2505.24760) |
| Chess puzzles | 5M–1B from scratch | GRPO | 1,000–5,000 steps | "2000 RL steps take approximately 160 H200 GPU-hours for a 50M model" | [S21](https://arxiv.org/html/2607.16097v2) |
| Arithmetic DAG | 100M from scratch | GRPO | 200K samples, global batch 1,024, 2 epochs, lr 1e-6, KL 1e-3 | not found | [S16](https://arxiv.org/html/2512.07783) |
| GSM8K formats | 150M and 1B from scratch | PPO/GRPO | 8 samples per prompt, batch 64, 10 epochs, actor lr 1e-6, KL 1e-3 | not found | [S17](https://arxiv.org/html/2504.07912) |
| Graph traversal / cyclic shift | ~45M from scratch (+0.5B check) | GRPO | 60 steps, batch 64, 8 samples per prompt, lr 3e-6, KL 0.005 | not stated | [S12](https://arxiv.org/html/2510.15990v1) |
| Countdown, Sudoku | 17M and 38M from scratch | SFT then GRPO (verl) | GRPO hyperparameters not given | 2×H100 (supervised stage) | [S2](https://arxiv.org/html/2504.07052) |
| String inversion | Qwen2.5-7B-Instruct | GRPO | 200 steps, 16 prompts × 16 rollouts, lr 1e-6, 8,192 response tokens | 8×H100 for about 1 day | [S15](https://arxiv.org/html/2611.03627) |
| String composition | Llama-3.1-8B-Instruct | DAPO/GRPO | 16 prompts × 16 rollouts, lr 1e-6, 8,192 tokens | not stated | [S14](https://arxiv.org/html/2509.25123) |

Further small-model results:
- RAGEN's Qwen2.5-0.5B reaches 20.70% on Sokoban and 21.48% on FrozenLake, comparable to zero-shot GPT-4o (27.73% / 26.56%) — [S25](https://arxiv.org/html/2504.20073)
- On TextWorld w2-o3-q4 with Qwen2.5-1.5B: base 0.17, PPO 0.88, RLOO 0.51, GRPO 0.18; on w4-o6-q8: PPO 0.59, GRPO 0.02 — [S26](https://arxiv.org/html/2510.01132v2)
- Pang and Wang rejected Qwen3-4B as a testbed model because it reached 97.8% after 20 RL steps (saturated) and Llama-3.1-8B because it reached only 27.1% (too weak); they chose a model for which the task "sits at the edge" of capability — [S15](https://arxiv.org/html/2611.03627)
- Search snippets (not verified against full text) describe Stanford CS224R student reports training Qwen2.5-0.5B on Countdown, one with a performance-gated curriculum reporting Pass@1 0.716, and one running on a single NVIDIA L4 with lr 1e-6 and RLOO with k=8 — [search-listed report URL](https://cs224r.stanford.edu/projects/pdfs/cs224r_project_final_report__1_.pdf)

### Inferences
- A "few GPU-hours" budget is below anything reported for Countdown with free-text reasoning (1k–8k response tokens × hundreds of steps on multi-GPU nodes). Tasks with one short action per turn (hidden tree, bandit, FrozenLake, chain traversal with short outputs) are the ones whose token cost fits that budget; this is an inference from response lengths, since almost no paper reports GPU-hours.
- The convergent recipe across papers (lr 1e-6, KL 0–1e-3, 4–16 rollouts, 100–250 steps, format reward 0.1 + correctness 0.9) is a defensible default to cite.
- From-scratch small models (17M–100M with a custom vocabulary) are the accepted way to get full control over what the model saw before RL (S2, S12, S16, S17, S21); a pretrained Qwen2.5-0.5B cannot provide that guarantee, which the existing review already acknowledges.

### Gaps
- GRPO step counts and group sizes are missing for S2, S3, S10, S13 and learning rate for S25 (not stated or in appendices not reached).
- No peer-reviewed paper found reports a successful GRPO Countdown run at 0.5B; the only evidence is the TinyZero README's negative statement and unverified student reports.
- TinyZero's exact hyperparameters live in its scripts/W&B log, which were not read.

---

## 4. Which tasks have known failure modes for small models?

### Takeaway
The recurring failures are reward sparsity (training plateaus at the format reward), zero-variance groups, collapse after early gains, shortcut or greedy policies that raise reward without the intended strategy, and format/legality errors; several are specific to models at or below 3B.

### Cited Findings
- **Does not learn at 0.5B.** "For Qwen2.5-0.5B base, we know it fails to learn reasoning" on Countdown — [S6](https://github.com/Jiayi-Pan/TinyZero)
- **Plateau at the format reward.** Pure RL on 9×9 Sudoku stagnates at reward 0.1 — [S3](https://arxiv.org/html/2505.24273v2); SFT+RL on chain-of-parities plateaus at 0.1, "only the output format was learned" — [S19](https://arxiv.org/html/2506.18110v2)
- **Sparse reward fails outright.** Binary best-move reward fails completely for Qwen2.5-3B and Llama3.1-8B in chess — [S22](https://arxiv.org/html/2507.00726v3); in TextWorld, dense rewards beat sparse (PPO 0.58 vs 0.41) — [S26](https://arxiv.org/html/2510.01132v2); beyond a critical horizon the outcome-only policy gradient is exponentially small — [S18](https://arxiv.org/html/2602.14872); with zero mass on easy instances the policy stays near initialization for exponentially long — [S10](https://arxiv.org/html/2601.15158v3)
- **GRPO-specific instability at 1.5B.** GRPO, RLOO and Reinforce++ collapse on harder TextWorld settings with the 1.5B model while PPO does not — [S26](https://arxiv.org/html/2510.01132v2); GRPO shows "brief performance collapses" relative to PPO — [S17](https://arxiv.org/html/2504.07912)
- **Collapse after early gains ("Echo Trap").** Reward-variance collapse, entropy drop and gradient spikes; reasoning length shrinks during training (Sokoban `<think>` length 307.1 → 104.6 → 89.5 at steps 0/100/200) — [S25](https://arxiv.org/html/2504.20073); Sokoban baseline peaks ~24% then falls below 10% — [S15](https://arxiv.org/html/2611.03627)
- **Reasoning not actually used.** On RAGEN's symbolic tasks the no-think variant is close to or better than the thinking variant on several environments (e.g. SokobanNewVocab 26.17 vs 18.75) — [S25](https://arxiv.org/html/2504.20073)
- **Loss of diversity.** After GRPO the direct-solution Countdown model "loses its ability to generate diverse solutions" — [S2](https://arxiv.org/html/2504.07052); RL converges to a single output format within the first epoch, and not always the most accurate one — [S17](https://arxiv.org/html/2504.07912)
- **Shortcut / greedy strategies.** Frequency bias: Gemma2 2B repeats the most frequent action 96% of the time — [S23](https://arxiv.org/html/2504.16078v1); RL-trained bandit agents become greedier, with higher suffix failure than the pretrained model, and 3B models barely improve from task reward alone — [S24](https://arxiv.org/html/2509.24923v1); in-distribution success coexists with a switch to brute-force enumeration and loops on shifted inputs — [S15](https://arxiv.org/html/2611.03627); naïve graph distributions let models use heuristics instead of search — [S11](https://arxiv.org/html/2412.04703)
- **Too much scaffolding hurts.** Three warm-up backtracks reduce Countdown accuracy below zero backtracks (32.4 vs 38.9), and 1 or 10 backtracks gives 0.0 on Sudoku for Qwen2.5-3B — [S3](https://arxiv.org/html/2505.24273v2); training on detailed DFS traces can lock the model into a suboptimal search strategy — [S2](https://arxiv.org/html/2504.07052)
- **Format, legality and state-tracking errors.** Base 1.5B and 7B models score 0% on mazes with invalid moves into walls; after GRPO the model "still struggles with backtracking" — [S13](https://arxiv.org/html/2502.14669v3); without the legal-move list chess models "cannot learn anything meaningful", and board-state prediction is 0.0% — [S22](https://arxiv.org/html/2507.00726v3); base Qwen3-0.6B gets 0.0% on the hidden graph — [S9](https://arxiv.org/html/2607.07492); SoS error types include jumping to a node with no parent — [S1](https://arxiv.org/html/2404.03683)
- **Backtracking quantity vs outcome.** More failed-branch supervision improves backtrack validity without reliably improving solve rate — [S9](https://arxiv.org/html/2607.07492)
- **No support, no learning.** With 0% exposure to a skill in pretraining, GRPO leaves OOD accuracy at 0% — [S12](https://arxiv.org/html/2510.15990v1); at 0% or 0.1% context exposure RL does not transfer, at 1% it does — [S16](https://arxiv.org/html/2512.07783)
- **Reward-hacking via auxiliary rewards.** Directly rewarding distinct-state count or length causes repetition and reward hacking — [S31](https://arxiv.org/html/2602.11748)

### Inferences
- Position or label bias (e.g. always picking the first listed edge letter) is not named as such in the graph papers read, but the bandit "frequency bias" finding (S23) and the shortcut analysis in S11 are the nearest published analogues; the project's own permutation test addresses a pitfall the literature has documented only indirectly.
- For a hidden tree with 0.5B, the predictable failure sequence is: illegal actions → format reward plateau → zero-variance groups at depth ≥3. S8's depth curriculum and S10's easy-instance mass are the published remedies.

### Gaps
- No paper read measures option-position or letter-label bias in an RL-trained LLM on a graph task.
- No systematic study of GRPO failure rates as a function of model size below 1.5B was found.

---

## 5. What do task-design and limitations sections say a good testbed needs, and what do authors call for?

### Takeaway
Authors converge on five requirements: exact verification, a tunable difficulty axis with easy instances present, a base model at the edge of competence, an observable strategy with a clean OOD split, and control over prior exposure. The most common calls for future work are separating components of recovery, moving to agentic/long-horizon settings, and removing supervised scaffolding.

### Cited Findings

**Stated design criteria**
- Countdown was chosen because it needs search and planning in a restricted space with little dependence on domain knowledge — [S4](https://arxiv.org/html/2503.01307)
- Games and from-scratch models are described as "common practices for controlled studies" — [S2](https://arxiv.org/html/2504.07052)
- Studies on opaque pretrained models are confounded; controlled from-scratch studies are advocated — [S17](https://arxiv.org/html/2504.07912)
- The model should be at the edge of capability: one candidate was rejected as saturated (97.8% after 20 steps) and one as too weak (27.1%) — [S15](https://arxiv.org/html/2611.03627); RL gains are largest when difficulty is calibrated to the model's edge of competence (up to +42% pass@128) — [S16](https://arxiv.org/html/2512.07783)
- Easy instances must be present: "simple training examples are both sufficient and necessary" — [S10](https://arxiv.org/html/2601.15158v3); mixed horizons create an implicit curriculum — [S18](https://arxiv.org/html/2602.14872); "Curriculum matters" — [S26](https://arxiv.org/html/2510.01132v2); depth-1 training alone does not generalize, depth-2 does — [S8](https://arxiv.org/html/2606.00183)
- Balanced instance distributions are needed to remove shortcuts — [S11](https://arxiv.org/html/2412.04703)
- Score the process, not just the answer: process-verified reward improves pass@1 by about 4–5% on the hardest split — [S16](https://arxiv.org/html/2512.07783); "Granularity beats approximation" for rewards — [S26](https://arxiv.org/html/2510.01132v2)
- Deduplicate and execute every answer to guard against reward hacking — [S15](https://arxiv.org/html/2611.03627)

**Limitations authors admit**
- Only small or synthetic tasks with exact validators and tightly constrained action formats — [S9](https://arxiv.org/html/2607.07492)
- Reliance on synthetic tasks — [S14](https://arxiv.org/html/2509.25123)
- Two-way strategy taxonomy is too coarse; single base model — [S15](https://arxiv.org/html/2611.03627)
- Short RL runs (250 steps) and 3B models only — [S4](https://arxiv.org/html/2503.01307)
- Each configuration trained once, so significance tests ignore training-run variance — [S29](https://arxiv.org/html/2610.20334)
- Small evaluation sets (100 episodes) and inconsistent numbers across tables — [S26](https://arxiv.org/html/2510.01132v2)
- Theory limited to toy policies, gradient flow, perfect k-ary trees — [S7](https://arxiv.org/html/2606.22938), [S8](https://arxiv.org/html/2606.00183)

**Calls for future work**
- Separate next-action quality, failure detection, backtrack-target quality and post-backtrack continuation — [S9](https://arxiv.org/html/2607.07492)
- Characterize which tasks benefit from backtracking; hybrid models that choose between direct generation and search — [S2](https://arxiv.org/html/2504.07052)
- Whether RL can acquire atomic and compositional skills together without supervised scaffolding — [S14](https://arxiv.org/html/2509.25123)
- How models choose, combine and switch strategies under shift; agentic RLVR with memory, exploration and delayed rewards; cleaner OOD testbeds for long-horizon tasks — [S15](https://arxiv.org/html/2611.03627)
- Memory management, context pruning and scalable RL for long-horizon interactive reasoning — [S8](https://arxiv.org/html/2606.00183)
- Methods that reduce wrong-mode amplification and widen support of correct solutions — [S21](https://arxiv.org/html/2607.16097v2)
- Algorithms that expand the solution space beyond the base model's support — [S12](https://arxiv.org/html/2510.15990v1)
- SFT on successful searches before RL; rewarding search efficiency directly — [S29](https://arxiv.org/html/2610.20334)
- Explicit state evaluation, subgoals, cycle checks in search traces — [S1](https://arxiv.org/html/2404.03683)
- Finer-grained rewards for partial correctness — [S25](https://arxiv.org/html/2504.20073)
- Stateful environments and other algorithms (DAPO, REINFORCE++) — [S23](https://arxiv.org/html/2504.16078v1), [S27](https://arxiv.org/html/2603.12011)

### Inferences
- A multi-fork hidden tree satisfies each stated criterion: exact validator, depth and branching as difficulty knobs, easy instances (depth 1) available, and a simulator-defined strategy. Its main weakness against these criteria is control over prior exposure when using a pretrained model.
- S9's call to separate the four recovery components and S15's call to study strategy switching in agentic settings are direct, citable motivations for a tree task with per-stage metrics.
- Reporting multiple seeds addresses a limitation that S29 and S26 concede, which is cheap at 0.5B scale.

### Gaps
- No paper read offers an explicit checklist of testbed criteria; the list above is assembled from scattered statements.
- S18's and S31's limitations sections were not reached.

---

## 6. Graph and tree search specifically: graph families, observation formats and metrics

### Takeaway
Two observation regimes exist: local view with interaction (hidden k-ary tree; fork-and-diamond; hidden directed graph), which makes exploration and backtracking necessary, and full graph in the prompt (edge lists, chains, mazes), which tests planning or step-by-step traversal instead. Metrics in use are success, steps or hitting time, number of backtracks, backtrack-quality categories, and lookahead-stratified accuracy.

### Cited Findings

| Paper | Graph family | Observation | Actions | Reward | Metrics |
|---|---|---|---|---|---|
| Wei and Kim (S7) | Source → one fork → W branches of K diamonds with L parallel edges | Policy does not depend on the prompted target; Markov over edge states | Next edge (forward or backward) | 1{hit} − β·length, β=1 | Transition probabilities; expected hitting time Θ(WK) vs Θ(W·L^K) |
| Yang et al. (S8) | Full k-ary trees, depth ≤ L, random node IDs, hidden goal leaf (goal prior optionally imbalanced) | Current node ID + label (internal / wrong leaf / goal); full history in context | `up`, `down_i`; illegal or repeated action ends episode; horizon 2N | Terminal 1 at goal; optional discount γ=0.9 | Success per depth; match to randomized / ranked DFS |
| Pyligent (S9) | Directed graph with START, GOAL, FAIL (sizes unspecified) | Outgoing neighbours of current node, revealed per move | `MOVE X`, `backtrack ID REASON`, `done path`; 30-step budget | None (supervised) | Success, average steps, average backtracks, invalid/valid/correct/perfect backtrack % |
| Ran-Milo et al. (S10) | Two disjoint directed chains of n vertices (n up to 15 for the LLM) | Full shuffled edge list + start vertex | Free generation, final answer = chain terminal | Answer correctness + format | Accuracy, % solved by forward chain traversal, length generalization |
| Saparov et al. (S11) | DAGs: naïve random, balanced-lookahead, star | Full edge list + start + goal | Next vertex (or DFS-trace step) | Supervised | Accuracy by lookahead and graph size |
| Ni et al. (S12) | Fixed graph over tokens, 1–3 hop traversal | In-weights graph; prompt gives start and hops | Output path | Exact match | ID vs OOD exact match across depth, length, token set, composition |
| AlphaMaze (S13) | 5×5 grid mazes, 1–13 step solutions | Full tokenized maze | Movement tokens | +0.2 per solution step, +0.5 per valid move token, +0.25 for think tag | Success rate on 100 mazes |
| RAGEN (S25) | Sokoban and FrozenLake grids | Full grid as text each turn | Up to 5 actions per turn, 10 per episode | Shaped (Sokoban) or terminal (FrozenLake) | Success, entropy, reward variance, think length |
| Chess puzzles (S21) | Game tree | Board/move history | One move per step; wrong move ends episode | Binary, all moves correct | pass@k by difficulty bin; reasoning-tree breadth, branching, depth |

Sources: [S7](https://arxiv.org/html/2606.22938), [S8](https://arxiv.org/html/2606.00183), [S9](https://arxiv.org/html/2607.07492), [S10](https://arxiv.org/html/2601.15158v3), [S11](https://arxiv.org/html/2412.04703), [S12](https://arxiv.org/html/2510.15990v1), [S13](https://arxiv.org/html/2502.14669v3), [S25](https://arxiv.org/html/2504.20073), [S21](https://arxiv.org/html/2607.16097v2)

Additional specifics:
- In the Wei–Kim analysis SFT on shortest paths leaves backward transitions fixed at L/(L+1) and 1/(L+1) forever, while RLVR drives all four transition types toward 1; an early phase is reported in which backward probabilities for middle-depth nodes decrease before rising — [S7](https://arxiv.org/html/2606.22938)
- With a search harness that blocks revisiting a directed edge, the SFT model improves to Θ(WKL) and a Θ(L) gap to RLVR remains — [S7](https://arxiv.org/html/2606.22938)
- Yang et al.: training on depth 1 only gives success O(1/k^(l−1)) on depth l ≥ 2; adding depth 2 yields ≥ 1−ε on all depths ≤ L — [S8](https://arxiv.org/html/2606.00183)
- Pyligent hidden graph: average steps 24.21 (gold-only) vs 10.96 (Pyligent); average backtracks 0.47 vs 2.14; 11.0% of runs with at least one merely-valid backtrack still succeeded — [S9](https://arxiv.org/html/2607.07492)
- A separate 2026 preprint on latent multi-hop graph search distinguishes an in-context setting (new graph per sample) from an in-weights setting (one shared graph) and notes that in-weights path-star setups can collapse to lookup; seen only as a search snippet, not read — [arXiv 2610.31439](https://arxiv.org/pdf/2610.31439)

### Inferences
- The metric set a multi-fork tree study should report to be comparable: success; steps to goal against the randomized-DFS expectation (S7/S8 give closed forms); illegal-action and repeat-action rates (S8's termination conditions); backtracks per episode and perfect-backtrack rate (S9); and success by depth with held-out deeper trees (S8's generalization claim).
- S8 gives three directly testable predictions for an LLM: (i) depth-1 training does not transfer but depth-1→2 curriculum does; (ii) the learned policy avoids already-tried children; (iii) with a skewed goal prior and a step penalty or discount, branch order follows the prior. None of these has been tested with a pretrained LLM under GRPO in the papers read.
- Local view is essential for the project's question: with the full graph in the prompt (S10, S13) the optimal policy needs no backtracking, so those tasks measure traversal or planning instead.
- S8 terminates on illegal moves while S9 lets a validator reject them; this design choice changes reward sparsity substantially for a small model and should be stated explicitly.

### Gaps
- Pyligent's graph sizes and family are not specified, so its task cannot be reproduced exactly without code, and no code link was found.
- No code was found for S7, S8 or S10 (S10 says code "will be made available soon").
- No paper read uses path-efficiency ratios (steps / optimal) on hidden graphs for RL-trained LLMs; hitting time (S7) and average steps (S9) are the closest.

---

## 7. Ranked shortlist for a 0.5B–1.5B model at a few GPU-hours per run

### Takeaway
A hidden multi-fork (k-ary) tree with local observations ranks first: it is the published generalization of the current task, has theory predicting randomized DFS and a small-LLM precedent, and is the cheapest per episode. Reduced Countdown ranks second for comparability, but carries a documented risk at 0.5B.

### Cited Findings (evidence each ranking rests on)
- Hidden k-ary tree: theory of staged DFS emergence and depth generalization — [S8](https://arxiv.org/html/2606.00183); fork-and-diamond theory — [S7](https://arxiv.org/html/2606.22938); Qwen3-0.6B learns hidden-graph recovery from 300 examples — [S9](https://arxiv.org/html/2607.07492)
- Countdown: most-used strategy testbed — [S1](https://arxiv.org/html/2404.03683), [S2](https://arxiv.org/html/2504.07052), [S3](https://arxiv.org/html/2505.24273v2), [S4](https://arxiv.org/html/2503.01307); 0.5B base fails — [S6](https://github.com/Jiayi-Pan/TinyZero); 1B works with supervised backtracking — [S5](https://arxiv.org/html/2502.04404)
- Chain identification: GRPO on Qwen2.5-3B, easy-instance dependence — [S10](https://arxiv.org/html/2601.15158v3)
- Sokoban/FrozenLake: Qwen2.5-0.5B results and Echo Trap — [S25](https://arxiv.org/html/2504.20073)
- 4×4 Sudoku: validator-defined backtracks — [S9](https://arxiv.org/html/2607.07492); 9×9 pure RL stagnates — [S3](https://arxiv.org/html/2505.24273v2)
- Mazes: 1.5B, needs 500k-maze SFT first — [S13](https://arxiv.org/html/2502.14669v3)
- Bandits: 3B barely learns from task reward — [S24](https://arxiv.org/html/2509.24923v1)
- TextWorld: GRPO 0.18 vs PPO 0.88 at 1.5B — [S26](https://arxiv.org/html/2510.01132v2)
- String tasks: 7B–8B, 8,192-token rollouts, 8×H100 for a day — [S15](https://arxiv.org/html/2611.03627), [S14](https://arxiv.org/html/2509.25123)
- Chess: 160 H200 GPU-hours per 2,000 steps for a 50M model — [S21](https://arxiv.org/html/2607.16097v2)

### Inferences (the ranking itself; feasibility judgements are mine, not from any single paper)

| Rank | Task | Strategy measurable | Why it fits / what to watch | Public code |
|---|---|---|---|---|
| 1 | **Hidden k-ary tree, local view, one action per turn** (k=2–3, depth 2–4; optionally skewed goal prior) | Randomized vs ranked DFS; avoiding tried children; where the model resumes after a dead end; perfect-backtrack rate | Direct extension of the current task and of S7/S8; exact simulator metrics; a few tokens per step so hundreds of GRPO steps are cheap; S8's curriculum and depth-generalization claims are untested on LLMs. Watch: episode termination on illegal moves makes reward sparse; base 0.6B scored 0% untrained in S9; needs depth-1 instances in the mix | None found for S7–S9; simple to implement |
| 2 | **Countdown, reduced (3–4 numbers), with SFT warm-up** | Backtrack count, verification, deviation from DFS (Jaccard), error types | Highest comparability. Watch: 0.5B base reported not to learn; 1k+ token rollouts; behaviour counts need an LLM judge or a strict trace format; 1.5B is the safer size | TinyZero, stream-of-search, cognitive-behaviors, Self-Backtracking, Reasoning Gym |
| 3 | **Chain identification / multi-hop traversal with the graph in the prompt** | Step-by-step traversal vs guessing; length generalization; dependence on easy-instance mass | Cheap, crisp theory-backed manipulation (remove short chains → no learning). Watch: only shown at 3B; tests traversal, not backtracking | None yet (S10) |
| 4 | **FrozenLake / small Sokoban (RAGEN setup)** | Plan length, think length, success; collapse dynamics | Only family with published Qwen2.5-0.5B RL numbers. Watch: ~20% ceilings, Echo Trap, reasoning may not be used; strategy is hard to name | RAGEN |
| 5 | **4×4 Sudoku with step validator** | Validator-defined backtrack quality | Clean recovery definition. Watch: shown with a 4B model and supervised recovery; pure RL plateaus on larger boards; longer outputs (full grid per step) | Reasoning Gym `mini_sudoku` (generator only) |
| 6 | **5×5 maze, full view** | Success; loops | Works at 1.5B but only after heavy SFT; backtracking is not required by the task | Not found |
| 7 | **Few-armed bandit** | Coverage, greedy frequency, suffix failure | Clean exploration metrics. Watch: 3B barely learns from reward alone; 50-step horizons with reasoning are token-heavy | meta-bandit-llm |
| — | Not recommended at this budget: string composition/inversion, chess, TextWorld/ALFWorld, math benchmarks | | Require 3B–8B models, long rollouts, custom pretraining, or PPO rather than GRPO | |

- If the team keeps a pretrained Qwen2.5-0.5B, option 1 is the only shortlisted task where both a small-LLM precedent (0.6B) and a per-step simulator definition of the strategy exist.
- A credible framing sentence: "we test, with a pretrained 0.5B LLM under GRPO, the staged emergence of depth-first search that Yang et al. prove for a two-head transformer, using the recovery-quality metrics of Beresnev et al."
- Option 3 is a low-cost secondary task if a second testbed is wanted for generality.

### Gaps
- No GPU-hour figure for any ≤1.5B run was found in a paper; the "few GPU-hours" judgement rests on token counts and step counts, not on reported wall-clock.
- Whether Qwen2.5-0.5B can learn depth ≥3 hidden-tree search from outcome reward alone is untested in the literature read.
- Work after early November 2026 may exist that the searches did not surface; coverage of November 2026 is limited to S15 and S21 v3 (abstract only for v3).
