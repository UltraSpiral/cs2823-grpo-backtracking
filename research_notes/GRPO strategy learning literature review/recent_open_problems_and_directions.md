# Recent open problems in RL-for-reasoning, and directions a small GRPO strategy-learning project can pursue

Research date: 2026-12-02. Independent second look after `paper/backtracking-literature-review.tex`.

**How to read the quotations.** Every paper below was read through a fetch tool that returns a model-written digest of the page and caps verbatim quotes at about 125 characters. Quoted strings are therefore fragments, sometimes split mid-sentence, and were not re-read against the source by eye. Spot-check any quote against the linked section before it goes into the paper. "Full text: yes (truncated at X)" means the fetch covered the main body, limitations and conclusion but stopped inside the appendices at X. Most of these papers post-date my training data, so nothing here rests on memory.

**Access failures.** OpenReview forum pages returned a browser-verification screen, so no reviews were read (see Key Question 4). arXiv PDFs could not be parsed locally (no PDF tooling installed), so everything relies on arXiv HTML.

---

## Key Question 1: Which 2026 papers study strategy learning, selection or generalisation under RLVR/GRPO, and what do their limitations and future-work sections ask for?

### Takeaway
Three papers the earlier review did not use change the motivation: Yang's "What Outcome RL Buys" (gains are mostly finishing within budget, rarely new reach), Zhou and Li's "Locked at the Entrance" (RLVR narrows the first choice while improving execution after it), and Prakash and Buvanesh's zero-reward study on a star-graph search task with Qwen2.5-1.5B. Across the set, authors repeatedly ask for (i) strategy analysis in multi-step/agentic settings where strategies can be labelled cleanly, (ii) separating the stages of recovery, (iii) results beyond one model, one task, one seed, and (iv) analysis of training dynamics beyond a single local update.

### Cited Findings

#### A. Papers new relative to the earlier review

- **Shan Yang, "What Outcome RL Buys: Finishing, Reliability, Rarely Reach"**, arXiv 2610.34894v1, 26 Oct 2026. Full text: yes (truncated inside Appendix A.1). 20 released outcome-RL models paired with their bases, 1.5B to 32B; one controlled run on Qwen3-VL-8B-Thinking. Decomposes each pass@1 change exactly into a finishing term, a reliability term and a net reach term (k=8 samples, with a mirror term to control for chance solves). Reported: at 4k and 8k token budgets finishing accounts for 82% of the change; net reach adds at most 2.1 points on any of four sets; of 144 physics problems solved only by the RL model, 3.5% hold up on resampling or reading. A search snippet from the same paper says RL halves backtracking words ("wait", "actually") per derivation. Stated limits, §6: "The controlled run has one seed per treated arm, one model family and one domain."; "Prolonged training is untested."; §4.3: "Whether real reach grows with scale is open."; §4.2: "Our reads cannot explain why some recipes gain more reliability than others."; §5: "The probe cannot tell whether the channels failed or supplied knowledge does not transfer this way." — [arXiv 2610.34894](https://arxiv.org/html/2610.34894v1)

- **Qiancheng Zhou, Ruizhe Li, "Locked at the Entrance, Open Inside: Where RLVR Narrows the Solution Space"**, arXiv 2608.29188v1, 29 Aug 2026. Full text: yes (main body to references, then Appendices A and I; the middle appendices were not read). Qwen2.5-3B (PPO, TinyZero), a public Qwen2.5-3B-Instruct GRPO checkpoint series, larger models for corroboration; Countdown is the main testbed. An exact solver enumerates all valid solutions and groups them into "entrance families" by first operand and operator. Teacher-forced NLL shifts 4.50 nats/token at the entrance versus 0.28 downstream under PPO (16x; 11x under GRPO). Supplying a minimal entrance prefix raises designated-family completion from 0.018 to 0.212 at PPO step 275: access to entrances falls while conditional execution improves. Appendix A (Limitations): "Exhaustive enumeration is what makes access and execution separately measurable" ... "which currently ties the direct analysis to Countdown."; the PPO run uses "rollout group size G=1, no actor KL penalty, and a 1,024-token training rollout cap"; the GRPO series is "a public GRPO series we evaluate rather than train". No future-work sentences were found in the parts read. Hardware (Appendix I): two RTX 4090 GPUs, 276 optimizer steps. — [arXiv 2608.29188](https://arxiv.org/html/2608.29188)

- **Jatin Prakash, Anirudh Buvanesh, "What Can You Do When You Have Zero Rewards During RL?"**, arXiv 2510.03971v1, 4 Oct 2025 (earlier, judged essential). Full text: yes, not truncated. Qwen2.5-1.5B-Instruct on star-graph search (source is the centre, destination a leaf, output the path). On Degree-10-Path-10, Dr.GRPO, VinePPO, progress rewards and best-of-N-aware finetuning all reach zero test success; all four solve Degree-3-Path-3. Mixing in Degree-5-Path-5 samples with plain Dr.GRPO fixes it; mixing Degree-2-Path-5 or Degree-5-Path-2 does not. The authors suggest skills or correlated actions learned on easier samples transfer, and call those skill descriptions informal. Compute: 4 H100 GPUs, runs capped at 24 hours or 1,000 iterations. §7: "Our analysis focuses on the graph search problem, and it remains an open question to what extent these findings generalize"; "exploring optimal weightings or curricula for easy versus hard tasks could further improve convergence."; "our approach relies on a non-zero success rate on simple problems to bootstrap learning."; §8: "We recommend that future evaluations include settings where base models initially fail," — [arXiv 2510.03971](https://arxiv.org/html/2510.03971v1)

- **Azwar Abdulsalam, Nishil Patel, Andrew Saxe, "RL Post-Training Builds Compositional Reasoning Strategies"**, arXiv 2607.07646v1, 8 Jul 2026. Full text: yes, not truncated (figure values unreadable). A 12-layer, d=512 transformer trained from scratch on rewrite chains, then GRPO with binary final-answer reward, compared with rejection fine-tuning. Absence before RL is shown by base pass@k up to k=1024 (hardest buckets 0% at every k); presence after RL by auditing every rewrite against the grammar as primitive, macro, parallel or spurious. Macro contractions overtake primitives around iteration 12,500. No probing or internal interventions. §8: "The scope is controlled rather than universal: we do not claim that large language models must exhibit the same phases or taxonomy."; §5: "This is a feature-level approximation rather than a full model of Transformer optimization". Compute: a node with 4x4 H100 GPUs. — [arXiv 2607.07646](https://arxiv.org/html/2607.07646v1)

- **Shreeyam Bangera, Manya Gupta, "RLVR Sharpens the Pencil, Not the Mind"**, arXiv 2611.02574v1, 2 Nov 2026, MOSS workshop at COLM 2026. Full text: yes, not truncated. OLMo-2 1B at 13 RLVR checkpoints on GSM8K, inference only. Pass@1 rose 58.0% to 61.3% and pass@256 rose 94.5% to 96.9%; linear probes for injected arithmetic errors stayed at AUROC 0.798 to 0.840 across checkpoints, while the same pipeline separated early from late checkpoints at the answer token (AUROC 0.93). §1: "We report a single-model, single-task (arithmetic) result and scope claims accordingly."; Appendix B(iv): "Linear probes establish that information is present in activations but not that the model uses it causally." — [arXiv 2611.02574](https://arxiv.org/html/2611.02574)

- **Kangqi Ni et al., "Can GRPO Help LLMs Transcend Their Pretraining Origin?"**, arXiv 2510.15990v1, 14 Oct 2025 (earlier, essential). Full text: yes, not truncated. About 45M-parameter transformers trained from scratch on synthetic graph traversal and cyclic shift, plus a 0.5B scaling check. Theory treats GRPO as reweighting the base distribution with support preserved; gains appear on OOD tasks mainly when pretraining exposed related data. Abstract: "Our findings motivate future development of algorithms that can expand a model's capabilities beyond its pretraining origin."; §6: "However, we still observe no ID-OOD transfer, but rather significant forgetting."; §7: "highlighting the need for algorithms that explicitly expand the solution space." Compute not reported. — [arXiv 2510.15990](https://arxiv.org/html/2510.15990)

- **Zhilin Wang et al., "New Skills or Sharper Primitives? A Probabilistic Perspective on the Emergence of Reasoning in RLVR"**, arXiv 2602.08281v1, 9 Feb 2026. Full text: yes, not truncated. 3B to 12B models trained on single operations, tested on 2 to 5 operation composites. "Absent" is operational: Avg@128 below about 0.023. RL moves 22.6% of base Null-Set tasks into the feasible set. No limitations section; §2: "However, the underlying mechanism driving this emergence remains underexplored."; §7.4: "While RLVR fosters capability emergence, it can also induce performance erosion." — [arXiv 2602.08281](https://arxiv.org/html/2602.08281)

- **Md Tanvirul Alam, Nidhi Rastogi, "Limits of Generalization in RLVR: Two Case Studies in Mathematical Reasoning"**, arXiv 2510.27044v2, MATH-AI workshop, Nov 2025. Full text: yes, not truncated. Qwen2.5-7B on Activity Scheduling and LIS with unique optima. §4: "conclusions may not generalize across tasks, model families, or scales"; "Such analysis may clarify whether improvements reflect genuine task learning or superficial strategies". — [arXiv 2510.27044](https://arxiv.org/html/2510.27044v2)

- **Ankur Samanta et al., "Credit Assignment with Resets in Language Model Reasoning"**, arXiv 2605.25507v1, 25 May 2026. Full text: yes (truncated in Appendix A.1). Qwen2.5-14B and OLMo-3-7B; resets to an intermediate reasoning state with resampled suffixes and the shared prefix masked. §7: "self-localization quality is the active bottleneck"; future work: "extending SRPO to long-horizon tasks with several intermediate decision points, agentic tasks, and multi-turn dialogue." No model under 7B. — [arXiv 2605.25507](https://arxiv.org/html/2605.25507v1)

- **Dan Shi et al., "Why Does Reinforcement Learning Generalize? A Feature-Level Mechanistic Study of Post-Training in Large Language Models"**, arXiv 2604.25011v1, 27 Apr 2026. Full text: yes (truncated in Appendix B.4). Limitations: interventions "do not directly inform how to design training objectives that explicitly encourage generalization-controlling features." See Key Question 3. — [arXiv 2604.25011](https://arxiv.org/html/2604.25011)

- **Stephen Cheng et al., "On the Interplay between Backtracking and Latent Confidence Directions in Reasoning Models"**, arXiv 2611.29265, 22 Nov 2026, listed as under review at ICLR 2027. **Abstract only.** In three 32B models about 87% of rollouts contain one unique answer but average roughly eight answer proposals; a linear confidence direction steers the probability of a backtracking token about as well as a direction extracted from backtracking examples. The abstract does not mention RL training. — [arXiv 2611.29265](https://arxiv.org/abs/2611.29265)

#### B. Papers already in the earlier review, re-read for their exact asks

- **Ziqi Pang, Yu-Xiong Wang, "Not All Reasoning Generalizes"**, arXiv 2611.03627v1, 2 Nov 2026. Full text: yes, including Appendix H. Qwen2.5-7B-Instruct, 200 GRPO/DAPO-style steps on 8 H100s for about a day. Mono's derivation rate falls from about 85% in distribution to below 50% on three harder OOD sets; accuracy drops to 6% on Length Change. Tighter bit rates (shorter budget or constrained solution space) raise the derivation rate (§5.3). §6.4 on Sokoban: "we acknowledge that the multi-step scenario is not a direct analogy with our investigation"; "there is no clear categorization of derivation and enumeration in this setting". Appendix H (paraphrased by the fetch tool): realistic traces may mix strategies and need a finer taxonomy; future work should move toward a compositional account of strategy choice and switching under distribution shift, a sharper theory of strategy selection, and agentic RLVR; long-horizon extension "would require better measures"; one base model only. Appendix B.2.2: future work on "how to control the difficulty levels of the functions themselves". — [arXiv 2611.03627](https://arxiv.org/html/2611.03627)

- **Dmitry Beresnev et al., "Search, Fail, Recover"**, arXiv 2607.07492v1, 8 Jul 2026. Full text: yes (figures unreadable). Qwen3-0.6B on the hidden directed graph task with 300 training examples: base 0.0%, gold-only SFT 3.8%, Pyligent 76.5%; 47.7% of its backtracks are "perfect". Backtracks are scored in four nested categories (invalid, valid, correct, perfect). §6: "increasing exposure to failed branches can improve the number of non-invalid backtracks" ... "without reliably improving final solve rate."; "This suggests that learning to emit a syntactically valid recovery action is easier than learning the full policy"; "Future work should therefore separate next-action quality, failure detection, backtrack target quality," (sentence cut by the tool). §7: "It remains unclear how much of the observed recovery behavior would persist with open-ended natural-language actions."; "Future work should measure this accuracy-cost tradeoff more systematically." — [arXiv 2607.07492](https://arxiv.org/html/2607.07492)

- **Jingyan Shen et al., "Understanding Reasoning from Pretraining to Post-Training"**, arXiv 2607.16097 (v1 17 Jul, v3 4 Nov 2026). Full text: v2 HTML, truncated in Appendix B; the v3 HTML returned 404 and Appendix G.8 on limits of the fitted law was not read. Chess models from 5M to 1B parameters plus a 1B OLMo-2 math model. On easy puzzles RL mostly amplifies moves SFT already preferred; on hard puzzles it surfaces correct moves that were nearly absent and also reinforces incorrect ones. "Nearly absent" means probability below 0.05 and outside the top 3 under the SFT policy (§4.1). §7: "improving RL beyond pass@1 likely requires methods that reduce wrong-mode amplification"; Appendix A: "different reasoning trace formats could yield different CoT evolution dynamics under RL". — [arXiv 2607.16097](https://arxiv.org/abs/2607.16097), [v2 HTML](https://arxiv.org/html/2607.16097v2)

- **Lirui Luo et al., "Beyond Forgetting: Diagnosing and Harnessing Shared Reasoning in Continual RLVR"**, arXiv 2608.18574v3, 24 Sep 2026. Full text: yes (truncated in Appendix C.3). Qwen3-4B and Qwen2.5-VL-7B; mean pairwise task-gradient cosine 0.345, 82.2% of pairs positive. Conclusion, Limitations: "Extending CRG to agentic settings and larger models remains future work."; "Our analysis characterizes local update effects and does not capture nonlinear dynamics over extended training." Compute: about 14.8 hours on eight B200 GPUs per run. — [arXiv 2608.18574](https://arxiv.org/html/2608.18574)

- **Dongzhuo Li et al., "TreeFlex: Agents Navigating Their Own Search Trees"**, arXiv 2610.20334v1, 14 Oct 2026. Full text: yes (truncated in Appendix C.5). Qwen3-4B and Qwen3.5-9B on BrowseComp-Plus and SWE-bench Verified. §6: "Our experiments are small in scale."; "SFT on successful searches that save, compare, and revisit nodes could give RL a better starting point in both domains."; "Future work could also reward efficiency directly by penalizing generated tokens or tool calls in successful searches."; each configuration was trained once. — [arXiv 2610.20334](https://arxiv.org/html/2610.20334)

- **Stanley Wei, Juno Kim, "Provable Benefits of RLVR over SFT for Reasoning Models: Learning to Backtrack Efficiently"**, ICML 2026 (PMLR 306), arXiv 2606.22938v1, 22 Jun 2026. Full text: main body yes (truncated in Appendix B.2; Appendices C to E not read). No language model is trained: the policy is a single-layer softmax bigram over edge states with tabular logits and no built-in parameter sharing; the one experiment uses W=15, K=15, L=5. No limitations section; §4.4: "(albeit in this toy setting)"; "it is an open question to develop better orchestration and inference pipelines." — [arXiv 2606.22938](https://arxiv.org/html/2606.22938), [PMLR](https://proceedings.mlr.press/v306/wei26o.html)

#### C. Seen only in search snippets (not read; treat as unverified leads)
- "RL Grokking Recipe" / DELTA (arXiv 2509.21016, ICLR 2026): dense-then-binary rewards reportedly produce a grokking-style jump on families the base never solves. — [arXiv 2509.21016](https://arxiv.org/abs/2509.21016)
- "Does RLVR Extend Reasoning Boundaries?" (Ariadne mazes, VLMs, arXiv 2511.00710). — [arXiv 2511.00710](https://arxiv.org/html/2511.00710)
- "Does Reinforcement Fine-Tuning Improve Generalization of LLM Agents?" (arXiv 2603.12011). — [listing](https://paperswithcode.co/paper/2603.12011)
- Diversity-collapse cluster: arXiv 2606.15455, 2610.11064, 2610.24236, 2605.19461, 2605.00365, and "When RLVR Shrinks the Reasoning Boundary" 2607.20543. — [arXiv 2606.15455](https://arxiv.org/abs/2606.15455), [arXiv 2607.20543](https://arxiv.org/html/2607.20543)
- "Emergent Search and Backtracking in Latent Reasoning Models" (arXiv 2602.08100), not GRPO-specific. — [arXiv 2602.08100](https://arxiv.org/pdf/2602.08100)
- AlphaMaze (arXiv 2502.14669), small-model maze navigation with GRPO. — [arXiv 2502.14669](https://arxiv.org/pdf/2502.14669)

### Inferences
- The project's negative result (gains were stopping less and choosing by position) is the small-scale analogue of two independent 2026 findings: Yang's "finishing" term and Zhou and Li's entrance lock-in. That is a stronger motivation than "backtracking did not emerge": the project can be reframed as a controlled test of *what kind* of change outcome RL makes, in a setting where every action is auditable.
- Pang and Wang's own admission that Sokoban has "no clear categorization" of strategies is an explicit opening for a simulator-backed graph or tree task, where strategies can be labelled exactly without an LLM judge.
- Wei and Kim's theorem uses tabular logits with no parameter sharing, and Luo et al. limit themselves to local update effects. Whether shared weights carry improvement to a behaviour kept out of the update is not addressed by either.

### Gaps
- Appendices were truncated for Yang, Zhou and Li (middle appendices), Luo, TreeFlex, Wei and Kim (C to E), Shen (G.8 onwards), Shi, Samanta. Limitation statements located only there are missing.
- Cheng et al. (2611.29265) was abstract-only.
- I did not re-read Qin et al., Cai et al., Yuan et al., Yue et al. or the other 2025 papers already covered by the earlier review.

---

## Key Question 2: Novelty check on excluding a behaviour's trajectories from RL updates, and on strategy emergence in a small model with the strategy verifiably absent

### Takeaway
No paper found runs the project's core experiment: drop every rollout that exhibits a target behaviour before the GRPO update, then measure whether that behaviour still improves. The nearest neighbours filter rollouts for other reasons or mask at the token level. Absence of a match after these searches is not proof of absence.

### Cited Findings
- Searches run (web search, standard and extended modes), with phrasings covering: excluding trajectories exhibiting a behaviour from policy-gradient updates and off-support generalisation; GRPO masking or filtering rollouts containing self-correction or backtracking; emergent backtracking and strategy discovery with GRPO in small models; held-out behaviour, never-sampled behaviours and removed-trajectory ablations; leave-one-skill-out and parameter-sharing spillover; counterfactual credit assignment and data attribution for rollouts; strategy absent from the base model and zero-probability exploration barriers; ICLR 2027 OpenReview submissions on strategy emergence. None returned a matching experiment.
- Nearest neighbour, peer filtering: GRAFT keeps only successful peer responses in the peer policy-gradient term and does not measure whether the excluded behaviour improves (search snippet; paper already cited in the earlier review). — [arXiv 2609.37868](https://arxiv.org/html/2609.37868v1)
- Nearest neighbour, token-level masking in the opposite direction: ScRPO restricts the loss to reflection tokens rather than removing them (search snippet only). — [arXiv 2511.06065](https://arxiv.org/pdf/2511.06065)
- Nearest neighbour, down-weighting self-correction: FAPO treats self-corrected rollouts as flawed positives and shifts training toward fully correct ones; a snippet says both FAPO and the baseline initially depend on self-correction (search snippet only). — [arXiv 2510.22543](https://arxiv.org/pdf/2510.22543)
- Nearest neighbour, rollout exclusion for unrelated reasons: "Escaping the Verifier" masks rollouts that fail for formatting or networking reasons and still reports emergent backtracking (search snippet only). — [arXiv 2511.21667](https://arxiv.org/html/2511.21667)
- Nearest neighbour, prefix masking: Samanta et al. mask the shared prefix after a reset, which is a credit-assignment device, not a behaviour exclusion. — [arXiv 2605.25507](https://arxiv.org/html/2605.25507v1)
- On "strategy verifiably absent then emerges": Abdulsalam et al. verify absence by pass@1024 = 0% on hard buckets and audit emergence against a grammar, in a from-scratch 12-layer transformer, not a pretrained LM and not backtracking. — [arXiv 2607.07646](https://arxiv.org/html/2607.07646v1)
- Ni et al. argue the opposite direction in from-scratch 45M models: GRPO preserves support and cannot find solutions whose initial mass is negligible. — [arXiv 2510.15990](https://arxiv.org/html/2510.15990)
- Wei and Kim prove RLVR learns backtracking from outcome reward, but in a tabular bigram policy where failed rollouts supply the signal; the masked variant removes exactly that signal. — [arXiv 2606.22938](https://arxiv.org/html/2606.22938)
- Prakash and Buvanesh use a pretrained Qwen2.5-1.5B on graph search but study the zero-reward barrier, not a specific strategy's emergence or exclusion. — [arXiv 2510.03971](https://arxiv.org/html/2510.03971v1)
- A search summary of Qin et al. says GRPO moved a backtracking model away from its DFS training traces (lower Jaccard overlap), i.e. strategy drift in a model that already backtracks, not emergence from absence (snippet; paper is in the earlier review). — [arXiv 2504.07052](https://arxiv.org/pdf/2504.07052)

### Inferences
- The behaviour-exclusion design still looks novel as a combination: whole-trajectory exclusion before group statistics, a pretrained shared-weight LM, and a behaviour scored separately. The earlier review's narrow novelty claim stands after a second, differently phrased search.
- "Backtracking emerges under GRPO in a small pretrained model with the strategy verifiably absent" is also unclaimed in what I found, but the verification standard has risen: Abdulsalam et al. and Wang et al. both define absence by a sampling budget (pass@1024, Avg@128). The project should state absence the same way, as "zero in N samples", not as absolute.
- Ni et al.'s support-preservation argument predicts a null for emergence from true absence; Wei and Kim predict success when failed rollouts are in the update. The masked variant sits between the two predictions, which makes either outcome informative.

### Gaps
- OpenReview could not be searched or read directly, so ICLR 2027 submissions without an arXiv version are not covered.
- Search engines index arXiv full text unevenly; an ablation buried in an appendix would not surface. Workshop papers and theses were not searched systematically.

---

## Key Question 3: Which diagnostics separate "learned the strategy" from shortcuts, and which are considered convincing?

### Takeaway
The most convincing recent designs pair an exact, simulator- or solver-based behavioural decomposition with an intervention and a positive control; probes and LLM judges are used but their authors flag them as non-causal or proxy evidence. Label-position controls specific to RLVR-trained policies are rare.

### Cited Findings
- Exact decomposition of gains: finishing, reliability and reach terms with a mirror term for chance solves, plus resampling of RL-only solves (only 3.5% of 144 held up). — [Yang, arXiv 2610.34894](https://arxiv.org/html/2610.34894v1)
- Access versus execution: enumerate all solutions, attribute NLL change to the entrance token versus downstream tokens, then intervene by supplying the entrance prefix. The authors note the supplied-entrance quantity is interventional and that the execution term "conditions on entrances selected by the policy itself." — [Zhou and Li, arXiv 2608.29188](https://arxiv.org/html/2608.29188)
- Grammar auditing of every step, with absence shown by pass@k up to 1024 and a matched-fraction pretraining control; no internal probes. — [Abdulsalam et al., arXiv 2607.07646](https://arxiv.org/html/2607.07646v1)
- Stage-wise backtrack scoring (invalid, valid, correct, perfect) from a validator. — [Beresnev et al., arXiv 2607.07492](https://arxiv.org/html/2607.07492)
- LLM-judge strategy labels (Gemini judge, 96% agreement with manual labels on 100 traces) plus linear probes scored against a shuffled null. — [Pang and Wang, arXiv 2611.03627](https://arxiv.org/html/2611.03627)
- Probes with a positive control and surface-cue baselines (layer-0 and norm proxies near chance), with the stated caveat that probes do not establish causal use. — [Bangera and Gupta, arXiv 2611.02574](https://arxiv.org/html/2611.02574)
- Bidirectional feature interventions via sparse crosscoders: zeroing features in the RL model lowers accuracy, amplifying them in the base raises it; thresholds were author-chosen. — [Shi et al., arXiv 2604.25011](https://arxiv.org/html/2604.25011)
- Matched control corpus for shortcut use: train one policy on original data and one on artifact-neutralised data, compare an exploitation gap; §5 heading "Detectable does not imply exploited."; single seed per arm, 60 GRPO steps on one 16 GB GPU with Qwen3-1.7B. — [Xin, arXiv 2610.00202](https://arxiv.org/html/2610.00202)
- Exhaustive answer-order permutation (all 24 orderings for four options) with chi-squared, Cramér's V and Spearman's rho; position bias is detectable mainly at 60 to 95% base accuracy and is hidden by ceiling effects. Evaluated on API models and MMLU, not on RLVR policies. — [Tamba, arXiv 2607.20864](https://arxiv.org/html/2607.20864)
- Sequence-level checks beyond answer accuracy, and fitting a random forest on input features to detect heuristic reliance. — [Alam and Rastogi, arXiv 2510.27044](https://arxiv.org/html/2510.27044v2)
- Steering directions for backtracking: a latent confidence direction steers backtracking-token probability (abstract only). — [Cheng et al., arXiv 2611.29265](https://arxiv.org/abs/2611.29265)
- Tail discovery threshold: a correct move counts as newly surfaced if it was below 0.05 probability and outside the top 3 before RL. — [Shen et al., arXiv 2607.16097v2](https://arxiv.org/html/2607.16097v2)

### Inferences
- The project's menu-permutation gate is ahead of most of this literature: only Tamba runs exhaustive permutations, and not on trained policies. Reporting it as a required gate before any strategy claim is a methodological contribution worth stating.
- Tamba's "Goldilocks zone" implies the permutation gate loses power when accuracy is near floor or ceiling; the project should report base accuracy alongside each permutation result.
- A convincing package for a small project is: simulator-exact stage scoring, a forced-prefix intervention, a permutation control, and a positive control showing the pipeline can detect a change when one is installed by SFT.

### Gaps
- No source ranks these methods against each other; "convincing" here is my reading of which designs include interventions and controls, not a community verdict.
- I found no 2026 paper studying circuits (as opposed to probes, features or steering vectors) in RL-trained reasoning models.

---

## Key Question 4: What do reviewers, critics, surveys and position papers say is missing?

### Takeaway
Critics converge on budget-matched evaluation, multiple seeds, behaviour-change-versus-capability confounds, and the lack of agentic and long-horizon training studies. I could not read any OpenReview reviews.

### Cited Findings
- Fang Wu et al., "Position: The Hidden Costs and Measurement Gaps of Reinforcement Learning with Verifiable Rewards", arXiv 2509.21882 (v2 11 Apr 2026; a v3 from May 2026 is reported by search). Full text: yes (truncated in references; appendix not read). Gaps named: budget mismatch, attempt inflation and calibration drift (reduced abstention so "headline accuracy can rise while accuracy on shared items barely changes", as paraphrased by the tool), small-sample variance, contamination. Proposed minimum: budget-matched saturation curves, at least three seeds with confidence intervals, not-attempted rates and shared accuracy. Limitations: "Our goal is measurement clarity rather than a complete theory of when RLVR yields capability expansion"; "findings may not transfer directly to agentic, multimodal, or tool-use settings where programmatic verification is harder". — [arXiv 2509.21882](https://arxiv.org/html/2509.21882v2)
- Savyasachi Gupta, Aniruddha Srinivas Joshi, "Checking the Checkers: A Synthesis of Verifier Noise and Robustness in RLVR", arXiv 2610.17824v1, 13 Oct 2026, survey of 58 studies. Full text: body read through the conclusion (truncated in references). §VIII-A (F4): "Of the 46 studies that train a policy, 44 use a Qwen model."; "Several central results rest on a single seed or a single policy and judge pair."; "Training studies of agentic verification do not yet exist." §VIII-D open problems: "the interaction between correlated errors and group size remains unexplored."; verifier error "should be measured on the policy's own outputs as training proceeds." §VIII-B: "The mechanism behind spurious-reward gains is contested." This survey is about verifier noise, so only the cross-cutting points apply here. — [arXiv 2610.17824](https://arxiv.org/html/2610.17824v1)
- Single-seed and single-model caveats are stated by the authors themselves in Yang (§6), TreeFlex (§6), Xin (§6), Bangera and Gupta (§1), Pang and Wang (Appendix H) and Alam and Rastogi (§4). — [Yang](https://arxiv.org/html/2610.34894v1), [TreeFlex](https://arxiv.org/html/2610.20334), [Xin](https://arxiv.org/html/2610.00202)
- Prakash and Buvanesh recommend that evaluations "include settings where base models initially fail," — [arXiv 2510.03971](https://arxiv.org/html/2510.03971v1)

### Inferences
- "Attempt inflation" in Wu et al. and "finishing" in Yang are the same confound the project hit as "stopping less". Three independent sources naming it make the negative result citable as a replication of a known measurement gap in a fully controlled setting.
- A small project can exceed the field's norm on two axes critics ask for, seeds and budget-matched baselines, because its runs are cheap.

### Gaps
- OpenReview forum pages (Wei and Kim, forum id P3Mnh7mF5a; Ni et al., forum id 9fwvcl0Jur) returned a verification screen. No reviewer text was read, and I report none.
- I found no 2026 survey of RLVR as a whole with an open-problems section on strategy learning. The one survey with such a section is about verifier noise. The only position paper found dates from 2025 with 2026 revisions.
- A Paper Digest page reports ICLR 2027 reviews are public; I did not confirm this on OpenReview. — [Paper Digest](https://www.paperdigest.org/2026/11/iclr-2027-papers-highlights/)

---

## Key Question 5: Ranked candidate directions, and whether a small-model result suggests each fits the budget

### Takeaway
Six directions follow from named future-work statements. The top two reuse the existing graph infrastructure and turn the negative result into the subject: decompose what GRPO changed, stage by stage, on a multi-fork tree. Budget fit is supported directly only for directions 1, 2 and 5; the others rely on scaled-down versions of larger experiments.

### Cited Findings (evidence each direction rests on)
- Qwen3-0.6B learns recovery on a hidden directed graph task from 300 examples under supervised recovery training (76.5% versus 3.8% gold-only). — [Beresnev et al.](https://arxiv.org/html/2607.07492)
- Qwen2.5-1.5B with plain Dr.GRPO solves star-graph Degree-3-Path-3, and Degree-10-Path-10 once easier samples are mixed in, on 4 H100s with a 24-hour or 1,000-iteration cap. — [Prakash and Buvanesh](https://arxiv.org/html/2510.03971v1)
- The entrance/execution analysis ran on two RTX 4090s with 276 optimizer steps on Qwen2.5-3B. — [Zhou and Li](https://arxiv.org/html/2608.29188)
- A shortcut audit with GRPO ran in 60 steps on one 16 GB GPU with Qwen3-1.7B. — [Xin](https://arxiv.org/html/2610.00202)
- A checkpoint-probing study on a 1B model was inference-only, about 2.0e17 FLOPs. — [Bangera and Gupta](https://arxiv.org/html/2611.02574)
- Pang and Wang's strategy study used a 7B model on 8 H100s for about a day. — [Pang and Wang](https://arxiv.org/html/2611.03627)
- Ni et al. include a 0.5B scaling check on synthetic graph traversal. — [Ni et al.](https://arxiv.org/html/2510.15990)

### Inferences (the ranked directions; these are my proposals)

**1. Stage-wise decomposition of what GRPO buys in tree search.**
- Motivating statements: Beresnev et al. §6, "Future work should therefore separate next-action quality, failure detection, backtrack target quality,"; Yang §4.3, "Whether real reach grows with scale is open."
- Question: on a multi-fork tree, how much of a GRPO success gain is finishing (not stopping early), reliability (legal, on-path next actions), and reach (correct return target after a dead end, on instances the start policy never solves in N samples)?
- Task: two- or three-fork trees with paired histories where the same local view requires a different return target; the simulator scores each stage and Beresnev's four backtrack categories.
- Interesting either way: mostly finishing replicates Yang in a setting with exact labels and extends it to 0.5B; measurable reach in return-target choice would be a counterexample to "rarely reach" at small scale.
- Small-model evidence: Beresnev's Qwen3-0.6B result shows the task family is learnable at this size, though under supervision, not GRPO.
- Main risk: the start policy is at floor on multi-fork trees, so every term is zero. Mitigate with a difficulty ladder and an SFT-installed positive control.

**2. Entrance lock-in versus execution in a second enumerable domain.**
- Motivating statement: Zhou and Li Appendix A, "Exhaustive enumeration is what makes access and execution separately measurable" ... "which currently ties the direct analysis to Countdown."
- Question: does GRPO on tree search concentrate the first-branch choice (possibly by option position) while improving completion once a branch is fixed?
- Task: trees with several valid routes or symmetric branches; measure first-choice entropy, per-token NLL shift at the first decision versus later ones, and completion under a forced first edge.
- Interesting either way: lock-in by position would explain the project's letter-position finding as an instance of a documented RLVR effect; no lock-in would bound Zhou and Li's claim to Countdown-like tasks. They also trained only PPO with G=1 themselves, so a trained GRPO run is new.
- Small-model evidence: their compute (two 4090s, 276 steps) is close to the budget; the project already has the permutation gate.
- Main risk: with few branches the entropy measure has little range; needs wider forks.

**3. Behaviour exclusion aimed at return-target choice (the current idea, sharpened).**
- Motivating statements: Luo et al., "Our analysis characterizes local update effects and does not capture nonlinear dynamics over extended training."; Wei and Kim's policy has no parameter sharing; Ni et al. call for "algorithms that explicitly expand the solution space."
- Question: with every rollout containing a backward move removed before group statistics, does the probability of the correct return target at held-out paired histories change over a full run, relative to the shared start and to standard GRPO?
- Task: the multi-fork tree from direction 1.
- Interesting either way: a rise shows shared weights carry a history-dependent decision that was never in the update; a null with a positive standard-GRPO effect supports Wei and Kim's account that failed rollouts are the necessary signal.
- Small-model evidence: the project's own single-fork runs; no external small-model result.
- Main risk: standard GRPO also shows no effect, leaving nothing to compare. The novelty check found no prior run of this design.

**4. Strategy selection under shift with exact strategy labels.**
- Motivating statements: Pang and Wang §6.4, "there is no clear categorization of derivation and enumeration in this setting"; Appendix H asks for a compositional account of strategy choice and switching under distribution shift.
- Question: after GRPO on small trees, does the model use systematic search (never revisiting a failed leaf) or memoryless retry, and does the choice persist on deeper or wider trees? Does a tighter step budget shift it, as their §5.3 bit-rate result predicts?
- Task: trees where both strategies succeed in distribution but only systematic search fits the budget out of distribution; strategies labelled from the action log, no judge model.
- Interesting either way: collapse to retry out of distribution replicates their finding at 0.5B with exact labels; persistence would suggest their effect depends on task or scale.
- Small-model evidence: none direct; their study used 7B and far more compute.
- Main risk: a 0.5B model may show only one strategy, so there is no selection to study.

**5. Does GRPO change the dead-end representation or only the readout?**
- Motivating statements: Bangera and Gupta §1, "We report a single-model, single-task (arithmetic) result and scope claims accordingly."; Appendix B, "Linear probes establish that information is present in activations but not that the model uses it causally."
- Question: is "current node is a dead end" or "branch X already failed" linearly decodable before GRPO, and does decodability change across saved checkpoints, or does only the action distribution move?
- Task: existing checkpoints; probes at the decision token with layer-0 and shuffled-label baselines, a positive control, and one steering test.
- Interesting either way: a flat probe with changed behaviour extends their null to a search task; a rising probe would be the first small-scale evidence that RLVR changes a state representation relevant to search.
- Small-model evidence: their study is inference-only on 1B; this adds no training cost.
- Main risk: nulls from probes are weak evidence without the positive control, and steering in a 0.5B model may be noisy.

**6. What transfers from easy to hard graph search?**
- Motivating statements: Prakash and Buvanesh §7, "exploring optimal weightings or curricula for easy versus hard tasks could further improve convergence."; they describe the transferred skills only informally.
- Question: when easier trees are mixed in, which audited sub-behaviour (legal moves, not stopping, return-target choice) improves first on the hard trees, and is it the one the easy trees exercise?
- Task: a difficulty grid over fork count and depth, mirroring their degree and path-length grid.
- Interesting either way: identifies the transferred "skill" concretely or shows the gain is again finishing.
- Small-model evidence: same model family and task type at 1.5B, but their runs used 4 H100s for up to 24 hours.
- Main risk: compute; the effect may need more iterations than a few single-GPU hours allow.

Ranking rationale: 1 and 2 reuse existing code, are supported at or near budget, and are interesting under a null; 3 keeps the project's novel core but depends on a non-null baseline; 4 has the strongest named motivation but the weakest evidence of fit; 5 is cheapest but gives the weakest evidence alone and works best as an add-on to 1 to 3; 6 is the most compute-hungry.

### Gaps
- No source shows plain GRPO teaching multi-fork tree search to a 0.5B model within hours; fit for directions 1, 3 and 4 is inferred, not demonstrated.
- I did not find the compute used by Ni et al. or by Yang.
- The ranking is a judgement from the papers' stated limits and compute; it was not tested against the project's own code or run times.
