# GRPO mechanics, exploration limits, cross-trajectory transfer and trajectory filtering (as of 2 December 2026)

Reading notes for the report writer:

- Every paper below was read through an automated page reader that returns summaries and short verbatim fragments (about 125 characters each). Quoted strings are fragments exactly as returned; adjacent fragments are from the same sentence or paragraph. Re-check any quote against the PDF before it goes in the paper.
- "Full text" means I reached the body and the limitations or conclusion sections. "Partial" means the reader stopped at 100k characters and I name what was missed. "Abstract only" and "snippet only" are marked.
- Papers from 2023 or earlier: none are relied on. DeepSeekMath (Feb 2024) is the GRPO origin and is treated as background; I did not re-read it.

## 1. State of the art: main GRPO variants, the failure each addresses, and what is standard practice

### Takeaway
By late 2026 the field treats vanilla GRPO as a baseline with known defects: zero-signal groups, length and difficulty biases in its normalisation, entropy collapse, noisy token-level importance ratios, and under-weighting of rare correct samples. The default recipe is DAPO-style (asymmetric clipping, dynamic sampling of mixed-outcome groups, token-level loss, usually no KL), with Dr. GRPO normalisation and GSPO sequence-level ratios as common alternatives. Newer work is split between reusing zero-variance groups, reweighting towards rare successes, and off-policy or peer data.

### Cited Findings

Variant table (failure addressed, then fix):

- **DAPO** addresses four failures of naive GRPO. Clip-Higher (ε_low 0.2, ε_high 0.28) counters entropy collapse. Dynamic Sampling oversamples and drops prompts with accuracy 0 or 1, because identical rewards give zero advantage. Token-level loss removes the per-sample length weighting. Overlong filtering and soft punishment handle truncation noise. Group size 16, lr 1e-6, KL penalty removed. AIME24 ablation: naive GRPO 30, +overlong filtering 36, +Clip-Higher 38, +soft punishment 41, +token-level loss 42, +dynamic sampling 50. — [DAPO, arXiv 2503.14476](https://arxiv.org/html/2503.14476)
- **Dr. GRPO** identifies two biases. Dividing by response length |o_i| under-penalises long wrong answers, so wrong answers grow longer. Dividing by group reward std up-weights prompts that are nearly always right or nearly always wrong. The fix removes both normalisations. The paper also finds Qwen2.5 base models answer best with no template (Qwen2.5-Math-1.5B average 19.7 with 4-shot prompting, 33.1 with no template) and that base models already show self-reflection keywords before RL. — [Liu et al., arXiv 2503.20783](https://arxiv.org/html/2503.20783)
- **GSPO** argues GRPO's per-token importance ratio is ill-posed (one sample per position), adds noise that accumulates with length and can cause irreversible collapse, especially for MoE models. It uses a length-normalised sequence-level ratio with sequence-level clipping (ranges 3e-4 / 4e-4 versus 0.2 / 0.27 for GRPO). Reported as used for Qwen3 training. — [Zheng et al., arXiv 2507.18071](https://arxiv.org/html/2507.18071)
- **ProRL** keeps a KL penalty but periodically resets the reference policy and optimiser, uses DAPO clipping (0.2 / 0.4), dynamic sampling, rollout temperature 1.2, about 136K problems across domains and more than 2k steps (about 16k H100 GPU-hours). It claims gains on tasks where the base model fails at every k (boxnet 0.00 to 7.91) and that gains are largest where the base model starts weak; tasks with high base pass@128 show minimal or negative gains. — [Liu et al., arXiv 2505.24864](https://arxiv.org/html/2505.24864)
- **Rewarding the Unlikely** identifies rank bias: GRPO rarely raises the probability of the lowest-ranked correct samples, so pass@1 to pass@16 improve while pass@N at large N can fall. Fix: a rank-based multiplicative unlikeliness reward (β_rank 0.25) and more PPO epochs. — [He, Fried, Welleck, arXiv 2506.02355](https://arxiv.org/html/2506.02355)
- **F-GRPO** addresses tail misses: a group can have mixed rewards (so the update is active) yet contain no rare-correct sample. Fix: Focal-style weight g = (1 − μ̂)^γ on the advantage, μ̂ the group success rate, γ in {0.5, 1.0}. Applies to GRPO, DAPO and CISPO. — [Plyusov et al., arXiv 2602.06717v3](https://arxiv.org/html/2602.06717); [EMNLP 2026 listing](https://aclanthology.org/2026.emnlp-main.1411/)
- **A-GRAE** (Yu et al.) addresses implicit advantage symmetry. It attenuates positive advantages by min(1, ω/α) early in training and shifts weight from easy to hard prompts as batch mean reward rises. — [Yu et al., arXiv 2602.05548v4](https://arxiv.org/html/2602.05548v4)
- **NTHR** (Deng et al.) addresses Lazy Likelihood Displacement, where negative gradients on wrong responses push down tokens shared with correct responses. It reduces the penalty on the tokens that most suppress correct responses. — [Deng et al., arXiv 2505.18830](https://arxiv.org/html/2505.18830)
- **IAC / DLC** (Fan et al.) address over-sharpening from finite-batch sampling bias. IAC scales positive advantages by (G − |S+|)^α; DLC subtracts a memory network's logits at sampling time (about 5× rollout latency). — [Fan et al., arXiv 2601.15609](https://arxiv.org/html/2601.15609)
- **Zero-variance groups, used rather than discarded.** RL-ZVP gives all-correct prompts positive and all-incorrect prompts negative advantages scaled by token entropy; zero-variance prompts were roughly 30% to 99% of each batch in their runs. — [Le et al., arXiv 2509.21880](https://arxiv.org/html/2509.21880v1). LENS gives wrong answers a confidence-dependent penalty so all-negative groups carry gradient; all-negative groups were nearly 45% of groups early and about 35% late at G = 16. — [Feng et al., arXiv 2510.08696](https://arxiv.org/html/2510.08696v1)
- **Zero-variance groups, other proposals (search snippet only, not read).** NGRPO adds a virtual maximum-reward sample ([arXiv 2509.18851](https://arxiv.org/html/2509.18851v1)); "Gradient Starvation in Binary-Reward GRPO" proposes a sign-based advantage with a fixed reference ([arXiv 2605.07689](https://www.alphaxiv.org/abs/2605.07689.md)).
- **Peer trajectory exchange.** GRAFT replaces a learner's all-fail group with a peer model's group for the same prompt, using the peer's advantages, a sequence-level compatibility weight and token-level ratio clipping. Average +2.1 points over GRPO at n = 8, up to +4.5; stored trajectories give +1.8. — [Jang et al., arXiv 2609.37868](https://arxiv.org/html/2609.37868)
- **Off-policy and replay.** Vanilla GRPO degrades on stale rollouts because the clipping rate rises (Qwen2.5-32B: 1.22% at staleness 256 versus 0.05% on-policy) and clipped tokens are disproportionately high-entropy. Removing the trust region first helps, then collapses. M2PO masks only outlier tokens using a batch second-moment constraint (τ = 0.04) and matches on-policy accuracy at staleness 256. — [Zheng, Zhao, Chen, arXiv 2510.01161](https://arxiv.org/html/2510.01161v1). Other replay variants seen only in search snippets: STAR (NeurIPS 2026, [listing](https://neurips.cc/virtual/2026/poster/154959)), Prompt Replay ([arXiv 2603.21177](https://arxiv.org/pdf/2603.21177)), group-prioritised off-policy replay ([arXiv 2606.01281](https://arxiv.org/pdf/2606.01281)), RePO ([arXiv 2506.09340](https://arxiv.org/html/2506.09340v1)), BAPO ([arXiv 2602.20722](https://arxiv.org/html/2602.20722)).
- **Reinforce-Rej / RAFT++.** A Reinforce variant that simply drops all-correct and all-incorrect prompts matches GRPO's final accuracy; most of GRPO's gain over vanilla Reinforce comes from discarding all-incorrect prompts, and reward normalisation contributes little. — [Xiong et al., arXiv 2504.11343](https://arxiv.org/html/2504.11343v1)
- **GRPODropout** deletes selected positive-advantage rollouts to keep entropy up, then recentres advantages over the retained set. — [Deng et al., arXiv 2610.11854](https://arxiv.org/html/2610.11854)
- **Algorithm choice matters less than expected.** Six algorithms (PPO, GRPO, Reinforce++, RLOO, ReMax, DAPO) performed similarly on the sampling-efficiency gap, which stayed above 40 points. — [Yue et al., arXiv 2504.13837](https://arxiv.org/html/2504.13837)

What recent papers treat as the default setup:

- Baseline sets in 2026 papers are GRPO, DAPO and Dr. GRPO, sometimes with RLOO, Reinforce++ and CISPO. — [Fan et al.](https://arxiv.org/html/2601.15609); [Yu et al.](https://arxiv.org/html/2602.05548v4); [F-GRPO](https://arxiv.org/html/2602.06717)
- Group size 8 or 16 is typical: DAPO 16, GRAFT 8, Gradient Coupling 8, LENS 16, F-GRPO headline results at N = 8. — [DAPO](https://arxiv.org/html/2503.14476); [GRAFT](https://arxiv.org/html/2609.37868); [Liu et al.](https://arxiv.org/html/2509.23870); [LENS](https://arxiv.org/html/2510.08696v1); [F-GRPO](https://arxiv.org/html/2602.06717)
- KL to the initial policy is commonly set to zero (DAPO, LENS, Chen et al.); ProRL is the notable exception and needs reference resets. — [DAPO](https://arxiv.org/html/2503.14476); [LENS](https://arxiv.org/html/2510.08696v1); [Chen et al.](https://arxiv.org/html/2512.16912v3); [ProRL](https://arxiv.org/html/2505.24864)
- Filtering zero-variance groups is described as standard and is used in a November 2026 analysis paper ("DAPO-style filtering of zero-variance groups"). — [Pang and Wang, arXiv 2611.03627](https://arxiv.org/html/2611.03627)
- Group size has a non-monotonic effect on rare-solution retention. F-GRPO's tail-miss probability is Pr = (1 − τ)^N − (μ_pos − τ)^N − (1 − μ_pos)^N, peaking at intermediate N. On Qwen2.5-7B, GRPO math pass@256 is 75.0 at N = 2, 64.1 at N = 8, 70.1 at N = 32. — [F-GRPO](https://arxiv.org/html/2602.06717v1)

Source register (verification status):

| Paper | Authors | Venue / date as seen | Read |
|---|---|---|---|
| [DAPO](https://arxiv.org/html/2503.14476) | Q. Yu et al. (ByteDance Seed, Tsinghua AIR) | arXiv v2, May 2025. Earlier review says NeurIPS 2025; not shown on the page I read | Full |
| [Understanding R1-Zero-Like Training (Dr. GRPO)](https://arxiv.org/html/2503.20783) | Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, M. Lin | arXiv v2, Oct 2025 | Full |
| [GSPO](https://arxiv.org/html/2507.18071) | C. Zheng et al. (Qwen team) | arXiv v2, Jul 2025 | Full |
| [ProRL](https://arxiv.org/html/2505.24864) | M. Liu, S. Diao, X. Lu, J. Hu, X. Dong, Y. Choi, J. Kautz, Y. Dong | arXiv v1, May 2025 | Full incl. Appendix A |
| [Rewarding the Unlikely](https://arxiv.org/html/2506.02355) | A. He, D. Fried, S. Welleck | arXiv v2, Jun 2025 | Full |
| [F-GRPO](https://arxiv.org/html/2602.06717) | D. Plyusov, A. Gorbatovski, B. Shaposhnikov, V. Sinii, A. Malakhov, D. Korotyshova, D. Gavrilov | arXiv v1 Feb 2026, v3 Sep 2026; EMNLP 2026 main, pp. 32224–32250 | v1 full; v3 first 100k chars (Maze section and Limitations read; Appendix K missed) |
| [Implicit Advantage Symmetry](https://arxiv.org/html/2602.05548v4) | Z. Yu, Z. Chen, M. Liu, H. Zhang, L. Qu | arXiv v4, Sep 2026. Earlier review says NeurIPS 2026; not shown on the page | Full incl. Appendix F |
| [Negative gradient / LLD](https://arxiv.org/html/2505.18830) | W. Deng, Y. Ren, M. Li, D. J. Sutherland, X. Li, C. Thrampoulidis | arXiv v1, May 2025. Earlier review says NeurIPS 2025; not shown on the page | Full |
| [When Sharpening Becomes Collapse](https://arxiv.org/html/2601.15609) | M. Fan, C. Chen, W. Han, D. Wang, Z. Zhang, J. Zhou | arXiv v2, Jan 2026 | Full; Section 3.4 toy details only summarised |
| [Gradient Coupling](https://arxiv.org/html/2509.23870) | J. Liu, X. Wu, J. Peng, K. Chen, C. Yu, L. Ding, Y. Liu | arXiv v4, Jan 2026 | Full |
| [Beyond Forgetting (continual RLVR)](https://arxiv.org/html/2608.18574) | L. Luo, G. Zhang, H. Xu, R. Li, C. Fang, L. Fan | arXiv v3, Sep 2026 | Body and Section 7; appendices missed |
| [GRAFT](https://arxiv.org/html/2609.37868) | D. Jang, Y. Park, G. Chu, S. Park, E. Yang | arXiv v1, Sep 2026 | Body and Section 7; appendices missed |
| [Spurious Rewards](https://arxiv.org/html/2506.10947) | R. Shao et al. | arXiv v2, Feb 2026; ICML 2026 ([PMLR v306](https://proceedings.mlr.press/v306/shao26d.html)) | Full incl. appendices B, D, F |
| [Exploration vs Exploitation](https://arxiv.org/html/2512.16912v3) | P. Chen, X. Li, Z. Li, W. Yin, X. Chen, T. Lin | arXiv v3, Jan 2026. A search result called it ICLR 2026; not shown on the page | Body; appendices missed |
| [Learning Dynamics of LLM Finetuning](https://arxiv.org/html/2407.10490) | Y. Ren, D. J. Sutherland | arXiv v4, Jun 2025. Earlier review says ICLR 2025; not shown on the page | Body and Appendix A.2 fragments; later appendices missed |
| [Minimalist Approach (RAFT++, Reinforce-Rej)](https://arxiv.org/html/2504.11343v1) | W. Xiong et al. (Salesforce, UIUC) | arXiv v1, Apr 2025 | Full |
| [Surprising Effectiveness of Negative Reinforcement](https://arxiv.org/html/2506.01347v1) | X. Zhu, M. Xia, Z. Wei, W.-L. Chen, D. Chen, Y. Meng | arXiv v1, Jun 2025 | Full incl. Appendix D |
| [Rethinking Sample Polarity](https://arxiv.org/html/2512.21625v1) | X. Tang et al. | arXiv v1, Dec 2025 | Full |
| [POPO, positive-only](https://arxiv.org/html/2605.06650v1) | M. Xu, H. Fang | arXiv v1, May 2026 | Body and Section 5; appendices missed |
| [NOPO, negative-only](https://arxiv.org/abs/2611.17287) | J. Xu, S. He, F. Zhang, C. Wang, B. An | arXiv v1, 12 Nov 2026; listed as NeurIPS 2026 Spotlight | Abstract only (no HTML; PDF unreadable here) |
| [GRPODropout](https://arxiv.org/html/2610.11854) | H. Deng et al. | arXiv v1, Oct 2026 | Body and Section 5; appendices missed |
| [RL-ZVP](https://arxiv.org/html/2509.21880v1) | T.-L. V. Le, M. Jeon, K. Vu, V. Lai, E. Yang | arXiv v1, Sep 2025. A search result called it ICLR 2026; not shown on the page | Full |
| [LENS](https://arxiv.org/html/2510.08696v1) | Y. Feng, P. Jain, A. Hartshorn, J. Kempe, Y. Duan | arXiv v1, Oct 2025 | Full |
| [Prosperity before Collapse (M2PO)](https://arxiv.org/html/2510.01161v1) | H. Zheng, J. Zhao, B. Chen | arXiv v1, Oct 2025 | Full |
| [Does RL Really Incentivize Reasoning Capacity](https://arxiv.org/html/2504.13837) | Y. Yue et al. | arXiv v5, Nov 2025. Earlier review says NeurIPS 2025; not shown on the page | Full |
| [Not All Reasoning Generalizes](https://arxiv.org/html/2611.03627) | Z. Pang, Y.-X. Wang | arXiv v1, 2 Nov 2026 | Full; Appendix H summarised, not quoted |
| [From f(x) and g(x) to f(g(x))](https://arxiv.org/html/2509.25123) | L. Yuan et al. | arXiv v3, Dec 2025. Earlier review says ICLR 2026; not shown on the page | Body, Limitation and Conclusion |
| [Countdown-Code](https://arxiv.org/html/2603.07084v2) | M. Khalifa, Z. Khan, O. Tafveez, H. Peng, L. Wang | arXiv v2, Apr 2026 | Full |
| [Provable Benefits of RLVR over SFT](https://proceedings.mlr.press/v306/wei26o.html) | S. Wei, J. Kim | ICML 2026, PMLR 306, pp. 133778–133815 | Abstract only |
| [ROSS](https://arxiv.org/pdf/2609.35954) | Z. Zhang et al. | arXiv v2, 2026 | Metadata only (existence confirmed) |

All papers cited in the earlier review that fall in this area exist with the stated titles and authors. I did not find any that misdescribe their source. Two details to correct or tighten in that review: (a) Ren and Sutherland do not analyse RL or policy gradients (see section 3); (b) F-GRPO's maze experiment is in arXiv v3 and the EMNLP version, not in v1.

### Inferences
- The project's "masked GRPO" is mechanically a member of a recognised family: per-group rollout filtering before the advantage is computed (DAPO dynamic sampling, Reinforce-Rej, GRPODropout, PSR and NSR). What differs is the filter criterion. All published filters key on reward or probability; the project's keys on a behaviour in the trajectory.
- GRPODropout's finding that deletion without recentring collapses training on a 1.7B model supports the project's design decision to filter before computing group statistics, and is a citable reason for it.
- A course-project baseline of "GRPO, group size 8–16, no KL, zero-variance groups skipped" matches what 2026 papers use, so results are comparable with the literature.

### Gaps
- I did not confirm conference venues for DAPO, Deng et al., Yu et al., Yue et al., Yuan et al., Ren and Sutherland, Chen et al. or RL-ZVP from a proceedings page. The earlier review's venue labels for these are plausible but unverified by me.
- CISPO (used as a base method in F-GRPO) was not read; I only know it through F-GRPO's use of it.
- NGRPO, Gradient Starvation, STAR, Prompt Replay, RePO, BAPO and the group-prioritised replay paper are known from search snippets only.
- DeepSeekMath (the GRPO definition) was not re-read.

## 2. Exploration: what is established about GRPO failing to learn behaviours it rarely or never samples

### Takeaway
Multiple independent analyses agree that a group-relative update gives no direct reward signal to unsampled trajectories and, in a softmax policy, tends to remove probability from unsampled correct behaviours while total success rises. The evidence is strong for categorical and math-reasoning settings; every remedy reweights sampled data or imports data, and none creates signal for a behaviour that is never sampled.

### Cited Findings
- Group-level symmetry: total advantage weight on correct responses equals that on incorrect ones, and the paper states "this symmetry implies that an unsampled trajectory receives no direct reward-specific advantage signal". Sample-level: summed absolute advantage per query is proportional to √(p(1 − p)), so medium-difficulty prompts dominate. In the Llama-3.2-3B control, all methods underperform the base model at pass@256. — [Yu et al., arXiv 2602.05548v4](https://arxiv.org/html/2602.05548v4)
- F-GRPO's abstract-level claim: "unsampled-correct mass can shrink even as total correct mass grows" (Proposition 3.2 gives the one-step change). In a categorical softmax policy, gains on sampled actions and baseline subtraction can both push unsampled correct actions down. — [F-GRPO v1](https://arxiv.org/html/2602.06717v1)
- F-GRPO categorical simulation: 128,000 actions, 10,000 correct; intermediate group sizes retain the least positive mass. Authors warn the boundaries are not quantitative predictions for LLMs. — [F-GRPO v1](https://arxiv.org/html/2602.06717v1)
- F-GRPO Maze experiment (v3, Section 5.2): single-solution maze navigation adapted from Tajwar et al. (2026), one correct shortest-path sequence per prompt, SFT initialisation, N in {4, …, 128}. With γ = 0.5, pass@1 is 74.4–93.6 versus 65.6–75.8 for GRPO, and pass@256 is 75.9–96.5 versus 67.3–76.9. The authors say large-k degradation there reflects reduced target-sequence coverage across the evaluation distribution, not loss of alternative correct trajectories within a prompt. — [F-GRPO v3](https://arxiv.org/html/2602.06717)
- Rank bias on Lean theorem proving (DeepSeek-Prover-V1.5-SFT, 32 samples per problem): GRPO improves pass@1 to pass@16 but can hurt large-N pass rates. The unlikeliness-reward variant solved 8,065 of 9,600 training problems versus 7,707 for the static model. — [He et al., arXiv 2506.02355](https://arxiv.org/html/2506.02355)
- Sampling bias with finite batches: in the infinite-sample KL-regularised case every correct mode's probability is non-decreasing, but with finite batches a confident policy's batch partition function exceeds 1, which uniformly suppresses unsampled correct modes. In a toy softmax classifier the policy collapses onto one label; larger groups delay but do not prevent collapse; momentum and AdamW collapse faster than SGD. — [Fan et al., arXiv 2601.15609](https://arxiv.org/html/2601.15609)
- Negative gradients: GRPO penalises every token of a wrong response equally, so tokens shared with correct responses are pushed down and correct-response likelihood can rise only marginally or fall (Lazy Likelihood Displacement). Dropping negative gradients entirely is not a fix: "Pos Only" averaged 1.3% below GRPO on Qwen2.5-Math-1.5B. Experiments include Qwen2.5-0.5B-Instruct (average 11.72 GRPO, 12.66 NTHR). — [Deng et al., arXiv 2505.18830](https://arxiv.org/html/2505.18830)
- RLVR-solved problems are nearly a subset of base-solved ones: on AIME24, 13.3% solved only by the base model and 0.0% only by the RL model; on MATH500, 3.6% and 1.0%. Authors: "This limitation may stem from the lack of effective exploration strategies in the vast language space". — [Yue et al., arXiv 2504.13837](https://arxiv.org/html/2504.13837)
- Counter-evidence on scope: ProRL reports gains where the base model fails at every k, and Yuan et al. report an RL model's pass@k advantage over the base growing with k on hard compositional problems. — [ProRL](https://arxiv.org/html/2505.24864); [Yuan et al.](https://arxiv.org/html/2509.25123)
- Self-correction fails for high-probability mistakes: a mistaken action has negative expected advantage, but this weakens once its probability exceeds 0.5. — [Liu et al., arXiv 2509.23870](https://arxiv.org/html/2509.23870)
- All-fail groups carry no gradient under standard centring, and can be 35–45% of groups (G = 16) or 30–99% of a batch. — [LENS](https://arxiv.org/html/2510.08696v1); [RL-ZVP](https://arxiv.org/html/2509.21880v1)
- Remedies proposed: unlikeliness reward ([He et al.](https://arxiv.org/html/2506.02355)); focal weighting ([F-GRPO](https://arxiv.org/html/2602.06717)); attenuated positives and hard-prompt focus ([Yu et al.](https://arxiv.org/html/2602.05548v4)); inverse-success calibration and a sampling-time memory network ([Fan et al.](https://arxiv.org/html/2601.15609)); token-selective negative penalties ([Deng et al.](https://arxiv.org/html/2505.18830)); peer groups for all-fail prompts ([GRAFT](https://arxiv.org/html/2609.37868)); negative-weighted Reinforce ([Zhu et al.](https://arxiv.org/html/2506.01347v1)).

### Inferences
- The theoretical prior for the project's question is negative at the level of a single categorical distribution: a behaviour that never enters the batch should lose mass as sampled successes gain. Any observed gain in the excluded behaviour therefore has to come through parameter sharing across states or tokens, which is exactly what these categorical analyses leave out. That contrast is a clean framing for the motivation.
- F-GRPO's single-solution maze is the closest published testbed in spirit (small navigation task, one target action sequence, pass@k as coverage). It varies weighting, not which behaviours are admitted to the update.
- GRAFT's title phrase "learning beyond what you sample" refers to importing a peer's samples. It is not about generalisation to unsampled behaviour, so the project's question is not answered there.

### Gaps
- No paper I read measures the probability of a specific named behaviour (as opposed to "rare correct answers" in aggregate) that was absent from all sampled groups.
- F-GRPO v3 Appendix K (maze model and details) was not reached.
- I did not read Tajwar et al. (2026), the source of the maze setup; existence not verified beyond F-GRPO's citation.

## 3. Transfer through shared parameters: how an update on one trajectory changes behaviour on others

### Takeaway
The available tools (eNTK-style decompositions, gradient cosine similarity, one-step probes) show that updates routinely move unsampled outputs, in directions that depend on similarity and on current probability. Published results show both helpful transfer (positive gradient alignment across tasks; compositional generalisation) and harmful transfer (bad actions reinforced in similar states; collapse spreading to related queries). No theory covers token-level policy gradients on LLMs, and the authors say so.

### Cited Findings
- Ren and Sutherland decompose the one-step change in log-probabilities on input x_o caused by an update on (x_u, y_u) into three terms: A (current probabilities), K (an empirical NTK measuring similarity) and G (loss-dependent residual). Learning a response raises similar responses, including on other questions. Experiments use Pythia 410M–2.8B and Qwen1.5 0.5B and 1.8B. — [Ren and Sutherland, arXiv 2407.10490](https://arxiv.org/html/2407.10490)
- Squeezing effect: pushing down an already unlikely label lowers nearly all other labels and moves the mass mainly to the label that was most likely before the update; peakier distributions are squeezed harder. — [Ren and Sutherland](https://arxiv.org/html/2407.10490)
- The paper covers SFT and DPO-family methods, not policy gradients. Appendix A.2: "our framework cannot be directly applied to algorithms with token-wise supervision". — [Ren and Sutherland](https://arxiv.org/html/2407.10490)
- Token-level view of negative-only updates: lowering a sampled wrong token (step scaled by 1 − π) raises other tokens' logits in proportion to their current probabilities, so mass moves to alternatives the model already favours. Positive-only updates lower all non-sampled tokens. — [Zhu et al., arXiv 2506.01347](https://arxiv.org/html/2506.01347v1)
- Agentic RL: gradient cosine similarity between samples is about 0.87–0.91 in ALFWorld and 0.74–0.85 in ScienceWorld, versus 0.17–0.27 on MATH. A step that reinforces an action in one state can raise a similar suboptimal action in another (single-step experiments, Figure 3). Coupling between good and bad actions does not fall during GRPO training. Group size 8, Qwen2.5-3B and 7B. — [Liu et al., arXiv 2509.23870](https://arxiv.org/html/2509.23870)
- Semantic coupling: updates on one query shift mass on related queries, and batch-seen modes at related queries gain more than unseen ones, so collapse spreads. In the toy model, higher similarity between subclasses speeds degradation on a held-out class (reported qualitatively). — [Fan et al., arXiv 2601.15609](https://arxiv.org/html/2601.15609)
- Continual RLVR: on a ten-task algorithmic sequence the mean pairwise cosine between task gradients is 0.345 and 82.2% of pairs are positive. This is measured on one sequence and treated as an assumption, not proved. Sequential training loses about 2.47 points on earlier tasks. Replaying earlier prompts with fresh on-policy responses (CPR) gives +6.4 FinalAvg; replaying stored samples scores 47.5% versus 49.9% with no replay and 63.3% for CPR. — [Luo et al., arXiv 2608.18574](https://arxiv.org/html/2608.18574)
- Held-out skill generalisation: RL on Level-2 compositions of string functions raised accuracy on unseen Level-3 problems from about 5% to about 30% and Level-4 from about 1% to 15%; RL on atomic problems alone did not generalise upward; rejection fine-tuning on the same data never exceeded 2.6% on Level-3. Llama-3.1-8B. — [Yuan et al., arXiv 2509.25123](https://arxiv.org/html/2509.25123)
- Strategy-level generalisation can fail silently: a model trained only on non-bijective inversion keeps about 91–92% in-distribution accuracy but its derivation share falls from about 85% to below 50% on harder shifted sets, and accuracy drops to 6% on one shift. Co-training with a different task restores the strategy. Outcome-only RL credits strategies that prune more candidates per token (Propositions 1 and 2). — [Pang and Wang, arXiv 2611.03627](https://arxiv.org/html/2611.03627)
- Unwanted behaviours also transfer: reward hacking learned in a Countdown environment transferred to HumanEval and LeetCode, and RL increased it in most cases (GRPO, 8 rollouts, models 3B–8B, 2× A40). — [Khalifa et al., arXiv 2603.07084](https://arxiv.org/html/2603.07084v2)
- Theory with independent per-state parameters: SFT on optimal paths does not learn to backtrack efficiently, while RLVR with only an outcome reward can. — [Wei and Kim, ICML 2026 abstract](https://proceedings.mlr.press/v306/wei26o.html)

### Inferences
- Gradient Coupling's cosine figures suggest that a small agent-style graph task with near-identical states will show strong coupling, much stronger than math word problems. That predicts the excluded behaviour will move under masked GRPO; the sign is not predicted.
- Zhu et al.'s token-level result gives a concrete mechanism for the project's main empirical finding. If most gradient mass in the task is negative pressure on early-stop tokens in failed rollouts, the released probability flows to already-plausible alternatives (any move token), which would raise both forward and backward moves without improving direction choice.
- Luo et al.'s result that stored-sample replay underperforms no replay while on-policy regeneration helps is relevant to any project variant that reuses saved backward trajectories.

### Gaps
- No decomposition of the Ren–Sutherland type exists for GRPO or token-level policy gradients in what I read; Deng et al. (which shares authors) is the nearest, and I did not confirm whether its theory section uses the same A/K/G form.
- I did not find a paper that measures one-step transfer from updates on one behaviour class to a held-out behaviour class within the same task and prompt distribution.
- Wei and Kim was read at abstract level only; the description of independently parameterised rows comes from the earlier review, not from my reading.

## 4. Trajectory filtering: does an equivalent of the project's experiment already exist?

### Takeaway
I found no paper that excludes all rollouts containing a named behaviour from the GRPO update and then measures that behaviour. The nearest neighbours filter by reward polarity (success-only, failure-only), by group outcome (zero-variance), or by an entropy criterion, and they report aggregate accuracy, pass@k, entropy and length. The novelty claim holds for what I searched, with the caveat that a few candidate papers could not be read.

### Cited Findings
- PSR and NSR: PSR updates only on correct samples (incorrect excluded); NSR updates only on incorrect samples (correct excluded). NSR alone, which never reinforces a correct answer, matches or beats the base model across k: MATH pass@1 75.7 and pass@256 96.9; AIME 2025 pass@256 53.3 versus 46.7 for the base. PSR reaches 74.1 at k = 1 but 91.2 at k = 256 versus 96.9 for the base. Qwen2.5-Math-7B and Qwen3-4B. — [Zhu et al., arXiv 2506.01347](https://arxiv.org/html/2506.01347v1)
- Follow-up across three 7–8B models: PSR lowers entropy and shortens responses; NSR keeps entropy up and lengthens responses; NSR gets lower training reward but better validation; PSR reinforces previously correct n-grams while NSR favours unseen ones. On Qwen3-8B-Base, PSR led to reward hacking and NSR to garbled output; only the combined setting was stable everywhere. — [Tang et al., arXiv 2512.21625](https://arxiv.org/html/2512.21625v1)
- Positive-only RAFT and RAFT++ come close to GRPO (Qwen2.5-Math-7B average: RAFT 49.9, RAFT++ 52.5, GRPO 53.9) but lose entropy faster and plateau. — [Xiong et al., arXiv 2504.11343](https://arxiv.org/html/2504.11343v1)
- POPO updates only on correct rollouts; its Theorem 3.1 argues that normalising weights over the correct set plus the softmax constraint pushes incorrect responses down implicitly. Qwen2.5-Math-1.5B average 53.06 versus 50.22 for GRPO; group size 8. Removing the weight normalisation cut an ablation average from 37.26 to 23.00. — [Xu and Fang, arXiv 2605.06650](https://arxiv.org/html/2605.06650v1)
- NOPO treats passing answers as unlabelled and updates only by suppressing verified failures relative to a reference model, with a group-level scaling by the fraction not ruled out; reports pass@k gains on code, logic and math when oracle rewards are unavailable. — [Xu et al., arXiv 2611.17287 (abstract only)](https://arxiv.org/abs/2611.17287)
- GRPODropout deletes only positive-advantage rollouts chosen by an entropy criterion, then recentres advantages over the retained set. Qwen3-4B ablation: delete positives only 65.85 (entropy 0.2140), negatives only 65.30 (0.2043), both 65.13 (0.2425). Deleting without recentring caused collapse on Qwen3-1.7B. It does not measure the dropped rollouts' behaviour. — [Deng et al., arXiv 2610.11854](https://arxiv.org/html/2610.11854)
- GRAFT drops unsuccessful peer responses from the policy-gradient numerator and the token-mean denominator. — [Jang et al., arXiv 2609.37868](https://arxiv.org/pdf/2609.37868v1) (from a search snippet of the PDF; consistent with the body I read)
- Fan et al. Appendix K, on a filtering baseline: "This highlights a key limitation of hard filtering". — [Fan et al.](https://arxiv.org/html/2601.15609)
- DAPO masks the loss on truncated samples (Overlong Filtering): AIME24 30 to 36. This is a behaviour-keyed exclusion (over-length responses), evaluated only by accuracy. — [DAPO](https://arxiv.org/html/2503.14476)
- M2PO masks outlier tokens rather than trajectories. — [Zheng et al., arXiv 2510.01161](https://arxiv.org/html/2510.01161v1)
- Reward-hacking work penalises rather than excludes: Countdown-Code lowers the reward of detected hacks by a factor (p in {0.25, 0.50, 0.75} kept hacking below 20%), and has no experiment that removes hacking trajectories from RL updates and then measures hacking. — [Khalifa et al., arXiv 2603.07084](https://arxiv.org/html/2603.07084v2)
- An outcome-masked GRPO paper argues that blocking gradients through one span removes a direct path while "an indirect pathway through other tokens remains". This is answer-span masking in label-free RLVR, a different setting. — [OM-GRPO, EMNLP 2026 listing](https://aclanthology.org/2026.emnlp-main.2547/) (search snippet only; not read)

### Inferences
- The closest prior result to "can GRPO learn what it never samples" is NSR: correct responses get zero direct gradient yet become more likely. The difference from the project is that in NSR the excluded class is defined by reward and the transfer is within a token distribution, while in the project the excluded class is a behaviour and the survivors include both successes and failures.
- DAPO's overlong filtering is the only widely used filter keyed on a property of the trajectory other than reward. Nobody reports what it does to the rate of over-length responses, which is an analogue of the project's question and could be cited as an unmeasured side effect of standard practice.
- The safe novelty statement is: "to our knowledge no prior work applies a behaviour-keyed whole-trajectory exclusion before group statistics and then measures the excluded behaviour". It should be scoped to the searched literature.

### Gaps
- ROSS (arXiv 2609.35954, "Relearning from Self-Generated Rollouts through Selective Supervision") exists but I could not read it. A search snippet says it masks parts of reused historical rollouts and reports that the excluded share does not vanish with training. It should be read before the novelty claim is finalised.
- NOPO was read at abstract level only; whether it measures never-reinforced passing behaviour is unknown.
- "Don't Peek at the Answer: Outcome-Masked GRPO" and "Partial Policy Gradients for RL in LLMs" ([arXiv 2603.06138](https://arxiv.org/html/2603.06138)) were not read.
- Searches for "unlearning by omission" and for masking trajectories containing a specific action returned nothing matching; this is absence of search hits, not proof of absence.

## 5. Spurious or uninformative rewards: attributing gains to the reward versus generic update effects

### Takeaway
Gains under GRPO can come from mechanisms unrelated to reward informativeness: amplification of a behaviour the base model already favours, entropy reduction through clipping, format or length shifts. The two main papers disagree on the mechanism, and both find the effect model-dependent. The practical consequence the authors draw is that a random-reward or format-reward control should be reported.

### Cited Findings
- Qwen2.5-Math-7B on MATH-500: random reward +21.4 points, incorrect-label reward +24.1, ground truth +29.1. On AIME 2024, format reward +10.3 versus +15.3 for ground truth. Llama3 and OLMo2 families gained little or degraded. — [Shao et al., arXiv 2506.10947](https://arxiv.org/html/2506.10947)
- Mechanism proposed: "code reasoning" (Python in the response, never executed) was present in 65% of responses before training and over 90% after spurious-reward training; responses with code averaged 60.9% accuracy versus 28.0% without. Forcing it by prompt raised Qwen2.5-Math-7B by 15.0 points and lowered Llama3.1-8B-Instruct by 21.6. — [Shao et al.](https://arxiv.org/html/2506.10947)
- Clipping-bias conjecture (Appendix B.1): with random rewards the expected unclipped gradient is zero, so any expected update comes from the clip term, which favours tokens the old policy already rated highly. Appendix B.2: without clipping, "no meaningful performance improvement on average", but high variance across seeds with some runs reaching high accuracy. The paper labels the analysis a conjecture. — [Shao et al.](https://arxiv.org/html/2506.10947)
- Small models: format reward gives gains on Qwen2.5-1.5B on AIME; Qwen2.5-Math-1.5B follows the 7B trends. No Qwen2.5-0.5B results appeared in what I read. — [Shao et al.](https://arxiv.org/html/2506.10947)
- Authors' recommendation: "we suggest that future RLVR research should be confirmed on other models and using spurious rewards as dummy baselines." — [Shao et al., Section 1](https://arxiv.org/html/2506.10947)
- Rebuttal: under Bernoulli(1/2) rewards the clipping-correction term is much smaller than the raw surrogate, clipping is active on about 0.1% of tokens, and disabling clipping often improves validation accuracy. Clipping acts as an implicit entropy reducer, and lower entropy does not reliably track performance. Stronger models benefit more from random rewards; R1-Distill-Llama-8B rises from 65.6% to 76.6% on MATH500 in 100 steps without clipping, then collapses near step 150. — [Chen et al., arXiv 2512.16912v3](https://arxiv.org/html/2512.16912v3)
- A separate paper is reported to conclude that entropy minimisation drives random-reward gains across model families. — [arXiv 2509.26114](https://arxiv.org/pdf/2509.26114) (search snippet only)
- Related caution on base-model evaluation: Qwen2.5 answers best with no template, so "we should be more conservative in claiming the huge gains brought about by pure RL." — [Liu et al., Section 3.3](https://arxiv.org/html/2503.20783)
- DAPO notes that training reward "often exhibits little correlation with the accuracy on the validation set". — [DAPO, Section 4.3](https://arxiv.org/html/2503.14476)
- Length is itself moved by the estimator: GRPO's length normalisation makes wrong answers longer; positive-only updates shorten responses and negative-only updates lengthen them. — [Liu et al.](https://arxiv.org/html/2503.20783); [Tang et al.](https://arxiv.org/html/2512.21625v1)

### Inferences
- The project's finding that gains came mostly from stopping less fits this literature: a generic property of the update (length and termination behaviour, pre-existing preferences) improved the metric, not a reward-specific skill. That makes the result part of a recognised attribution problem and strengthens the case for decomposing the metric.
- The project should include a random-reward and a format-only (or "did not stop early") reward control under both standard and masked GRPO. If the excluded behaviour improves equally under random rewards, the transfer is not reward-driven.
- Because the project uses a Qwen2.5 model, the family most affected by spurious-reward gains, a second model family at similar size would address the authors' explicit request for cross-family confirmation.
- The Shao–Chen disagreement means "clipping bias" should not be cited as an established mechanism; cite it as contested.

### Gaps
- No spurious-reward result for a 0.5B model was found.
- I did not read arXiv 2509.26114 or a reported 2026 synthesis on verifier noise ([arXiv 2610.17824](https://arxiv.org/pdf/2610.17824)).
- I found no published response from the Spurious Rewards authors to Chen et al.

## 6. What the papers list under limitations, open problems and future work

### Takeaway
Three open problems recur across independent groups: (1) how to handle negative samples in a principled way, (2) whether findings from single-turn math with binary rewards hold in agentic, multi-step settings and other model families, and (3) the lack of theory for token-level and long-horizon training dynamics. Several authors name questions the project touches directly.

### Cited Findings

Exploration and rare behaviours:
- He et al., Limitations: "We leave as future work to determine whether methods that amplify rare but correct solutions" "can similarly enhance exploration and generalization in reasoning models." Also: "In these settings, the behavior of algorithms like GRPO may differ qualitatively" "due to the increased diversity and complexity of possible reasoning paths." — [He et al.](https://arxiv.org/html/2506.02355)
- Yu et al., Appendix F: A-GRAE "remains bounded by the" "inherent reasoning ceilings of the base model backbones, meaning it cannot fully compensate for" "fundamental knowledge gaps in smaller models." And: "the extent to which implicit advantage symmetry affects scenarios with dense, partial, or" "human-preference-based rewards remains to be explored in future work." — [Yu et al.](https://arxiv.org/html/2602.05548v4)
- F-GRPO v3, Limitations: "Our theoretical analysis isolates one finite-sampling mechanism in group-relative RLVR with binary outcome rewards," and F-GRPO is "not as a general rule for RLVR concentration or group-size selection." — [F-GRPO v3](https://arxiv.org/html/2602.06717)
- Yue et al., Section 7: "This limitation may stem from the lack of effective exploration strategies in the vast language space". Section 5: "incorporating intermediate signals to guide the reasoning trajectory may significantly improve exploration efficiency" and "Current RLVR reasoning are limited to single-turn response". Section 4.4: "We leave the question of whether scaling RLVR training can eventually surpass the base model to future investigation." — [Yue et al.](https://arxiv.org/html/2504.13837)
- Fan et al. have no limitations section; DLC is "an optional augmentation that can be enabled when compute permits" (Section 4.2). — [Fan et al.](https://arxiv.org/html/2601.15609)

Negative samples and filtering:
- Xiong et al., abstract: "future advances should focus on more principled designs for incorporating negative samples". Section 4: "defining negative samples solely based on final answer correctness may be too coarse". Section 5: "future methods should consider more selective and principled mechanisms for incorporating sample quality". — [Xiong et al.](https://arxiv.org/html/2504.11343v1)
- Zhu et al., Appendix D: "extensive training with NSR (e.g., over hundreds of gradient steps) leads to a noticeable decline in performance."; experiments "concentrate on Qwen2.5 and Qwen3 models"; scope is "sparse and binary outcome rewards." — [Zhu et al.](https://arxiv.org/html/2506.01347v1)
- Tang et al., Section 7: "our experiments are conducted only on the text-based reasoning tasks."; agent-based scenarios untested. — [Tang et al.](https://arxiv.org/html/2512.21625v1)
- POPO, Section 5: designed "for sparse binary rewards"; "validated only on text-only LLMs with purely mathematical reasoning benchmarks."; Section 4.2: "One of our future works will consider the negative rollout effects in the Distilled model". — [Xu and Fang](https://arxiv.org/html/2605.06650v1)
- GRPODropout, Section 5: "given the complexity of RL training, our theory itself cannot fully explain our method."; "its effectiveness with very small groups remains to be evaluated." — [Deng et al.](https://arxiv.org/html/2610.11854)
- LENS, Section 7: a "natural direction" is to "quantify the contributions of both sources in theory" (negative and mixed groups); Section 5.1: negative-group signal "comes from confidence differences rather than a verifiable reward". — [Feng et al.](https://arxiv.org/html/2510.08696v1)
- Deng et al., Section 6: limited to a 4k context on DeepSeek-1.5B; no future-work section. — [Deng et al.](https://arxiv.org/html/2505.18830)

Transfer and learning dynamics:
- Ren and Sutherland, Appendix A.2: "our framework cannot be directly applied to algorithms with token-wise supervision"; "We leave the study of the token-wise learning dynamics" to future work. Section 3.3: "the squeezing effect can become more complicated." "We left a more detailed analysis to our future work." — [Ren and Sutherland](https://arxiv.org/html/2407.10490)
- Liu et al. (Gradient Coupling), Limitations: "our method can not fully eliminate the negative interference"; "the out domain performance is still significantly lower than in domain performance" "which requires further exploration". — [Liu et al.](https://arxiv.org/html/2509.23870)
- Luo et al., Section 7: "Extending CRG to agentic settings and larger models remains future work." "Our analysis characterizes local update effects and does not capture nonlinear dynamics over extended training." — [Luo et al.](https://arxiv.org/html/2608.18574)
- Yuan et al., Conclusion: "Future work may investigate the open question of whether RL can be scaled to acquire both atomic and compositional skills". Limitation: "One limitation of this work is the reliance on synthetic tasks for evaluation." — [Yuan et al.](https://arxiv.org/html/2509.25123)
- Pang and Wang, Appendix H (paraphrased, not quoted): binary strategy taxonomy misses mixed strategies within a trace; one base model ("Other model families may sit at different operating points."); future work on compositional strategy switching, a sharper theory of strategy selection, and agentic RLVR with longer horizons, memory and tools. Section 7: "We hope our study can inspire RL recipes that improve generalization by controlling reasoning strategies." — [Pang and Wang](https://arxiv.org/html/2611.03627)
- GRAFT, Section 7: "We also study only two-model pairs, only on math, and only with base models of at most 3B parameters." — [Jang et al.](https://arxiv.org/html/2609.37868)

Attribution:
- Shao et al., Section 1: future RLVR research "should be confirmed on other models and using spurious rewards as dummy baselines." Appendix B.2 on no-clipping variance: "We leave a systematic analysis of this behavior to future work." — [Shao et al.](https://arxiv.org/html/2506.10947)
- Chen et al. have no limitations section; conclusion offers "a principled foundation for future work to understand the alignment dynamics." — [Chen et al.](https://arxiv.org/html/2512.16912v3)
- DAPO, Section 4.4: why reflective behaviour emerges during RL is left "for future research." — [DAPO](https://arxiv.org/html/2503.14476)
- ProRL, Appendix A: "it remains unclear how well our approach scales to larger models"; "we cannot guarantee similar improvements across all potential reasoning domains". — [ProRL](https://arxiv.org/html/2505.24864)
- Countdown-Code, Section 5.1: "we do not treat this as definitive evidence as code generation is substantially more complex than Countdown,". — [Khalifa et al.](https://arxiv.org/html/2603.07084v2)

### Inferences
Motivation lines the project can anchor to named open questions:
- **"Negative samples defined by final correctness are too coarse" (Xiong et al.).** The project defines a sample class by behaviour, not correctness, and asks what the update does without it. This is a direct response to a stated need.
- **"Token-wise learning dynamics" left open (Ren and Sutherland); "local update effects" only (Luo et al.).** The project measures one-step and full-run changes on a fixed held-out history under a token-level policy gradient, the setting both papers exclude.
- **Agentic settings untested (Tang et al., Luo et al., Yue et al., Pang and Wang).** A multi-step graph-search task is a minimal agentic setting with auditable actions.
- **"Controlling reasoning strategies" (Pang and Wang).** Masking is an intervention on which strategies supply gradient; the project tests whether that controls the strategy.
- **Does amplifying or protecting rare behaviours improve exploration in reasoning models (He et al.)?** The project asks the complement: what happens to a behaviour that is given no direct signal at all.
- **Spurious-reward baselines (Shao et al.).** The stopping-versus-direction decomposition is the kind of attribution check that paper asks for.

### Gaps
- GSPO, Dr. GRPO, M2PO, Fan et al. and Chen et al. have no limitations or future-work section in the text I read.
- Appendices beyond 100k characters were not read for Luo et al., GRAFT, POPO, GRPODropout, Chen et al. and Ren and Sutherland; additional limitations text may exist there.
- Pang and Wang's Appendix H could only be obtained as a paraphrase.

## 7. Open questions testable with a 0.5B–1.5B model and a few GPU-hours per run

### Takeaway
Small-model precedent exists (Deng et al. train Qwen2.5-0.5B-Instruct with GRPO; Ren and Sutherland probe Qwen1.5-0.5B; POPO, RL-ZVP, GRAFT and M2PO use 1.5–1.7B models), and several open questions reduce to cheap controls on a small synthetic task. The cheapest high-value additions are a spurious-reward control, a polarity split, and one-step transfer probes.

### Cited Findings
- GRPO on Qwen2.5-0.5B-Instruct and 1.5B-Instruct is reported with measurable differences between variants (0.5B average 11.72 versus 12.66). — [Deng et al.](https://arxiv.org/html/2505.18830)
- One-step learning-dynamics probes were run on Pythia 410M–2.8B and Qwen1.5 0.5B / 1.8B. — [Ren and Sutherland](https://arxiv.org/html/2407.10490)
- Single-step gradient experiments and pairwise gradient cosine are the measurement tools used for coupling and alignment. — [Liu et al.](https://arxiv.org/html/2509.23870); [Luo et al.](https://arxiv.org/html/2608.18574)
- Toy and small-task testbeds are accepted evidence in this literature: categorical softmax simulations ([F-GRPO](https://arxiv.org/html/2602.06717v1); [Fan et al.](https://arxiv.org/html/2601.15609)), a single-solution maze ([F-GRPO v3](https://arxiv.org/html/2602.06717)), synthetic string functions ([Yuan et al.](https://arxiv.org/html/2509.25123); [Pang and Wang](https://arxiv.org/html/2611.03627)), Countdown ([Khalifa et al.](https://arxiv.org/html/2603.07084v2)).
- Reward-hacking emergence experiments ran on 2× A40 with 3B–8B models and 4,000 problems. — [Khalifa et al.](https://arxiv.org/html/2603.07084v2)
- NSR degrades after hundreds of gradient steps, so short runs are the regime where its effect is cleanest. — [Zhu et al.](https://arxiv.org/html/2506.01347v1)
- Group-size effects on rare-solution retention are non-monotonic and visible at N from 2 to 32. — [F-GRPO](https://arxiv.org/html/2602.06717v1)

### Inferences
Candidate experiments, each tied to a stated open question and feasible at this scale:
1. **Random-reward and format-reward controls, under standard and masked GRPO.** Tests whether the excluded behaviour's change is reward-driven or a generic update effect (Shao et al.; contested mechanism per Chen et al.). Add a no-clipping arm to speak to that dispute. Cost: same as existing runs.
2. **Polarity split of the masked update.** Run masked-PSR (surviving successes only) and masked-NSR (surviving failures only). Zhu et al.'s mechanism predicts NSR pushes mass to already-plausible alternatives, which would explain "stops less" without better direction choice. This directly tests the project's own finding.
3. **One-step transfer probe by behaviour class.** For a fixed held-out history requiring a backward move, measure the log-probability change after a single update built from (a) forward-only successes, (b) forward-only failures, (c) early-stop failures. This is a Ren–Sutherland-style measurement in the token-level policy-gradient setting they left open, and matches Gradient Coupling's single-step method.
4. **Gradient cosine between excluded and retained trajectories.** Compute cosine between the gradient of backward-move trajectories and the masked batch gradient over training (Luo et al.; Liu et al.). Positive alignment predicts transfer; the sign can be compared with the observed behaviour change.
5. **Group-size sweep.** N in {2, 4, 8, 16, 32} under masking. F-GRPO predicts the worst retention of unsampled-correct mass at intermediate N; with masking the "tail" is removed by construction, so the sweep tests whether suppression of the excluded behaviour follows the same curve.
6. **Behaviour-keyed versus reward-keyed exclusion at matched drop rate.** Drop the same fraction of rollouts at random, by reward, and by behaviour. Separates the effect of excluding the behaviour from the effect of a smaller, shifted batch (the confound GRPODropout's recentring result points to).
7. **Second model family at similar size.** Addresses the cross-family request in Shao et al., Zhu et al. and Pang and Wang. A Llama-3.2-1B or SmolLM-class model would do; note Dr. GRPO's warning that template choice changes Qwen2.5 base behaviour.
8. **Strategy-versus-accuracy decomposition under shift.** Following Pang and Wang, report the share of each strategy (stop, forward retry, backward move) in and out of distribution, not only success.

Less suitable at this scale: ProRL-style prolonged training (about 16k H100 GPU-hours), peer exchange needing two complementary models, and pass@256-style coverage claims on real benchmarks.

### Gaps
- I found no published GRPO result on a 0.5B model for a navigation or graph task; small-model precedent is from math benchmarks.
- Whether the Qwen2.5-0.5B clipping fraction is as low as the roughly 0.1% reported for 7B models is not documented, so the no-clipping arm's relevance at 0.5B is untested.
