"""GRPO with masked rollouts on a hidden-graph search task (Qwen2.5-0.5B).

Run modules from the repository root with ``python -m backtracking.<module> ...``. See README.md.

Core
    env, policy       the graph task, the Qwen action policy, rollouts and the clipped GRPO update
    longrun, fast     GRPO training with the masks (standard, masked, resume-masked, random drop)
    leaky             the turn mask with a fraction of masked rollouts let through
    fork_start        supervised starting models, including the give-up variants
    stopsplit         splits a gain into "stops less" and "chooses better"
    tabular           the lookup-table control (CPU, standard library only)

Analysis (CPU, saved run files only)
    figures_paper     figures, tables and numbers of paper/paper.tex
    p9_checks         per-run checks: replay of saved rollouts against the mask, shuffle scores
    checks            simulator, masking and optimizer checks

Replication study (Appendix F)
    starts, transfer, resume    starting models, the turn-mask transfer test and its follow-ups
    label_reading               its tables

The remaining modules (pilot, debiased, permutation, audit, followups, returns, nested, nested_search,
tree, tree_start, neutral, common) are libraries that the modules above import.
"""
