"""Masked GRPO and retreat behavior in a fork-and-diamond graph-search task.

Run modules from the repository root with ``python -m backtracking.<module> <command> ...``.

Library
    env             single-fork graphs, episodes, tasks, and group-relative advantages
    nested          nested-fork geometry and the matched histories
    policy          Qwen action policy, rollouts, format SFT, and the clipped GRPO update
    returns         exact forced-return trees and STOP substitution
    common          JSON output and file hashing

Experiments (GPU entry points; manifests freeze code and checkpoint hashes)
    pilot           core grid: SFT starts, matched SFT ablation, GRPO pilot, prompt-only scout
    followups       forced-return and free-search scoring, alignment, tabular control
    review          dose-matched and tied-failure comparisons, optimizer steps, repeated SFT pairs
    audit           seven-action audit of STOP, legality, direction, and edge mix
    reward          tied-failure reward comparison and crossed training schedules
    nested_search   nested-fork histories: freeze, score, report, tables
    permutation     menu-permutation test of content versus letter position

Analyses (CPU, saved records only)
    paper_tables    matched-grid summary, figure, critique and follow-up tables
    letters         letter-position baseline for direction, turn, and recovery measures
    critique_checks numbers cited in docs/mechanism_critique.md
    checks          deterministic simulator, masking, and optimizer checks
"""
