"""Evaluate the three saved seed-42 policies on paired forced-return suites."""
import argparse
import json
import math
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from graph_env import ACTIONS
from graph_train import Policy, dead_end, rollout, score_actions

CHECKPOINTS = {
    'starting': 'smoke-retry/starting_policy',
    'standard': 'standard/checkpoint',
    'masked': 'masked/checkpoint',
}
OUTCOMES = ('returned', 'stop', 'incorrect', 'budget')
SUITES = ((3, 14, 4_200_000), (6, 20, 4_300_000))
SAMPLING_SEED = 424_242
BOOTSTRAP_SEED = 424_243
BOOTSTRAP_DRAWS = 10_000


def forced_trace(seed, depth, budget):
    """Record canonical return prefixes and all correct codes at each state."""
    episode, targets = dead_end(seed, depth=depth, budget=budget)
    states = []
    for target in targets:
        options = episode.options()
        correct = tuple(code for code, (_, direction, destination) in options.items()
                        if direction == 'backward' and destination == target)
        canonical = episode.toward(target)
        assert len(correct) == 2 and canonical == correct[0]
        states.append((deepcopy(episode), target, correct))
        episode.step(canonical)
    assert episode.node == episode.graph.fork and not episode.done
    return states


def score_states(policy, traces):
    states = [state for trace in traces for state in trace]
    prompts = [policy.prompt(episode) for episode, _, _ in states]
    full_logp, alphabet_logp = score_actions(policy, prompts)
    rows = torch.arange(len(states), device=policy.codes.device)
    correct_indices = torch.tensor([[ACTIONS.index(code) for code in correct]
                                    for _, _, correct in states], device=rows.device)
    alphabet_correct = alphabet_logp.gather(1, correct_indices)
    pairs = alphabet_correct.exp().tolist()
    full_single = full_logp[rows, correct_indices[:, 0]].tolist()
    alphabet_single = alphabet_correct[:, 0].tolist()

    grouped = []
    for i, trace in enumerate(traces):
        results = []
        for step, (episode, target, correct) in enumerate(trace):
            index = i * len(trace) + step
            total = sum(pairs[index])
            assert 0 < total <= 1.000001 and math.isfinite(full_single[index])
            results.append(dict(
                backward_step=step + 1, node=episode.node, target=target,
                options=episode.options(), correct_codes=correct, canonical_code=correct[0],
                edge_alphabet_probs=dict(zip(correct, pairs[index])),
                total_correct_alphabet_prob=total,
                canonical_full_logp=full_single[index],
                canonical_alphabet_logp=alphabet_single[index],
            ))
        grouped.append(results)
    return grouped


def evaluate_suite(policy, suite, graph_batch):
    depth, budget = suite['depth'], suite['budget']
    replicates = suite['replicates']
    generator = torch.Generator().manual_seed(suite['sampling_seed'])
    all_uniforms = torch.rand((len(suite['seeds']), replicates, depth - 1),
                              generator=generator).to(policy.codes.device)
    for start in range(0, len(suite['seeds']), graph_batch):
        seeds = suite['seeds'][start:start + graph_batch]
        traces = [forced_trace(seed, depth, budget) for seed in seeds]
        scored = score_states(policy, traces)
        forced = [deepcopy(trace[1][0]) for trace in traces for _ in range(replicates)]
        uniforms = all_uniforms[start:start + len(seeds)].flatten(0, 1)
        _, outcomes = rollout(policy, forced, forced_return=True, uniforms=uniforms)
        for i, seed in enumerate(seeds):
            graph = traces[i][0][0].graph
            goal = traces[i][0][0].goal
            sampled = outcomes[i * replicates:(i + 1) * replicates]
            assert len(sampled) == replicates and set(sampled).issubset(OUTCOMES)
            yield dict(seed=seed, depth=depth, budget=budget, start=graph.start,
                       fork=graph.fork, goal=goal, edges=graph.edges,
                       approach=traces[i][0][0].trace, first=scored[i][0],
                       continuation=scored[i][1:], sampled_outcomes=sampled,
                       outcome_counts={key: sampled.count(key) for key in OUTCOMES})


def metrics(record):
    continuation = record['continuation']
    return dict(
        first_correct_prob=record['first']['total_correct_alphabet_prob'],
        continuation_correct_prob=fmean(x['total_correct_alphabet_prob'] for x in continuation),
        continuation_single_prob=fmean(x['edge_alphabet_probs'][x['canonical_code']]
                                       for x in continuation),
        continuation_single_full_logp=fmean(x['canonical_full_logp'] for x in continuation),
        continuation_single_alphabet_logp=fmean(x['canonical_alphabet_logp'] for x in continuation),
        return_rate=record['outcome_counts']['returned'] / len(record['sampled_outcomes']),
    )


def outcome_totals(records):
    totals = Counter()
    for record in records:
        totals.update(record['outcome_counts'])
    return {key: totals[key] for key in OUTCOMES}


def summarize(records_by_policy):
    summary = {}
    for depth, _, _ in SUITES:
        records = {label: [row for row in rows if row['depth'] == depth]
                   for label, rows in records_by_policy.items()}
        baseline = records['starting']
        n = len(baseline)
        rng = np.random.default_rng(BOOTSTRAP_SEED + depth)
        indices = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
        before = [metrics(row) for row in baseline]
        policies = {}
        for label, rows in records.items():
            assert len(rows) == n
            for start, current in zip(baseline, rows):
                for key in ('seed', 'depth', 'budget', 'start', 'fork', 'goal', 'edges', 'approach'):
                    assert start[key] == current[key]
                for left, right in zip([start['first']] + start['continuation'],
                                       [current['first']] + current['continuation'], strict=True):
                    for key in ('node', 'target', 'correct_codes', 'canonical_code', 'options'):
                        assert left[key] == right[key]
            after = [metrics(row) for row in rows]
            means = {key: fmean(row[key] for row in after) for key in before[0]}
            by_step = [dict(
                backward_step=i + 2,
                correct_prob=fmean(row['continuation'][i]['total_correct_alphabet_prob']
                                   for row in rows),
                single_full_logp=fmean(row['continuation'][i]['canonical_full_logp']
                                       for row in rows),
            ) for i in range(depth - 1)]
            result = dict(mean=means, outcome_counts=outcome_totals(rows), continuation_by_step=by_step)
            if label != 'starting':
                paired = {}
                for key in means:
                    deltas = np.array([after_row[key] - before_row[key]
                                       for before_row, after_row in zip(before, after, strict=True)])
                    ci = np.quantile(deltas[indices].mean(axis=1), [.025, .975])
                    paired[key] = dict(change=float(deltas.mean()), graph_bootstrap_95=ci.tolist())
                gained, lost = 0, 0
                for left, right in zip(baseline, rows, strict=True):
                    for old, new in zip(left['sampled_outcomes'], right['sampled_outcomes'], strict=True):
                        gained += old != 'returned' and new == 'returned'
                        lost += old == 'returned' and new != 'returned'
                assert gained - lost == (result['outcome_counts']['returned']
                                          - policies['starting']['outcome_counts']['returned'])
                result['paired_vs_starting'] = paired
                result['paired_sampled_returns'] = dict(gained=gained, lost=lost)
            policies[label] = result
        summary[str(depth)] = dict(graphs=n, rollouts_per_graph=len(baseline[0]['sampled_outcomes']),
                                   policies=policies)
    return summary


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision('high')
    if args.policy:
        checkpoints = {'starting': args.starting_policy.resolve(strict=True), **{
            label: Path(path).resolve(strict=True) for label, path in args.policy}}
    else:
        checkpoints = {label: (args.pilot / suffix).resolve(strict=True)
                       for label, suffix in CHECKPOINTS.items()
                       if label != 'starting' or args.starting_policy is None}
        if args.starting_policy is not None:
            checkpoints = {'starting': args.starting_policy.resolve(strict=True), **checkpoints}
    for directory in checkpoints.values():
        for filename in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'):
            if not (directory / filename).is_file():
                raise FileNotFoundError(directory / filename)
    graphs, replicates, offset = (3, 4, 1000) if args.smoke else (128, 32, 0)
    offset += args.seed_offset
    suites = [
        dict(depth=depth, budget=budget, seeds=list(range(seed + offset, seed + offset + graphs)),
             replicates=replicates, sampling_seed=SAMPLING_SEED + depth + offset)
        for depth, budget, seed in SUITES
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(checkpoints=checkpoints, suites=suites, alphabet=ACTIONS,
                    graph_batch=args.graph_batch, bootstrap_seed=BOOTSTRAP_SEED,
                    bootstrap_draws=BOOTSTRAP_DRAWS, torch_version=torch.__version__,
                    gpu=torch.cuda.get_device_name(), slurm_job_id=args.slurm_job_id)
    (args.output / 'config.json').write_text(json.dumps(settings, default=str, indent=2) + '\n')
    records = {}
    reference = None
    with (args.output / 'per_graph.jsonl').open('w') as output:
        for label, checkpoint in checkpoints.items():
            print(f'Loading {label} policy from {checkpoint}', flush=True)
            policy = Policy(checkpoint)
            tokenizer = (policy.codes.tolist(), policy.tokenizer.chat_template)
            if reference is None:
                reference = tokenizer
            assert tokenizer == reference
            records[label] = []
            for suite in suites:
                for row in evaluate_suite(policy, suite, args.graph_batch):
                    records[label].append(row)
                    output.write(json.dumps(dict(policy=label, **row), allow_nan=False) + '\n')
                output.flush()
                print(f"Scored {label}, depth {suite['depth']}, {len(suite['seeds'])} graphs",
                      flush=True)
            del policy
    summary = summarize(records)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary), flush=True)
    (args.output / 'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--policy', action='append', nargs=2, metavar=('LABEL', 'CHECKPOINT'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--starting-policy', type=Path)
    parser.add_argument('--seed-offset', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--graph-batch', type=int, default=8)
    args = parser.parse_args()
    if args.graph_batch < 1:
        parser.error('--graph-batch must be positive')
    if args.policy:
        labels = [label for label, _ in args.policy]
        if args.pilot is not None or args.starting_policy is None:
            parser.error('--policy requires --starting-policy without --pilot')
        if len(set(labels)) != len(labels) or 'starting' in labels:
            parser.error('Policy labels must be unique and exclude the reserved label starting')
    elif args.pilot is None:
        parser.error('--pilot or --policy is required')
    args.slurm_job_id = os.environ.get('SLURM_JOB_ID')
    run(args)
