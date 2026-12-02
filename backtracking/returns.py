"""Enumerate exact forced returns and swap STOP probabilities across policies."""
import argparse
import json
import os
from copy import deepcopy
from math import fsum, isclose
from pathlib import Path

from backtracking.env import ACTIONS, STOP


LABELS = ('starting', 'standard', 'masked')


OUTCOMES = ('returned', 'stop', 'incorrect')


def return_tree(episode, targets, prefix=''):
    if not targets:
        return
    target, *remaining = targets
    edges = tuple(code for code, (_, direction, neighbor) in episode.options().items()
                  if direction == 'backward' and neighbor == target)
    if len(edges) != 2:
        raise ValueError(f'Expected two correct edges at {episode.node}, got {edges}')
    yield prefix, episode, edges
    if remaining:
        for code in edges:
            child = deepcopy(episode)
            child.step(code)
            yield from return_tree(child, remaining, prefix + code)


def exact_outcomes(choices, stop_source, steps):
    """Use non-STOP choices from one policy and the STOP hazard from another."""
    outcomes = dict.fromkeys(OUTCOMES, 0.)

    def visit(prefix, mass):
        if len(prefix) == steps:
            outcomes['returned'] += mass
            return
        stop, non_stop, _ = stop_source[prefix]
        _, _, correct = choices[prefix]
        outcomes['stop'] += mass * stop
        surviving = mass * non_stop
        outcomes['incorrect'] += surviving * (1. - fsum(correct.values()))
        for code, probability in correct.items():
            visit(prefix + code, surviving * probability)

    visit('', 1.)
    if not isclose(fsum(outcomes.values()), 1., abs_tol=1e-10):
        raise ValueError(f'Exact outcome probabilities do not sum to one: {outcomes}')
    return outcomes


def decompose(start, trained, steps):
    baseline = exact_outcomes(start, start, steps)
    actual = exact_outcomes(trained, trained, steps)
    fixed_stop = exact_outcomes(trained, start, steps)
    swapped_stop = exact_outcomes(start, trained, steps)
    return dict(
        actual=actual,
        baseline_stop=fixed_stop,
        baseline_choices=swapped_stop,
        total_change=actual['returned'] - baseline['returned'],
        choice_change_at_baseline_stop=fixed_stop['returned'] - baseline['returned'],
        stop_change_at_trained_choices=actual['returned'] - fixed_stop['returned'],
    )


def score_trees(policy, trees, batch_size):
    import torch

    nodes = [(i, prefix, episode, edges) for i, tree in enumerate(trees)
             for prefix, episode, edges in tree]
    scored = [{} for _ in trees]
    stop_index = ACTIONS.index(STOP)
    for start in range(0, len(nodes), batch_size):
        batch = nodes[start:start + batch_size]
        logits = policy.logits([policy.prompt(episode) for _, _, episode, _ in batch]).double()
        joint = logits.softmax(-1).tolist()
        conditional = logits[:, :stop_index].softmax(-1).tolist()
        for (i, prefix, _, edges), full, non_stop in zip(batch, joint, conditional, strict=True):
            scored[i][prefix] = (full[stop_index], fsum(full[:stop_index]),
                                 {code: non_stop[ACTIONS.index(code)] for code in edges})
    return scored


def summarize(rows, depth, labels=LABELS):
    import numpy as np

    selected = [row for row in rows if row['depth'] == depth]
    n = len(selected)
    indices = np.random.default_rng(424_244 + depth).integers(0, n, size=(10_000, n))
    result = {'graphs': n}
    for label in labels:
        data = [row['policies'][label] for row in selected]
        means = {metric: float(np.mean([row['actual'][metric] for row in data]))
                 for metric in OUTCOMES}
        entry = {'actual': means}
        if label != 'starting':
            for hybrid in ('baseline_stop', 'baseline_choices'):
                entry[hybrid] = {metric: float(np.mean([row[hybrid][metric] for row in data]))
                                 for metric in OUTCOMES}
            for key in ('total_change', 'choice_change_at_baseline_stop',
                        'stop_change_at_trained_choices'):
                deltas = np.array([row[key] for row in data])
                entry[key] = {'mean': float(deltas.mean()),
                              'graph_bootstrap_95': np.quantile(
                                  deltas[indices].mean(axis=1), [.025, .975]).tolist()}
        result[label] = entry
    return result


def run(args):
    import torch

    from backtracking.followups import forced_trace
    from backtracking.policy import Policy

    config = json.loads((args.evaluation / 'config.json').read_text())
    labels = tuple(config['checkpoints'])
    if not labels or labels[0] != 'starting':
        raise ValueError('The evaluation must list the starting policy first')
    if config['alphabet'] != ACTIONS or not ACTIONS.endswith(STOP):
        raise ValueError('The saved evaluation uses a different action alphabet')
    if args.smoke:
        for suite in config['suites']:
            suite['seeds'] = suite['seeds'][:3]
    config['source_evaluation'] = str(args.evaluation)
    config['slurm_job_id'] = os.environ.get('SLURM_JOB_ID')
    config['batch_size'] = args.batch_size
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    torch.set_float32_matmul_precision('high')
    all_nodes = {}
    with torch.inference_mode():
        for label in labels:
            checkpoint = config['checkpoints'][label]
            print(f'Loading {label} from {checkpoint}', flush=True)
            policy = Policy(checkpoint)
            all_nodes[label] = {}
            for suite in config['suites']:
                traces = [forced_trace(seed, suite['depth'], suite['budget']) for seed in suite['seeds']]
                trees = [list(return_tree(trace[1][0], [target for _, target, _ in trace[1:]]))
                         for trace in traces]
                expected = 2 ** (suite['depth'] - 1) - 1
                if any(len(tree) != expected for tree in trees):
                    raise ValueError('A return prefix is missing from the tree')
                all_nodes[label].update(zip(suite['seeds'], score_trees(policy, trees, args.batch_size),
                                            strict=True))
                print(f"Scored {label}, depth {suite['depth']}, {len(trees)} graphs", flush=True)
            del policy

    rows = []
    for suite in config['suites']:
        for seed in suite['seeds']:
            nodes = {label: all_nodes[label][seed] for label in labels}
            baseline = nodes['starting']
            if any(nodes[label].keys() != baseline.keys() for label in labels):
                raise ValueError(f'Policies did not see the same prefixes on graph {seed}')
            steps = suite['depth'] - 1
            outcomes = {'starting': dict(actual=exact_outcomes(baseline, baseline, steps))}
            for label in labels[1:]:
                outcomes[label] = decompose(baseline, nodes[label], steps)
            rows.append(dict(seed=seed, depth=suite['depth'], policies=outcomes, nodes=nodes))
    with (args.output / 'per_graph.jsonl').open('w') as destination:
        for row in rows:
            destination.write(json.dumps(row, allow_nan=False) + '\n')
    summary = {str(suite['depth']): summarize(rows, suite['depth'], labels)
               for suite in config['suites']}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary), flush=True)
    (args.output / 'PASSED').touch()


def check():
    baseline = {'': (.2, .8, {'A': .5, 'B': .25}),
                'A': (.5, .5, {'C': .5, 'D': .5}),
                'B': (0., 1., {'A': .25, 'B': .25})}
    trained = {'': (.1, .9, {'A': .5, 'B': .25}),
               'A': (.2, .8, {'C': .5, 'D': .5}),
               'B': (0., 1., {'A': .5, 'B': .25})}
    answer = decompose(baseline, trained, steps=2)
    start_return = .8 * (.5 * .5 + .25 * .5)
    actual = .9 * (.5 * .8 + .25 * .75)
    clamped = .8 * (.5 * .5 + .25 * .75)
    assert isclose(exact_outcomes(baseline, baseline, 2)['returned'], start_return)
    assert isclose(answer['actual']['returned'], actual)
    assert isclose(answer['baseline_stop']['returned'], clamped)
    assert isclose(answer['choice_change_at_baseline_stop'], clamped - start_return)
    assert isclose(answer['stop_change_at_trained_choices'], actual - clamped)
    print('PASS exact returns, branching on equivalent edges, and STOP substitution')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    options = parser.parse_args()
    if options.self_test:
        check()
    elif options.evaluation is None or options.output is None or options.batch_size < 1:
        parser.error('--evaluation, --output, and a positive --batch-size are required')
    else:
        run(options)
