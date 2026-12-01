"""Reconstruct nested-fork metrics and paired graph intervals from the saved actions."""
import argparse
from collections import Counter
import csv
import json
from math import exp, fsum, isfinite
from pathlib import Path
from statistics import fmean

from graph_confirm import digest, write_json
from graph_env import ACTIONS, STOP, Episode
from graph_nested import (BUDGET, HISTORIES, RETURN_EDGES, NestedGraph, at_dead_end,
                          at_inner_fork, codes_to, exit_codes, shortest_walk)

MATCHED = ('success', 'first_backward', 'reached_inner', 'correct_first_exit',
           'goal_branch', 'stop', 'budget', 'revisited_dead')
FREE = ('success', 'visited_dead', 'goal_after_dead', 'goal_without_dead', 'stop',
        'budget', 'revisited_dead')


def load(path):
    return json.loads(path.read_text())


def probabilities(logits):
    assert len(logits) == len(ACTIONS) and all(isfinite(x) for x in logits)
    weights = [exp(x-max(logits)) for x in logits]
    total = fsum(weights)
    return {code: weight/total for code, weight in zip(ACTIONS, weights, strict=True)}


def distribution(logits, options, groups):
    raw = probabilities(logits)
    legal = fsum(raw[code] for code in options)
    result = {name: fsum(raw[code] for code in codes) for name, codes in groups.items()}
    return result | {f'{key}_given_legal': value/legal for key, value in result.items()} | dict(
        stop=raw[STOP], invalid=fsum(raw[code] for code in ACTIONS if code != STOP and code not in options))


def replay(episode, actions):
    assert actions and set(actions) <= set(ACTIONS)
    assert not episode.done
    for code in actions:
        episode.step(code)
    assert episode.done and len(episode.trace) <= episode.budget
    return episode


def outcomes(episode):
    dead = [move['target'] for move in episode.trace if move['target'] != move['source']
            and move['target'] in episode.graph.leaves and move['target'] != episode.goal]
    stop = episode.trace[-1]['direction'] == 'stop'
    return dict(success=episode.success, stop=stop, budget=not (episode.success or stop),
                revisited_dead=len(set(dead)) != len(dead), visited_dead=bool(dead))


def evaluate_actions(graph, layout, history, actions):
    wrong = layout['wrong_index']
    if history == 'free':
        final = replay(Episode(graph, graph.leaves[layout['free_goal']], BUDGET), actions)
        result = outcomes(final)
        return result | dict(goal_after_dead=final.success and result['visited_dead'],
                             goal_without_dead=final.success and not result['visited_dead'])
    initial = at_dead_end(graph, wrong, history)
    prefix = len(initial.trace)
    final = replay(initial, actions)
    suffix = final.trace[prefix:]
    arrived = next((i for i, move in enumerate(suffix) if move['target'] == graph.inner
                    and move['target'] != move['source']), None)
    right = graph.inner_middles[1-wrong] if history == 'inner_available' else graph.fork
    good_exit = arrived is not None and arrived+1 < len(suffix) and suffix[arrived+1]['target'] == right
    toward_goal = shortest_walk(graph, graph.start, final.goal)
    parent, child = toward_goal[-3:-1]
    return outcomes(final) | dict(first_backward=suffix[0]['direction'] == 'backward',
                                  reached_inner=arrived is not None, correct_first_exit=good_exit,
                                  goal_branch=any((step['source'], step['target']) == (parent, child)
                                                  for step in suffix))


def discrimination(inner_available, outer_available):
    return ((inner_available['inner_given_legal'] - outer_available['inner_given_legal'])
            + (outer_available['outer_given_legal'] - inner_available['outer_given_legal'])) / 2


def metrics(layout, row, repeats):
    graph = NestedGraph(layout['seed'])
    wrong = layout['wrong_index']
    assert graph.seed == row['seed']
    measurements = {}
    fork = {}
    raw_counts = {}
    for history in HISTORIES:
        dead = at_dead_end(graph, wrong, history)
        dead_scores = distribution(row['dead_logits'][history], dead.options(),
                                   {'backward': codes_to(dead, graph.inner_middles[wrong])})
        measurements.update({f'{history}_dead_{name}': value for name, value in dead_scores.items()})
        paths = []
        for route, logits in zip(RETURN_EDGES, row['fork_logits'][history], strict=True):
            episode = at_inner_fork(graph, wrong, history, route)
            paths.append(distribution(logits, episode.options(), exit_codes(episode, wrong)))
        fork[history] = paths
        values = {name: fmean(path[name] for path in paths) for name in paths[0]}
        measurements.update({f'{history}_fork_{name}': value for name, value in values.items()})
    scores = [discrimination(a, b) for a, b in zip(*(fork[name] for name in HISTORIES), strict=True)]
    measurements.update(history_score=fmean(scores), canonical_history_score=scores[0])
    for name, scores_for_route in enumerate(scores):
        measurements[f'history_score_route_{name}'] = scores_for_route
    for case in (*HISTORIES, 'free'):
        actions = row['actions'][case]
        assert len(actions) == repeats
        episodes = [evaluate_actions(graph, layout, case, action) for action in actions]
        fields = FREE if case == 'free' else MATCHED
        counts = {key: sum(result[key] for result in episodes) for key in fields}
        counts['trials'] = repeats
        assert counts['success'] + counts['stop'] + counts['budget'] == repeats
        raw_counts[case] = counts
        measurements.update({f'{case}_{key}': counts[key]/repeats for key in fields})
    for key in MATCHED:
        measurements[f'matched_{key}'] = fmean(measurements[f'{case}_{key}'] for case in HISTORIES)
    return measurements, raw_counts


def single_fork(path, manifest):
    rows = load(path)
    suite = manifest['single_fork_control']
    expected = {(prompt, seed, offset)
                for prompt in ('neutral', 'original') for seed in suite['seeds']
                for offset in range(suite['depth']+1, 2*suite['depth']+1)}
    assert len(rows) == len(expected)
    assert {(r['prompt'], r['seed'], r['step']) for r in rows} == expected
    scores = {}
    for prompt in ('neutral', 'original'):
        subsets = dict(turn=[], post_turn=[], post_turn_given_legal=[])
        for row in rows:
            if row['prompt'] != prompt:
                continue
            assert len(row['correct']) == 2 and set(row['correct']) <= set(row['legal'])
            values = distribution(row['logits'], row['legal'], {'correct': row['correct']})
            if row['step'] == suite['depth'] + 1:
                subsets['turn'].append(values['correct'])
            else:
                subsets['post_turn'].append(values['correct'])
                subsets['post_turn_given_legal'].append(values['correct_given_legal'])
        scores[prompt] = {key: fmean(vals) for key, vals in subsets.items()}
    return scores


def inventory(path, root):
    manifest = load(path)
    fingerprint = digest(path)
    assert tuple(manifest['return_edges']) == tuple(list(edge) for edge in RETURN_EDGES)
    assert manifest['budget'] == BUDGET and manifest['alphabet'] == ACTIONS
    assert tuple(manifest['histories']) == HISTORIES
    required = set(manifest['labels'])
    assert {p.name for p in root.iterdir() if p.is_dir()} == required
    records, policies = {}, {}
    for label in manifest['labels']:
        directory = root/label
        if not (directory/'PASSED').is_file():
            raise ValueError(f'Incomplete checkpoint evaluation: {label}')
        config = load(directory/'config.json')
        assert config['label'] == label and config['manifest_sha256'] == fingerprint
        assert config['checkpoint'] == manifest['checkpoints'][label]
        with (directory/'per_graph.jsonl').open() as handle:
            rows = [json.loads(line) for line in handle]
        labels = (*HISTORIES, 'free')
        counts = {name: Counter() for name in labels}
        units = []
        for layout, row in zip(manifest['layouts'], rows, strict=True):
            unit, outcomes_by_case = metrics(layout, row, manifest['replicates'])
            for name, details in outcomes_by_case.items():
                counts[name].update(details)
            units.append(unit)
        records[label] = units
        policies[label] = dict(
            job=config['slurm_job_id'], means={key: fmean(r[key] for r in units) for key in units[0]},
            counts={name: dict(values) for name, values in counts.items()},
            single_fork=single_fork(directory/'single-fork.json', manifest),
        )
    return manifest, fingerprint, records, policies


def contrast_metrics(before, after, indices):
    import numpy as np

    result = {}
    for metric in before[0]:
        a = np.array([row[metric] for row in before])
        b = np.array([row[metric] for row in after])
        change = b - a
        result[metric] = dict(before=float(a.mean()), after=float(b.mean()), change=float(change.mean()),
                              graph_bootstrap_95=np.quantile(change[indices].mean(axis=1),
                                                            [.025, .975]).tolist())
    return result


def summarize(path, root):
    import numpy as np

    manifest, fingerprint, records, policies = inventory(path, root)
    n = len(manifest['layouts'])
    draws = np.random.default_rng(manifest['bootstrap_seed']).integers(
        0, n, (manifest['bootstrap_draws'], n))
    seeds = [seed for seed in manifest['training_seeds'] if f'masked_{seed}' in records]
    names = ('masked_vs_starting', 'standard_vs_starting', 'masked_vs_standard')
    pairs = {seed: dict(zip(names, (
        ('starting', f'masked_{seed}'), ('starting', f'standard_{seed}'),
        (f'standard_{seed}', f'masked_{seed}')), strict=True)) for seed in seeds}
    paired = {seed: {name: contrast_metrics(records[left], records[right], draws)
                     for name, (left, right) in labels.items()} for seed, labels in pairs.items()}

    def seed_average(side, name):
        return [{metric: fmean(records[pairs[seed][name][side]][graph][metric] for seed in seeds)
                 for metric in records['starting'][0]} for graph in range(n)]

    average = {name: contrast_metrics(seed_average(0, name), seed_average(1, name), draws)
               for name in names}
    report = dict(manifest_sha256=fingerprint, layouts=n, policies=policies, paired_by_seed=paired,
                  paired_descriptive_seed_average=average,
                  uncertainty='Intervals pair and resample layouts, conditional on these training seeds.')
    write_json(root/'summary.json', report)
    with (root/'paired.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('training_seed', 'comparison', 'metric', 'before', 'after', 'change',
                         'lower_95', 'upper_95'))
        for seed, scores in paired.items():
            for name, measures in scores.items():
                for metric, values in measures.items():
                    writer.writerow((seed, name, metric, values['before'], values['after'],
                                     values['change'], *values['graph_bootstrap_95']))
    print(root/'summary.json')


def check():
    layout = dict(seed=8_303_000, wrong_index=0, free_goal=0)
    graph = NestedGraph(layout['seed'])
    uniform = [0.] * len(ACTIONS)
    row = dict(seed=graph.seed, fork_logits={history: [uniform] * 4 for history in HISTORIES},
               dead_logits=dict.fromkeys(HISTORIES, uniform), actions={'free': [STOP]})
    for history in HISTORIES:
        episode = at_dead_end(graph, 0, history)
        solution = []
        for target in shortest_walk(graph, episode.node, episode.goal):
            code = codes_to(episode, target)[0]
            solution.append(code)
            episode.step(code)
        row['actions'][history] = [''.join(solution)]
    observed, counts = metrics(layout, row, 1)
    assert observed['history_score'] == 0 and observed['matched_success'] == 1
    assert observed['matched_correct_first_exit'] == 1 and counts['free']['stop'] == 1
    for history, target in zip(HISTORIES, ('inner', 'outer'), strict=True):
        episode = at_inner_fork(graph, 0, history, RETURN_EDGES[0])
        right = exit_codes(episode, 0)[target]
        row['fork_logits'][history] = [[10. if action in right else -10. for action in ACTIONS]] * 4
    oracle, _ = metrics(layout, row, 1)
    assert oracle['history_score'] > .999
    for history in HISTORIES:
        row['fork_logits'][history] = [[10. if action == STOP else value
                                      for action, value in zip(ACTIONS, logits, strict=True)]
                                     for logits in row['fork_logits'][history]]
    stop_shifted, _ = metrics(layout, row, 1)
    assert abs(stop_shifted['history_score'] - oracle['history_score']) < 1e-12
    print('PASS graph replay, correct exits, history-independent null, and STOP invariance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('check')
    report = sub.add_parser('report')
    report.add_argument('manifest', type=Path)
    report.add_argument('root', type=Path)
    args = parser.parse_args()
    if args.mode == 'check':
        check()
    else:
        summarize(args.manifest, args.root)
