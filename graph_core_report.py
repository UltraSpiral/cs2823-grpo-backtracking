"""Rebuild the matched-protocol summary from archived rollouts and per-graph scores."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np

import graph_followup
import graph_stop
from graph_env import ACTIONS, advantages

RUN_PREFIXES = {'retrace': 'qwen-base-retrace-temp17', 'shortest': 'qwen-base-shortest',
                'prompt': 'qwen-base-prompt'}
SEEDS = (42, 43, 44)
ARMS = ('standard', 'masked')
LABELS = ('starting', *ARMS)
EXACT_METRICS = {'exact_return': 'total_change', 'fixed_stop': 'choice_change_at_baseline_stop',
                 'stop_component': 'stop_change_at_trained_choices'}
CROSS_BOOTSTRAP_SEED = 4_700_100


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def training(directory, arm, seed):
    config = load(directory / 'config.json')
    assert (config['seed'], config['mode'], config['action_alphabet']) == (seed, arm, ACTIONS)
    protocol = {key: config[key] for key in ('temperature', 'groups', 'learning_rate', 'kl')}
    protocol['rollouts_per_group'] = config['rollouts']
    history = rows(directory / 'metrics.jsonl')
    groups = [row for row in history if row['event'] == 'group']
    trajectories = [row for row in history if row['event'] == 'trajectories']
    assert [row['group'] for row in groups] == list(range(1, config['groups'] + 1))
    retained_total = contributing = successes = variation = 0
    statuses = Counter()
    for group, batch in zip(groups, trajectories, strict=True):
        assert group['group'] == batch['group'] and group['mode'] == batch['mode'] == arm
        episodes = [SimpleNamespace(**episode) for episode in batch['episodes']]
        assert len(episodes) == config['rollouts']
        retained, weights, status = advantages(episodes, masked=arm == 'masked')
        assert retained == batch['retained'] and weights == batch['advantages']
        assert (len(retained), status) == (group['retained'], group['status'])
        statuses[status] += 1
        retained_total += len(retained)
        active = retained if status == 'active' else []
        assert group['contributing'] == len(active)
        wins = sum(episodes[index].success for index in active)
        contributing += len(active)
        successes += wins
        variation += 0 < wins < len(active)
    return protocol, dict(retained=retained_total, contributing=contributing,
                          contributing_successes=successes, goal_variation_groups=variation,
                          group_statuses=dict(statuses))


def sampled_data(directory, suites):
    records = {label: [] for label in LABELS}
    for row in rows(directory / 'per_graph.jsonl'):
        records[row['policy']].append(row)
    keys = [(suite['depth'], seed, suite['budget']) for suite in suites for seed in suite['seeds']]
    replicates = {suite['depth']: suite['replicates'] for suite in suites}
    for policy_rows in records.values():
        assert [(row['depth'], row['seed'], row['budget']) for row in policy_rows] == keys
        for row in policy_rows:
            assert len(row['sampled_outcomes']) == replicates[row['depth']]
            counts = Counter(row['sampled_outcomes'])
            assert counts == Counter(row['outcome_counts'])
    return records, graph_followup.summarize(records)


def exact_data(directory, suites):
    records = rows(directory / 'per_graph.jsonl')
    keys = [(suite['depth'], seed) for suite in suites for seed in suite['seeds']]
    assert [(row['depth'], row['seed']) for row in records] == keys
    for row in records:
        steps = row['depth'] - 1
        nodes = row['nodes']
        assert set(nodes) == set(LABELS)
        starting = nodes['starting']
        assert len(starting) == 2 ** steps - 1
        outcomes = {'starting': dict(actual=graph_stop.exact_outcomes(starting, starting, steps))}
        for arm in ARMS:
            assert starting.keys() == nodes[arm].keys()
            assert all(starting[prefix][2].keys() == nodes[arm][prefix][2].keys()
                       for prefix in starting)
            outcomes[arm] = graph_stop.decompose(starting, nodes[arm], steps)
        assert outcomes == row['policies']
        row['policies'] = outcomes
    return records, {str(suite['depth']): graph_stop.summarize(records, suite['depth'], LABELS)
                     for suite in suites}


def graph_changes(sampled, exact, suites):
    result = {}
    for suite in suites:
        depth = suite['depth']
        start = [graph_followup.metrics(row) for row in sampled['starting'] if row['depth'] == depth]
        entries = [row['policies'] for row in exact if row['depth'] == depth]
        result[str(depth)] = {}
        for arm in ARMS:
            end = [graph_followup.metrics(row) for row in sampled[arm] if row['depth'] == depth]
            changes = np.array([[b['continuation_correct_prob'] - a['continuation_correct_prob'],
                                 b['return_rate'] - a['return_rate']]
                                for a, b in zip(start, end, strict=True)])
            result[str(depth)][arm] = dict(two_edge=changes[:, 0], sampled_return=changes[:, 1],
                                          **{name: np.array([row[arm][key] for row in entries])
                                             for name, key in EXACT_METRICS.items()})
    return result


def cross_recipe(changes, suites):
    def summarize(values):
        return {metric: dict(mean=float(data.mean()),
                             graph_bootstrap_95=np.quantile(data[draws].mean(axis=1),
                                                           [.025, .975]).tolist())
                for metric, data in values.items()}

    result = {}
    for suite in suites:
        depth = str(suite['depth'])
        n = len(suite['seeds'])
        draws = np.random.default_rng(CROSS_BOOTSTRAP_SEED + int(depth)).integers(0, n, (10_000, n))
        result[depth] = {}
        for arm in ARMS:
            deltas = {}
            for seed in SEEDS:
                retrace = changes['retrace'][seed][depth][arm]
                shortest = changes['shortest'][seed][depth][arm]
                deltas[seed] = {metric: values - shortest[metric] for metric, values in retrace.items()}
            means = {metric: np.mean([delta[metric] for delta in deltas.values()], axis=0)
                     for metric in deltas[SEEDS[0]]}
            result[depth][arm] = dict(per_seed={seed: summarize(data) for seed, data in deltas.items()},
                                      mean_over_training_seeds=summarize(means))
    return result


def rebuild(root):
    protocol = suites = None
    recipes = {recipe: {} for recipe in RUN_PREFIXES}
    changes = {recipe: {} for recipe in RUN_PREFIXES}
    for recipe, prefix in RUN_PREFIXES.items():
        for seed in SEEDS:
            directory = root / f'{prefix}-seed{seed}'
            sampled_dir = directory / 'return-eval'
            exact_dir = directory / 'stop-diagnostic'
            sampled_config = load(sampled_dir / 'config.json')
            exact_config = load(exact_dir / 'config.json')
            trials = {}
            for arm in ARMS:
                settings, trials[arm] = training(directory / arm, arm, seed)
                if protocol is None:
                    protocol = settings
                assert settings == protocol
            if suites is None:
                suites = sampled_config['suites']
            for config in (sampled_config, exact_config):
                assert config['suites'] == suites and config['alphabet'] == ACTIONS
            assert sampled_config['bootstrap_seed'] == graph_followup.BOOTSTRAP_SEED
            assert sampled_config['bootstrap_draws'] == graph_followup.BOOTSTRAP_DRAWS
            assert sampled_config['checkpoints'] == exact_config['checkpoints']
            sampled, sampled_summary = sampled_data(sampled_dir, suites)
            exact, exact_summary = exact_data(exact_dir, suites)
            changes[recipe][seed] = graph_changes(sampled, exact, suites)
            recipes[recipe][seed] = dict(
                training=trials, checkpoints={arm: sampled_config['checkpoints'][arm] for arm in ARMS},
                evaluation_job=sampled_config['slurm_job_id'], diagnostic_job=exact_config['slurm_job_id'],
                sampled_summary=sampled_summary, exact_summary=exact_summary,
            )
    descriptive = {
        recipe: {str(suite['depth']): {
            arm: {metric: fmean(by_seed[seed][str(suite['depth'])][arm][metric].mean()
                                for seed in SEEDS)
                  for metric in by_seed[SEEDS[0]][str(suite['depth'])][arm]}
            for arm in ARMS} for suite in suites}
        for recipe, by_seed in changes.items()
    }
    tabular = root / 'tabular-control' / 'results' / 'summary.json'
    if not tabular.is_file():
        raise FileNotFoundError(tabular)
    return dict(training_protocol=protocol, held_out_suites=suites,
                prompt_scout=load(root / 'prompt-only-scout' / 'results' / 'summary.json'),
                recipes=recipes, retrace_minus_shortest=cross_recipe(changes, suites),
                descriptive_mean_across_training_seeds=descriptive, tabular_control=str(tabular),
                uncertainty='Graph bootstrap resamples matching held-out graphs and conditions on the trained seeds.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--output', type=Path, default=Path('runs/matched-protocol-rebuilt.json'))
    args = parser.parse_args()
    result = rebuild(args.runs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(args.output)
