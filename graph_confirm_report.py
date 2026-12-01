"""Audit completed review experiments and report graph-paired and seed-level effects."""
import argparse
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import fmean, stdev
from types import SimpleNamespace

import numpy as np

from graph_confirm import digest, select_dose, write_json
from graph_env import advantages, training_reward


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def audit_training(manifest, block, directory):
    methods = manifest['arms'][block['experiment']]
    summary = json.loads((directory / 'training-summary.json').read_text())
    training = {}
    for mode in methods:
        rows = read_rows(directory / f'{mode}.jsonl')
        assert [row['seed'] for row in rows] == manifest['training_graphs'][block['experiment']]
        assert all(len(row['episodes']) == manifest['rollouts'] for row in rows)
        active = 0
        for i, row in enumerate(rows):
            episodes = [SimpleNamespace(**e) for e in row['episodes']]
            tie_failures = mode == 'tied_failures'
            assert all(e.training_reward == training_reward(e, tie_failures) for e in episodes)
            retained, weights, status = advantages(
                episodes, masked=mode in ('masked', 'tied_failures'), tie_failures=tie_failures)
            selected = retained if status == 'active' else []
            if mode == 'standard_dose':
                target = training['masked']['tokens_by_group'][i]
                assert row['target_action_tokens'] == target
                if target and status == 'active':
                    selected = select_dose([len(e.actions) for e in episodes], target,
                                           seed=1000 * block['rollout_seed'] + i)
                else:
                    selected = []
                    status = 'dose_skip' if status == 'active' else status
            assert selected == row['selected'] and retained == row['retained'] and status == row['status']
            assert all(isclose(a, b, abs_tol=1e-12)
                       for a, b in zip(weights, row['advantages'], strict=True))
            assert row['optimized_action_tokens'] == sum(len(episodes[j].actions) for j in selected)
            weight_by_index = dict(zip(retained, weights)) if weights else {}
            assert row['nonzero_advantage_tokens'] == sum(
                len(episodes[j].actions) for j in selected if weight_by_index[j] != 0)
            if mode in ('masked', 'tied_failures'):
                assert all(not episodes[j].backward for j in selected)
            active += bool(selected)
            assert row['optimizer_steps'] == active
        total = summary[mode]
        tokens = [r['optimized_action_tokens'] for r in rows]
        assert (total['optimizer_steps'], total['optimized_action_tokens']) == (active, sum(tokens))
        expected_probes = min(active, block['probe_updates']) if mode == 'masked' else 0
        assert len(total['step_probes']) == expected_probes
        training[mode] = dict(
            optimizer_steps=active, tokens_by_group=tokens, optimized_action_tokens=sum(tokens),
            nonzero_advantage_tokens=total['nonzero_advantage_tokens'],
            group_status=dict(Counter(row['status'] for row in rows)),
            selected_trajectories=sum(len(row['selected']) for row in rows),
            selected_backward=sum(row['episodes'][j]['backward'] for row in rows for j in row['selected']),
            step_probes=total['step_probes'])
    if 'standard_dose' in training:
        a, b = training['masked'], training['standard_dose']
        b['token_difference_vs_masked'] = [y-x for x, y in
                                          zip(a['tokens_by_group'], b['tokens_by_group'], strict=True)]
        b['same_step_schedule'] = [bool(n) for n in a['tokens_by_group']] == [
            bool(n) for n in b['tokens_by_group']]
    return training


def per_graph_metrics(row):
    canonical = row['canonical']
    metrics = dict(
        exact=canonical['actual']['returned'], forced_stop=canonical['actual']['stop'],
        alternate_exact=row['alternate']['actual']['returned'],
        fixed_stop_exact=canonical.get('baseline_stop', canonical['actual'])['returned'],
        stop_only_exact=canonical.get('baseline_choices', canonical['actual'])['returned'],
        two_edge=row['two_edge'], first_correct=row['first_correct'],
        single_edge_full_logp=row['single_edge_full_logp'],
    )
    if row['free']:
        trials = row['free']
        metrics.update(
            goals=fmean(e['success'] for e in trials),
            stop=fmean(e['stopped'] for e in trials),
            wrong_leaf=fmean(e['wrong_leaf_attempt'] is not None for e in trials),
            retreat=fmean(e['retreat_attempt'] is not None for e in trials),
            returned_after_retreat=fmean(e['returned_after_retreat'] for e in trials),
            capped_attempts=fmean(e['attempts'] if e['success'] else row['budget'] for e in trials),
        )
    return metrics


def free_counts(records):
    trials = [e for row in records for e in row['free']]
    if not trials:
        return None
    assert all(e['wrong_leaf_attempt'] is not None and e['retreat_attempt'] is not None
               for e in trials if e['returned_after_retreat'])
    return dict(episodes=len(trials), goals=sum(e['success'] for e in trials),
                wrong_leaf=sum(e['wrong_leaf_attempt'] is not None for e in trials),
                retreat=sum(e['retreat_attempt'] is not None for e in trials),
                returned_after_retreat=sum(e['returned_after_retreat'] for e in trials),
                stopped=sum(e['stopped'] for e in trials),
                early_stop=sum(e['stopped'] and e['wrong_leaf_attempt'] is None for e in trials),
                budget_exhausted=sum(not e['success'] and not e['stopped'] for e in trials))


def suite_results(rows, suite, block, manifest):
    arms = ('starting', *manifest['arms'][block['experiment']])
    records = {arm: [row for row in rows if row['policy']==arm and row['depth']==suite['depth']]
               for arm in arms}
    for selected in records.values():
        assert [row['seed'] for row in selected] == suite['seeds']
        assert all(len(row['free']) == suite['unforced_replicates'] for row in selected)
    values = {arm: [per_graph_metrics(row) for row in selected] for arm, selected in records.items()}
    means = {arm: {key: fmean(row[key] for row in data) for key in data[0]}
             for arm, data in values.items()}
    comparisons = [('masked', 'starting')]
    if block['experiment'] == 'dose':
        comparisons.extend([('masked', 'standard_dose'), ('standard_dose', 'starting'),
                            ('standard', 'starting'), ('masked', 'standard')])
    else:
        comparisons.extend([('tied_failures', 'starting'), ('tied_failures', 'masked')])
    n = len(suite['seeds'])
    sample = np.random.default_rng(871_200 + suite['depth']).integers(0, n, (5_000, n))
    effects = {}
    for arm, from_arm in comparisons:
        estimates = {}
        for key in means[arm]:
            differences = np.array([after[key]-before[key] for after, before
                                    in zip(values[arm], values[from_arm], strict=True)])
            estimates[key] = dict(
                change=float(differences.mean()),
                graph_bootstrap_95=np.quantile(differences[sample].mean(axis=1), [.025,.975]).tolist())
        effects[f'{arm}_vs_{from_arm}'] = estimates
    return dict(graphs=n, means=means, contrasts=effects,
                unforced_counts={arm: free_counts(selected) for arm, selected in records.items()})


def combine(blocks):
    groups = {}
    for experiment, comparison in [('dose', 'masked_vs_standard_dose'),
                                   ('reward', 'tied_failures_vs_masked')]:
        entries = [entry for entry in blocks if entry['block']['experiment'] == experiment]
        if not entries:
            continue
        suite_results = {}
        for depth in ('3', '6'):
            suite = [entry['depths'][depth]['contrasts'][comparison] for entry in entries]
            metrics = {}
            for name in suite[0]:
                by_seed = {entry['block']['rollout_seed']: unit[name]['change']
                           for entry, unit in zip(entries, suite, strict=True)}
                values = list(by_seed.values())
                metrics[name] = dict(by_rollout_seed=by_seed, mean=fmean(values),
                                     range=[min(values), max(values)],
                                     sample_sd=stdev(values) if len(values) > 1 else None)
            suite_results[depth] = metrics
        groups[experiment] = dict(comparison=comparison, rollout_seeds=len(entries), depths=suite_results)
    return groups


def run(args):
    manifest = json.loads(args.manifest.read_text())
    checksum = digest(args.manifest)
    blocks = []
    for index, block in enumerate(manifest['blocks']):
        directory = args.root / f'block-{index}'
        if not (directory/'PASSED').is_file():
            raise RuntimeError(f'Incomplete experiment block: {directory}')
        config = json.loads((directory/'config.json').read_text())
        assert config['manifest_sha256'] == checksum and config['block'] == block
        rows = read_rows(directory/'per_graph.jsonl')
        training = audit_training(manifest, block, directory)
        depths = {str(suite['depth']): suite_results(rows, suite, block, manifest)
                  for suite in manifest['suites']}
        blocks.append(dict(block=block, job=config['slurm_job_id'], training=training, depths=depths))
    result = dict(manifest_sha256=checksum, per_block=blocks, across_rollout_seeds=combine(blocks))
    write_json(args.root/'summary.json', result)
    with (args.root/'per-seed.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('experiment', 'seed', 'depth', 'arm', 'exact_return', 'alternate_exact_return',
                         'fixed_stop_exact_return', 'two_edge_prob', 'single_edge_full_logp',
                         'optimizer_steps', 'action_tokens'))
        for entry in blocks:
            block = entry['block']
            for depth, results in entry['depths'].items():
                for arm, metrics in results['means'].items():
                    training = entry['training'].get(arm, {})
                    writer.writerow((block['experiment'], block['rollout_seed'], depth, arm,
                                     metrics['exact'], metrics['alternate_exact'],
                                     metrics['fixed_stop_exact'], metrics['two_edge'],
                                     metrics['single_edge_full_logp'], training.get('optimizer_steps', 0),
                                     training.get('optimized_action_tokens', 0)))
    print(args.root/'summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    run(parser.parse_args())
