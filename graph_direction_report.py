"""Report graph-paired changes in seven-action retreat scores."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from graph_direction import VARIANTS, exact, outcome_summary, write_json


def index_rows(directory, filename='per_graph.jsonl'):
    records = defaultdict(dict)
    with (directory/filename).open() as handle:
        for line in handle:
            row = json.loads(line)
            key = row['seed'], row['goal_variant'], row['approach_variant']
            group = records[row['policy']]
            assert key not in group
            group[key] = row
    return records


def paired(before, after, seeds, variants, bootstrap):
    start, final = [], []
    for seed in seeds:
        baselines, trained = [], []
        for goal, approach in variants:
            key = seed, goal, approach
            a, b = before[key], after[key]
            assert (a['goal'], a['wrong_leaf'], a['approach']) == (
                b['goal'], b['wrong_leaf'], b['approach'])
            assert a['nodes'].keys() == b['nodes'].keys()
            for prefix in a['nodes']:
                assert a['nodes'][prefix]['legal'] == b['nodes'][prefix]['legal']
                assert a['nodes'][prefix]['correct'] == b['nodes'][prefix]['correct']
            if a['policy'] == 'starting':
                baselines.append(a['metrics'])
                trained.append(b['metrics'])
            else:
                baselines.append(outcome_summary(a['nodes'], a['nodes'], 3))
                trained.append(outcome_summary(a['nodes'], b['nodes'], 3))
        start.append({k: fmean(m[k] for m in baselines) for k in baselines[0]})
        final.append({k: fmean(m[k] for m in trained) for k in trained[0]})

    result = {}
    for metric in start[0]:
        baseline = np.array([m[metric] for m in start])
        actual = np.array([m[metric] for m in final])
        delta = actual - baseline
        result[metric] = dict(before=float(baseline.mean()), after=float(actual.mean()),
                              change=float(delta.mean()),
                              graph_bootstrap_95=np.quantile(delta[bootstrap].mean(axis=1),
                                                            [.025, .975]).tolist())
    return result


def compare_policies(records, pairs, seeds, variants=VARIANTS, *, bootstrap_seed):
    """Keep the graph as the bootstrap unit across histories and policy pairs."""
    expected = {(seed, goal, approach) for seed in seeds for goal, approach in VARIANTS}
    for policy, rows in records.items():
        if rows.keys() != expected:
            raise ValueError(f'Unexpected graph or history coverage for {policy}')
    draws = np.random.default_rng(bootstrap_seed).integers(0, len(seeds), (10_000, len(seeds)))
    return {
        f'{after}_vs_{before}': paired(records[before], records[after], seeds, variants, draws)
        for before, after in pairs
    }


def stop_log_odds(node):
    logits = node['logits']
    return logits[-1] - np.logaddexp.reduce(logits[:-1])


def stop_shift_control(before, after, seeds):
    """Fit one STOP-logit offset on wrong-leaf arrivals and test on later prefixes."""
    results = []
    for split in (0, 1):
        calibration = [key for key in before if key[0] % 2 == split]
        odds = np.array([stop_log_odds(before[key]['nodes']['']) for key in calibration])
        target = fmean(after[key]['nodes']['']['stop'] for key in calibration)
        lower, upper = -200., 200.
        for _ in range(60):
            midpoint = (lower + upper)/2
            mean = (1/(1+np.exp(-np.clip(odds+midpoint, -200, 200)))).mean()
            if mean < target:
                lower = midpoint
            else:
                upper = midpoint
        bias = (lower + upper)/2
        held_out = [key for key in before if key[0] % 2 != split]
        corrected = []
        for key in held_out:
            baseline = before[key]['nodes']
            nodes = {
                prefix: node | {'continue_prob': float(1/(1+np.exp(
                    np.clip(stop_log_odds(node)+bias, -200, 200))))}
                for prefix, node in baseline.items()
            }
            first = min(baseline['']['edge_mix'])
            corrected.append(exact(nodes, first, 3))
        assert len(calibration)+len(held_out) == len(seeds)*len(VARIANTS)
        results.append(dict(calibration_parity=split, logit_shift=bias,
                            cases=len(held_out), predicted_total=sum(corrected),
                            before_total=sum(before[key]['metrics']['canonical_exact'] for key in held_out),
                            actual_total=sum(after[key]['metrics']['canonical_exact'] for key in held_out)))
    n = sum(split['cases'] for split in results)
    baseline = sum(split['before_total'] for split in results)/n
    return dict(folds=results,
                actual_change=sum(split['actual_total'] for split in results)/n-baseline,
                stop_shift_change=sum(split['predicted_total'] for split in results)/n-baseline)


def summarize(root):
    output = {}
    for cohort in ('retrace', 'prompt'):
        directory = root/cohort
        if not (directory/'PASSED').is_file():
            raise RuntimeError(f'Incomplete cohort: {directory}')
        config = json.loads((directory/'config.json').read_text())
        audit = json.loads((directory/'archive-audit.json').read_text())
        records = index_rows(directory)
        assert records.keys() == audit.keys()
        seeds = config['suite']['seeds']
        pairs = [('starting', name) for name in records if name != 'starting']
        pairs += [(f'standard_{seed}', f'masked_{seed}') for seed in config['rollout_seeds']]
        contrasts = {}
        for name, variants in [('balanced', VARIANTS), ('original_prefixes', (VARIANTS[0],))]:
            contrasts[name] = compare_policies(records, pairs, seeds, variants, bootstrap_seed=830_130)
        means = {}
        for suite, values in contrasts.items():
            means[suite] = {}
            for after, before in (('masked', 'starting'), ('standard', 'starting'), ('masked', 'standard')):
                runs = []
                for seed in config['rollout_seeds']:
                    reference = before if before == 'starting' else f'{before}_{seed}'
                    runs.append(values[f'{after}_{seed}_vs_{reference}'])
                means[suite][f'{after}_vs_{before}'] = aggregate(runs)
        stop_control = {arm: stop_shift_control(records['starting'], rows, seeds)
                        for arm, rows in records.items() if arm != 'starting'}
        output[cohort] = dict(config=config, audit=audit, contrasts=contrasts,
                              descriptive_seed_means=means, crossfit_stop_shift=stop_control)
    write_json(root/'summary.json', output)
    with (root/'paired.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('cohort','suite','contrast','metric','before','after','change','lower_95','upper_95'))
        for cohort, block in output.items():
            for suite, contrasts in block['contrasts'].items():
                for label, metrics in contrasts.items():
                    for metric, values in metrics.items():
                        writer.writerow((cohort, suite, label, metric, values['before'], values['after'],
                                         values['change'], *values['graph_bootstrap_95']))
    print(root/'summary.json')


def aggregate(runs):
    metrics = {}
    for metric in runs[0]:
        changes = [run[metric]['change'] for run in runs]
        metrics[metric] = dict(mean_change=fmean(changes), range=[min(changes), max(changes)])
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summarize(parser.parse_args().root)
