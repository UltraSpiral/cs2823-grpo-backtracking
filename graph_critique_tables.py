"""Generate the manuscript endpoint and free-search tables from saved records."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

FROM = Path('runs/direction-audit/archived-endpoints.csv')
RECIPES = {'prompt': 'Prompt only', 'shortest': 'Shortest-path', 'retrace': 'Retracing'}
ARM_LABELS = {'starting': 'Shared start', 'standard': 'Standard',
              'standard_dose': 'Dose-matched standard', 'masked': 'Masked'}
CORE_COLUMNS = {
    'original_trace_logp_nats': 'Full vocab.',
    'alphabet_trace_logp_nats': 'A--G',
    'first_turn': 'First turn',
    'two_edge_mass': 'Two-edge',
    'exact_return': 'Exact',
    'fixed_stop_return': 'Fixed STOP',
}
CSV_FIELDS = ('block', 'recipe', 'rollout_seed', 'depth', 'arm', 'graphs', 'first_turn',
              'two_edge_mass', 'original_trace_logp_nats', 'alphabet_trace_logp_nats',
              'exact_return', 'fixed_stop_return', 'free_trials', 'free_goals',
              'free_goals_after_dead', 'free_stops')


def load(path):
    return json.loads(path.read_text())


def archived_core(runs, core_path=None):
    core = load(core_path or runs/'matched-protocol-summary.json')
    for recipe, pairs in core['recipes'].items():
        free = load(runs/'remaining-analyses'/f'free-{recipe}'/'summary.json')
        for seed, pair in sorted(pairs.items()):
            for depth, suite in pair['sampled_summary'].items():
                for arm, policy in suite['policies'].items():
                    mean = policy['mean']
                    exact = pair['exact_summary'][depth][arm]
                    searched = free[depth]['starting' if arm == 'starting' else f'{arm}_{seed}']
                    yield dict(block='exploratory core', recipe=recipe, rollout_seed=seed,
                               depth=depth, arm=arm, graphs=suite['graphs'],
                               first_turn=mean['first_correct_prob'],
                               two_edge_mass=mean['continuation_correct_prob'],
                               original_trace_logp_nats=mean['continuation_single_full_logp'],
                               alphabet_trace_logp_nats=mean['continuation_single_alphabet_logp'],
                               exact_return=exact['actual']['returned'],
                               fixed_stop_return=exact.get('baseline_stop', exact['actual'])['returned'],
                               free_trials=searched['attempts'], free_goals=searched['successes'],
                               free_stops=searched['stops'])


def archived_frozen(runs):
    root = runs/'review-experiments'/'results'
    for i, unit in enumerate(load(root/'summary.json')['per_block']):
        block = unit['block']
        recoveries = Counter()
        with (root/f'block-{i}'/'per_graph.jsonl').open() as handle:
            for line in handle:
                record = json.loads(line)
                key = str(record['depth']), record['policy']
                recoveries[key] += sum(e['success'] and e['wrong_leaf_attempt'] is not None
                                       for e in record['free'])
        for depth, summary in unit['depths'].items():
            for arm, mean in summary['means'].items():
                row = dict(block=f'frozen {block["experiment"]}', recipe=block['recipe'],
                           rollout_seed=block['rollout_seed'], depth=depth, arm=arm,
                           graphs=summary['graphs'], first_turn=mean['first_correct'],
                           two_edge_mass=mean['two_edge'],
                           original_trace_logp_nats=mean['single_edge_full_logp'],
                           exact_return=mean['exact'], fixed_stop_return=mean['fixed_stop_exact'])
                searched = summary['unforced_counts'][arm]
                if searched:
                    row.update(free_trials=searched['episodes'], free_goals=searched['goals'],
                               free_goals_after_dead=recoveries[depth, arm], free_stops=searched['stopped'])
                yield row


def write_archive(path, runs, core_path=None):
    rows = [*archived_core(runs, core_path), *archived_frozen(runs)]
    assert len(rows) == 104
    assert all(0 <= row['exact_return'] <= 1 and 0 <= row['fixed_stop_return'] <= 1 for row in rows)
    with path.open('w', newline='') as handle:
        output = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        output.writeheader()
        output.writerows(rows)


def core_rows(rows):
    selected = [row for row in rows if row['block'] == 'exploratory core' and row['depth'] == '3']
    for recipe, label in RECIPES.items():
        starts = {row['rollout_seed']: row for row in selected
                  if row['recipe'] == recipe and row['arm'] == 'starting'}
        for arm in ('standard', 'masked'):
            trained = [row for row in selected if row['recipe'] == recipe and row['arm'] == arm]
            assert len(trained) == len(starts) == 3
            means = []
            for field in CORE_COLUMNS:
                change = fmean(float(row[field])-float(starts[row['rollout_seed']][field])
                               for row in trained)
                means.append(f'{change:+.2f}' if 'nats' in field else f'{100*change:+.2f}')
            yield ' & '.join([label, ARM_LABELS[arm], *means]) + r' \\'


def free_rows(rows):
    selected = [row for row in rows if row['block'] == 'frozen dose' and row['depth'] == '3']
    for arm in ('starting', 'masked', 'standard_dose', 'standard'):
        trials = [row for row in selected if row['arm'] == arm]
        assert len(trials) == 4
        if arm == 'starting':
            assert all(all(trial[k] == trials[0][k] for k in (
                'free_trials', 'free_goals', 'free_goals_after_dead', 'free_stops')) for trial in trials)
            trials = trials[:1]
        n, goals, after_dead, stopped = (
            sum(int(row[field]) for row in trials)
            for field in ('free_trials', 'free_goals', 'free_goals_after_dead', 'free_stops')
        )
        yield ' & '.join([ARM_LABELS[arm], *(f'{value:,}' for value in (
            n, goals, goals-after_dead, after_dead, stopped, n-goals-stopped))]) + r' \\'


def write(output, archive):
    with archive.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    output.write_text('\n'.join([
        r'\newcommand{\CoreEndpointsTable}{%',
        r'\begin{table}[htbp]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
        r'\caption{Exploratory depth-3 changes from each shared start. Values are descriptive',
        r'means of three rollout seeds. Trace scores are canonical-edge log probability',
        r'changes in nats per token. Other columns are percentage-point changes.}',
        r'\begin{tabular}{llrrrrrr}', r'\toprule',
        r' & & \multicolumn{2}{c}{Canonical trace} & & & & \\',
        r'\cmidrule(lr){3-4}',
        ' & '.join(('Start', 'Arm', *CORE_COLUMNS.values())) + r' \\',
        r'\midrule', *core_rows(rows), r'\bottomrule', r'\end{tabular}',
        r'\label{tab:core-endpoints}', r'\end{table}}', '',
        r'\newcommand{\FrozenFreeTable}{%',
        r'\begin{table}[htbp]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
        r'\caption{Unforced search on the frozen depth-3 retracing suite. The three trained',
        r'rows pool four rollout seeds. The shared start is counted once. Each policy',
        r'has eight draws per graph.}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
        r'Policy & Trials & Goals & Goals without DEAD & Goals after DEAD & STOP & Budget \\',
        r'\midrule', *free_rows(rows), r'\bottomrule', r'\end{tabular}',
        r'\label{tab:frozen-free}', r'\end{table}}', ''
    ]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('paper/critique-tables.tex'))
    parser.add_argument('--archive', type=Path, default=FROM)
    parser.add_argument('--rebuild-archive', action='store_true')
    parser.add_argument('--core', type=Path, help='Core summary to use with --rebuild-archive')
    args = parser.parse_args()
    if args.rebuild_archive:
        write_archive(args.archive, Path('runs'), args.core)
    write(args.output, args.archive)
