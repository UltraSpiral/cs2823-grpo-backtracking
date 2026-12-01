"""Render the frozen nested-fork results as manuscript tables."""
import argparse
import json
from pathlib import Path


def pct(value):
    return f'{100*value:.2f}'


def change(values):
    lo, hi = values['graph_bootstrap_95']
    return f"{100*values['change']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def policy_rows(report):
    yield 'Shared start', 'starting', None
    for arm in ('standard', 'masked'):
        for seed, row in report['paired_by_seed'].items():
            yield f'{arm.capitalize()} {seed}', f'{arm}_{seed}', row[f'{arm}_vs_starting']['history_score']


def tables(report):
    policies = report['policies']
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    yield (r'\caption{Choices at the matched inner fork. Correct-exit rates are percentages. '
           r'The history score and changes are in percentage points. The intervals resample layouts.}')
    yield r'\begin{tabular}{lrrrr}'
    yield r'\toprule'
    yield (r'Policy & \shortstack{Try sibling\\when correct} & \shortstack{Go outward\\when correct} & '
           r'\shortstack{History\\score} & Change [95\% interval] \\')
    yield r'\midrule'
    for display, label, delta in policy_rows(report):
        means = policies[label]['means']
        cells = [display, pct(means['inner_available_fork_inner_given_legal']),
                 pct(means['outer_available_fork_outer_given_legal']), pct(means['history_score']),
                 change(delta) if delta is not None else '--']
        yield ' & '.join(cells) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:nested-choices}'
    yield r'\end{table}'
    yield ''
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    start_counts = policies['starting']['counts']
    trials = sum(start_counts[case]['trials'] for case in ('inner_available', 'outer_available'))
    free_trials = start_counts['free']['trials']
    yield (r'\caption{Raw counts with every recovery move chosen by the policy. Each policy '
           rf'has {trials:,} runs from matched dead ends and {free_trials:,} free runs from the start. '
           r'The first three columns count runs from matched dead ends.}')
    yield r'\begin{tabular}{lrrrrr}'
    yield r'\toprule'
    yield (r'Policy & \shortstack{Reached\\inner fork} & \shortstack{Correct\\first exit} & '
           r'\shortstack{Reached\\goal} & \shortstack{Free goals\\after DEAD} & '
           r'\shortstack{Free goals\\without DEAD} \\')
    yield r'\midrule'
    for display, label, _ in policy_rows(report):
        counts = policies[label]['counts']
        matched = [counts[case] for case in ('inner_available', 'outer_available')]
        assert sum(row['trials'] for row in matched) == trials and counts['free']['trials'] == free_trials
        values = [sum(row[key] for row in matched) for key in ('reached_inner', 'correct_first_exit', 'success')]
        values.extend(counts['free'][key] for key in ('goal_after_dead', 'goal_without_dead'))
        yield ' & '.join((display, *(f'{value:,}' for value in values))) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:nested-recovery}'
    yield r'\end{table}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = json.loads(args.summary.read_text())
    args.output.write_text('\n'.join(tables(result)) + '\n')
