"""Training dose and seed variation in the transfer comparisons (CPU, chosen after the results).

For every comparison of Table followup (start x scoring rule), this reads the finished runs and reports:
  - optimizer updates per run: groups that produced an update, out of 192, and attempts per update;
  - the change in the retreat-continuation probability (group 0 to 192) for each GRPO seed;
  - a seed-level 95% t-interval for each method's change (three seeds, 2 degrees of freedom);
  - the standard GRPO change by group 48, the first evaluation;
  - the frozen decision rules applied to the seed-level intervals instead of the test-graph intervals;
  - pooled over the comparisons whose positive control passes at the seed level: every masked run's change,
    a t-interval over those runs, and how they compare with the standard runs.

The frozen verdicts are not changed; this is a sensitivity analysis. It first checks that it reproduces
the published graph-level changes in runs/paper-results/followup.json.

    python -m backtracking.robustness
"""
import argparse
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev

from backtracking.common import write_json


GRIDS = (  # (results root, manifest, default scoring rule), in the order of Table followup
    ('runs/transfer/results', 'runs/transfer/manifest.json', 'original'),
    ('runs/resume/old-tied', 'runs/resume/old-tied.json', None),
    ('runs/resume/new-starts', 'runs/resume/new-starts.json', None),
)


ARMS = ('standard', 'masked')


SEEDS = (42, 43, 44)


PRIMARY = 'post_turn_backward_given_legal'


T_975 = {2: 4.302652729696142, 5: 2.570581835636314, 8: 2.306004135204166, 11: 2.200985160082949,
         14: 2.1447866879169273, 17: 2.1098155778331806}  # 97.5th percentiles of Student's t, by degrees of freedom


def seed_interval(values):
    mean = fmean(values)
    half = T_975[len(values) - 1] * stdev(values) / sqrt(len(values))
    return dict(mean=mean, interval_95=[mean - half, mean + half])


def pooled(rows):
    """Masked runs from every comparison whose positive control passes at the seed level."""
    kept = [r for r in rows if r['seed_level_verdict'] != 'inconclusive: positive control failed']
    masked = [x for r in kept for x in r['arms']['masked']['per_seed']]
    standard = [x for r in kept for x in r['arms']['standard']['per_seed']]
    smallest_control = min(r['arms']['standard']['seed_level']['mean'] for r in kept)
    summary = seed_interval(masked)
    return dict(comparisons=[[r['start'], r['reward']] for r in kept], masked_runs=masked, masked=summary,
                smallest_standard_mean=smallest_control,
                below_quarter_of_smallest_control=summary['interval_95'][1] < .25 * smallest_control,
                largest_masked_run=max(masked), smallest_standard_run=min(standard),
                masked_updates=[d['updates'] for r in kept for d in r['arms']['masked']['dose']],
                standard_updates=[d['updates'] for r in kept for d in r['arms']['standard']['dose']])


def verdict(standard, masked):
    """The frozen rules of backtracking/transfer.py, applied to whichever intervals are passed in."""
    if not (standard['mean'] >= .05 and standard['interval_95'][0] > 0):
        return 'inconclusive: positive control failed'
    if masked['interval_95'][0] > 0:
        return 'transfer'
    if masked['interval_95'][1] < .25 * standard['mean']:
        return 'no meaningful transfer'
    return 'inconclusive'


def updates(directory):
    groups = [json.loads(line) for line in open(directory / 'metrics.jsonl')]
    groups = [g for g in groups if g.get('event') == 'group']
    active = [g for g in groups if g['status'] == 'active']
    return dict(groups=len(groups), updates=len(active),
                attempts_per_update=fmean(g['contributing'] for g in active) if active else 0.)


def primary(directory, group):
    return json.loads((directory / f'group-{group}' / 'summary.json').read_text())['audit_means'][PRIMARY]


def analyse():
    published = json.loads(Path('runs/paper-results/followup.json').read_text())['rows']
    rows = []
    for root, manifest_path, default_reward in GRIDS:
        manifest = json.loads(Path(manifest_path).read_text())
        for start in manifest['starts']:
            row = dict(start=start.get('source_label', start['label']), reward=start.get('reward', default_reward), arms={})
            for arm in ARMS:
                runs = [Path(root) / f"{start['label']}-{arm}-{seed}" for seed in SEEDS]
                assert all((r / 'PASSED').is_file() for r in runs), runs
                change = [primary(r, 192) - primary(r, 0) for r in runs]
                row['arms'][arm] = dict(per_seed=change, seed_level=seed_interval(change),
                                        by_group_48=fmean(primary(r, 48) - primary(r, 0) for r in runs),
                                        dose=[updates(r) for r in runs])
            match, = [p for p in published if p['start'] == row['start'] and p['reward'] == row['reward']]
            for arm in ARMS:
                assert isclose(row['arms'][arm]['seed_level']['mean'], match[arm]['change'], abs_tol=1e-12), (row['start'], arm)
            row['frozen_verdict'] = match['verdict']
            row['graph_level'] = {arm: match[arm] for arm in ARMS}
            row['seed_level_verdict'] = verdict(row['arms']['standard']['seed_level'], row['arms']['masked']['seed_level'])
            rows.append(row)
    assert len(rows) == len(published)
    return rows


def table(rows):
    short = {'inconclusive: positive control failed': 'control failed', 'no meaningful transfer': 'none',
             'inconclusive': 'inconclusive', 'transfer': 'transfer'}
    pp = lambda x: f'{100 * x:+.1f}'
    interval = lambda s: f"{pp(s['mean'])} [{pp(s['interval_95'][0])}, {pp(s['interval_95'][1])}]"
    body = []
    for row in rows:
        recipe = 'Resume' if row['start'].startswith('resume') else 'Retrace'
        seed = row['start'].split('seed')[1].split('-')[0]
        dose = {arm: [d['updates'] for d in row['arms'][arm]['dose']] for arm in ARMS}
        cells = [f'{recipe} {seed}', row['reward'],
                 f"{min(dose['standard'])}--{max(dose['standard'])}", f"{min(dose['masked'])}--{max(dose['masked'])}",
                 ', '.join(pp(x) for x in row['arms']['standard']['per_seed']),
                 ', '.join(pp(x) for x in row['arms']['masked']['per_seed']),
                 interval(row['arms']['standard']['seed_level']), interval(row['arms']['masked']['seed_level']),
                 f"{short[row['frozen_verdict']]} / {short[row['seed_level_verdict']]}"]
        body.append(' & '.join(cells) + r' \\')
    return ['% Generated by backtracking/robustness.py. Do not edit.',
            r'\newcommand{\RobustnessTable}{%', r'\begin{table}[htbp]', r'\centering\scriptsize',
            r"\caption{Training dose and seed variation in every transfer comparison of Table~\ref{tab:followup}. "
            r"``Updates'' is the range over the three GRPO seeds of the number of groups, out of 192, that produced an "
            r'optimizer step; masked GRPO skips a group when fewer than two attempts remain after removing those with a '
            r'backward move or when the remaining attempts all score the same. The per-seed columns give the change for each seed '
            r'in the retreat-continuation probability from group 0 to group 192, in points. The seed-level intervals are '
            r'95\% $t$-intervals over the three seeds (2 degrees of freedom). The verdict column gives the frozen verdict '
            r'(test-graph intervals) and the verdict from the same rules applied to the seed-level intervals; '
            r"``none'' means no meaningful transfer. This analysis was chosen after the results.}",
            r'\setlength{\tabcolsep}{2.5pt}', r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{llrrllllc}', r'\toprule',
            r' & & \multicolumn{2}{c}{Updates} & \multicolumn{2}{c}{Change per seed} & \multicolumn{2}{c}{Seed-level change [95\%]} & \\',
            r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
            r'Start & Scoring & Std. & Masked & Standard & Masked & Standard & Masked & Verdict \\',
            r'\midrule', *body, r'\bottomrule', r'\end{tabular}}', r'\label{tab:robustness}', r'\end{table}}']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=Path('runs/paper-results/robustness.json'))
    parser.add_argument('--tex', type=Path, default=Path('paper/robustness-tables.tex'))
    args = parser.parse_args(argv)
    rows = analyse()
    summary = pooled(rows)
    write_json(args.output, dict(rows=rows, pooled=summary))
    args.tex.write_text('\n'.join(table(rows)) + '\n')
    for row in rows:
        s, m = row['arms']['standard'], row['arms']['masked']
        print(f"{row['start']:28s} {row['reward']:8s} updates std {[d['updates'] for d in s['dose']]} "
              f"masked {[d['updates'] for d in m['dose']]} (attempts/update {fmean(d['attempts_per_update'] for d in m['dose']):.0f}); "
              f"std by g48 {100 * s['by_group_48']:+.1f} final {100 * s['seed_level']['mean']:+.1f}; "
              f"masked seed-level {100 * m['seed_level']['mean']:+.1f} "
              f"[{100 * m['seed_level']['interval_95'][0]:+.1f}, {100 * m['seed_level']['interval_95'][1]:+.1f}]; "
              f"verdict {row['frozen_verdict']} / seed-level {row['seed_level_verdict']}")
    m = summary['masked']
    print(f"pooled over {len(summary['comparisons'])} comparisons with a seed-level control: {len(summary['masked_runs'])} masked runs, "
          f"mean {100 * m['mean']:+.1f} [{100 * m['interval_95'][0]:+.1f}, {100 * m['interval_95'][1]:+.1f}], "
          f"range {100 * min(summary['masked_runs']):+.1f} to {100 * summary['largest_masked_run']:+.1f}; smallest standard run "
          f"{100 * summary['smallest_standard_run']:+.1f}; below a quarter of the smallest control mean "
          f"({100 * summary['smallest_standard_mean'] / 4:.1f}): {summary['below_quarter_of_smallest_control']}")
    print(args.output, args.tex)


if __name__ == '__main__':
    main()
