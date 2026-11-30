"""Export the matched-grid results and audit the proposed masked subsets."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from graph_env import advantages

RECIPES = {'prompt': 'Prompt only', 'shortest': 'Shortest-path SFT',
           'retrace': 'Post-goal retracing SFT'}
ARMS = ('standard', 'masked')
PLOT_FIELDS = (
    ('two_edge', 'Correct continuation action'),
    ('exact_return', 'Exact return to fork'),
    ('fixed_stop', 'Exact return with STOP fixed'),
)


def add_effect(row, label, estimate, change_key='mean', in_pp=True):
    multiplier = 100 if in_pp else 1
    suffix = '_pp' if in_pp else ''
    row[f'{label}_change{suffix}'] = multiplier * estimate[change_key]
    lower, upper = estimate['graph_bootstrap_95']
    row[f'{label}_lo{suffix}'] = multiplier * lower
    row[f'{label}_hi{suffix}'] = multiplier * upper


def grid_rows(summary):
    rows = []
    for recipe in RECIPES:
        for seed, pair in sorted(summary['recipes'][recipe].items()):
            for depth in ('3', '6'):
                sample = pair['sampled_summary'][depth]['policies']
                exact = pair['exact_summary'][depth]
                for arm in ARMS:
                    counts = sample[arm]['outcome_counts']
                    assert sum(counts.values()) == 4096
                    training = pair['training'][arm]
                    row = dict(recipe=recipe, seed=int(seed), depth=int(depth), arm=arm,
                               evaluation_job=pair['evaluation_job'],
                               exact_job=pair['diagnostic_job'],
                               training_rollouts=576, retained_training=training['retained'],
                               contributing_training=training['contributing'],
                               active_groups=training['group_statuses'].get('active', 0),
                               goal_variation_groups=training['goal_variation_groups'],
                               baseline_exact_return=exact['starting']['actual']['returned'],
                               exact_return=exact[arm]['actual']['returned'],
                               fixed_stop_return=exact[arm]['baseline_stop']['returned'],
                               baseline_exact_stop=exact['starting']['actual']['stop'],
                               exact_stop=exact[arm]['actual']['stop'],
                               **{f'sampled_{key}': value for key, value in counts.items()})
                    effects = sample[arm]['paired_vs_starting']
                    for label, stored in (('first_turn', 'first_correct_prob'),
                                          ('two_edge', 'continuation_correct_prob'),
                                          ('sampled_return', 'return_rate')):
                        add_effect(row, label, effects[stored], 'change')
                    add_effect(row, 'canonical_logp', effects['continuation_single_full_logp'],
                               'change', in_pp=False)
                    for label, stored in (('exact_return', 'total_change'),
                                          ('fixed_stop', 'choice_change_at_baseline_stop'),
                                          ('stop_component', 'stop_change_at_trained_choices')):
                        add_effect(row, label, exact[arm][stored])
                    rows.append(row)
    assert len(rows) == 36
    return rows


def audit_subsets(summary, run_root):
    rows = []
    for recipe in RECIPES:
        for seed, pair in sorted(summary['recipes'][recipe].items()):
            model = Path(pair['checkpoints']['masked'])
            metrics = run_root / model.parents[1].name / 'masked' / 'metrics.jsonl'
            with metrics.open() as handle:
                groups = [record for line in handle
                          if (record := json.loads(line))['event'] == 'trajectories']
            assert len(groups) == 12
            for subset in ('masked', 'success_only', 'failure_only'):
                counts = Counter()
                rewards = set()
                eligible = contributing = 0
                for group in groups:
                    raw = group['episodes']
                    assert len(raw) == 48
                    assert group['retained'] == [i for i, outcome in enumerate(raw)
                                                  if not outcome['backward']]
                    outcomes = [SimpleNamespace(reward=o['reward'], backward=o['backward'])
                                for o in raw if subset == 'masked'
                                or o['success'] == (subset == 'success_only')]
                    retained, _, status = advantages(outcomes, masked=True)
                    counts[status] += 1
                    eligible += len(retained)
                    rewards.update(outcomes[i].reward for i in retained)
                    if status == 'active':
                        contributing += len(retained)
                if subset == 'masked':
                    actual = pair['training']['masked']
                    assert (eligible, contributing) == (actual['retained'], actual['contributing'])
                rows.append(dict(recipe=recipe, seed=int(seed), subset=subset, raw_groups=len(groups),
                                 raw_rollouts=sum(len(g['episodes']) for g in groups),
                                 eligible_rollouts=eligible, contributing_rollouts=contributing,
                                 active_groups=counts['active'], flat_groups=counts['flat'],
                                 too_few_groups=counts['too_few'],
                                 min_retained_reward=min(rewards) if rewards else '',
                                 max_retained_reward=max(rewards) if rewards else ''))
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    colors = {'standard': '#2364A0', 'masked': '#C55520'}
    markers = {'standard': 's', 'masked': 'o'}
    fig, axes = plt.subplots(2, 3, sharey=True, figsize=(10.6, 5.3))
    for i, depth in enumerate((3, 6)):
        for j, (metric, title) in enumerate(PLOT_FIELDS):
            ax = axes[i, j]
            shown = [row for row in rows if row['depth'] == depth]
            for r, recipe in enumerate(RECIPES):
                if r % 2 == 0:
                    ax.axhspan(r - .49, r + .49, color='#F2F5F8', zorder=0)
                for arm, offset in zip(ARMS, (-.21, .21), strict=True):
                    selected = [row for row in shown if row['recipe'] == recipe and row['arm'] == arm]
                    for seed_offset, row in zip((-.11, 0, .11), sorted(selected, key=lambda x: x['seed']),
                                                strict=True):
                        mean = row[f'{metric}_change_pp']
                        below, above = row[f'{metric}_lo_pp'], row[f'{metric}_hi_pp']
                        ax.errorbar(mean, r + offset + seed_offset, xerr=[[mean - below], [above - mean]],
                                    fmt=markers[arm], color=colors[arm], ms=4, elinewidth=.9,
                                    capsize=1.8, zorder=3)
            ax.axvline(0, color='#526070', linewidth=.85, linestyle='--', zorder=2)
            ax.set_title(f'{title}\nDepth {depth}', fontsize=10, loc='left', pad=8)
            ax.set_yticks(range(3), list(RECIPES.values()))
            ax.set_ylim(2.55, -.55)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis='x', linewidth=.5, color='#DBE1E8')
            ax.tick_params(axis='y', length=0)
            ax.tick_params(axis='x', labelsize=9)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#BDC7D2')
    fig.legend(handles=[Line2D([], [], color=colors[arm], marker=markers[arm], linestyle='',
                               label=f'{arm.capitalize()} GRPO') for arm in ARMS],
               loc='lower center', bbox_to_anchor=(.56, .01), ncols=2, frameon=False)
    fig.text(.56, .10, 'Change from the starting policy (percentage points)',
             ha='center', fontsize=10)
    fig.suptitle('Backtracking after the forced first turn', x=.17, y=.97,
                 ha='left', fontsize=15, fontweight='bold')
    fig.text(.17, .915, 'Each point is a training seed. Bars are 95% paired graph-bootstrap intervals.',
             fontsize=9.5, color='#465361')
    fig.subplots_adjust(left=.17, bottom=.19, right=.985, top=.82, wspace=.18, hspace=.55)
    fig.savefig(path)
    plt.close(fig)


def run(args):
    summary = json.loads(args.summary.read_text())
    grid = grid_rows(summary)
    audit = audit_subsets(summary, args.summary.parent)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'per-seed-grid.csv', grid)
    write_csv(args.output/'masked-subset-audit.csv', audit)
    plot(args.output/'backtracking-effects.pdf', grid)
    for name in ('masked', 'success_only', 'failure_only'):
        subset = [row for row in audit if row['subset'] == name]
        print(name, {key: sum(row[key] for row in subset) for key in (
            'raw_groups', 'eligible_rollouts', 'contributing_rollouts', 'active_groups',
            'flat_groups', 'too_few_groups')})
    print(f'Exported {len(grid)} grid rows and {len(audit)} subset audit rows to {args.output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=Path('runs/matched-protocol-summary.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/paper-results'))
    run(parser.parse_args())
