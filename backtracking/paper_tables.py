"""Manuscript results from saved records: rebuild the matched-grid summary, export the figure and
per-seed tables, write the critique tables, and summarize the follow-up analyses.

python -m backtracking.paper_tables {rebuild,export,critique,supplement} ...
"""
import argparse
import csv
import json
import sys
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import fmean, median
from types import SimpleNamespace

import numpy as np

from backtracking import returns

from backtracking.env import ACTIONS, advantages, select_update_terms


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
    from backtracking import followups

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
    return records, followups.followup_summarize(records)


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
        outcomes = {'starting': dict(actual=returns.exact_outcomes(starting, starting, steps))}
        for arm in ARMS:
            assert starting.keys() == nodes[arm].keys()
            assert all(starting[prefix][2].keys() == nodes[arm][prefix][2].keys()
                       for prefix in starting)
            outcomes[arm] = returns.decompose(starting, nodes[arm], steps)
        assert outcomes == row['policies']
        row['policies'] = outcomes
    return records, {str(suite['depth']): returns.summarize(records, suite['depth'], LABELS)
                     for suite in suites}


def graph_changes(sampled, exact, suites):
    from backtracking import followups

    result = {}
    for suite in suites:
        depth = suite['depth']
        start = [followups.metrics(row) for row in sampled['starting'] if row['depth'] == depth]
        entries = [row['policies'] for row in exact if row['depth'] == depth]
        result[str(depth)] = {}
        for arm in ARMS:
            end = [followups.metrics(row) for row in sampled[arm] if row['depth'] == depth]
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
    from backtracking import followups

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
            assert sampled_config['bootstrap_seed'] == followups.BOOTSTRAP_SEED
            assert sampled_config['bootstrap_draws'] == followups.BOOTSTRAP_DRAWS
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


def _rebuild(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--output', type=Path, default=Path('runs/matched-protocol-rebuilt.json'))
    args = parser.parse_args(argv)
    result = rebuild(args.runs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(args.output)


EXPORT_RECIPES = {'prompt': 'Prompt only', 'shortest': 'Shortest-path SFT',
           'retrace': 'Post-goal retracing SFT'}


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
    for recipe in EXPORT_RECIPES:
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
    for recipe in EXPORT_RECIPES:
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
            for r, recipe in enumerate(EXPORT_RECIPES):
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
            ax.set_yticks(range(3), list(EXPORT_RECIPES.values()))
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


def export_run(args):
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


def _export(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=Path('runs/matched-protocol-summary.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/paper-results'))
    export_run(parser.parse_args(argv))


FROM = Path('runs/direction-audit/archived-endpoints.csv')


TABLE_RECIPES = {'prompt': 'Prompt only', 'shortest': 'Shortest-path', 'retrace': 'Retracing'}


ARM_LABELS = {'starting': 'Shared start', 'standard': 'Standard',
              'standard_dose': 'Dose-matched standard', 'masked': 'Masked'}


CORE_COLUMNS = {
    'original_trace_logp_nats': 'Full vocab.',
    'alphabet_trace_logp_nats': 'A--G',
    'first_turn': 'Turn back',
    'two_edge_mass': 'Next two',
    'exact_return': 'Return',
    'fixed_stop_return': 'STOP fixed',
}


CSV_FIELDS = ('block', 'recipe', 'rollout_seed', 'depth', 'arm', 'graphs', 'first_turn',
              'two_edge_mass', 'original_trace_logp_nats', 'alphabet_trace_logp_nats',
              'exact_return', 'fixed_stop_return', 'free_trials', 'free_goals',
              'free_goals_after_dead', 'free_stops')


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
    for recipe, label in TABLE_RECIPES.items():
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
        r"\caption{Change from each starting model on three-step branches, averaged over three seeds.",
        r"``Turn back'' is the probability of turning back at DEAD; ``Next two'' is the probability of the next",
        r"two correct moves after the turn; ``Return'' is the probability of completing the walk back to the fork,",
        r"and ``STOP fixed'' recomputes it with the starting model's STOP probabilities (percentage points). The",
        r"``canonical trace'' columns are the original proposal's score, in nats per move (Appendix~\ref{sec:core-details}).}",
        r'\begin{tabular}{llrrrrrr}', r'\toprule',
        r' & & \multicolumn{2}{c}{Canonical trace} & & & & \\',
        r'\cmidrule(lr){3-4}',
        ' & '.join(('Start', 'Method', *CORE_COLUMNS.values())) + r' \\',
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


def _critique(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('paper/critique-tables.tex'))
    parser.add_argument('--archive', type=Path, default=FROM)
    parser.add_argument('--rebuild-archive', action='store_true')
    parser.add_argument('--core', type=Path, help='Core summary to use with --rebuild-archive')
    args = parser.parse_args(argv)
    if args.rebuild_archive:
        write_archive(args.archive, Path('runs'), args.core)
    write(args.output, args.archive)


SUPPLEMENT_RECIPES = ('prompt', 'shortest', 'retrace')


MODES = ('standard', 'masked')


def read(path):
    return json.loads(path.read_text())


def checked_result(directory):
    if not (directory/'PASSED').is_file():
        raise RuntimeError(f'Incomplete analysis at {directory}')
    return read(directory/'summary.json')


def capped_attempts(records):
    return fmean(trial['attempts'] if trial['success'] else row['budget']
                 for row in records for trial in row['rollouts'])


def unforced(root, core, recipes=SUPPLEMENT_RECIPES):
    response = {}
    for recipe in recipes:
        destination = root/f'free-{recipe}'
        stats = checked_result(destination)
        config = read(destination/'config.json')
        assert config['suites']==core['held_out_suites']
        with (destination/'per_graph.jsonl').open() as handle:
            raw=[json.loads(line) for line in handle]
        assert len(raw)==7*256
        assert len({(r['policy'],r['depth'],r['graph_seed']) for r in raw})==len(raw)
        response[recipe]={}
        for suite in config['suites']:
            depth=str(suite['depth'])
            by_policy=stats[depth]
            baseline_rows=[r for r in raw if str(r['depth'])==depth and r['policy']=='starting']
            baseline_cost=[capped_attempts([row]) for row in baseline_rows]
            for label,entry in by_policy.items():
                records=[r for r in raw if str(r['depth'])==depth and r['policy']==label]
                assert [r['graph_seed'] for r in records]==suite['seeds']
                assert all(len(r['rollouts'])==config['rollout_replicates'] for r in records)
                trials=[trial for row in records for trial in row['rollouts']]
                assert sum(trial['success'] for trial in trials)==entry['successes']
                assert len(trials)==entry['attempts']==1024
                assert all(e['moves']+e['invalid']+e['stopped']==e['attempts']<=suite['budget']
                           for e in trials)
                assert all(e['success'] or e['stopped'] or e['attempts']==suite['budget']
                           for e in trials)
                entry['mean_capped_attempts']=capped_attempts(records)
                if label!='starting':
                    delta=[capped_attempts([row])-before
                           for row,before in zip(records,baseline_cost,strict=True)]
                    entry['paired_vs_starting']['capped_attempts']=paired_interval(
                        delta,981_600+suite['depth'])
                entry['stop_rate']=entry['stops']/entry['attempts']
                entry['success_with_backtracking']=entry['successes']-entry['success_without_backtracking']
            averaged = {}
            for mode in MODES:
                policies=[by_policy[f'{mode}_{seed}'] for seed in SEEDS]
                means={key:fmean(p[key] for p in policies) for key in (
                    'success_rate','backtracking_rate','valid_action_rate','mean_capped_attempts','stop_rate')}
                successes=sum(p['successes'] for p in policies)
                means['pooled_moves_given_success']=(
                    sum(p['successes']*p['mean_moves_given_success'] for p in policies if p['successes'])
                    /successes if successes else None)
                means['successes']=successes
                means['success_with_backtracking']=sum(p['success_with_backtracking'] for p in policies)
                means['attempts']=sum(p['attempts'] for p in policies)
                averaged[mode]=means
            response[recipe][depth]=dict(per_seed=by_policy, training_seed_means=averaged)
    return response


def gradients(root):
    data=checked_result(root/'alignment')
    assert set(data)==set(map(str,SEEDS))
    summary={}
    for seed, checkpoints in data.items():
        summary[seed]={}
        for phase,entry in checkpoints.items():
            rows=entry['trajectory_projections']
            assert rows and len(entry['target_graphs'])==16
            values={}
            for label in rows[0]['projections']:
                signed=[r['projections'][label]['weighted_dot'] for r in rows]
                cosines=[r['projections'][label]['cosine'] for r in rows]
                assert all(isfinite(x) for x in signed+cosines)
                values[label]=dict(group_dot=sum(signed),
                                   positive=sum(x>0 for x in signed),
                                   negative=sum(x<0 for x in signed),
                                   median_absolute_cosine=median(map(abs,cosines)),
                                   success_or_failure=entry['summary'][label])
            summary[seed][phase]=dict(group=entry['group'],n=len(rows),targets=values)
    return summary


def training_counts(path, subset=None):
    records=[json.loads(line) for line in (path/'metrics.jsonl').open()]
    trajectories=[r for r in records if r['event']=='trajectories']
    groups=[r for r in records if r['event']=='group']
    assert len(groups)==len(trajectories)==12
    for group,steps in zip(groups,trajectories,strict=True):
        assert len(steps['episodes'])==48
        if group['mode']!='standard':
            assert all(not steps['episodes'][index]['backward'] for index in steps['retained'])
        if subset is not None:
            episodes=[SimpleNamespace(**record) for record in steps['episodes']]
            retained, weights, status=advantages(episodes, masked=True)
            assert retained==steps['retained']
            assert all(isclose(a,b,abs_tol=1e-12)
                       for a,b in zip(weights,steps['advantages'],strict=True))
            selected=steps['selected_loss_terms']
            expected=select_update_terms(episodes,retained,weights,subset)[0] if status=='active' else []
            assert selected==expected
            assert all(steps['episodes'][i]['success']==(subset=='success') for i in selected)
            assert set(selected).issubset(steps['retained'])
            assert len(selected)==group['contributing']
    return dict(retained=sum(group['retained'] for group in groups),
                contributing=sum(group['contributing'] for group in groups),
                active_groups=sum(group['status']=='active' for group in groups))


def subsets(root):
    anchor=root/'subsets'
    observed=checked_result(anchor/'stop-diagnostic')
    sample=checked_result(anchor/'return-eval')
    details={label:training_counts(anchor/f'masked-{label}',subset=label)
             for label in ('success','failure')}
    return dict(exact=observed,sampled=sample,training=details)


def paired_interval(values, seed):
    rng=Random(seed)
    samples=sorted(fmean(rng.choices(values,k=len(values))) for _ in range(10_000))
    return dict(change=fmean(values), graph_bootstrap_95=[samples[250],samples[9749]])


def sft_ablation(root):
    summaries={}
    raw={}
    for label in ('targets-on','targets-off'):
        anchor=root/label
        sft=checked_result(anchor/'prep')
        assert sft['backward_loss']==(label=='targets-on')
        exact=checked_result(anchor/'stop-diagnostic')
        sampled=checked_result(anchor/'return-eval')
        training={mode:training_counts(anchor/mode) for mode in MODES}
        summaries[label]=dict(sft=sft, exact=exact,sampled=sampled,training=training)
        rows=[json.loads(line) for line in (anchor/'stop-diagnostic/per_graph.jsonl').open()]
        raw[label]={(row['depth'],row['seed']):row['policies'] for row in rows}
        assert len(raw[label])==256
    comparison={}
    on,off=[summaries[label]['sft'] for label in ('targets-on','targets-off')]
    for key in ('base','seed','graph_seed_start','learning_rate','sft_graphs','steps',
                'batch_size','data_sha256','schedule_sha256','sampled_target_slots'):
        assert on[key]==off[key]
    assert off['supervised_target_slots']['backward']==0<on['supervised_target_slots']['backward']
    for target in ('forward','stop'):
        assert on['supervised_target_slots'][target]==off['supervised_target_slots'][target]
    assert raw['targets-on'].keys()==raw['targets-off'].keys()
    for depth in (3,6):
        comparison[depth]={}
        for arm in MODES:
            comparison[depth][arm]={}
            for metric in ('total_change','choice_change_at_baseline_stop'):
                diffs=[raw['targets-on'][key][arm][metric]-raw['targets-off'][key][arm][metric]
                       for key in raw['targets-on'] if key[0]==depth]
                comparison[depth][arm][metric]=paired_interval(diffs,982_000+depth)
    return dict(conditions=summaries, paired_difference_in_grpo_change=comparison)


def stop_order_sensitivity(core):
    result={}
    for recipe,pairs in core['recipes'].items():
        result[recipe]={}
        for depth in ('3','6'):
            result[recipe][depth]={}
            for mode in MODES:
                selected=[pair['exact_summary'][depth] for pair in pairs.values()]
                result[recipe][depth][mode]=dict(
                    primary_stop_component=fmean(s[mode]['stop_change_at_trained_choices']['mean']
                                                 for s in selected),
                    alternate_stop_component=fmean(s[mode]['baseline_choices']['returned']
                                                   -s['starting']['actual']['returned'] for s in selected))
                for s in selected:
                    assert isclose(s[mode]['actual']['returned']-s['starting']['actual']['returned'],
                                   s[mode]['total_change']['mean'],abs_tol=1e-12)
    return result


def write_unforced_table(path, data):
    names={'prompt':'Prompt only','shortest':'Shortest-path SFT','retrace':'Retracing SFT'}
    lines=[
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{Unforced search on matched graphs. One starting policy received 1,024 episodes per depth. Each GRPO column pools 3,072 episodes from three training seeds. Moves are executed edge traversals per successful episode. No estimate is available where no episode succeeded.}',
        r'\small',
        r'\begin{tabular}{llrrrrrr}',
        r'\toprule',
        r'& & \multicolumn{3}{c}{Goal success (\%)} & \multicolumn{3}{c}{Moves per success} \\',
        r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
        r'Starting policy & Depth & Start & Standard & Masked & Start & Standard & Masked \\',
        r'\midrule',
    ]
    for recipe in SUPPLEMENT_RECIPES:
        for depth in ('3','6'):
            entry=data[recipe][depth]
            baseline=entry['per_seed']['starting']
            arms=[entry['training_seed_means'][mode] for mode in MODES]
            success=[baseline['success_rate']]+[arm['success_rate'] for arm in arms]
            lengths=[baseline['mean_moves_given_success']]+[arm['pooled_moves_given_success'] for arm in arms]
            cells=[names[recipe],depth]+[f'{100*p:.2f}' for p in success]
            cells += [f'{value:.2f}' if value is not None else '---' for value in lengths]
            lines.append(' & '.join(cells)+r' \\')
    lines.extend((r'\bottomrule',r'\end{tabular}',r'\label{tab:unforced}',r'\end{table}'))
    path.write_text('\n'.join(lines)+'\n')


def supplement_run(args):
    core=read(args.core)
    result=dict(unforced=unforced(args.root,core),gradient_alignment=gradients(args.root),
                reward_subsets=subsets(args.root),sft_ablation=sft_ablation(args.root),
                stop_order_sensitivity=stop_order_sensitivity(core))
    path=args.root/'combined-summary.json'
    with path.open('w') as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write('\n')
    if args.tex_output is not None:
        write_unforced_table(args.tex_output,result['unforced'])
    print(path)


def _supplement(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/remaining-analyses'))
    parser.add_argument('--core',type=Path,default=Path('runs/matched-protocol-summary.json'))
    parser.add_argument('--tex-output',type=Path)
    supplement_run(parser.parse_args(argv))


COMMANDS = {'rebuild': _rebuild, 'export': _export, 'critique': _critique, 'supplement': _supplement}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: python -m backtracking.paper_tables {{{",".join(COMMANDS)}}} [options]')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
