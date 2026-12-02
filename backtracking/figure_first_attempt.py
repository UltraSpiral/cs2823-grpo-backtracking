"""Figure 2: why the first attempt (12 GRPO groups from the old starting model) was uninformative.

Every number is read from a saved result; nothing is typed in.

  (a) recovery from matched dead-end histories, start against the three masked runs
      runs/letter-baseline/summary.json  nested_recovery[policy].saved.overall.goal
  (b) the same policies' STOP rate, and the share of each masked run's gain that the stop split
      assigns to stopping less
      runs/letter-baseline/summary.json  nested_recovery[policy].saved.overall.stop
                                         nested_recovery[policy].attribution.stop_share(+interval)
  (c) menu-shuffle score on the post-goal return states (1 = reads the menu, 0 = letter position)
      old start and first-attempt policies:
          runs/permutation-test/results/summary.json  policies[retrace_*].suites.post_goal
                                                      .backward_interior.lambda.class
      rebuilt starts used for the new experiments:
          runs/runpod/fork-starts/canonical-seed{43,45}/metrics.jsonl  "check" event at step 960
          runs/runpod/exp1-pilot/standard-start44-seed42-lr3e-6/metrics.jsonl  "permutation" at step 0
      A rebuilt start whose file is missing is left out with a printed note.

python -m backtracking.figure_first_attempt [--out paper/figures]
"""
import argparse
import json
from pathlib import Path

from backtracking.figures import ARM_COLOURS, PART_COLOURS, save, style

SEEDS = (42, 43, 44)
START_COLOUR = '#7F7F7F'
REBUILT_COLOUR = '#0072B2'
REBUILT = (('seed 43', 'runs/runpod/fork-starts/canonical-seed43/metrics.jsonl', 'check', 960),
           ('seed 45', 'runs/runpod/fork-starts/canonical-seed45/metrics.jsonl', 'check', 960),
           ('seed 44', 'runs/runpod/exp1-pilot/standard-start44-seed42-lr3e-6/metrics.jsonl', 'permutation', 0))


def rebuilt_scores(root):
    out = []
    for label, path, event, step in REBUILT:
        path = root / path
        if not path.exists():
            print(f'note: {path} missing, rebuilt start {label} left out')
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        row = next((r for r in rows if r['event'] == event and r['step'] == step), None)
        if row is None:
            print(f'note: no {event} event at step {step} in {path}, rebuilt start {label} left out')
            continue
        score = row['permutation']['post_goal_return'] if event == 'check' else row['post_goal_return']
        out.append((label, score['estimate'], score['interval_95']))
    return out


def draw(root, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    style(plt)
    recovery = json.loads((root / 'runs/letter-baseline/summary.json').read_text())['nested_recovery']
    shuffle = json.loads((root / 'runs/permutation-test/results/summary.json').read_text())['policies']
    masked = [f'masked_{seed}' for seed in SEEDS]
    rate = lambda policy, field: recovery[policy]['saved']['overall'][field]
    mean = lambda field: sum(rate(policy, field) for policy in masked) / len(masked)
    pct = lambda value: f'{100 * value:.1f}%'

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), gridspec_kw=dict(width_ratios=[1, 1.25, 1.45], wspace=.42))

    # (a) the apparent gain
    ax = axes[0]
    values = [rate('starting', 'goal'), mean('goal')]
    bars = ax.bar(['Start', 'Masked GRPO\n(mean of 3 runs)'], values, color=[START_COLOUR, ARM_COLOURS['masked']],
                  width=.6)
    ax.scatter([1] * len(masked), [rate(policy, 'goal') for policy in masked], color='white', edgecolor='#222222',
               s=60, zorder=5, label='one run')
    tops = [values[0], max(rate(policy, 'goal') for policy in masked)]
    for bar, value, top in zip(bars, values, tops):
        ax.annotate(pct(value), (bar.get_x() + bar.get_width() / 2, top), xytext=(0, 14),
                    textcoords='offset points', ha='center', fontsize=17, fontweight='bold')
    ax.set_ylim(0, .2)
    ax.set_yticks([0, .05, .1, .15, .2])
    ax.yaxis.set_major_formatter(lambda y, _: f'{100 * y:.0f}%')
    ax.set_ylabel('Reaches the goal after\ntwo dead ends')
    ax.set_title('(a) Recovery looked better', loc='left', fontweight='bold')
    ax.legend(loc='upper left', fontsize=14, handletextpad=.2)

    # (b) it was stopping less
    ax = axes[1]
    values = [rate('starting', 'stop'), mean('stop')]
    bars = ax.bar([0, 1], values, color=[START_COLOUR, ARM_COLOURS['masked']], width=.6)
    ax.scatter([1] * len(masked), [rate(policy, 'stop') for policy in masked], color='white', edgecolor='#222222',
               s=60, zorder=5)
    tops = [values[0], max(rate(policy, 'stop') for policy in masked)]
    for bar, value, top in zip(bars, values, tops):
        ax.annotate(pct(value), (bar.get_x() + bar.get_width() / 2, top), xytext=(0, 14),
                    textcoords='offset points', ha='center', fontsize=17, fontweight='bold')
    ax.set_xticks([0, 1], ['Start', 'Masked GRPO\n(mean of 3 runs)'])
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(lambda y, _: f'{100 * y:.0f}%')
    ax.set_ylabel('Attempts that end in STOP')
    ax.set_title('(b) It was stopping less', loc='left', fontweight='bold')
    shares = [recovery[policy]['attribution']['stop_share'] for policy in masked]
    ax.text(.5, .97, f'Share of the gain explained by\nstopping less: {100 * min(shares):.0f}% to '
                     f'{100 * max(shares):.0f}%', transform=ax.transAxes, ha='center', va='top', fontsize=16,
            bbox=dict(boxstyle='round,pad=.4', facecolor='#F2F2F2', edgecolor=PART_COLOURS['stop_part']))

    # (c) letters by position, then fixed
    ax = axes[2]
    old = [('old start', 'retrace_starting', START_COLOUR)]
    old += [(f'std {seed}', f'retrace_standard_{seed}', ARM_COLOURS['standard']) for seed in SEEDS]
    old += [(f'mask {seed}', f'retrace_masked_{seed}', ARM_COLOURS['masked']) for seed in SEEDS]
    rows = []
    for label, policy, colour in old:
        score = shuffle[policy]['suites']['post_goal']['backward_interior']['lambda']['class']
        rows.append((label, score['estimate'], score['interval_95'], colour))
    first = len(rows)
    rows += [(label, estimate, interval, REBUILT_COLOUR) for label, estimate, interval in rebuilt_scores(root)]
    xs = [i + (.8 if i >= first else 0) for i in range(len(rows))]
    for x, (label, estimate, interval, colour) in zip(xs, rows):
        ax.errorbar(x, estimate, yerr=[[estimate - interval[0]], [interval[1] - estimate]], fmt='o', color=colour,
                    markersize=11, capsize=5, lw=2)
    ax.axhline(0, color='#999999', lw=1, ls=':')
    ax.axhline(1, color='#999999', lw=1, ls=':')
    ax.axhline(.7, color='#444444', lw=1.2, ls=(0, (5, 4)))
    ax.text(xs[0] - .4, .72, 'gate 0.7', fontsize=14, color='#444444', va='bottom')
    ax.set_xticks(xs, [row[0] for row in rows], rotation=50, ha='right', fontsize=14)
    ax.set_ylim(-.12, 1.22)
    ax.set_yticks([0, .5, 1], ['0\nletter\nposition', '0.5', '1\nmenu\ncontent'])
    ax.set_ylabel('Menu-shuffle score')
    ax.set_title('(c) Old models chose by letter position', loc='left', fontweight='bold')
    if first < len(rows):
        ax.axvline((xs[first - 1] + xs[first]) / 2, color='#BBBBBB', lw=1)
        ax.text((xs[0] + xs[first - 1]) / 2, 1.2, 'first attempt', ha='center', va='top', fontsize=15)
        ax.text((xs[first] + xs[-1]) / 2, 1.2, 'rebuilt starts', ha='center', va='top', fontsize=15,
                color=REBUILT_COLOUR)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, out, 'fig_first_attempt')
    print('recovery start', rate('starting', 'goal'), 'masked mean', mean('goal'))
    print('stop start', rate('starting', 'stop'), 'masked mean', mean('stop'), 'stop shares', shares)
    for label, estimate, interval, _ in rows:
        print('shuffle', label, round(estimate, 4), [round(x, 4) for x in interval])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, default=Path('paper/figures'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw(args.root, args.out)
