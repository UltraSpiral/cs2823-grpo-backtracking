"""Figures and numbers for the four-page paper (paper/paper.tex).

Reads finished runs under runs/runpod (exp1, p7, p9) and writes to paper/figures:

  paper_main      start B: unaided success and success after a dead end for the four arms, and the
                  fork probe under the resume mask
  paper_mech      the options at the fork after a return, before and after training under the resume mask,
                  and the leaky turn mask (dose response)
  paper_giveup    give-up starts under the turn mask (appendix)
  paper_numbers.json   every number the text quotes, per run

Uses only the saved run files (no GPU, no torch).

python -m backtracking.figures_paper [--runs runs/runpod] [--out paper/figures]
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from backtracking.env import task

INK, MUTED, GRID = '#1b1f24', '#5d6670', '#e6e8eb'
STANDARD, RESUME, DROP, TURN, START = '#257de0', '#f47230', '#00a383', '#7a3b9c', '#9aa3ad'
FONT = 8


def load(path):
    """One finished run: evaluations, active groups, config. None if the run is missing or unfinished."""
    path = Path(path)
    if not (path / 'PASSED').exists():
        return None
    evals, active, groups, shuffle = [], 0, 0, None
    for line in (path / 'metrics.jsonl').open():
        if line.startswith('{"event": "eval"'):
            evals.append(json.loads(line))
        elif line.startswith('{"event": "group"'):
            groups += 1
            active += '"status": "active"' in line
        elif line.startswith('{"event": "permutation"'):
            row = json.loads(line)
            shuffle = {k: v['estimate'] for k, v in row.items() if isinstance(v, dict) and 'estimate' in v}
    return dict(path=path, name=path.name, evals=evals, active=active, groups=groups, shuffle=shuffle,
                config=json.loads((path / 'config.json').read_text()))


def family(root, pattern, seeds=(42, 43, 44)):
    """Runs for the seeds given; `pattern` holds {seed} and may list several folders separated by '|'."""
    out = []
    for seed in seeds:
        for option in pattern.split('|'):
            run = load(root / option.format(seed=seed))
            if run:
                out.append(run | dict(seed=seed))
                break
    return out


def success(e):
    return e['free']['free_success']


def after_dead(e):
    return e['free']['success_after_dead']


def turn(e):
    return e['dead_leaf']['backward']


def untried(e):
    return e['fork_return']['untried']


def replay(run):
    """Replay every saved training attempt. Counts kept attempts that were back at the fork after the
    dead leaf, split by their next move there, and checks that no kept attempt enters both branches."""
    count = Counter()
    for line in (run['path'] / 'metrics.jsonl').open():
        if '"trajectories"' not in line:
            continue
        row = json.loads(line)
        for saved in row['episodes']:
            episode = task(row['graph_seed'])
            for letter in saved['actions']:
                episode.step(letter)
            fork = episode.graph.fork
            dead = next(leaf for leaf in episode.graph.leaves if leaf != episode.goal)
            dead_branch = next(path for path in episode.graph.paths if path[-1] == dead)[2]
            entered, both, at_dead, back, first = set(), False, False, False, None
            for move in episode.trace:
                if back and first is None and move['source'] == fork:
                    if move['direction'] == 'forward':
                        first = 'searched' if move['target'] == dead_branch else 'untried'
                    else:
                        first = move['direction']  # backward, stop or invalid
                if move['direction'] == 'forward' and move['source'] == fork:
                    both |= bool(entered) and move['target'] not in entered
                    entered.add(move['target'])
                at_dead |= move['direction'] == 'forward' and move['target'] == dead
                back |= at_dead and move['direction'] == 'backward' and move['target'] == fork
            count['sampled'] += 1
            count['sampled_backward'] += episode.backward
            count['sampled_resume'] += both
            if saved['retained']:
                count['kept'] += 1
                count['kept_backward'] += episode.backward
                count['kept_resume'] += both
                if back:
                    count['kept_at_fork'] += 1
                    count['kept_at_fork_success'] += episode.success
                    count[f'kept_at_fork_{first or "budget"}'] += 1
    return dict(count)


def fonts():
    """Register Avenir Next where the system has it; otherwise matplotlib's default font is used."""
    source = Path('/System/Library/Fonts/Avenir Next.ttc')
    if not source.exists():
        return
    try:
        import tempfile
        from fontTools.ttLib import TTCollection
        from matplotlib import font_manager
        cache = Path(tempfile.gettempdir()) / 'paper-fonts'
        cache.mkdir(exist_ok=True)
        for face in TTCollection(source).fonts:
            name = face['name'].getDebugName(4)
            if name in ('Avenir Next Regular', 'Avenir Next Medium', 'Avenir Next Demi Bold'):
                target = cache / (name.replace(' ', '') + '.ttf')
                if not target.exists():
                    face.save(target)
                font_manager.fontManager.addfont(str(target))
    except Exception as error:  # the figures still render in the fallback font
        print('font setup skipped:', error)


def style(plt):
    fonts()
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Avenir Next', 'Avenir', 'Helvetica Neue', 'Helvetica'],
        'font.size': FONT, 'axes.titlesize': FONT, 'axes.labelsize': FONT, 'xtick.labelsize': FONT - 1,
        'ytick.labelsize': FONT - 1, 'legend.fontsize': FONT - .5, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#8b949e', 'axes.linewidth': .6, 'axes.labelcolor': INK,
        'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'axes.grid.axis': 'y',
        'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True, 'axes.titleweight': 600,
        'axes.titlelocation': 'left', 'axes.titlepad': 5, 'xtick.major.size': 2.5, 'ytick.major.size': 0,
        'xtick.major.width': .6, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2, 'pdf.fonttype': 42,
        'figure.facecolor': 'white', 'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round'})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{suffix}', bbox_inches='tight', pad_inches=.03, facecolor='white', dpi=300)
    print('wrote', out / name)


def curves(ax, runs, value, colour, label=None, lw=1.9, dashes=None):
    """A thin line per run and a thick line for the mean over the runs."""
    if not runs:
        return
    for run in runs:
        ax.plot([e['step'] for e in run['evals']], [value(e) for e in run['evals']], color=colour, lw=.7,
                alpha=.38)
    steps = sorted(set.intersection(*(set(e['step'] for e in run['evals']) for run in runs)))
    mean = [fmean(value(e) for run in runs for e in run['evals'] if e['step'] == step) for step in steps]
    line, = ax.plot(steps, mean, color=colour, lw=lw, label=label)
    if dashes:
        line.set_dashes(dashes)
    ax.plot(steps[-1:], mean[-1:], 'o', color=colour, ms=3.6, mec='white', mew=.7, clip_on=False, zorder=5)


def step_axis(ax, label=True):
    ax.set_xlim(-6, 309)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_ylim(-.02, 1.03)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels(['0', '', '0.5', '', '1'])
    if label:
        ax.set_xlabel('GRPO step')


def main_figure(plt, data, out):
    b = data['B']
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 1.55), gridspec_kw=dict(wspace=.24))
    arms = (('turn', 'Turn mask', TURN), ('drop', 'Random drop', DROP), ('standard', 'Standard GRPO', STANDARD),
            ('resume', 'Resume mask', RESUME))
    for ax, value, title in ((axes[0], success, 'Unaided success'), (axes[1], after_dead, 'Success after a dead end')):
        for arm, label, colour in arms:
            curves(ax, b[arm], value, colour, label)
        step_axis(ax)
        ax.set_title(title)
    axes[0].axhline(.5, color=MUTED, lw=.7, ls=(0, (1, 2)), zorder=1)
    axes[0].text(300, .47, 'no backtracking', ha='right', va='top', fontsize=FONT - 1.5, color=MUTED)
    for arm, _, colour in arms:
        if b[arm] and all('fork_return' in e for run in b[arm] for e in run['evals']):
            curves(axes[2], b[arm], untried, colour)
    step_axis(axes[2])
    axes[2].set_title('P(untried branch) at the fork')
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in ('Standard GRPO', 'Resume mask', 'Random drop', 'Turn mask') if n in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='lower center',
               bbox_to_anchor=(.5, .97), ncol=4, frameon=False, handlelength=1.5, columnspacing=1.6,
               handletextpad=.5, borderaxespad=0)
    save(fig, out, 'paper_main')
    plt.close(fig)


def fork_panel(ax, runs, title, labels):
    """Dumbbells for the four options at the fork after a return: before GRPO against the last evaluation."""
    from matplotlib.patches import FancyArrowPatch
    rows = (('untried', 'untried branch', 'never in a kept rollout'), ('tried', 'searched branch', 'kept, always fails'),
            ('backward', 'back to start', 'kept, always fails'), ('stop', 'STOP', 'kept, always fails'))
    first = runs[0]['evals'][0]['fork_return']
    for r, (option, label, note) in enumerate(rows):
        y = len(rows) - 1 - r
        before = first[option]
        ends = [run['evals'][-1]['fork_return'][option] for run in runs]
        after = fmean(ends)
        colour = RESUME if option == 'untried' else MUTED
        ax.plot([0, 1], [y, y], color=GRID, lw=.8, zorder=0)
        if abs(after - before) > .04:
            ax.add_patch(FancyArrowPatch((before, y), (after, y), arrowstyle='-|>', mutation_scale=7, lw=1.5,
                                         color=colour, shrinkA=2.5, shrinkB=1, zorder=2))
        ax.plot(ends, [y] * len(ends), '|', color=colour, ms=5, mew=.8, alpha=.55, zorder=3)
        ax.plot([before], [y], 'o', ms=4.3, color='white', mec=START, mew=1.1, zorder=4)
        ax.plot([after], [y], 'o', ms=4.6, color=colour, mec='white', mew=.6, zorder=5)
        if labels:
            ax.text(-.08, y + .14, label, ha='right', va='center', fontsize=FONT,
                    fontweight=600 if option == 'untried' else 'regular')
            ax.text(-.08, y - .26, note, ha='right', va='center', fontsize=FONT - 1.8, color=MUTED)
    ax.set_xlim(-.04, 1.04)
    ax.set_ylim(-.6, len(rows) - .45)
    ax.set_yticks([])
    ax.set_xticks([0, .5, 1])
    ax.set_xticklabels(['0', '0.5', '1'])
    ax.grid(False)
    ax.spines['left'].set_visible(False)
    ax.set_title(title, loc='center')
    ax.set_xlabel('probability at the fork')


def leak_panel(ax, data):
    leaks = data['leak']
    levels = [level for level in sorted(leaks) if leaks[level]]
    xs = range(len(levels))
    for value, colour, label, marker in ((success, INK, 'unaided success', 'o'),
                                         (after_dead, TURN, 'after a dead end', 's')):
        means = [fmean(value(run['evals'][-1]) for run in leaks[level]) for level in levels]
        ax.plot(xs, means, color=colour, lw=1.5, zorder=2)
        for x, level in zip(xs, levels):
            points = [value(run['evals'][-1]) for run in leaks[level]]
            ax.plot([x] * len(points), points, marker, color=colour, ms=2.8, alpha=.45, mew=0, zorder=3)
        ax.plot(xs, means, marker, color=colour, ms=4.2, mec='white', mew=.7, label=label, zorder=4)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f'{level:g}' for level in levels])
    ax.set_ylim(-.02, 1.03)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels(['0', '', '0.5', '', '1'])
    ax.set_xlabel('share of masked rollouts let through')
    ax.set_ylabel('success at step 300', labelpad=2)
    ax.set_title('Leaky turn mask, Stopper', loc='center')
    ax.legend(loc='lower right', frameon=False, handlelength=1.2, borderaxespad=.1, labelspacing=.25)


def mech_figure(plt, data, out):
    """Fork options under the resume mask for starts B and A', and the leaky turn mask on start B."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(6.5, 1.6))
    outer = fig.add_gridspec(1, 2, width_ratios=(1.72, 1), wspace=.22, left=.135, right=.995, bottom=.2, top=.8)
    inner = outer[0].subgridspec(1, 2, wspace=.1)
    left, middle, right = fig.add_subplot(inner[0]), fig.add_subplot(inner[1]), fig.add_subplot(outer[1])
    fork_panel(left, data['B']['resume'], 'Stopper, resume mask', True)
    fork_panel(middle, data['A']['resume'], 'Undecided, resume mask', False)
    leak_panel(right, data)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=4.3, color='white', mec=START, mew=1.1, label='before GRPO'),
                        Line2D([], [], marker='o', ls='', ms=4.6, color=MUTED, mec='white', label='after 300 steps (mean)'),
                        Line2D([], [], marker='|', ls='', ms=5, mew=.8, color=MUTED, alpha=.55, label='single seeds')],
               loc='lower left', bbox_to_anchor=(.135, .9), ncol=3, frameon=False, handletextpad=.1,
               columnspacing=1.2, borderaxespad=0)
    save(fig, out, 'paper_mech')
    plt.close(fig)


def giveup_figure(plt, data, out):
    """Give-up starts under the turn mask: the turn returns everywhere, recovery only where the start had it."""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 1.75), gridspec_kw=dict(wspace=.28))
    arms = (('D', RESUME, 'Undecided+quit', None), ('BD', TURN, 'Stopper+quit (16 steps)', None),
            ('BD128', MUTED, 'Stopper+quit (128 steps)', (2.5, 1.6)))
    for ax, value, title in ((axes[0], turn, 'P(turn back) at the dead end'),
                             (axes[1], after_dead, 'Success after a dead end'), (axes[2], success, 'Unaided success')):
        for name, colour, label, dashes in arms:
            curves(ax, data[name]['turn'], value, colour, label, lw=1.7, dashes=dashes)
        step_axis(ax)
        ax.set_title(title)
    axes[2].axhline(.5, color=MUTED, lw=.7, ls=(0, (1, 2)), zorder=1)
    axes[1].legend(loc='upper left', frameon=False, handlelength=1.6, borderaxespad=.2, labelspacing=.25)
    save(fig, out, 'paper_giveup')
    plt.close(fig)


def gather(root):
    p7, p9 = 'p7/', 'p9/'
    b_old = '{arm}-start45s960-seed{{seed}}-lr3e-6'
    data = dict(
        B=dict(standard=family(root, p9 + 'standard-startB-seed{seed}|exp1/' + b_old.format(arm='standard') + '|exp1-pilot/' + b_old.format(arm='standard')),
               turn=family(root, p9 + 'masked-startB-seed{seed}|exp1/' + b_old.format(arm='masked')),
               turn_drop=family(root, 'exp1/' + b_old.format(arm='random-drop')),
               resume=family(root, p9 + 'resume-masked-startB-seed{seed}'),
               drop=family(root, p9 + 'random-drop-resume-startB-seed{seed}')),
        A=dict(standard=family(root, p7 + 'standard-startA-seed{seed}'),
               resume=family(root, p7 + 'resume-masked-startA-seed{seed}'),
               drop=family(root, p7 + 'random-drop-resume-startA-seed{seed}')),
        N=dict(standard=family(root, p7 + 'standard-startN-seed{seed}'),
               resume=family(root, p7 + 'resume-masked-startN-seed{seed}'),
               drop=family(root, p7 + 'random-drop-resume-startN-seed{seed}')),
        D=dict(turn=family(root, p7 + 'masked-startD-seed{seed}'),
               standard=family(root, p7 + 'standard-startD-seed{seed}'),
               drop=family(root, p7 + 'random-drop-startD-seed{seed}')),
        BD=dict(turn=family(root, p9 + 'masked-startBD16-seed{seed}')),
        BD128=dict(turn=family(root, p9 + 'masked-startBD128-seed{seed}')),
        leak={})
    data['leak'] = {0: data['B']['turn'], .01: family(root, p9 + 'leak01-startB-seed{seed}'),
                    .05: family(root, p9 + 'leak05-startB-seed{seed}'), .2: family(root, p9 + 'leak20-startB-seed{seed}'),
                    .5: family(root, p9 + 'leak50-startB-seed{seed}'), 1: data['B']['standard']}
    return data


def numbers(data, out, with_replay=True):
    """Per-run numbers behind the text, as JSON and as a readable listing."""
    def row(run, counted):
        first, last = run['evals'][0], run['evals'][-1]
        item = dict(run=run['name'], seed=run['seed'], gpu=run['config'].get('gpu'), active=run['active'],
                    shuffle=run['shuffle'],
                    start=dict(success=success(first), after_dead=after_dead(first), turn=turn(first),
                               fork=first.get('fork_return')),
                    end=dict(step=last['step'], success=success(last), after_dead=after_dead(last), turn=turn(last),
                             fork=last.get('fork_return')),
                    turn_by_eval=[round(turn(e), 3) for e in run['evals']])
        if counted and with_replay:
            item['replay'] = replay(run)
        return item

    table = {}
    for name, arms in data.items():
        for arm, runs in arms.items():
            counted = arm in ('resume', 'turn') or (name == 'leak' and arm not in (0, 1))
            key = f'{name}/{arm:g}' if name == 'leak' else f'{name}/{arm}'
            table[key] = [row(run, counted and 'retained' in open(run['path'] / 'metrics.jsonl').read(200000))
                          for run in runs]
    (out / 'paper_numbers.json').write_text(json.dumps(table, indent=1, default=str) + '\n')
    for key, rows in table.items():
        if not rows:
            print(f'{key:16s} (no finished run)')
            continue
        f3 = lambda values: ' / '.join(f'{v:.3f}' for v in values)
        line = (f'{key:16s} n={len(rows)} success {rows[0]["start"]["success"]:.3f} -> {f3(r["end"]["success"] for r in rows)}'
                f' | after dead {rows[0]["start"]["after_dead"]:.3f} -> {f3(r["end"]["after_dead"] for r in rows)}'
                f' | turn {rows[0]["start"]["turn"]:.3f} -> {f3(r["end"]["turn"] for r in rows)}'
                f' | active {"/".join(str(r["active"]) for r in rows)}')
        print(line)
        if rows[0]['end']['fork']:
            for option in ('untried', 'tried', 'backward', 'stop', 'invalid'):
                print(f'{"":18s}fork {option:9s} {rows[0]["start"]["fork"][option]:.4f} -> '
                      f'{f3(r["end"]["fork"][option] for r in rows)}')
        if rows[0]['shuffle']:
            print(f'{"":18s}shuffle', [{k: round(v, 3) for k, v in r['shuffle'].items()} for r in rows])
        if 'replay' in rows[0]:
            for r in rows:
                print(f'{"":18s}replay seed {r["seed"]}:', r['replay'])
    return table


def tables(data, table, out):
    """LaTeX tables for paper/paper.tex, written as macros so the text file holds no table numbers."""
    def trio(rows, pick, digits=2):
        """Mean over seeds."""
        return f'{fmean(pick(r) for r in rows):.{digits}f}' if rows else '--'

    def spread(rows, pick, digits=2):
        """Mean over seeds."""
        return f'{fmean(pick(r) for r in rows):.{digits}f}'

    def block(name, label, arms):
        first = table[f'{name}/resume'][0]['start']
        small = first['fork']['untried'] < .001
        lines = [f"{label} & before GRPO & {'$<10^{-4}$' if small else format(first['fork']['untried'], '.2f')} & {first['after_dead']:.2f} & "
                 f"{first['success']:.3f} & --\\\\"]
        for arm, text in arms:
            rows = table[f'{name}/{arm}']
            if not rows:
                continue
            probe = spread(rows, lambda r: r['end']['fork']['untried']) if rows[0]['end']['fork'] else '--'
            lines.append(f" & {text} & {probe} & {spread(rows, lambda r: r['end']['after_dead'])} & "
                         f"{spread(rows, lambda r: r['end']['success'], 3)} & "
                         f"{fmean(r['active'] for r in rows):.0f}\\\\")
        return '\n'.join(lines)

    arms = (('standard', 'standard'), ('resume', 'resume mask'), ('drop', 'random drop'))
    main = '\n\\midrule\n'.join([
        block('B', '\\Stp', arms + (('turn', 'turn mask'),)), block('A', '\\Und', arms)])
    neutral = block('N', '\\Neu', arms)

    leak = []
    for level, rows in sorted(data['leak'].items()):
        key = f'leak/{level:g}'
        t = table[key]
        kept = (f"{fmean(r['replay']['kept_backward'] for r in t):.0f}" if t and 'replay' in t[0] else
                ('0' if level == 0 else 'all'))
        leak.append(f"{level:g} & {kept} & {trio(t, lambda r: r['end']['success'], 3)} & "
                    f"{trio(t, lambda r: r['end']['after_dead'], 3)} & {trio(t, lambda r: r['end']['turn'], 2)} & "
                    f"{fmean(r['active'] for r in t):.0f}\\\\")

    giveup = []
    for name, label in (('D', '\\UndQ'), ('BD', '\\StpQs'), ('BD128', '\\StpQl')):
        t = table[f'{name}/turn']
        if not t:
            continue
        s = t[0]['start']
        giveup.append(f"{label} & {s['turn']:.3f} $\\to$ {trio(t, lambda r: r['end']['turn'])} & "
                      f"{s['success']:.3f} $\\to$ {trio(t, lambda r: r['end']['success'], 3)} & "
                      f"{s['after_dead']:.3f} $\\to$ {trio(t, lambda r: r['end']['after_dead'], 3)} & "
                      f"{fmean(r['active'] for r in t):.0f}\\\\")

    rep = []
    for name, label in (('B', '\\Stp'), ('A', '\\Und'), ('N', '\\Neu')):
        runs = [r['replay'] for r in table[f'{name}/resume']]  # totals over the three seeds
        c = {k: sum(run.get(k, 0) for run in runs) for k in set().union(*runs)}
        other = c['kept_at_fork'] - sum(c.get(f'kept_at_fork_{k}', 0) for k in ('stop', 'backward', 'searched'))
        rep.append(f"{label} & {c['sampled']} & {c['sampled_resume']} & {c['kept']} & {c['kept_resume']} & "
                   f"{c['kept_at_fork']} & {c.get('kept_at_fork_backward', 0)} & {c.get('kept_at_fork_searched', 0)} & "
                   f"{c.get('kept_at_fork_stop', 0)} & {other} & {c['kept_at_fork_success']}\\\\")

    forks = []
    for name, label in (('B', '\\Stp'), ('A', '\\Und'), ('N', '\\Neu')):
        for arm, text in (('resume', 'resume mask'), ('drop', 'random drop'), ('standard', 'standard'),
                          ('turn', 'turn mask')):
            t = table.get(f'{name}/{arm}')
            if not t or not t[0]['end']['fork']:
                continue
            s = t[0]['start']['fork']
            if arm == 'resume':
                forks.append(f"{label} & before GRPO & {s['untried']:.4f} & {s['tried']:.4f} & {s['backward']:.4f} & "
                             f"{s['stop']:.4f} & -- & --\\\\")
            forks.append(f" & {text} & " + ' & '.join(trio(t, lambda r, o=o: r['end']['fork'][o]) for o in
                                                      ('untried', 'tried', 'backward', 'stop')) +
                         f" & {trio(t, lambda r: r['end']['turn'])} & "
                         f"{trio(t, lambda r: r['shuffle']['post_goal_return'])}\\\\")

    text = ('% Generated by python -m backtracking.figures_paper; do not edit by hand.\n'
            '\\newcommand{\\TableMainRows}{%\n' + main + '}\n'
            '\\newcommand{\\TableNeutralRows}{%\n' + neutral + '}\n'
            '\\newcommand{\\TableLeakRows}{%\n' + '\n'.join(leak) + '}\n'
            '\\newcommand{\\TableGiveupRows}{%\n' + '\n'.join(giveup) + '}\n'
            '\\newcommand{\\TableReplayRows}{%\n' + '\n'.join(rep) + '}\n'
            '\\newcommand{\\TableForkRows}{%\n' + '\n'.join(forks) + '}\n')
    (out.parent / 'paper-tables.tex').write_text(text)
    print('wrote', out.parent / 'paper-tables.tex')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs/runpod'))
    parser.add_argument('--out', type=Path, default=Path('paper/figures'))
    parser.add_argument('--no-replay', action='store_true')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    data = gather(args.runs)
    table = numbers(data, args.out, not args.no_replay)
    if not args.no_replay:
        tables(data, table, args.out)
    main_figure(plt, data, args.out)
    mech_figure(plt, data, args.out)
    giveup_figure(plt, data, args.out)
