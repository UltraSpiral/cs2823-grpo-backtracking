"""Figures for the poster (paper/poster.tex), drawn at the size they are printed.

Reads the finished runs under runs/runpod/p7 and runs/runpod/exp1 and writes to --out:

  poster_headline   Result 3: fork probe and unaided success under the resume mask, start A'
  poster_elim       Result 3: the four options at the fork after a return, start and end of training
  poster_r1         Result 1: standard GRPO on start B
  poster_r2         Result 2: turn mask on start B, standard GRPO in grey for reference
  poster_giveup     Result 4: give-up start D under the turn mask

python -m backtracking.figures_poster [--runs runs/runpod] [--out paper/figures]
"""
import argparse
import json
from pathlib import Path
from statistics import fmean

from backtracking.figures_p7 import runs_of

INK, MUTED, GRID = '#1b1f24', '#5d6670', '#e3e6ea'
STANDARD, RESUME, DROP, TURN, START = '#257de0', '#f47230', '#00b894', '#7a3b9c', '#9aa3ad'
FONT = 28


def fonts():
    """Register the regular, medium and demi-bold faces of Avenir Next where the system has them."""
    source = Path('/System/Library/Fonts/Avenir Next.ttc')
    if not source.exists():
        return
    try:
        import tempfile
        from fontTools.ttLib import TTCollection
        from matplotlib import font_manager
        cache = Path(tempfile.gettempdir()) / 'poster-fonts'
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
        'font.size': FONT, 'font.weight': 'regular', 'axes.labelweight': 'regular', 'axes.titlesize': FONT + 2, 'axes.labelsize': FONT, 'xtick.labelsize': FONT - 3,
        'ytick.labelsize': FONT - 3, 'legend.fontsize': FONT, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.edgecolor': MUTED, 'axes.linewidth': 1.5, 'axes.labelcolor': MUTED,
        'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'axes.grid.axis': 'y',
        'grid.color': GRID, 'grid.linewidth': 1.6, 'axes.axisbelow': True, 'axes.titleweight': 600,
        'axes.titlelocation': 'left', 'axes.titlepad': 16, 'xtick.major.size': 0, 'ytick.major.size': 0,
        'xtick.major.pad': 10, 'ytick.major.pad': 8, 'pdf.fonttype': 42, 'figure.facecolor': 'white'})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{suffix}', bbox_inches='tight', pad_inches=.08, facecolor='white', dpi=60)
    print('wrote', out / name)


def exp1(root, arm, start):
    """Experiment 1 runs at learning rate 3e-6 that finished: [(steps, evals)] for one arm and start."""
    out = []
    paths = [p for folder in ('exp1', 'exp1-pilot') for p in (root / folder).glob(f'{arm}-{start}-seed*-lr3e-6')]
    for path in sorted(paths, key=lambda p: p.name):
        if (path / 'PASSED').exists():
            rows = [json.loads(line) for line in (path / 'metrics.jsonl').open()
                    if line.startswith('{"event": "eval"')]
            out.append(rows)
    return out


def curves(ax, families, value, lw=6.5, mean=True):
    """One thin line per run and a thick line for the mean of the runs that share every step."""
    for colour, members, alpha in families:
        for evals in members:
            ax.plot([e['step'] for e in evals], [value(e) for e in evals], color=colour, lw=2.6 if mean else lw,
                    alpha=.42 * alpha if mean else alpha, solid_capstyle='round', solid_joinstyle='round')
        if mean and members:
            steps = sorted(set.intersection(*(set(e['step'] for e in evals) for evals in members)))
            ys = [fmean(value(e) for evals in members for e in evals if e['step'] == step) for step in steps]
            ax.plot(steps, ys, color=colour, lw=lw, alpha=alpha, solid_capstyle='round', solid_joinstyle='round')
            ax.plot(steps[-1:], ys[-1:], 'o', color=colour, ms=15, mec='white', mew=3, clip_on=False, zorder=5)


def axis(ax, xmax=300, xticks=(0, 100, 200, 300), xlabel='GRPO training step'):
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels(['0', '', '0.5', '', '1'])
    ax.set_xlim(-xmax * .02, xmax * 1.03)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel)


def ceiling(ax, text='best possible without backtracking', x=.985, drop=.022):
    ax.axhline(.5, color=MUTED, lw=2, ls=(0, (1, 2.4)))
    ax.text(x, .5 - drop, text, transform=ax.get_yaxis_transform(), ha='right', va='top', fontsize=FONT - 5,
            color=MUTED)


def key(fig, entries, y=1.0, x=.01):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colour, lw=6, solid_capstyle='round', label=text) for text, colour in entries]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(x, y), ncol=len(handles), frameon=False,
               handlelength=1.3, columnspacing=1.8, handletextpad=.6, borderaxespad=0)


def headline(plt, runs, out):
    a = [r for r in runs if r['start'] == 'A']
    families = [(colour, [r['evals'] for r in a if r['arm'] == arm], .9) for arm, colour in
                (('standard', STANDARD), ('random-drop-resume', DROP), ('resume-masked', RESUME))]
    fig, axes = plt.subplots(1, 2, figsize=(19.0, 6.3), gridspec_kw=dict(wspace=.12))
    curves(axes[0], families, lambda e: e['fork_return']['untried'])
    curves(axes[1], families, lambda e: e['free']['free_success'])
    axes[0].set_title('Enters the untried branch at the fork')
    axes[1].set_title('Games won')
    for ax in axes:
        axis(ax)
        ax.set_ylim(.3, 1.02)
        ax.set_yticks([.5, .75, 1])
        ax.set_yticklabels(['0.5', '0.75', '1'])
    ceiling(axes[1])
    start = families[2][1][0][0]
    for ax, value in ((axes[0], start['fork_return']['untried']), (axes[1], start['free']['free_success'])):
        ax.annotate(f'start {value:.2f}', xy=(0, value), xytext=(14, -46), textcoords='offset points',
                    fontsize=FONT - 4, color=MUTED, arrowprops=dict(arrowstyle='-', color=MUTED, lw=1.5))
    key(fig, (('Resume mask', RESUME), ('Standard GRPO', STANDARD), ('Random drop', DROP),
              ('thin lines: single runs', '#c3c9d0')), y=1.0)
    save(fig, out, 'poster_headline')
    plt.close(fig)


def elimination(plt, runs, out):
    from matplotlib.patches import FancyArrowPatch
    masked = [r for r in runs if r['start'] == 'A' and r['arm'] == 'resume-masked']
    first = masked[0]['evals'][0]['fork_return']
    last = {k: fmean(r['evals'][-1]['fork_return'][k] for r in masked) for k in first}
    rows = (('untried', 'Enter the untried branch', 'never in training'),
            ('tried', 'Re-enter the dead branch', 'never in training'),
            ('backward', 'Walk back to the start', 'only in kept failures'),
            ('stop', 'STOP', 'only in kept failures'))
    fig, ax = plt.subplots(figsize=(10.4, 8.4))
    for index, (name, label, note) in enumerate(rows):
        y = len(rows) - 1 - index
        before, after = first[name], last[name]
        colour = RESUME if name == 'untried' else MUTED
        ax.plot([0, 1], [y, y], color=GRID, lw=2.5, zorder=0, solid_capstyle='round')
        if abs(after - before) > .03:
            ax.add_patch(FancyArrowPatch((before, y), (after, y), arrowstyle='-|>', mutation_scale=38, lw=6,
                                         color=colour, shrinkA=9, shrinkB=2, zorder=2))
        ax.plot([before], [y], 'o', ms=17, color='white', mec=START, mew=4, zorder=3)
        ax.plot([after], [y], 'o', ms=19, color=colour, mec='white', mew=2.5, zorder=4)
        ax.text(-.2, y + .08, label, ha='right', va='center', fontsize=FONT, color=INK,
                fontweight=600 if name == 'untried' else 'regular')
        ax.text(-.2, y - .27, note, ha='right', va='center', fontsize=FONT - 6, color=MUTED)
        ahead = after > before
        ax.text(after + (.035 if ahead else -.035), y, f'{after:.2f}', ha='left' if ahead else 'right', va='center',
                fontsize=FONT, fontweight=600, color=INK)
        if abs(after - before) > .1:
            ax.text(before + (-.035 if ahead else .035), y, f'{before:.2f}', ha='right' if ahead else 'left',
                    va='center', fontsize=FONT - 3, color=MUTED)
    ax.set_xlim(-.17, 1.1)
    ax.set_ylim(-.6, len(rows) - .45)
    ax.set_yticks([])
    ax.set_xticks([0, .5, 1])
    ax.set_xticklabels(['0', '0.5', '1'])
    ax.grid(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel('probability at the fork after a dead end')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=15, color='white', mec=START, mew=4, label='before training'),
                        Line2D([], [], marker='o', ls='', ms=16, color=MUTED, mec='white', label='after 300 steps')],
               loc='lower right', bbox_to_anchor=(.98, .93), ncol=2, frameon=False, fontsize=FONT - 3,
               handletextpad=.2, columnspacing=1.4)
    save(fig, out, 'poster_elim')
    plt.close(fig)
    return first, last


def strip(plt, root, out):
    standard, turn = exp1(root, 'standard', 'start45s960'), exp1(root, 'masked', 'start45s960')
    value = lambda e: e['free']['free_success']
    for name, families, title, text, colour in (
            ('poster_r1', [(STANDARD, standard, .9)], 'Games won', 'Standard GRPO', STANDARD),
            ('poster_r2', [(START, standard, .55), (TURN, turn, .9)], 'Games won', 'Turn mask', TURN)):
        fig, ax = plt.subplots(figsize=(9.0, 4.3))
        curves(ax, families, value)
        axis(ax)
        ceiling(ax, text='limit without backtracking', x=.985, drop=.022 if name == 'poster_r1' else .055)
        ax.set_title(title)
        end = fmean(value(evals[-1]) for evals in families[-1][1])
        ax.text(308, end, text, color=INK, fontsize=FONT - 2, fontweight=600,
                va='center', ha='left', clip_on=False)
        if name == 'poster_r2':
            ax.text(308, fmean(value(evals[-1]) for evals in standard), 'Standard', color=MUTED,
                    fontsize=FONT - 2, va='center', ha='left', clip_on=False)
        ax.set_xlim(-6, 300 * 1.03)
        save(fig, out, name)
        plt.close(fig)
    return standard, turn


def giveup(plt, runs, out):
    close = [r for r in runs if r['start'] == 'D-closeup']
    full = [r for r in runs if r['start'] == 'D']
    pick = lambda group, arm: [r['evals'] for r in group if r['arm'] == arm]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), gridspec_kw=dict(wspace=.3))
    curves(axes[0], [(STANDARD, pick(close, 'standard'), .9), (TURN, pick(close, 'masked'), .9)],
           lambda e: e['dead_leaf']['backward'])
    axis(axes[0], xmax=60, xticks=(0, 20, 40, 60), xlabel='training step (first 60)')
    axes[0].set_title('Turns back at dead end')
    curves(axes[1], [(STANDARD, pick(full, 'standard'), .9), (TURN, pick(full, 'masked'), .9)],
           lambda e: e['free']['free_success'])
    axis(axes[1], xlabel='training step (all 300)')
    axes[1].set_title('Games won')
    ceiling(axes[1], text='limit without backtracking', x=.98)
    key(fig, (('Turn mask', TURN), ('Standard GRPO', STANDARD)), y=1.0)
    save(fig, out, 'poster_giveup')
    plt.close(fig)
    return close, full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, default=Path('runs/runpod'))
    parser.add_argument('--out', type=Path, default=Path('paper/figures'))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    runs = runs_of(args.runs, False)
    headline(plt, runs, args.out)
    first, last = elimination(plt, runs, args.out)
    print('fork probe, start:', {k: round(v, 3) for k, v in first.items()})
    print('fork probe, end (mean of masked seeds):', {k: round(v, 3) for k, v in last.items()})
    standard, turn = strip(plt, args.runs, args.out)
    for name, members in (('standard B', standard), ('turn mask B', turn)):
        print(name, [(round(m[0]['free']['free_success'], 3), round(m[-1]['free']['free_success'], 3),
                      round(m[0]['free']['success_after_dead'], 3), round(m[-1]['free']['success_after_dead'], 3))
                     for m in members])
    close, full = giveup(plt, runs, args.out)
    for r in sorted(full, key=lambda r: (r['arm'], r['seed'])):
        e0, e1 = r['evals'][0], r['evals'][-1]
        print('D', r['arm'], r['seed'], 'turn', round(e0['dead_leaf']['backward'], 3), '->',
              round(e1['dead_leaf']['backward'], 3), 'success', round(e0['free']['free_success'], 3), '->',
              round(e1['free']['free_success'], 3), 'updates', sum(g.get('status') == 'active' for g in r['groups']))


if __name__ == '__main__':
    main()
