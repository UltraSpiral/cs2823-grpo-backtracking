"""Figures and numbers for the give-up-start experiment (4) and the step-mask experiment (5).

Reads runs/runpod/p7/*/metrics.jsonl (finished runs only: PASSED marker), the stop splits and
forced-turn probes under runs/runpod/stopsplit, and the start candidates under runs/runpod/fork-starts.
Writes to --out:

  fig_giveup          Experiment 4: P(backward at dead leaf), success after a dead end and unaided
                      success against GRPO step, one line per run, by arm
  fig_stepmask        Experiment 5: the same three panels for the step-mask arms on start B
  p7_numbers.md       per-arm tables (mean, min to max over GRPO seeds) and the start-candidate table

python -m backtracking.figures_p7 [--runs runs/runpod] [--out paper/figures] [--include-unfinished]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from backtracking.figures import ARM_COLOURS, ARM_NAMES, save, style

STEP_COLOURS = {'before': '#D55E00', 'after': '#0072B2', 'random': '#009E73', 'none': '#555555'}
STEP_NAMES = {'before': 'Only moves before the first backward move', 'after': 'Only moves from the first backward move on',
              'random': 'Random moves, same count as "before"', 'none': 'All moves (standard GRPO, Phase 3 runs)'}
RESUME_NAMES = {'resume-masked': 'Resume mask', 'random-drop-resume': 'Random drop', 'standard': 'Standard GRPO'}
RESUME_COLOURS = {'resume-masked': '#D55E00', 'random-drop-resume': '#009E73', 'standard': '#0072B2'}
RESUME_PANELS = (('P(untried branch), fork after a return', lambda e: e['fork_return']['untried']),
                 ('Success after reaching a dead end', lambda e: e['free']['success_after_dead']),
                 ('Unaided success', lambda e: e['free']['free_success']))
PANELS = (('P(backward) at the dead leaf', lambda e: e['dead_leaf']['backward']),
          ('Success after reaching a dead end', lambda e: e['free']['success_after_dead']),
          ('Unaided success', lambda e: e['free']['free_success']))


def load(path):
    rows = [json.loads(line) for line in (path / 'metrics.jsonl').open()
            if not line.startswith('{"event": "trajectories"')]
    return json.loads((path / 'config.json').read_text()), rows


def runs_of(root, include_unfinished):
    out = []
    for path in sorted((root / 'p7').glob('*')):
        if not (path / 'metrics.jsonl').exists():
            continue
        done = (path / 'PASSED').exists()
        if not done and not include_unfinished:
            continue
        config, rows = load(path)
        split = root / 'stopsplit' / f'{path.name}.json'
        probe = root / 'stopsplit' / f'{path.name}.turned.json'
        out.append(dict(
            name=path.name, done=done, config=config,
            start=('D' if 'patchmix' in config['checkpoint'] else 'R' if 'rows-' in config['checkpoint']
                   else 'N' if 'neutral-' in config['checkpoint'] else 'A' if 'p7-canonical' in config['checkpoint']
                   else 'B') + ('-closeup' if config['groups'] < 300 else ''),
            kept=kept_counts(path) if 'p7-canonical' in config['checkpoint'] or 'neutral-' in config['checkpoint'] else None,
            arm=config['arm'], step_mask=config.get('step_mask', 'none'), seed=config['seed'],
            evals=[r for r in rows if r['event'] == 'eval'], groups=[r for r in rows if r['event'] == 'group'],
            shuffle=next((r for r in reversed(rows) if r['event'] == 'permutation'), None),
            split=json.loads(split.read_text())['split']['fork'] if split.exists() else None,
            probe=json.loads(probe.read_text()) if probe.exists() and probe.stat().st_size else None))
    return out


def kept_counts(path):
    """Counts over the saved attempts of one run: what the update kept and what it never saw."""
    c = defaultdict(int)
    for line in (path / 'metrics.jsonl').open():
        if not line.startswith('{"event": "trajectories"'):
            continue
        for e in json.loads(line)['episodes']:
            c['attempts'] += 1
            c['resumed'] += e['resumed']
            c['kept'] += e['retained']
            c['kept_resumed'] += e['retained'] and e['resumed']
            c['kept_backward'] += e['retained'] and e['backward']
            c['kept_backward_success'] += e['retained'] and e['backward'] and e['success']
            c['resumed_success'] += e['resumed'] and e['success']
    return dict(c)


def updates_before(run, step):
    return sum(g.get('status') == 'active' for g in run['groups'] if g['group'] <= step)


def resume_section(plt, runs, label, out, name):
    """Experiment 7 on one start: figures, per-evaluation table and kept-attempt counts."""
    arms = [arm for arm in ('standard', 'resume-masked', 'random-drop-resume') if any(r['arm'] == arm for r in runs)]
    families = [(RESUME_NAMES[arm], RESUME_COLOURS[arm], [r for r in runs if r['arm'] == arm]) for arm in arms]
    panels(plt, families, label, out, name, ceiling=.5, which=RESUME_PANELS)
    short = (('P(untried branch) at fork', RESUME_PANELS[0][1]), ('Success after dead end', RESUME_PANELS[1][1]),
             RESUME_PANELS[2])
    panels(plt, families, label, out, name + '_poster', ceiling=.5, which=short, figsize=(7.4, 2.9))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharex=True)
    for ax, (title, value) in zip(axes, RESUME_PANELS[:2]):
        for text, colour, members in families:
            for index, run in enumerate(members):
                ax.plot([updates_before(run, e['step']) for e in run['evals']], [value(e) for e in run['evals']],
                        color=colour, lw=1.4, alpha=.85, marker='o', ms=2.5, label=text if index == 0 else None)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-.03, 1.03)
        ax.set_xlabel('updates applied')
        ax.grid(alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.08), fontsize=9)
    fig.tight_layout()
    save(fig, out, name + '_updates')
    plt.close(fig)
    lines = ['| Arm | Seed | Step | Updates so far | Fork probe: untried | searched | backward | STOP | off-menu | '
             'Dead leaf: backward | off-menu | Back at fork after dead end | Success after dead end | Unaided success | '
             'Valid letters |', '|' + '---|' * 15]
    for run in sorted(runs, key=lambda r: (r['arm'], r['seed'])):
        for e in run['evals']:
            f, d, free = e['fork_return'], e['dead_leaf'], e['free']
            lines.append(f"| {run['arm']} | {run['seed']}{'' if run['done'] else ' (unfinished)'} | {e['step']} | "
                         f"{updates_before(run, e['step'])} | {f['untried']:.3f} | {f['tried']:.3f} | {f['backward']:.3f} | "
                         f"{f['stop']:.3f} | {f['invalid']:.3f} | {d['backward']:.3f} | {d['invalid']:.3f} | "
                         f"{free['fork_after_dead']:.3f} | {free['success_after_dead']:.3f} | {free['free_success']:.3f} | "
                         f"{free['valid_rate']:.3f} |")
    lines += ['', '| Arm | Seed | Attempts sampled | With a resume | With a resume and success | Kept | Kept with a resume | '
              'Kept with a backward move | Kept, backward move and success | Shuffle return / forward | '
              'Stop part / letter part |', '|' + '---|' * 11]
    for run in sorted(runs, key=lambda r: (r['arm'], r['seed'])):
        c = run['kept'] or {}
        cell = lambda k: str(c.get(k, '--'))
        lines.append(f"| {run['arm']} | {run['seed']} | " + ' | '.join(cell(k) for k in (
            'attempts', 'resumed', 'resumed_success', 'kept', 'kept_resumed', 'kept_backward', 'kept_backward_success'))
            + ' | ' + (f"{run['shuffle']['post_goal_return']['estimate']:.2f} / {run['shuffle']['post_goal_forward']['estimate']:.2f}"
                       if run['shuffle'] else '--')
            + ' | ' + (f"{run['split']['stop_part']:+.3f} / {run['split']['letter_part']:+.3f}" if run['split'] else '--') + ' |')
    return lines


def spread(values, digits=3):
    values = [v for v in values if v is not None]
    if not values:
        return '--'
    if len(values) == 1:
        return f'{values[0]:.{digits}f}'
    return f'{fmean(values):.{digits}f} ({min(values):.{digits}f} to {max(values):.{digits}f})'


def panels(plt, families, title_note, out, name, ceiling=None, which=PANELS, figsize=(11.5, 3.5)):
    """families: list of (label, colour, runs). A narrower figsize gives the poster version (larger type)."""
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True)
    poster = figsize[0] < 9
    for ax, (title, value) in zip(axes, which):
        for label, colour, members in families:
            for index, run in enumerate(members):
                steps = [e['step'] for e in run['evals']]
                ax.plot(steps, [value(e) for e in run['evals']], color=colour, lw=1.6, alpha=.85,
                        ls='-' if run['done'] else '--', label=f'{label} (n={len(members)})' if index == 0 else None)
        ax.set_title(title, fontsize=8 if poster else 10)
        ax.set_ylim(-.03, 1.03)
        ax.set_xlabel('GRPO step', **(dict(fontsize=10) if poster else {}))
        if poster:
            ax.tick_params(labelsize=9)
        ax.grid(alpha=.25)
    if ceiling is not None:
        axes[2].axhline(ceiling, color='#888888', lw=1, ls=(0, (5, 4)))
        axes[2].text(axes[2].get_xlim()[1], ceiling - .09, 'ceiling without backtracking', ha='right', fontsize=8,
                     color='#666666')
    axes[0].set_ylabel('share / probability', **(dict(fontsize=10) if poster else {}))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(families), frameon=False, bbox_to_anchor=(.5, -.09),
               **(dict(fontsize=9, handlelength=1.5, columnspacing=1.2) if poster else {}))
    if not poster:
        fig.suptitle(title_note, fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, out, name)
    plt.close(fig)


def arm_table(members, key):
    cells = defaultdict(list)
    for run in members:
        cells[key(run)].append(run)
    lines = ['| Arm | Seeds | Unaided success, step 0 | Unaided success, end | After dead end, step 0 | After dead end, end | '
             'P(backward) at dead leaf, step 0 | at step 25 | at end | STOP share of attempts, end | Valid letters, end | '
             'Active / flat / too-few / no-moves groups | Kept share of attempts | Kept attempts that succeeded | '
             'Shuffle score at end, return / forward | Success after a forced turn, end | End with STOP forbidden | '
             'Stop part / letter part of gain |', '|' + '---|' * 18]
    for name, items in sorted(cells.items()):
        items.sort(key=lambda run: run['seed'])
        first = items[0]['evals'][0]
        last = [run['evals'][-1] for run in items]
        at25 = [next((e for e in run['evals'] if e['step'] == 25), None) for run in items]
        status = lambda run, s: sum(g.get('status') == s for g in run['groups'])
        kept = [sum(g['retained'] for g in run['groups']) / (len(run['groups']) * run['config']['rollouts'])
                for run in items]
        kept_ok = [sum(g['retained_success'] for g in run['groups']) / max(sum(g['retained'] for g in run['groups']), 1)
                   for run in items]
        lines.append('| ' + ' | '.join([
            name, ','.join(str(run['seed']) for run in items),
            f"{first['free']['free_success']:.3f}", spread([e['free']['free_success'] for e in last]),
            f"{first['free']['success_after_dead']:.3f}", spread([e['free']['success_after_dead'] for e in last]),
            f"{first['dead_leaf']['backward']:.4f}", spread([e and e['dead_leaf']['backward'] for e in at25]),
            spread([e['dead_leaf']['backward'] for e in last]), spread([e['free']['stop_rate'] for e in last]),
            spread([e['free']['valid_rate'] for e in last]),
            '; '.join(f"{status(run, 'active')}/{status(run, 'flat')}/{status(run, 'too_few')}/{status(run, 'no_moves')}"
                      for run in items),
            spread(kept), spread(kept_ok),
            '; '.join(f"{run['shuffle']['post_goal_return']['estimate']:.2f}/{run['shuffle']['post_goal_forward']['estimate']:.2f}"
                      if run['shuffle'] else '--' for run in items),
            spread([run['probe'] and run['probe']['success'] for run in items]),
            spread([run['split'] and run['split']['success']['trained_no_stop'] for run in items]),
            '; '.join(f"{run['split']['stop_part']:.3f}/{run['split']['letter_part']:.3f}" if run['split'] else '--'
                      for run in items)]) + ' |')
    return lines


def candidates(root):
    lines = ['| Candidate | SFT step | Shuffle, return | Shuffle, forward | Valid letters | P(backward) at dead leaf | '
             'P(STOP) at dead leaf | Unaided success | Success after a forced turn |', '|' + '---|' * 9]
    for path in sorted((root / 'fork-starts').glob('*/metrics.jsonl')):
        for line in path.open():
            r = json.loads(line)
            if r['event'] != 'check' or 'turned' not in r:
                continue
            p = r['permutation']
            lines.append(f"| `{path.parent.name}` | {r['step']} | {p['post_goal_return']['estimate']:.3f} | "
                         f"{p['post_goal_forward']['estimate']:.3f} | {r['free']['valid_rate']:.3f} | "
                         f"{r['dead_leaf']['backward']:.4f} | {r['dead_leaf']['stop']:.4f} | "
                         f"{r['free']['free_success']:.3f} | {r['turned']['success']:.3f} |")
    return lines


RECIPES = (('giveup-', 'Dead-stop rows mixed in from the base model'), ('p7-canonical', 'Plain start (no give-up habit)'),
           ('patch-', 'P: patch, dead-stop rows only'), ('patchmix-', 'P2: patch mixed with the pool, one copy'),
           ('patchmix3-', 'P2: patch mixed with the pool, three copies'), ('rows-', 'R: dead-stop and post-turn rows'))


def candidate_tex(root, out):
    """LaTeX table of every start candidate with a forced-turn probe (step-0 measurements)."""
    lines = ['% Generated by backtracking.figures_p7; do not edit.', '\\begin{tabular}{llrcccccc}', '\\toprule',
             'Recipe & Candidate & Step & $\\lambda$ return & $\\lambda$ forward & Valid & P(STOP) at dead leaf & '
             'Unaided success & After forced turn\\\\', '\\midrule']
    for prefix, recipe in RECIPES:
        for path in sorted((root / 'fork-starts').glob(f'{prefix}*/metrics.jsonl')):
            for line in path.open():
                r = json.loads(line)
                if r['event'] != 'check' or 'turned' not in r:
                    continue
                p = r['permutation']
                name = path.parent.name.replace('_', '\\_')
                lines.append(f"{recipe} & \\texttt{{{name}}} & {r['step']} & {p['post_goal_return']['estimate']:.2f} & "
                             f"{p['post_goal_forward']['estimate']:.2f} & {r['free']['valid_rate']:.2f} & "
                             f"{r['dead_leaf']['stop']:.4f} & {r['free']['free_success']:.3f} & "
                             f"{r['turned']['success']:.3f}\\\\")
    lines += ['\\bottomrule', '\\end{tabular}']
    (out / 'table_candidates.tex').write_text('\n'.join(lines) + '\n')
    return len(lines) - 6


def main(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style(plt)
    runs = runs_of(args.runs, args.include_unfinished)
    exp4 = [run for run in runs if run['start'] == 'D']
    exp5 = [run for run in runs if run['start'] == 'B']
    args.out.mkdir(parents=True, exist_ok=True)
    if exp4:
        panels(plt, [(ARM_NAMES[arm], ARM_COLOURS[arm], [r for r in exp4 if r['arm'] == arm])
                     for arm in ('standard', 'masked', 'random-drop') if any(r['arm'] == arm for r in exp4)],
               'Give-up start: the start stops at dead ends; masked GRPO never updates on an attempt that turns back',
               args.out, 'fig_giveup', ceiling=.5)
        panels(plt, [({'masked': 'Turn mask'}.get(arm, ARM_NAMES[arm]), ARM_COLOURS[arm], [r for r in exp4 if r['arm'] == arm])
                     for arm in ('standard', 'masked', 'random-drop') if any(r['arm'] == arm for r in exp4)], '',
               args.out, 'fig_giveup_poster', ceiling=.5, figsize=(7.4, 2.9), which=(
                   ('P(backward) at dead leaf', PANELS[0][1]), ('Success after dead end', PANELS[1][1]), PANELS[2]))
    if exp5:
        panels(plt, [(STEP_NAMES[mode], STEP_COLOURS[mode], [r for r in exp5 if r['step_mask'] == mode])
                     for mode in ('before', 'after', 'random') if any(r['step_mask'] == mode for r in exp5)],
               'Start B, standard GRPO with the update restricted to some moves of each attempt', args.out,
               'fig_stepmask', ceiling=.5)
        panels(plt, [({'before': 'Moves before first backward move', 'after': 'From first backward move on',
                       'random': 'Random moves'}[mode], STEP_COLOURS[mode], [r for r in exp5 if r['step_mask'] == mode])
                     for mode in ('before', 'after', 'random') if any(r['step_mask'] == mode for r in exp5)], '', args.out,
               'fig_stepmask_poster', ceiling=.5, figsize=(7.4, 2.9), which=(
                   ('P(backward) at dead leaf', PANELS[0][1]), ('Success after dead end', PANELS[1][1]), PANELS[2]))
    closeup = [run for run in runs if run['start'] == 'D-closeup']
    if closeup:
        which = (PANELS[0], ('Success after a forced turn at the dead leaf (probe)', lambda e: e['turned']['success']),
                 PANELS[2])
        panels(plt, [(ARM_NAMES[arm], ARM_COLOURS[arm], [r for r in closeup if r['arm'] == arm])
                     for arm in ('standard', 'masked') if any(r['arm'] == arm for r in closeup)],
               'Give-up start, first 60 steps, evaluated every 5 steps', args.out, 'fig_giveup_closeup', ceiling=.5,
               which=which)
    lines = ['# Phase 7 numbers', '', f'{sum(r["done"] for r in runs)} finished runs under `runs/runpod/p7`; generated by '
             'backtracking.figures_p7. Mean (min to max) over GRPO seeds.', '',
             '## Experiment 4: give-up start D', ''] + arm_table(exp4, lambda run: run['arm'])
    exp4c = [run for run in runs if run['start'] == 'R']
    if exp4c:
        panels(plt, [(ARM_NAMES[arm], ARM_COLOURS[arm], [r for r in exp4c if r['arm'] == arm])
                     for arm in ('standard', 'masked') if any(r['arm'] == arm for r in exp4c)],
               'Second give-up start (R)', args.out, 'fig_giveup_startR', ceiling=.5,
               which=(PANELS[0], ('Success after a forced turn at the dead leaf (probe)',
                                  lambda e: e['turned']['success']), PANELS[2]))
    lines += ['', '## Experiment 4c: second give-up start R', ''] + arm_table(exp4c, lambda run: run['arm'])
    lines += ['', '### Prediction check: unaided success = direct success + dead-end share x forced-turn success', '',
              '| Start | Arm | Seed | Direct success share | Dead-end share | Forced-turn success, step 0 | '
              'Forced-turn success, end | Predicted from step-0 probe | Predicted from end probe | Observed unaided success |',
              '|' + '---|' * 10]
    for run in sorted(exp4 + exp4c, key=lambda r: (r['start'], r['arm'], r['seed'])):
        last = run['evals'][-1]
        counts = last['free']['counts']
        direct = (counts['success'] - counts['dead_success']) / counts['rollouts']
        dead = counts['dead'] / counts['rollouts']
        end = last.get('turned', run['probe'] or {}).get('success')
        first = run['evals'][0].get('turned', {}).get('success', .6 if run['start'] == 'D' else None)
        lines.append(f"| {run['start']} | {run['arm']} | {run['seed']} | {direct:.3f} | {dead:.3f} | "
                     + ' | '.join('--' if v is None else f'{v:.3f}' for v in (
                         first, end, None if first is None else direct + dead * first,
                         None if end is None else direct + dead * end, last['free']['free_success'])) + ' |')
    lines += ['', '## Experiment 5: step mask on start B (standard GRPO)', ''] + arm_table(
        exp5, lambda run: f"step mask: {run['step_mask']}")
    lines += ['', '## Experiment 4b: close-up (60 groups, evaluation every 5, forced-turn probe)', '',
              '| Arm | Seed | Step | P(backward) at dead leaf | Success after a forced turn | STOP share after a forced turn | '
              'Unaided success | Success after a dead end |', '|' + '---|' * 8]
    for run in sorted(closeup, key=lambda r: (r['arm'], r['seed'])):
        for e in run['evals']:
            lines.append(f"| {run['arm']} | {run['seed']} | {e['step']} | {e['dead_leaf']['backward']:.3f} | "
                         f"{e['turned']['success']:.3f} | {e['turned']['stop']:.3f} | {e['free']['free_success']:.3f} | "
                         f"{e['free']['success_after_dead']:.3f} |")
    for key, title, label, name in (
            ('A', 'Experiment 7a: resume mask, original prompt, plain start', 'Plain start, original prompt', 'fig_resume'),
            ('N', 'Experiment 7b: resume mask, neutral prompt', 'Plain start, neutral prompt', 'fig_resume_neutral')):
        members = [run for run in runs if run['start'] == key]
        if members:
            lines += ['', f'## {title}', ''] + arm_table(members, lambda run: run['arm']) + [''] + resume_section(
                plt, members, label, args.out, name)
    lines += ['', '## Start candidates (step-0 measurements)', ''] + candidates(args.runs)
    print(candidate_tex(args.runs, args.out), 'start candidates in table_candidates.tex')
    (args.out / 'p7_numbers.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs/runpod'))
    parser.add_argument('--out', type=Path, default=Path('paper/figures'))
    parser.add_argument('--include-unfinished', action='store_true')
    main(parser.parse_args())
