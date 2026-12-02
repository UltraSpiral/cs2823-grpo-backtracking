"""Figures and the run table for the paper and poster, from saved metrics only.

Reads every metrics.jsonl under --runs (written by backtracking.longrun, backtracking.tree_run and
backtracking.tree_start; backtracking.fork_start logs are only listed), every run under --tabular
(backtracking.tabular) and every stop-split JSON (backtracking.stopsplit), and writes to --out:

  fig_exp1_curves        Experiment 1, one column per starting checkpoint: unaided success, success
                         after a dead end, share of attempts ending in STOP, kept share of the mask
  fig_tree_depth         tree: success by evaluation depth for each training curriculum
  fig_tree_skills        tree: turn, climb and resume against step, by arm
  fig_tree_skills_final  the same three skills at the last evaluation, one dot per run
  fig_tabular            lookup-table control: success by arm, and the change of post-backward rows
  fig_stopsplit          stop part and letter part of the success gain, one stacked bar per run
  table_runs.tex / .md   one row per finished run
  table_stopsplit.tex / .md   the numbers behind fig_stopsplit

Each figure is written as PDF and PNG. A run counts as finished only if its directory holds a PASSED
marker. Unfinished runs are left out unless --include-unfinished is given; then they are drawn dashed
(hollow in the dot chart), labelled "running", kept out of every mean, and listed in the table with
their status. A run whose directory name contains "stopped" was killed after it collapsed: it is left
out of every figure, mean and table unless --include-stopped is given; then it is drawn dash-dotted and
labelled, and still kept out of every mean.
Anything that is missing is skipped with a printed note. Runs are grouped by their config.json; the
directory name is read only when the config lacks a field. Runs under a directory named smoke* are
ignored unless --include-smoke is given or --runs points inside it.

A figure never averages over different settings. If the runs of one experiment differ in learning
rate, group count, rollouts or temperature, the setting with the most finished runs is drawn and the
others are named in a printed note; choose another with --exp1-where / --tree-where key=value.
Experiment 1 prefers learning rate 3e-6 and never mixes starting checkpoints: each start is its own
column, and --exp1-where start=45 (the seed of the start, or its letter A, B, C) keeps one of them.
Stop-split files are read from <runs>/stopsplit/*.json unless --stopsplit names another directory.

python -m backtracking.figures --runs runs/runpod --tabular runs/tabular --out paper/figures
python -m backtracking.figures --runs runs/runpod --tabular runs/tabular --list
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


ARMS = ('standard', 'masked', 'random-drop', 'random-reward')


# Okabe-Ito blue, vermillion and green plus a dark purple: every pair separates under deutan, protan
# and tritan simulation (checked with the dataviz validator, all pairs, white surface).
ARM_COLOURS = {'standard': '#0072B2', 'masked': '#D55E00', 'random-drop': '#009E73',
               'random-reward': '#882E72'}


ARM_MARKERS = {'standard': 'o', 'masked': 's', 'random-drop': '^', 'random-reward': 'D'}


ARM_NAMES = {'standard': 'Standard GRPO', 'masked': 'Masked GRPO', 'random-drop': 'Random drop',
             'random-reward': 'Random reward (control)'}


# Evaluation depth is ordered, so it gets a dark-to-light ramp that shares no hue with the arms.
DEPTH_COLOURS = {1: '#2C115F', 2: '#B73779', 3: '#D9661F', 4: '#8C6D00'}


DEPTH_MARKERS = {1: 'o', 2: 's', 3: '^', 4: 'D'}


INK, MUTED, GRID = '#1A1A1A', '#5F5F5F', '#E3E3E3'


SKILLS = (('turn', 'dead_leaf', 'backward', 'Turn', 'Probability of going back\nat a dead end'),
          ('climb', 'exhausted_fork', 'backward', 'Climb', 'Probability of going back up\nfrom a used-up fork'),
          ('resume', 'open_fork_after_return', 'forward_open', 'Resume',
           'Probability of taking an untried\nbranch after returning'))


SETTING_KEYS = ('learning_rate', 'groups', 'rollouts', 'temperature')


# Starting checkpoints of Experiment 1, in column order: (seed, part of the checkpoint path, letter).
EXP1_STARTS = ((43, 'canonical-seed43/step-960', 'A'), (45, 'canonical-seed45/step-960', 'B'),
               (44, 'canonical-seed44/step-1920', 'C'))


EXP1_PREFER = {'learning_rate': 3e-6}


RUNNING, STOPPED = (0, (4, 3)), (0, (7, 2, 1.5, 2))


# Stop-split parts are not arms, so they stay off the arm hues: a neutral and an amber.
PART_COLOURS = {'stop_part': '#4D4D4D', 'letter_part': '#E69F00'}


PART_NAMES = {'stop_part': 'Stops less (STOP part)', 'letter_part': 'Chooses better letters (letter part)'}


def start_of(checkpoint):
    """(seed, label, order) of a starting checkpoint path; the three Experiment 1 starts get letters."""
    text = str(checkpoint or '').replace('\\', '/')
    for order, (seed, needle, letter) in enumerate(EXP1_STARTS):
        if needle in text:
            return seed, f'start {letter} (seed {seed})', order
    seed, step = re.search(r'seed(\d+)', text), re.search(r'step-(\d+)', text)
    if seed:
        seed = int(seed.group(1))
        kind = 'tree start' if 'tree-start' in text else 'start'
        return seed, f'{kind} seed {seed}' + (f', step {step.group(1)}' if step else ''), 10 + seed
    return None, None, 99


# ---------------------------------------------------------------------------------------------
# Loading


def read_events(path):
    """Events of a metrics.jsonl, without the bulky per-rollout lines; a cut-off last line is dropped."""
    events = []
    with open(path) as handle:
        for line in handle:
            if '"event": "trajectories"' in line[:40]:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def from_name(name):
    """Fallback only: arm, start, seed and learning rate from '<arm>-start<S>-seed<G>-<variant>'."""
    found = {}
    arm = re.search(r'(random-drop|standard|masked)', name)
    if arm:
        found['arm'] = arm.group(1)
    for key, pattern, kind in (('start', r'start([A-Za-z0-9]+)', str), ('seed', r'seed(\d+)', int),
                               ('learning_rate', r'lr(\d(?:\.\d+)?e-?\d+|\d*\.\d+)', float)):
        match = re.search(pattern, name)
        if match:
            found[key] = kind(match.group(1))
    if re.search(r'random-?reward', name):
        found['reward'] = 'random'
    return found


class Run:
    """One GPU run: a directory with config.json and metrics.jsonl, or a loose *-metrics.jsonl."""

    def __init__(self, metrics, root):
        self.metrics = metrics
        loose = metrics.name != 'metrics.jsonl'
        self.path = metrics if loose else metrics.parent
        self.name = metrics.name.removesuffix('-metrics.jsonl') if loose else metrics.parent.name
        try:
            self.label = str(self.path.relative_to(root))
        except ValueError:
            self.label = str(self.path)
        self.config = {} if loose else (read_json(metrics.parent / 'config.json') or {})
        self.has_config = bool(self.config)
        self.events = read_events(metrics)
        self.named = from_name(self.name)
        self.kind = self.sniff()
        summary = any(event.get('event') == 'summary' for event in self.events)
        self.stopped = 'stopped' in self.name.lower()
        self.finished = (summary if loose else (metrics.parent / 'PASSED').exists()) and not self.stopped
        seen = {}
        for event in self.events:
            if event.get('event') in ('eval', 'check') and 'step' in event:
                seen[event['step']] = event
        self.evals = [seen[step] for step in sorted(seen)]
        self.groups = [event for event in self.events if event.get('event') == 'group']

    def sniff(self):
        kinds = {event.get('event') for event in self.events}
        if any(event.get('event') == 'check' and 'permutation' in event and 'free' in event
               for event in self.events):
            return 'fork_start'
        if kinds & {'check', 'pool'}:
            return 'fork_start' if 'save_at' in self.config and 'check_at' not in self.config else 'tree_start'
        for event in self.events:
            if event.get('event') == 'eval':
                if 'depths' in event:
                    return 'tree'
                if 'free' in event and 'dead_leaf' in event:
                    return 'exp1'
        if 'arm' in self.config:
            return 'tree' if 'k' in self.config or 'depths' in self.config else 'exp1'
        if 'check_at' in self.config:
            return 'tree_start'
        return 'unknown'

    def get(self, key, default=None):
        if key in self.config and self.config[key] is not None:
            return self.config[key]
        return self.named.get(key, default)

    @property
    def base_arm(self):
        arm = self.get('arm')
        if arm is None:
            arm = next((event['arm'] for event in self.events if 'arm' in event), '?')
        return arm

    @property
    def reward(self):
        reward = self.get('reward')
        if reward is None:
            reward = next((event['reward'] for event in self.events if 'reward' in event), 'task')
        return reward

    @property
    def arm(self):
        """The colour group: the three arms, with every coin-flip-reward run as its own control."""
        return 'random-reward' if self.reward == 'random' else self.base_arm

    @property
    def arm_text(self):
        return self.base_arm + (' (random reward)' if self.reward == 'random' else '')

    @property
    def seed(self):
        return self.get('seed')

    @property
    def start(self):
        """Short name of the starting checkpoint, from the config; 'start<S>' of the name otherwise."""
        checkpoint = self.config.get('checkpoint')
        if checkpoint:
            parts = [part for part in Path(str(checkpoint)).parts if part not in ('checkpoint', '/')]
            return '/'.join(parts[-2:])
        return self.named.get('start', '?')

    @property
    def start_info(self):
        """(seed, label, order) of the start; from the directory name when the config has no checkpoint."""
        seed, label, order = start_of(self.config.get('checkpoint'))
        if label is None:
            digits = re.match(r'\d+', str(self.named.get('start', '')))
            if digits:
                seed = int(digits.group())
                label, order = f'start seed {seed} (from the name)', 10 + seed
            else:
                label = 'start unknown'
        return seed, label, order

    @property
    def start_label(self):
        return self.start_info[1]

    @property
    def status(self):
        return 'stopped' if self.stopped else 'finished' if self.finished else 'running'

    @property
    def train_depths(self):
        depths = self.config.get('depths')
        return tuple(depths) if depths else None

    @property
    def setting(self):
        return tuple(self.get(key) for key in SETTING_KEYS)

    @property
    def last_step(self):
        return self.evals[-1]['step'] if self.evals else None

    def rollouts(self):
        return self.get('rollouts') or 48

    def kept(self):
        """(group, share of the group's attempts that entered the update)."""
        rows = []
        for event in self.groups:
            if 'kept' in event:
                rows.append((event['group'], event['kept']))
            elif 'retained' in event:
                rows.append((event['group'], event['retained'] / self.rollouts()))
            elif 'discard_rate' in event:
                rows.append((event['group'], 1 - event['discard_rate']))
        return rows

    def status_counts(self):
        summary = next((event for event in reversed(self.events) if event.get('event') == 'summary'), None)
        if summary and 'active_groups' in summary:
            return {status: summary.get(f'{status}_groups') for status in ('active', 'flat', 'too_few')}
        if not all('status' in event for event in self.groups):
            return {status: None for status in ('active', 'flat', 'too_few')}
        counts = Counter(event.get('status') for event in self.groups)
        return {status: counts[status] for status in ('active', 'flat', 'too_few')}

    def lambdas(self):
        """Menu-shuffle score on post-goal return states at the first and last permutation event."""
        rows = sorted((event for event in self.events if event.get('event') == 'permutation'),
                      key=lambda event: event.get('step', 0))
        before = next((row for row in rows if row.get('step') == 0), None)
        after = next((row for row in reversed(rows) if row.get('step', 0) > 0), None)
        scores = []
        for row in (before, after):
            score = None if row is None else row.get('post_goal_return')
            scores.append(score.get('estimate') if isinstance(score, dict) else score)
        return tuple(scores)


class Tabular:
    """One backtracking.tabular output directory: several seeds in one metrics.jsonl."""

    def __init__(self, path, root):
        self.path, self.name = path, path.name
        self.label = str(path.relative_to(root))
        self.config = read_json(path / 'config.json') or {}
        self.summary = read_json(path / 'summary.json')
        self.finished = (path / 'PASSED').exists()
        self.seeds = defaultdict(dict)
        for event in read_events(path / 'metrics.jsonl'):
            if event.get('event') == 'eval':
                self.seeds[event.get('seed')][event['step']] = event
        self.seeds = {seed: [rows[step] for step in sorted(rows)] for seed, rows in self.seeds.items()}
        task = self.config.get('task') or ('fork' if self.name.startswith('fork') else 'tree')
        blind = self.config.get('key_depth', 'no' if 'nodepth' in self.name else 'yes') == 'no'
        self.task = task + ('-nodepth' if blind else '')
        arm = self.config.get('arm') or from_name(self.name).get('arm', '?')
        random = self.config.get('reward', 'random' if 'randomreward' in self.name else 'task') == 'random'
        self.base_arm, self.arm = arm, 'random-reward' if random else arm
        self.arm_text = arm + (' (random reward)' if random else '')

    def suite(self, depth):
        """Name of the evaluation suite to plot: 'fork', or 'depth<D>' on the tree."""
        names = list(next(iter(self.seeds.values()))[0]['free']) if self.seeds else []
        if f'depth{depth}' in names:
            return f'depth{depth}'
        return names[0] if names else None

    @property
    def last_step(self):
        steps = [rows[-1]['step'] for rows in self.seeds.values() if rows]
        return min(steps) if steps else None


def discover(root, include_smoke=False):
    runs, skipped = [], []
    if not root.is_dir():
        return runs, skipped
    for metrics in sorted({*root.rglob('metrics.jsonl'), *root.rglob('*-metrics.jsonl')}):
        inside = metrics.relative_to(root).parts[:-1]
        if not include_smoke and any(part.lower().startswith('smoke') for part in inside):
            skipped.append(metrics)
            continue
        runs.append(Run(metrics, root))
    return runs, skipped


class Split:
    """One backtracking.stopsplit output: the gain of a trained checkpoint over its start, in two parts."""

    def __init__(self, path, runs):
        data = read_json(path)
        data = data if isinstance(data, dict) else {}
        self.path, self.label = path, path.name
        self.tasks = {str(task): row for task, row in (data.get('split') or {}).items()
                      if isinstance(row, dict) and isinstance(row.get('success'), dict)
                      and all(row.get(key) is not None for key in ('gain', 'stop_part', 'letter_part'))}
        trained = Path(str(data.get('trained') or ''))
        self.name = trained.parent.name or path.stem
        folder = trained.parent.as_posix()
        self.run = (next((run for run in runs if folder.endswith(run.label)), None)
                    or next((run for run in runs if run.name == self.name), None))
        named = from_name(self.name)
        self.arm = self.run.arm if self.run else ('random-reward' if named.get('reward') == 'random'
                                                  else named.get('arm', '?'))
        self.seed = self.run.seed if self.run else named.get('seed')
        self.stopped = 'stopped' in self.name.lower()
        _, self.start_label, self.start_order = start_of(data.get('start'))
        if self.start_label is None:
            self.start_label = self.run.start_label if self.run else 'start unknown'

    @property
    def order(self):
        return (self.start_order, self.start_label, ARMS.index(self.arm) if self.arm in ARMS else 9,
                self.seed or 0, self.name)


def discover_splits(folder, runs):
    if not folder.is_dir():
        return None
    return sorted((Split(path, runs) for path in sorted(folder.glob('*.json'))), key=lambda item: item.order)


def discover_tabular(root):
    if root is None or not root.is_dir():
        return []
    return [Tabular(path.parent, root) for path in sorted(root.glob('*/metrics.jsonl'))]


# ---------------------------------------------------------------------------------------------
# Numbers


def exp1_success(event):
    return event.get('free', {}).get('free_success')


def exp1_turn(event):
    return event.get('dead_leaf', {}).get('backward')


def exp1_free(field):
    return lambda event: event.get('free', {}).get(field)


def tree_free(depth, field):
    return lambda event: event.get('depths', {}).get(str(depth), {}).get('free', {}).get(field)


def tree_forced(depth, state, field):
    return lambda event: (event.get('depths', {}).get(str(depth), {}).get('forced', {})
                          .get(state, {}).get(field))


def series(evals, value):
    """(steps, values) of one run, leaving out evaluations where the value is absent or null."""
    points = [(event['step'], value(event)) for event in evals]
    points = [(step, y) for step, y in points if y is not None]
    return [step for step, _ in points], [y for _, y in points]


def mean_series(curves):
    """Mean over runs at the steps every run has; None when fewer than one run or no shared step."""
    curves = [dict(zip(*curve)) for curve in curves if curve[0]]
    if not curves:
        return [], []
    steps = sorted(set.intersection(*(set(curve) for curve in curves)))
    return steps, [fmean(curve[step] for curve in curves) for step in steps]


def smooth(values, window):
    """Trailing mean over at most `window` groups."""
    out, total = [], 0.
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def key_value(text):
    """argparse type of --exp1-where / --tree-where."""
    key, sign, value = text.partition('=')
    if not sign or not key.strip() or not value.strip():
        raise argparse.ArgumentTypeError(f'expected KEY=VALUE, e.g. learning_rate=1e-5 or start=45, got {text!r}')
    return key.strip().replace('-', '_'), value.strip()


def start_matches(run, wanted):
    """`start=45`, `start=B`, `start=seed45`, the full label, or a part of the checkpoint path."""
    seed, label, _ = run.start_info
    wanted = wanted.strip().lower()
    letter = re.match(r'start (\w) ', label)
    names = {label.lower(), str(run.start).lower()}
    if seed is not None:
        names |= {str(seed), f'seed{seed}', f'seed {seed}'}
    if letter:
        names |= {letter.group(1).lower(), f'start {letter.group(1)}'.lower()}
    return wanted in names or (len(wanted) > 3 and wanted in str(run.config.get('checkpoint', '')).lower())


def matches(run, where):
    for key, wanted in where.items():
        if key == 'start':
            if not start_matches(run, wanted):
                return False
            continue
        have = run.get(key)
        try:
            same = math.isclose(float(have), float(wanted), rel_tol=1e-9)
        except (TypeError, ValueError):
            same = str(have) == wanted or (isinstance(have, list) and ','.join(map(str, have)) == wanted)
        if not same:
            return False
    return True


def one_setting(runs, where, what, prefer=None):
    """Keep the runs of one training setting, so no curve averages over different settings.

    Stopped runs (present only with --include-stopped) are never averaged, so they do not vote and are
    kept whatever their setting. `prefer` names the setting to take when the filter leaves a choice.
    """
    runs = [run for run in runs if matches(run, where)]
    halted = [run for run in runs if run.stopped]
    runs = [run for run in runs if not run.stopped]
    settings = Counter(run.setting for run in runs)
    if len(settings) <= 1:
        return runs + halted
    finished = Counter(run.setting for run in runs if run.finished)

    def liked(setting):
        for key, value in (prefer or {}).items():
            have = setting[SETTING_KEYS.index(key)]
            if key not in where and not (have is not None and math.isclose(float(have), value, rel_tol=1e-9)):
                return False
        return bool(prefer)

    chosen = max(settings, key=lambda setting: (liked(setting), finished[setting], settings[setting]))
    text = lambda setting: ', '.join(f'{key}={value}' for key, value in zip(SETTING_KEYS, setting))
    print(f'note: {what} runs use {len(settings)} settings; drawing [{text(chosen)}] '
          f'({settings[chosen]} runs). Left out:')
    for setting, count in settings.items():
        if setting != chosen:
            print(f'        [{text(setting)}] ({count} runs)')
    return [run for run in runs if run.setting == chosen] + halted


# ---------------------------------------------------------------------------------------------
# Drawing


def style(plt):
    plt.rcParams.update({
        'font.size': 17, 'axes.titlesize': 19, 'axes.labelsize': 17, 'xtick.labelsize': 15,
        'ytick.labelsize': 15, 'legend.fontsize': 16, 'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
        'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 1.,
        'axes.axisbelow': True, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.titlepad': 12, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 200, 'figure.dpi': 100, 'lines.solid_capstyle': 'round'})


def share_axis(ax, top=1.):
    from matplotlib.ticker import PercentFormatter

    ax.set_ylim(-.03 * top, top * 1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))


def step_axis(ax, label='GRPO step'):
    from matplotlib.ticker import MaxNLocator

    ax.set_xlabel(label)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.margins(x=.03)
    ax.set_xlim(0, max(ax.get_xlim()[1], 1))


def family(ax, curves, colour, marker, unfinished=(), size=7, stopped=(), labels=()):
    """Thin line per finished run, thick line for their mean, dashed thin lines for running runs.

    `stopped` curves are dash-dotted; `labels`, one per stopped curve, are written at their last point.
    """
    curves = [curve for curve in curves if curve[0]]
    for x, y in curves:
        ax.plot(x, y, color=colour, lw=1.3, alpha=.45, marker=marker if len(x) == 1 else None, ms=8, clip_on=len(x) > 1)
    x, y = mean_series(curves)
    if x:
        ax.plot(x, y, color=colour, lw=3.2, marker=marker, ms=size, markeredgecolor='white',
                markeredgewidth=1.2, markevery=max(1, len(x) // 13))
    for x, y in unfinished:
        if x:
            ax.plot(x, y, color=colour, lw=1.8, ls=RUNNING, alpha=.9,
                    marker=marker if len(x) == 1 else None, ms=8, mfc='white', clip_on=len(x) > 1)
    for index, (x, y) in enumerate(stopped):
        if x:
            ax.plot(x, y, color=colour, lw=1.6, ls=STOPPED, alpha=.8)
            ax.plot(x[-1:], y[-1:], color=colour, marker='X', ms=10, markeredgecolor='white', ls='none')
            if index < len(labels) and labels[index]:
                ax.annotate(labels[index], xy=(x[-1], y[-1]), xytext=(7, 0), textcoords='offset points',
                            ha='left', va='center', fontsize=12, color=INK, zorder=6,
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=.8))
    return bool(curves) or any(x for x, _ in unfinished) or any(x for x, _ in stopped)


def curves_of(members, value):
    """Arguments of `family` for the runs of one arm: finished, running and stopped curves."""
    done, running, halted = split(members)
    return dict(curves=[series(run.evals, value) for run in done],
                unfinished=[series(run.evals, value) for run in running],
                stopped=[series(run.evals, value) for run in halted])


def stopped_label(run):
    return f'stopped, lr {rate(run.get("learning_rate"))}'


def ceiling_line(ax, y, text=None, colour=MUTED, ls=(0, (5, 4))):
    ax.axhline(y, color=colour, lw=1.6, ls=ls, zorder=1)
    if text:
        ax.annotate(text, xy=(1, y), xycoords=('axes fraction', 'data'), xytext=(-6, -7),
                    textcoords='offset points', ha='right', va='top', fontsize=14, color=INK, zorder=6,
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=.85))


def arm_legend(fig, arms, counts, running, top=1.0, columns=None, unit='run', stopped=False, extra=()):
    from matplotlib.lines import Line2D

    handles = []
    for arm in arms:
        n = counts.get(arm, 0)
        text = f'{ARM_NAMES[arm]} ({n} {unit}{"s" if n != 1 else ""})' if n else ARM_NAMES[arm]
        handles.append(Line2D([], [], color=ARM_COLOURS[arm], lw=3.2, marker=ARM_MARKERS[arm], ms=8,
                              markeredgecolor='white', label=text))
    handles.append(Line2D([], [], color=MUTED, lw=1.3, alpha=.6, label=f'thin: one {unit}, thick: mean'))
    if running:
        handles.append(Line2D([], [], color=MUTED, lw=1.8, ls=RUNNING, label='dashed: still running'))
    if stopped:
        handles.append(stopped_handle())
    handles += list(extra)
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.01, top), ncol=columns or len(handles),
               handlelength=2.2, columnspacing=1.6, borderaxespad=0)


def stopped_handle():
    from matplotlib.lines import Line2D

    return Line2D([], [], color=MUTED, lw=1.6, ls=STOPPED, marker='X', ms=9, markeredgecolor='white',
                  label='dash-dot: stopped after collapse')


def save(fig, out, name):
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{suffix}', bbox_inches='tight', pad_inches=.15, facecolor='white')
    plt.close(fig)
    print(f'wrote {out / name}.pdf and .png')


def by_arm(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run.arm].append(run)
    return {arm: groups[arm] for arm in ARMS if arm in groups}


def split(runs):
    """Finished runs, runs still going, and runs that were stopped by hand."""
    return ([run for run in runs if run.finished], [run for run in runs if not run.finished and not run.stopped],
            [run for run in runs if run.stopped])


# ---------------------------------------------------------------------------------------------
# Figures


EXP1_ROWS = ((exp1_success, 'Unaided success', 'Share of attempts that\nreach the goal'),
             (exp1_free('success_after_dead'), 'Success after a dead end',
              'Share reaching the goal,\nof attempts that hit the dead end'),
             (exp1_free('stop_rate'), 'Attempts ending in STOP', 'Share of attempts that\nend in STOP'))


def fig_exp1(runs, out, where):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = [run for run in runs if run.kind == 'exp1' and run.evals and matches(run, where)]
    if not runs:
        print('skip fig_exp1_curves: no Experiment 1 run with an evaluation'
              + (f' matches {", ".join(f"{k}={v}" for k, v in where.items())}' if where else ''))
        return
    columns = {}
    for _, label, order in sorted({run.start_info for run in runs}, key=lambda info: (info[2], info[1])):
        members = one_setting([run for run in runs if run.start_label == label], {},
                              f'Experiment 1, {label}', EXP1_PREFER if 'learning_rate' not in where else None)
        if members:
            columns[label] = members
    if not columns:
        print('skip fig_exp1_curves: no Experiment 1 run left after choosing one setting')
        return
    runs = [run for members in columns.values() for run in members]
    arms = by_arm(runs)
    n = len(columns)
    width = max(7.4 * n + .6, 9.5)
    fig, axes = plt.subplots(4, n, figsize=(width, 17.2), sharex='col', sharey='row', constrained_layout=True,
                             squeeze=False)
    for column, (label, members) in enumerate(columns.items()):
        groups = by_arm(members)
        for row, (value, _, ylabel) in enumerate(EXP1_ROWS):
            ax = axes[row][column]
            for arm, group in groups.items():
                family(
                    ax, colour=ARM_COLOURS[arm], marker=ARM_MARKERS[arm], **curves_of(group, value),
                    labels=[stopped_label(run) for run in split(group)[2]] if row == 0 else ())
            share_axis(ax)
        ceiling_line(axes[0][column], .5, ls=(0, (1, 2.2)))
        done = len(split(members)[0])
        axes[0][column].set_title(f'{label[0].upper()}{label[1:]}\n{len(members)} run{"s" if len(members) != 1 else ""}, '
                                  f'{done} finished', linespacing=1.35)

        ax = axes[3][column]
        masked = [run for run in groups.get('masked', []) if run.kept()]
        if masked:
            window = max(1, min(25, max(len(run.kept()) for run in masked) // 12))
            curves = lambda group: [([g for g, _ in run.kept()], smooth([k for _, k in run.kept()], window))
                                    for run in group]
            done, running, halted = split(masked)
            family(ax, curves(done), ARM_COLOURS['masked'], None, curves(running), stopped=curves(halted))
            ax.annotate(f'mean of the last {window} groups' if window > 1 else 'per group', xy=(1, 1),
                        xycoords='axes fraction', xytext=(-4, -6), textcoords='offset points', ha='right',
                        va='top', fontsize=13, color=MUTED)
        else:
            ax.text(.5, .5, 'no masked run with\ntraining groups yet', transform=ax.transAxes, ha='center',
                    va='center', color=MUTED)
        share_axis(ax)
        step_axis(ax)
    for row, (_, title, ylabel) in enumerate((*EXP1_ROWS, (None, 'Attempts the mask keeps',
                                                          'Share of attempts kept\nin the masked update'))):
        axes[row][0].set_ylabel(ylabel)
        for ax in axes[row]:
            ax.yaxis.set_tick_params(labelleft=True)
            ax.annotate(title, xy=(0, 1), xycoords='axes fraction', xytext=(8, -6), textcoords='offset points',
                        ha='left', va='top', fontsize=15, fontweight='bold', color=INK, zorder=7,
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=.8))
    ceiling = Line2D([], [], color=MUTED, lw=1.6, ls=(0, (1, 2.2)), label='dotted: no-backtracking ceiling (50%)')
    arm_legend(fig, list(arms), {arm: len(split(members)[0]) for arm, members in arms.items()},
               any(run.status == 'running' for run in runs), columns=max(1, int(width // 5.6)),
               stopped=any(run.stopped for run in runs), extra=[ceiling])
    save(fig, out, 'fig_exp1_curves')


def curriculum_name(depths):
    depths = sorted(set(depths))
    if len(depths) == 1:
        return f'Trained on depth {depths[0]} only'
    return 'Trained on depths ' + ' and '.join(map(str, depths))


def fig_tree_depth(runs, out, where, arm):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = [run for run in runs if run.kind == 'tree' and run.evals and run.train_depths]
    chosen = [run for run in runs if run.arm == arm]
    if not chosen:
        present = sorted({run.arm for run in runs})
        print(f'skip fig_tree_depth: no tree run of arm {arm!r}'
              + (f' (arms present: {", ".join(present)}; choose one with --depth-arm)' if present else ''))
        return
    chosen = one_setting(chosen, where, 'tree (success by depth)')
    if not chosen:
        print(f'skip fig_tree_depth: no tree run of arm {arm!r} matches the filter')
        return
    curricula = sorted({run.train_depths for run in chosen}, key=lambda d: (len(set(d)), d))
    fig, axes = plt.subplots(1, len(curricula), figsize=(max(8.6 * len(curricula) + 1.2, 13), 6.4), sharey=True,
                             constrained_layout=True, squeeze=False)
    depths_seen = set()
    for ax, curriculum in zip(axes[0], curricula):
        members = [run for run in chosen if run.train_depths == curriculum]
        done = split(members)[0]
        depths = sorted({int(depth) for run in members for event in run.evals for depth in event.get('depths', {})})
        depths_seen.update(depths)
        for depth in depths:
            colour, marker = DEPTH_COLOURS.get(depth, INK), DEPTH_MARKERS.get(depth, 'o')
            value = tree_free(depth, 'success')
            family(ax, colour=colour, marker=marker, **curves_of(members, value))
            ceilings = [tree_free(depth, 'ceiling')(run.evals[0]) for run in members]
            ceilings = [c for c in ceilings if c is not None] or [1 / (members[0].get('k') or 2) ** depth]
            ax.axhline(ceilings[0], color=colour, lw=1.6, ls=(0, (5, 4)), alpha=.8, zorder=1)
        n = len(done)
        ax.set_title(f'{curriculum_name(curriculum)}  ({n} finished run{"s" if n != 1 else ""})')
        step_axis(ax)
        share_axis(ax)
    axes[0][0].set_ylabel('Share of attempts that reach the goal')
    handles = []
    for depth in sorted(depths_seen):
        unseen = all(depth not in curriculum for curriculum in curricula)
        handles.append(Line2D([], [], color=DEPTH_COLOURS.get(depth, INK), lw=3.2,
                              marker=DEPTH_MARKERS.get(depth, 'o'), ms=8, markeredgecolor='white',
                              label=f'Tested on depth {depth}' + (' (never trained on)' if unseen else '')))
    if any(run.status == 'running' for run in chosen):
        handles.append(Line2D([], [], color=MUTED, lw=1.8, ls=RUNNING, label='short dashes: still running'))
    if any(run.stopped for run in chosen):
        handles.append(stopped_handle())
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.01, 1.0),
               ncol=min(len(handles), 4 if len(curricula) > 1 else 3), handlelength=2.2, columnspacing=1.6,
               borderaxespad=0)
    fig.text(.99, -.02, f'{ARM_NAMES[arm]}. Thin: one run, thick: mean. Dashed: no-backtracking ceiling for each depth', ha='right',
             va='top', fontsize=14, color=MUTED)
    save(fig, out, 'fig_tree_depth')


def skill_runs(runs, where, curriculum):
    runs = [run for run in runs if run.kind == 'tree' and run.evals and run.train_depths]
    if not runs:
        return [], None
    present = Counter(run.train_depths for run in runs)
    if curriculum not in present:
        chosen = max(present, key=present.get)
        print(f'note: no tree run trained on depths {list(curriculum)}; using {list(chosen)} for the skills')
        curriculum = chosen
    elif len(present) > 1:
        print(f'note: skills figures use runs trained on depths {list(curriculum)} only '
              f'(others present: {[list(d) for d in present if d != curriculum]})')
    return one_setting([run for run in runs if run.train_depths == curriculum], where, 'tree (skills)'), curriculum


def fig_tree_skills(runs, out, where, depth, curriculum):
    import matplotlib.pyplot as plt

    runs, curriculum = skill_runs(runs, where, curriculum)
    if not runs:
        print('skip fig_tree_skills and fig_tree_skills_final: no tree run with an evaluation')
        return
    if not any(str(depth) in event.get('depths', {}) for run in runs for event in run.evals):
        print(f'skip fig_tree_skills and fig_tree_skills_final: no evaluation at depth {depth}')
        return
    arms = by_arm(runs)
    counts = {arm: len(split(members)[0]) for arm, members in arms.items()}
    running = any(run.status == 'running' for run in runs)
    halted = any(run.stopped for run in runs)
    footer = f'{curriculum_name(curriculum)}, tested on depth {depth}; exact probabilities at fixed states'

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2), sharey=True, constrained_layout=True)
    for ax, (key, state, field, title, ylabel) in zip(axes, SKILLS):
        value = tree_forced(depth, state, field)
        drawn = False
        for arm, members in arms.items():
            drawn |= family(ax, colour=ARM_COLOURS[arm], marker=ARM_MARKERS[arm], **curves_of(members, value))
        if not drawn:
            ax.text(.5, .5, f'not defined at depth {depth}', transform=ax.transAxes, ha='center',
                    va='center', color=MUTED)
            print(f'note: {key} has no value at depth {depth} (no such state); panel left empty')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_tick_params(labelleft=True)
        share_axis(ax)
        step_axis(ax)
    arm_legend(fig, list(arms), counts, running, stopped=halted, columns=4 if halted else None)
    fig.text(.99, -.02, footer, ha='right', va='top', fontsize=14, color=MUTED)
    save(fig, out, 'fig_tree_skills')

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.6), sharey=True, constrained_layout=True)
    for ax, (key, state, field, title, ylabel) in zip(axes, SKILLS):
        value = tree_forced(depth, state, field)
        starts = []
        for slot, (arm, members) in enumerate(arms.items()):
            colour = ARM_COLOURS[arm]
            done, live, dead = split(members)
            final = lambda group: [y for y in (value(run.evals[-1]) for run in group) if y is not None]
            starts += [y for y in (value(run.evals[0]) for run in members) if y is not None]
            values, pending, crossed = final(done), final(live), final(dead)
            if crossed:
                ax.scatter([slot + .24] * len(crossed), crossed, s=110, color=colour, marker='X',
                           edgecolor='white', linewidth=1.2, zorder=3)
            if values:
                mean = fmean(values)
                ax.bar(slot, mean, width=.62, color=colour, alpha=.3, edgecolor=colour, linewidth=1.5)
                ax.annotate(f'{mean:.0%}', xy=(slot, max(values + pending)), xytext=(0, 11), textcoords='offset points',
                            ha='center', fontsize=16, color=INK)
            elif pending:
                ax.bar(slot, fmean(pending), width=.62, facecolor='none', edgecolor=colour, hatch='///',
                       linewidth=1.5)
                ax.annotate('running', xy=(slot, max(pending)), xytext=(0, 9), textcoords='offset points',
                            ha='center', fontsize=14, color=MUTED)
            for group, face in ((values, colour), (pending, 'white')):
                spread = [(i - (len(group) - 1) / 2) * .13 for i in range(len(group))]
                ax.scatter([slot + dx for dx in spread], group, s=95, facecolor=face, edgecolor=colour if
                           face == 'white' else 'white', linewidth=1.6, marker=ARM_MARKERS[arm], zorder=3)
        if starts:
            ceiling_line(ax, fmean(starts))
        else:
            ax.text(.5, .5, f'not defined at depth {depth}', transform=ax.transAxes, ha='center',
                    va='center', color=MUTED)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([ARM_NAMES[arm].replace(' (control)', '').replace(' ', '\n', 1) for arm in arms])
        ax.tick_params(axis='x', labelsize=16, colors=INK, length=0)
        ax.set_xlim(-.6, len(arms) - .4)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.yaxis.set_tick_params(labelleft=True)
        share_axis(ax, 1.08)
        ax.set_ylim(-.03, 1.13)
    note = 'Bars: mean of finished runs at the last evaluation. One dot per run. Dashed line: before GRPO'
    if running:
        note += '. Hollow dots and hatched bars: still running'
    if halted:
        note += '. Crosses: stopped after collapse'
    fig.text(.01, 1.01, note, ha='left', va='bottom', fontsize=15, color=INK)
    fig.text(.99, -.02, footer, ha='right', va='top', fontsize=14, color=MUTED)
    save(fig, out, 'fig_tree_skills_final')


def fig_tabular(tables, out, depth, include_unfinished):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    kept = [table for table in tables if table.seeds and (table.finished or include_unfinished)]
    for table in tables:
        if table not in kept:
            print(f'note: lookup-table run {table.label} left out ({"no evaluations" if not table.seeds else "unfinished"})')
    if not kept:
        print('skip fig_tabular: no lookup-table run found')
        return
    titles = {'fork': 'Single fork', 'tree': f'Tree, tested on depth {depth}',
              'tree-nodepth': f'Tree, table cannot see depth\n(tested on depth {depth})'}
    tasks = [task for task in titles if any(table.task == task for table in kept)]
    panels = len(tasks) + 1
    columns = 2 if panels == 4 else panels
    fig, axes = plt.subplots(panels // columns, columns, figsize=(8.2 * columns, 6.2 * (panels // columns)),
                             constrained_layout=True, squeeze=False)
    axes = axes.ravel()
    arms_seen, counts = [], Counter()
    for ax, task in zip(axes, tasks):
        for arm in ARMS:
            for table in (t for t in kept if t.task == task and t.arm == arm):
                suite = table.suite(depth)
                value = lambda event: event['free'].get(suite, {}).get('success')
                curves = [series(rows, value) for rows in table.seeds.values()]
                # identical curves hide each other: the first arm gets a larger marker so it shows
                family(ax, curves if table.finished else [], ARM_COLOURS[arm], ARM_MARKERS[arm],
                       [] if table.finished else curves, size=12 if arm == 'standard' else 7)
                ceilings = {rows[0]['free'][suite].get('ceiling') for rows in table.seeds.values()}
                if arm not in arms_seen:
                    arms_seen.append(arm)
                counts[arm] = max(counts[arm], len(table.seeds))
        ceiling_line(ax, next(iter(ceilings)))
        ax.set_title(titles[task])
        ax.set_ylabel('Share of attempts that reach the goal')
        share_axis(ax)
        step_axis(ax, 'GRPO step (lookup table)')

    ax = axes[-1]
    styles = {'fork': '-', 'tree': (0, (6, 2)), 'tree-nodepth': (0, (1, 2))}
    change = lambda event: event.get('change', {}).get('post_backward', {}).get('max_abs_logit')
    worst = defaultdict(float)
    for task in tasks:
        for arm in ARMS:
            for table in (t for t in kept if t.task == task and t.arm == arm):
                curves = [dict(zip(*series(rows, change))) for rows in table.seeds.values()]
                steps = sorted(set.intersection(*(set(curve) for curve in curves)))
                if not steps:
                    continue
                top = [max(curve[step] for curve in curves) for step in steps]
                worst[arm] = max(worst[arm], max(top))
                ax.plot(steps, top, color=ARM_COLOURS[arm], lw=2.6, ls=styles[task],
                        zorder=4 if arm == 'masked' else 2)
    if 'masked' in worst:
        text = 'exactly 0' if worst['masked'] == 0 else f'at most {worst["masked"]:.2g}'
        ax.annotate(f'Masked: {text}', xy=(.97, 0), xycoords=('axes fraction', 'data'), xytext=(0, -7),
                    textcoords='offset points', ha='right', va='top', fontsize=16, color=INK)
    ax.set_title('Change in rows reached only\nafter a backward move')
    ax.set_ylabel('Largest change in a logit')
    step_axis(ax, 'GRPO step (lookup table)')
    top = max(worst.values(), default=1) or 1
    ax.set_ylim(-.11 * top, 1.05 * top)
    names = {'fork': 'fork', 'tree': 'tree', 'tree-nodepth': 'tree, depth hidden'}
    ax.legend(handles=[Line2D([], [], color=MUTED, lw=2.6, ls=styles[task], label=names[task]) for task in tasks],
              loc='center right', fontsize=14, handlelength=2.6)
    arm_legend(fig, arms_seen, {arm: counts[arm] for arm in arms_seen},
               any(not table.finished for table in kept), columns=3 if columns == 2 else None, unit='seed',
               extra=[Line2D([], [], color=MUTED, lw=1.6, ls=(0, (5, 4)), label='dashed grey: no-backtracking ceiling')])
    save(fig, out, 'fig_tabular')


TASK_ORDER = ('fork', '1', '2', '3', '4')


def task_name(task):
    return 'Single fork' if task == 'fork' else f'Tree, tested on depth {task}'


def split_tasks(splits):
    seen = {task for item in splits for task in item.tasks}
    return [task for task in TASK_ORDER if task in seen] + sorted(seen - set(TASK_ORDER))


def fig_stopsplit(splits, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    splits = [item for item in splits if item.tasks]
    if not splits:
        print('skip fig_stopsplit: no stop-split result with a complete split')
        return
    tasks = split_tasks(splits)
    most = max(sum(task in item.tasks for item in splits) for task in tasks)
    fig, axes = plt.subplots(len(tasks), 1, figsize=(max(1.45 * most + 3.2, 10.5), 6.3 * len(tasks)),
                             constrained_layout=True, squeeze=False)
    for ax, task in zip(axes[:, 0], tasks):
        members = [item for item in splits if task in item.tasks]
        low = high = 0.
        for slot, item in enumerate(members):
            row = item.tasks[task]
            floor = ceiling = 0.
            for key in ('stop_part', 'letter_part'):
                part = row[key]
                base = ceiling if part >= 0 else floor
                ax.bar(slot, part, bottom=base, width=.62, color=PART_COLOURS[key], edgecolor='white', linewidth=2)
                if part >= 0:
                    ceiling += part
                else:
                    floor += part
            ax.plot([slot - .4, slot + .4], [row['gain']] * 2, color=INK, lw=2.6, solid_capstyle='butt', zorder=4)
            down = row['gain'] < 0
            ax.annotate(f'{row["gain"]:+.2f}', xy=(slot, min(floor, row['gain']) if down else max(ceiling, row['gain'])),
                        xytext=(0, -7 if down else 7), textcoords='offset points', ha='center',
                        va='top' if down else 'bottom', fontsize=14, color=INK)
            low, high = min(low, floor), max(high, ceiling)
        span = max(high - low, .05)
        ax.set_ylim(low - (.2 if low < 0 else .05) * span, high + .34 * span)
        ax.axhline(0, color=MUTED, lw=1.2, zorder=1)
        edges = [i for i in range(1, len(members)) if members[i].start_label != members[i - 1].start_label]
        for start, end in zip([0, *edges], [*edges, len(members)]):
            label = members[start].start_label
            ax.annotate(label[0].upper() + label[1:], xy=((start + end - 1) / 2, 1), xycoords=('data', 'axes fraction'),
                        xytext=(0, -6), textcoords='offset points', ha='center', va='top', fontsize=14, color=MUTED)
        for edge in edges:
            ax.axvline(edge - .5, color=GRID, lw=1.5, zorder=0)
        ax.set_xticks(range(len(members)))
        ax.set_xticklabels([ARM_NAMES.get(item.arm, item.arm).replace(' (control)', '').replace(' ', '\n', 1)
                            + (f'\nseed {item.seed}' if item.seed is not None else '')
                            + ('\n(depth 1 only)' if '-d1-' in item.name else '')
                            + ('\n(stopped)' if item.stopped else '') for item in members])
        ax.tick_params(axis='x', labelsize=14, colors=INK, length=0)
        ax.set_xlim(-.7, max(len(members), 4) - .3)
        ax.set_title(task_name(task))
        ax.set_ylabel('Change in success\n(trained minus start)')
    handles = [Patch(facecolor=PART_COLOURS[key], edgecolor='white', label=PART_NAMES[key])
               for key in ('stop_part', 'letter_part')]
    handles.append(Line2D([], [], color=INK, lw=2.6, label='Total gain (number above)'))
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.01, 1.0), ncol=2, handlelength=1.6,
               columnspacing=1.6, borderaxespad=0)
    save(fig, out, 'fig_stopsplit')


SPLIT_COLUMNS = ('Run', 'Start', 'Arm', 'Seed', 'Task', 'Success, start', 'Stop only', 'Letters only',
                 'Success, trained', 'Start, no STOP', 'Trained, no STOP', 'Gain', 'Stop part', 'Letter part',
                 'Stop share')


def write_split_table(splits, out):
    rows = []
    for item in splits:
        for task in split_tasks([item]):
            row = item.tasks[task]
            success = row['success']
            rows.append((item.name, item.start_label, ARM_NAMES.get(item.arm, item.arm).replace(' (control)', ''),
                         '--' if item.seed is None else str(item.seed), 'fork' if task == 'fork' else f'depth {task}',
                         *(number(success.get(key)) for key in ('start', 'stop_only', 'letters_only', 'trained',
                                                               'start_no_stop', 'trained_no_stop')),
                         *(signed(row.get(key)) for key in ('gain', 'stop_part', 'letter_part')),
                         number(row.get('stop_share'), 2)))
    note = ('One row per stop-split result (backtracking.stopsplit) and task. Stop only: P(STOP) from the '
            'trained checkpoint, letters from the start; letters only: the reverse. Gain = trained minus start; '
            'the stop part is the Shapley average of the two ways of swapping P(STOP), the letter part is the '
            'rest; stop share = stop part / gain (-- when the gain is zero). No STOP: STOP forbidden.')
    out.mkdir(parents=True, exist_ok=True)
    lines = ['| ' + ' | '.join(SPLIT_COLUMNS) + ' |', '|' + '---|' * len(SPLIT_COLUMNS)]
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    (out / 'table_stopsplit.md').write_text('\n'.join(lines) + '\n\n' + note + '\n')
    head = ('Run', 'Start', 'Arm', 'Seed', 'Task', 'Start', 'Stop only', 'Letters only', 'Trained',
            'Start', 'Trained', 'Gain', 'Stop part', 'Letter part', 'Stop share')
    body = [r'% Written by python -m backtracking.figures; do not edit by hand. Needs booktabs.',
            '% ' + note, r'\begin{tabular}{lllllrrrrrrrrrr}', r'\toprule',
            r' & & & & & \multicolumn{4}{c}{Success} & \multicolumn{2}{c}{STOP forbidden} & & & & \\',
            r'\cmidrule(lr){6-9}\cmidrule(lr){10-11}', ' & '.join(head) + r' \\', r'\midrule']
    body += [' & '.join(tex(cell) for cell in row) + r' \\' for row in rows]
    body += [r'\bottomrule', r'\end{tabular}']
    (out / 'table_stopsplit.tex').write_text('\n'.join(body) + '\n')
    print(f'wrote {out / "table_stopsplit.tex"} and .md ({len(rows)} rows)')


# ---------------------------------------------------------------------------------------------
# Table


COLUMNS = ('Experiment', 'Arm', 'Start', 'Seed', 'LR', 'Status', 'Groups', 'Success, step 0', 'Success, final',
           'Success, best (step)', 'Turn prob., final', 'Shuffle score before', 'Shuffle score after',
           'Groups run', 'Active groups', 'Flat groups', 'Too-few groups')


def number(value, digits=3):
    return '--' if value is None else f'{value:.{digits}f}'


def rate(value):
    return '--' if value is None else f'{value:g}'


def signed(value):
    return '--' if value is None else f'{value:+.3f}'


def count(value):
    return '--' if value is None else str(value)


def best(curve):
    steps, values = curve
    if not values:
        return '--'
    top = max(range(len(values)), key=values.__getitem__)
    return f'{values[top]:.3f} ({steps[top]})'


def table_rows(runs, tables, depth):
    rows = []
    order = lambda run: (run.kind, run.train_depths or (), run.start_info[2], run.start_label,
                         ARMS.index(run.arm) if run.arm in ARMS else 9,
                         run.base_arm, run.seed or 0, run.get('learning_rate') or 0, run.label)
    for run in sorted((run for run in runs if run.kind in ('exp1', 'tree')), key=order):
        if run.kind == 'exp1':
            name, success, turn, start = 'Exp. 1 (fork)', exp1_success, exp1_turn, run.start_label
        else:
            start = run.start
            trained = '+'.join(map(str, run.train_depths or '?'))
            name = f'Tree, train depth {trained}, test depth {depth}'
            success, turn = tree_free(depth, 'success'), tree_forced(depth, 'dead_leaf', 'backward')
        curve = series(run.evals, success)
        turns = series(run.evals, turn)[1]
        before, after = run.lambdas()
        counts = run.status_counts()
        status = run.status if run.finished else f'{run.status} at step {run.last_step}'
        rows.append((name, run.arm_text, start, str(run.seed), rate(run.get('learning_rate')), status,
                     str(run.get('groups', '--')), number(curve[1][0] if curve[0] and curve[0][0] == 0 else None),
                     number(curve[1][-1] if curve[1] else None), best(curve),
                     number(turns[-1] if turns else None), number(before, 2), number(after, 2),
                     str(len(run.groups)), count(counts['active']), count(counts['flat']),
                     count(counts['too_few'])))
    for table in sorted((t for t in tables if t.finished and t.seeds), key=lambda t: (
            t.task, ARMS.index(t.arm) if t.arm in ARMS else 9)):
        suite = table.suite(depth)
        curves = [series(rows_, lambda event: event['free'][suite]['success']) for rows_ in table.seeds.values()]
        mean = mean_series(curves)
        turn = fmean(rows_[-1]['rows'][suite]['turn']['backward'] for rows_ in table.seeds.values())
        counts = [sum(event['since_last_eval'].get(status, 0) for event in rows_)
                  for status in ('active', 'flat', 'too_few') for rows_ in [next(iter(table.seeds.values()))]]
        task = {'fork': 'fork', 'tree': f'tree, test depth {depth}',
                'tree-nodepth': f'tree, depth hidden, test depth {depth}'}[table.task]
        seeds = sorted(table.seeds)
        rows.append((f'Lookup table ({task})', table.arm_text, 'fixed table',
                     f'{seeds[0]}-{seeds[-1]} (mean)' if len(seeds) > 1 else str(seeds[0]),
                     rate(table.config.get('learning_rate')), 'finished', str(table.config.get('groups', '--')),
                     number(mean[1][0]), number(mean[1][-1]), best(mean), number(turn), '--', '--',
                     str(sum(counts)), str(counts[0]), str(counts[1]), str(counts[2])))
    return rows


def tex(text):
    for char in '&%#_':
        text = text.replace(char, '\\' + char)
    return text


def write_table(rows, out, depth):
    out.mkdir(parents=True, exist_ok=True)
    note = (f'One row per run; Status is finished (PASSED marker), running or stopped, and only finished runs '
            f'are listed unless --include-unfinished / --include-stopped was given. Experiment 1 starts: '
            f'A = canonical-seed43/step-960, B = canonical-seed45/step-960, C = canonical-seed44/step-1920. '
            f'Groups run counts the training groups logged so far; an active group is one that produced an '
            f'update (flat: all kept rewards equal; too few: fewer than two attempts kept). Success is the share of held-out attempts that reach '
            f'the goal at temperature 1.0; tree runs are scored at evaluation depth {depth}. Turn probability '
            f'is the exact probability of a backward letter at the dead leaf. Shuffle score is the '
            f'menu-shuffle score (lambda) on post-goal return states, 1 = follows menu content; tree runs '
            f'do not record it. Lookup-table rows average the seeds of one run; their group counts are '
            f'those of the first seed.')
    lines = ['| ' + ' | '.join(COLUMNS) + ' |', '|' + '---|' * len(COLUMNS)]
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    if not rows:
        lines.append('| ' + ' | '.join(['(no finished run yet)'] + [''] * (len(COLUMNS) - 1)) + ' |')
    (out / 'table_runs.md').write_text('\n'.join(lines) + '\n\n' + note + '\n')
    head = ('Experiment', 'Arm', 'Start', 'Seed', 'LR', 'Status', 'Groups', 'Step 0', 'Final', 'Best (step)',
            'Turn', r'$\lambda$ before', r'$\lambda$ after', 'Run', 'Active', 'Flat', 'Too few')
    body = [r'% Written by python -m backtracking.figures; do not edit by hand. Needs booktabs.',
            '% ' + note, r'\begin{tabular}{llllllrrrrrrrrrrr}', r'\toprule',
            r' & & & & & & & \multicolumn{3}{c}{Success} & & & & \multicolumn{4}{c}{Groups} \\',
            r'\cmidrule(lr){8-10}\cmidrule(lr){14-17}', ' & '.join(head) + r' \\', r'\midrule']
    previous = None
    for row in rows:
        if previous is not None and row[0] != previous:
            body.append(r'\addlinespace')
        previous = row[0]
        body.append(' & '.join(tex(cell) for cell in row) + r' \\')
    if not rows:
        body.append(rf'\multicolumn{{{len(head)}}}{{c}}{{No finished run yet.}} \\')
    body += [r'\bottomrule', r'\end{tabular}']
    (out / 'table_runs.tex').write_text('\n'.join(body) + '\n')
    print(f'wrote {out / "table_runs.tex"} and .md ({len(rows)} rows)')


# ---------------------------------------------------------------------------------------------
# Command line


def listing(runs, skipped, tables):
    names = {'exp1': 'exp1 (longrun)', 'tree': 'tree (tree_run)', 'tree_start': 'tree_start',
             'fork_start': 'fork_start', 'unknown': 'unknown'}
    print(f'{"kind":16s} {"status":9s} {"last eval":>10s} {"of":>6s}  {"arm":28s} {"seed":>5s}  path')
    for run in runs:
        last = '-' if run.last_step is None else str(run.last_step)
        total = run.get('groups') or run.get('steps') or '-'
        arm = run.arm_text if run.kind in ('exp1', 'tree') else '-'
        if run.kind == 'tree' and run.train_depths:
            arm += f' d{"+".join(map(str, run.train_depths))}'
        extra = '' if run.has_config or run.kind == 'unknown' else '  [no config.json: fields from the name]'
        if run.kind == 'tree_start' and run.evals:
            check = run.evals[-1]
            score = check.get('shuffle', {}).get('return_interior', {}).get('edge', {}).get('estimate')
            picked = [event['step'] for event in run.evals if event.get('selected')]
            extra += f'  [shuffle score {number(score, 2)}, selected step {picked[0] if picked else "none"}]'
        if run.kind == 'fork_start' and run.evals:
            scores = ', '.join(f'step {check["step"]}: '
                               + number(((check.get('permutation') or {}).get('post_goal_return') or {})
                                        .get('estimate'), 3) for check in run.evals)
            extra += f'  [post_goal_return shuffle score, {scores}]'
        if run.kind == 'exp1':
            extra += f'  [{run.start_label}, lr {rate(run.get("learning_rate"))}]'
        print(f'{names[run.kind]:16s} {run.status:9s} {last:>10s} '
              f'{str(total):>6s}  {arm:28s} {str(run.seed if run.seed is not None else "-"):>5s}  '
              f'{run.label}{extra}')
    for table in tables:
        last = '-' if table.last_step is None else str(table.last_step)
        seeds = ','.join(map(str, sorted(table.seeds))) or '-'
        print(f'{"tabular " + table.task:16s} {"finished" if table.finished else "running":9s} {last:>10s} '
              f'{str(table.config.get("groups", "-")):>6s}  {table.arm_text:28s} {seeds:>5s}  {table.label}')
    if skipped:
        print(f'ignored {len(skipped)} smoke log(s) (use --include-smoke): '
              + ', '.join(str(path.parent.name if path.name == 'metrics.jsonl' else path.name) for path in skipped))
    if not runs and not tables:
        print('no runs found')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    numbers = lambda text: tuple(int(part) for part in text.split(','))
    parser.add_argument('--runs', type=Path, default=Path('runs/runpod'))
    parser.add_argument('--tabular', type=Path, default=Path('runs/tabular'))
    parser.add_argument('--out', type=Path, default=Path('paper/figures'))
    parser.add_argument('--list', action='store_true', help='print the runs found, their status and last eval step')
    parser.add_argument('--include-unfinished', action='store_true',
                        help='also draw runs without a PASSED marker, dashed and labelled as running')
    parser.add_argument('--include-smoke', action='store_true', help='also read runs under smoke* directories')
    parser.add_argument('--depth', type=int, default=2,
                        help='evaluation depth for the skills figures, the lookup-table tree panels and the table')
    parser.add_argument('--depth-arm', choices=ARMS, default='standard', help='arm drawn in fig_tree_depth')
    parser.add_argument('--skills-depths', type=numbers, default=(1, 2),
                        help='training curriculum drawn in the skills figures, e.g. 1,2')
    parser.add_argument('--include-stopped', action='store_true',
                        help='also draw runs whose directory name contains "stopped", dash-dotted and labelled')
    parser.add_argument('--stopsplit', type=Path, default=None,
                        help='directory of backtracking.stopsplit JSON files (default: <runs>/stopsplit)')
    parser.add_argument('--exp1-where', action='append', metavar='KEY=VALUE', type=key_value,
                        help='keep only Experiment 1 runs whose config matches, e.g. learning_rate=1e-5, or '
                             'whose starting checkpoint matches, e.g. start=45 (start seed) or start=B')
    parser.add_argument('--tree-where', action='append', metavar='KEY=VALUE', type=key_value,
                        help='keep only tree runs whose config matches, e.g. groups=300')
    args = parser.parse_args()

    if not args.runs.is_dir():
        print(f'note: {args.runs} does not exist; no GPU runs read')
    if not args.tabular.is_dir():
        print(f'note: {args.tabular} does not exist; no lookup-table runs read')
    runs, skipped = discover(args.runs, args.include_smoke)
    tables = discover_tabular(args.tabular)
    if args.list:
        listing(runs, skipped, tables)
        return
    if skipped:
        print(f'note: ignored {len(skipped)} smoke log(s) under {args.runs} (use --include-smoke)')
    for run in runs:
        if run.kind == 'unknown':
            print(f'note: {run.label}: log format not recognised, skipped')
        elif run.kind in ('exp1', 'tree') and not run.has_config:
            print(f'note: {run.label}: no config.json, arm and seed read from the directory name')
    waiting = [run for run in runs if run.kind in ('exp1', 'tree') and run.status == 'running']
    if waiting and not args.include_unfinished:
        print(f'note: {len(waiting)} unfinished run(s) left out (no PASSED marker; use --include-unfinished): '
              + ', '.join(run.label for run in waiting))
    halted = [run for run in runs if run.kind in ('exp1', 'tree') and run.stopped]
    if halted and not args.include_stopped:
        print(f'note: {len(halted)} stopped run(s) left out (use --include-stopped): '
              + ', '.join(run.label for run in halted))
    drawn = [run for run in runs if run.finished or (run.status == 'running' and args.include_unfinished)
             or (run.stopped and args.include_stopped)]

    import logging

    import matplotlib
    matplotlib.use('Agg')
    logging.getLogger('fontTools').setLevel(logging.ERROR)
    import matplotlib.pyplot as plt

    style(plt)
    exp1_where, tree_where = dict(args.exp1_where or ()), dict(args.tree_where or ())
    folder = args.stopsplit or args.runs / 'stopsplit'
    splits = discover_splits(folder, runs)
    if splits is not None:
        for item in splits:
            if not item.tasks:
                print(f'note: {folder / item.label}: no complete split, skipped')
        if not args.include_stopped:
            splits = [item for item in splits if not item.stopped]

    def attempt(name, draw, *arguments):
        """A figure that cannot be drawn is skipped with a note; the others are still written."""
        try:
            draw(*arguments)
        except Exception as error:  # noqa: BLE001 - one bad log must not cost the other figures
            plt.close('all')
            print(f'skip {name}: {type(error).__name__}: {error}')

    attempt('fig_exp1_curves', fig_exp1, drawn, args.out, exp1_where)
    attempt('fig_tree_depth', fig_tree_depth, drawn, args.out, tree_where, args.depth_arm)
    attempt('fig_tree_skills', fig_tree_skills, drawn, args.out, tree_where, args.depth, args.skills_depths)
    attempt('fig_tabular', fig_tabular, tables, args.out, args.depth, args.include_unfinished)
    if splits is None:
        print(f'skip fig_stopsplit and table_stopsplit: {folder} does not exist')
    elif not any(item.tasks for item in splits):
        print(f'skip fig_stopsplit and table_stopsplit: no stop-split result in {folder}')
    else:
        attempt('fig_stopsplit', fig_stopsplit, splits, args.out)
        attempt('table_stopsplit', write_split_table, [item for item in splits if item.tasks], args.out)
    attempt('table_runs', lambda: write_table(table_rows(drawn, tables, args.depth), args.out, args.depth))


if __name__ == '__main__':
    main()
