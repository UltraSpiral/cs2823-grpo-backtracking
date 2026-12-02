"""Per-arm numbers quoted in the paper, from saved metrics only.

Reads runs/runpod/{exp1,exp1-pilot,tree-exp,tree-pilot}/*/metrics.jsonl and runs/runpod/stopsplit/*.json.
Only runs with a PASSED marker count; runs whose directory name contains "stopped" are listed apart.
Writes paper/figures/summary_numbers.md (one table per experiment; mean with min and max over GRPO seeds).

python -m backtracking.summary_table [--runs runs/runpod] [--out paper/figures/summary_numbers.md]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

STARTS = {'canonical-seed43/step-960': 'A (seed 43)', 'canonical-seed45/step-960': 'B (seed 45)',
          'canonical-seed44/step-1920': 'C (seed 44)'}


def load(path):
    rows = [json.loads(line) for line in (path / 'metrics.jsonl').open()]
    config = json.loads((path / 'config.json').read_text())
    return config, rows


def spread(values):
    values = [v for v in values if v is not None]
    if not values:
        return '--'
    if len(values) == 1:
        return f'{values[0]:.3f}'
    return f'{mean(values):.3f} ({min(values):.3f} to {max(values):.3f})'


def arm_name(config):
    return config['arm'] + (' (random reward)' if config.get('reward') == 'random' else '')


def exp1(runs, splits):
    cells = defaultdict(list)
    for path in runs:
        config, rows = load(path)
        if 'free' not in next(r for r in rows if r['event'] == 'eval'):
            continue
        start = next((label for key, label in STARTS.items() if key in config['checkpoint']), config['checkpoint'])
        evals = [r for r in rows if r['event'] == 'eval']
        groups = [r for r in rows if r['event'] == 'group']
        lambdas = [r for r in rows if r['event'] == 'permutation']
        split = splits.get(path.name, {}).get('fork')
        cells[start, arm_name(config), config['learning_rate']].append(dict(
            seed=config['seed'], first=evals[0]['free'], last=evals[-1]['free'],
            best=max(e['free']['free_success'] for e in evals),
            active=sum(g.get('status') == 'active' for g in groups), groups=len(groups),
            kept=sum(g['retained'] for g in groups) / (len(groups) * config['rollouts']) if groups else None,
            kept_success=(sum(g['retained_success'] for g in groups) / max(sum(g['retained'] for g in groups), 1)
                          if groups else None),
            flat=sum(g.get('status') == 'flat' for g in groups),
            too_few=sum(g.get('status') == 'too_few' for g in groups),
            turn=(evals[0]['dead_leaf']['backward'], evals[-1]['dead_leaf']['backward']),
            shuffle=lambdas[-1]['post_goal_return']['estimate'] if lambdas and lambdas[-1]['step'] > 0 else None,
            split=split))
    lines = ['## Experiment 1 (single fork): last evaluation, mean (min to max) over GRPO seeds', '',
             '| Start | Arm | lr | Seeds | Success at step 0 | Success at end | After dead end, step 0 | After dead end, end | '
             'STOP share, end | Active groups | Shuffle score, end | Start with STOP forbidden | End with STOP forbidden | '
             'Stop share of gain | Kept share of attempts | Kept attempts that succeeded | Flat / too-few groups | '
             'P(backward) at dead leaf, step 0 | P(backward) at dead leaf, end | Valid letters, end | Stop part / letter part '
             'of gain (Shapley) |', '|' + '---|' * 21]
    for (start, arm, rate), items in sorted(cells.items()):
        items.sort(key=lambda item: item['seed'])
        with_split = [item['split'] for item in items if item['split']]
        lines.append('| ' + ' | '.join([
            start, arm, f'{rate:g}', ','.join(str(item['seed']) for item in items),
            f"{items[0]['first']['free_success']:.3f}", spread([item['last']['free_success'] for item in items]),
            f"{items[0]['first']['success_after_dead']:.3f}",
            spread([item['last']['success_after_dead'] for item in items]),
            spread([item['last']['stop_rate'] for item in items]),
            ', '.join(f"{item['active']}/{item['groups']}" for item in items),
            spread([item['shuffle'] for item in items]),
            spread([s['success']['start_no_stop'] for s in with_split][:1]),
            spread([s['success']['trained_no_stop'] for s in with_split]),
            spread([s['stop_share'] for s in with_split if abs(s['gain']) >= .05]) + f' (n={len(with_split)})',
            spread([item['kept'] for item in items]), spread([item['kept_success'] for item in items]),
            ', '.join(f"{item['flat']}/{item['too_few']}" for item in items),
            f"{items[0]['turn'][0]:.3f}", spread([item['turn'][1] for item in items]),
            spread([item['last']['valid_rate'] for item in items]),
            '; '.join(f"{s['stop_part']:.3f}/{s['letter_part']:.3f}" for s in with_split) or '--',
        ]) + ' |')
    return lines


def forced(record, state, name):
    cell = record['forced'][state]
    return cell[name] if cell['n'] else None


def tree(runs, splits):
    cells = defaultdict(list)
    for path in runs:
        config, rows = load(path)
        evals = [r for r in rows if r['event'] == 'eval']
        if 'depths' not in evals[0]:
            continue
        groups = [r for r in rows if r['event'] == 'group']
        depths = config['depths'] if isinstance(config['depths'], str) else ','.join(map(str, config['depths']))
        cells[arm_name(config), depths, config['learning_rate']].append(dict(
            seed=config['seed'], first=evals[0]['depths'], last=evals[-1]['depths'],
            active=sum(g.get('status') == 'active' for g in groups), groups=len(groups),
            flat=sum(g.get('status') == 'flat' for g in groups),
            too_few=sum(g.get('status') == 'too_few' for g in groups),
            split=splits.get(path.name)))
    lines = ['', '## Tree (binary, start seed 43 step 960): last evaluation, mean (min to max) over GRPO seeds', '',
             'Step-0 values are the same for every run. Resume = P(untried branch) after a return to a fork; '
             'climb = P(backward) at an exhausted fork; both from forced states.', '',
             '| Arm | Trained on | Seeds | Depth | Success, step 0 | Success, end | STOP share, end / success after dead end, end | Turn, end | '
             'Resume, step 0 | Resume, end | Re-enter searched branch, end | Climb, step 0 | Climb, end | Active groups | '
             'End with STOP forbidden | Start with STOP forbidden | Stop share of gain |', '|' + '---|' * 17]
    for (arm, depths, rate), items in sorted(cells.items()):
        items.sort(key=lambda item: item['seed'])
        for depth in sorted(items[0]['last']):
            first = items[0]['first'][depth]
            get = lambda state, name: spread([forced(item['last'][depth], state, name) for item in items])
            one = lambda state, name: spread([forced(first, state, name)])
            with_split = [item['split'][depth] for item in items if item['split'] and depth in item['split']]
            lines.append('| ' + ' | '.join([
                arm, depths, ','.join(str(item['seed']) for item in items), depth,
                f"{first['free']['success']:.3f}", spread([item['last'][depth]['free']['success'] for item in items]),
                spread([item['last'][depth]['free']['stop_rate'] for item in items]) + ' / after dead end '
                + spread([item['last'][depth]['free']['success_after_dead'] for item in items]),
                get('dead_leaf', 'backward'), one('open_fork_after_return', 'forward_open'),
                get('open_fork_after_return', 'forward_open'), get('open_fork_after_return', 'forward_exhausted'),
                one('exhausted_fork', 'backward'), get('exhausted_fork', 'backward'),
                ', '.join(f"{item['active']}/{item['groups']} (flat {item['flat']}, too few {item['too_few']})"
                          for item in items),
                spread([s['success']['trained_no_stop'] for s in with_split]),
                spread([s['success']['start_no_stop'] for s in with_split][:1]),
                spread([s['stop_share'] for s in with_split if abs(s['gain']) >= .05]) + f' (n={len(with_split)})',
            ]) + ' |')
    return lines


def main(args):
    folders = [p for name in ('exp1', 'exp1-pilot', 'tree-exp', 'tree-pilot')
               for p in sorted((args.runs / name).glob('*')) if (p / 'metrics.jsonl').exists()]
    finished = [p for p in folders if (p / 'PASSED').exists() and 'stopped' not in p.name]
    other = [p for p in folders if p not in finished]
    splits = {}
    for path in sorted((args.runs / 'stopsplit').glob('*.json')):
        splits[path.stem] = json.loads(path.read_text())['split']
    lines = ['# Numbers for the paper', '', f'{len(finished)} finished runs; generated by backtracking.summary_table.',
             ''] + exp1(finished, splits) + tree(finished, splits)
    lines += ['', '## Not counted above', ''] + [
        f"- `{p.parent.name}/{p.name}`: {'stopped early' if 'stopped' in p.name else 'no PASSED marker'}" for p in other]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=Path('runs/runpod'))
    parser.add_argument('--out', type=Path, default=Path('paper/figures/summary_numbers.md'))
    main(parser.parse_args())
