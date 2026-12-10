"""Checks for the Phase 9 runs (everything on start B), from the saved run files only (no GPU, no torch).

For every run folder given: first and last evaluation, active groups, end-of-run shuffle scores, and a
replay of every saved training attempt in the environment. The replay does not trust the logged flags:
it rebuilds each attempt with env.task and steps its letters, then compares.

Counted per run: sampled attempts; kept attempts; attempts with a backward move and how many of them
were kept (0 under the turn mask, about leak x total under the leaky mask); attempts with a resume
(entering a second branch from the fork) and how many were kept (0 under the resume mask); kept attempts
that were back at the fork after the dead leaf and how many of those reached the goal; kept successes
and how many of them contain a backward move; disagreements between logged flags and the replay.

python -m backtracking.p9_checks runs/runpod/p9 [--json out.json]
"""
import argparse
import glob
import json
import os

from backtracking.env import task


def replay(path):
    names = ('sampled', 'kept', 'backward', 'kept_backward', 'resumed', 'kept_resumed', 'kept_back_at_fork',
             'kept_back_at_fork_success', 'success', 'kept_success', 'kept_success_backward', 'flag_mismatch')
    count = dict.fromkeys(names, 0)
    # kept attempts back at the fork after the dead leaf, by the move they make there (first such visit)
    count['kept_fork_next'] = dict.fromkeys(('stop', 'walk_back', 'reenter_searched', 'untried', 'off_menu', 'none'), 0)
    count['blocks'] = {}  # per 25 groups: sampled, dropped, resumed, kept attempts back at the fork
    for line in open(path):
        if '"trajectories"' not in line:
            continue
        row = json.loads(line)
        for saved in row['episodes']:
            episode = task(row['graph_seed'])
            for letter in saved['actions']:
                episode.step(letter)
            assert episode.done, (path, row['group'])
            fork = episode.graph.fork
            dead = next(leaf for leaf in episode.graph.leaves if leaf != episode.goal)
            entered, both, at_dead, back_after_dead, fork_next = set(), False, False, False, None
            for index, move in enumerate(episode.trace):
                if move['direction'] == 'forward' and move['source'] == fork:
                    both |= bool(entered) and move['target'] not in entered
                    entered.add(move['target'])
                at_dead |= move['direction'] == 'forward' and move['target'] == dead
                if at_dead and move['direction'] == 'backward' and move['target'] == fork and not back_after_dead:
                    back_after_dead = True
                    after = episode.trace[index + 1] if index + 1 < len(episode.trace) else None
                    fork_next = ('none' if after is None else 'stop' if after['direction'] == 'stop'
                                 else 'off_menu' if after['direction'] == 'invalid'
                                 else 'walk_back' if after['direction'] == 'backward'
                                 else 'reenter_searched' if after['target'] in entered else 'untried')
            block = count['blocks'].setdefault(str((row['group'] - 1) // 25 * 25 + 25), dict(
                sampled=0, dropped=0, resumed=0, backward=0, kept_back_at_fork=0, kept_success=0))
            block['sampled'] += 1
            block['dropped'] += not saved['retained']
            block['resumed'] += both
            block['backward'] += episode.backward
            block['kept_back_at_fork'] += bool(saved['retained'] and back_after_dead)
            block['kept_success'] += bool(saved['retained'] and episode.success)
            kept = saved['retained']
            count['sampled'] += 1
            count['flag_mismatch'] += ((saved['success'] != episode.success) or (saved.get('resumed', both) != both)
                                       or (saved['backward'] != episode.backward))
            count['backward'] += episode.backward
            count['resumed'] += both
            count['success'] += episode.success
            if kept:
                count['kept'] += 1
                count['kept_backward'] += episode.backward
                count['kept_resumed'] += both
                count['kept_back_at_fork'] += back_after_dead
                if back_after_dead:
                    count['kept_fork_next'][fork_next] += 1
                count['kept_back_at_fork_success'] += back_after_dead and episode.success
                count['kept_success'] += episode.success
                count['kept_success_backward'] += episode.success and episode.backward
    return count


def summary(folder):
    rows = [json.loads(line) for line in open(folder + '/metrics.jsonl') if '"trajectories"' not in line]
    evals = [r for r in rows if r['event'] == 'eval']
    groups = [r for r in rows if r['event'] == 'group']
    shuffle = [r for r in rows if r['event'] == 'permutation']

    def pick(e):
        return dict(step=e['step'], success=e['free']['free_success'],
                    success_after_dead=e['free']['success_after_dead'],
                    fork_after_dead=e['free']['fork_after_dead'], turn_after_dead=e['free']['turn_after_dead'],
                    valid=e['free']['valid_rate'], stop_rate=e['free']['stop_rate'],
                    fork=e.get('fork_return'), dead_leaf=e['dead_leaf'])

    config = json.load(open(folder + '/config.json'))
    statuses = {}
    for g in groups:
        statuses[g['status']] = statuses.get(g['status'], 0) + 1
    return dict(run=os.path.basename(folder), arm=config['arm'], leak=config.get('leak'), seed=config['seed'],
                checkpoint=config['checkpoint'], gpu=config['gpu'], passed=os.path.exists(folder + '/PASSED'),
                groups=len(groups), statuses=statuses, first=pick(evals[0]), last=pick(evals[-1]),
                evals=[pick(e) for e in evals],
                shuffle={k: v['estimate'] for k, v in shuffle[-1].items()
                         if isinstance(v, dict) and 'estimate' in v} if shuffle else None,
                replay=replay(folder + '/metrics.jsonl'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder')
    parser.add_argument('--json')
    args = parser.parse_args()
    out = []
    for folder in sorted(glob.glob(args.folder + '/*')):
        if not os.path.exists(folder + '/metrics.jsonl'):
            continue
        s = summary(folder)
        out.append(s)
        f, l, r = s['first'], s['last'], s['replay']
        fork = lambda e: ('fork untried %.3f tried %.3f back %.3f stop %.3f' % tuple(
            e['fork'][k] for k in ('untried', 'tried', 'backward', 'stop'))) if e['fork'] else ''
        print(f"{s['run']}  {'PASSED' if s['passed'] else 'NOT FINISHED'}  groups {s['groups']} {s['statuses']}")
        for tag, e in (('start', f), ('end', l)):
            print(f"   {tag:5s} step {e['step']:>3}: success {e['success']:.3f}  after dead end {e['success_after_dead']:.3f}  "
                  f"turn {e['dead_leaf']['backward']:.3f}  {fork(e)}")
        print(f"   shuffle {s['shuffle']}")
        print(f"   replay {r}")
    if args.json:
        with open(args.json, 'w') as handle:
            json.dump(out, handle, indent=1)
