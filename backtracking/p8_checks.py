"""Checks for the Phase 8 runs, from the saved run files only (no GPU, no torch).

For every run under the given folder: the first and last evaluation, active groups, the end-of-run
shuffle scores, and a replay of every saved training attempt in the environment. The replay does
not trust the logged flags: it rebuilds each attempt with env.task and steps its letters.

Counted per run: sampled attempts; kept attempts; kept attempts that enter both branches (must be
0 under the resume mask); kept attempts that were back at the fork after the dead leaf, and how
many of those reached the goal; kept successes; kept successes with a backward move; and the share
of first moves from the fork that enter the goal branch.

python -m backtracking.p8_checks runs/runpod/p8 [--json out.json]
"""
import argparse
import glob
import json
import os

from backtracking.env import task


def replay(path):
    count = dict(sampled=0, kept=0, kept_both=0, kept_back_at_fork=0, kept_back_at_fork_success=0,
                 kept_success=0, kept_success_backward=0, flag_mismatch=0, first=0, first_goal=0,
                 resumed=0, resumed_success=0)
    for line in open(path):
        if '"trajectories"' not in line:
            continue
        row = json.loads(line)
        for saved in row['episodes']:
            episode = task(row['graph_seed'])
            for letter in saved['actions']:
                episode.step(letter)
            fork, goal = episode.graph.fork, episode.goal
            dead = next(leaf for leaf in episode.graph.leaves if leaf != goal)
            goal_branch = next(p[2] for p in episode.graph.paths if p[-1] == goal)
            entered, both, at_dead, back_after_dead, first = [], False, False, False, None
            for move in episode.trace:
                if move['direction'] == 'forward' and move['source'] == fork:
                    if first is None:
                        first = move['target']
                    if entered and move['target'] not in entered:
                        both = True
                    if move['target'] not in entered:
                        entered.append(move['target'])
                if move['direction'] == 'forward' and move['target'] == dead:
                    at_dead = True
                if at_dead and move['direction'] == 'backward' and move['target'] == fork:
                    back_after_dead = True
            kept = saved['retained']
            count['sampled'] += 1
            count['flag_mismatch'] += (saved['success'] != episode.success) or (saved['resumed'] != both)
            count['resumed'] += both
            count['resumed_success'] += both and episode.success
            if first is not None:
                count['first'] += 1
                count['first_goal'] += first == goal_branch
            if not kept:
                continue
            count['kept'] += 1
            count['kept_both'] += both
            count['kept_back_at_fork'] += back_after_dead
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
                    fork=e['fork_return'], dead_leaf=e['dead_leaf'])

    return dict(run=os.path.basename(folder), passed=os.path.exists(folder + '/PASSED'),
                groups=len(groups), active=sum(g['status'] == 'active' for g in groups),
                evals=[pick(e) for e in evals],
                shuffle_end=({k: shuffle[-1][k] for k in ('post_goal_return', 'post_goal_forward')}
                             if shuffle else None),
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
        first, last, r = s['evals'][0], s['evals'][-1], s['replay']
        print(f"{s['run']}  groups {s['groups']} active {s['active']} {'PASSED' if s['passed'] else 'NOT FINISHED'}")
        for name, e in (('start', first), ('end', last)):
            f = e['fork']
            print(f"  {name:5s} step {e['step']:3d}: untried {f['untried']:.3f} searched {f['tried']:.3f} "
                  f"backward {f['backward']:.3f} stop {f['stop']:.3f} off-menu {f['invalid']:.3f} | "
                  f"success {e['success']:.3f} after dead end {e['success_after_dead']:.3f} "
                  f"back at fork {e['fork_after_dead']:.3f} turn {e['turn_after_dead']:.3f} valid {e['valid']:.3f}")
        print(f"  shuffle end {s['shuffle_end']}")
        print(f"  replay: sampled {r['sampled']} kept {r['kept']} kept-with-both-branches {r['kept_both']} "
              f"kept-back-at-fork-after-dead {r['kept_back_at_fork']} (successes {r['kept_back_at_fork_success']}) "
              f"kept successes {r['kept_success']} (with a backward move {r['kept_success_backward']}) "
              f"resumes sampled {r['resumed']} (successful {r['resumed_success']}) "
              f"first move into goal branch {r['first_goal'] / max(r['first'], 1):.3f} flag mismatches {r['flag_mismatch']}")
    if args.json:
        with open(args.json, 'w') as handle:
            json.dump(out, handle, indent=1)
