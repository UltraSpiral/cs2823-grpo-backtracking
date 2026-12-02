"""Reproduce the numbers cited in docs/mechanism_critique.md from saved results.

CPU only, standard library only, reads saved logits/trajectories and never loads a model.
Run from the project root:  python -m backtracking.critique_checks [check ...]
Checks: nested_fork, post_turn, reward_schedule, seed43, neutral, nested_replay, nested_attribution,
        training, sft_targets, tabular
"""
import json
import math
import random
import sys
from collections import Counter, defaultdict
from statistics import fmean

from backtracking.env import ACTIONS
from backtracking.nested import at_dead_end, at_inner_fork, exit_codes, HISTORIES, NestedGraph, RETURN_EDGES


NESTED = 'runs/nested-search'


NESTED_LABELS = ('starting', 'masked_42', 'masked_43', 'masked_44',
                 'standard_42', 'standard_43', 'standard_44')


def softmax(logits, keep=None):
    keep = range(len(logits)) if keep is None else keep
    top = max(logits[i] for i in keep)
    weights = {i: math.exp(logits[i] - top) for i in keep}
    total = sum(weights.values())
    return {i: w / total for i, w in weights.items()}


def pearson(xs, ys):
    mx, my = fmean(xs), fmean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx and vy else float('nan')


def jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def letter_prior_fit(states, letters):
    """states: list of (probabilities over `letters` given legal, indices of correct letters).
    Returns the mean letter prior, actual mean P(correct), prior-predicted mean, and R^2."""
    prior = {i: fmean(p[i] for p, _ in states) for i in letters}
    actual = [sum(p[i] for i in correct) for p, correct in states]
    predicted = [sum(prior[i] for i in correct) for _, correct in states]
    tv = fmean(0.5 * sum(abs(p[i] - prior[i]) for i in letters) for p, _ in states)
    return prior, fmean(actual), fmean(predicted), pearson(actual, predicted) ** 2, tv


def check_nested_fork():
    """F1: at the nested inner fork, a single letter-position prior predicts P(correct exit)."""
    manifest = json.load(open(f'{NESTED}/manifest.json'))
    print('policy       | legal-letter prior A..F (%)              | P(correct exit|legal) actual / prior-only | R2    | mean TV')
    for label in NESTED_LABELS:
        rows = jsonl(f'{NESTED}/results/{label}/per_graph.jsonl')
        states = []
        for layout, row in zip(manifest['layouts'], rows, strict=True):
            assert layout['seed'] == row['seed']
            graph = NestedGraph(layout['seed'])
            for history in HISTORIES:
                right = 'inner' if history == 'inner_available' else 'outer'
                for route, logits in zip(RETURN_EDGES, row['fork_logits'][history], strict=True):
                    episode = at_inner_fork(graph, layout['wrong_index'], history, route)
                    codes = exit_codes(episode, layout['wrong_index'])[right]
                    states.append((softmax(logits, range(6)), [ACTIONS.index(c) for c in codes]))
        prior, actual, predicted, r2, tv = letter_prior_fit(states, range(6))
        print(f'{label:12s} | {[round(100 * prior[i], 1) for i in range(6)]!s:40s} | '
              f'{100 * actual:6.2f} / {100 * predicted:6.2f}                       | {r2:.3f} | {tv:.3f}')


def direction_states(path, policies=None):
    """Post-turn interior prefixes from a seven-action audit file, grouped by policy."""
    grouped = defaultdict(list)
    dead_leaf = defaultdict(list)
    for row in jsonl(path):
        if policies and row['policy'] not in policies:
            continue
        for prefix, node in row['nodes'].items():
            if not prefix:
                dead_leaf[row['policy']].append(softmax(node['logits']))
                continue
            legal = [ACTIONS.index(c) for c in node['legal']]
            assert legal == [0, 1, 2, 3], node['legal']
            grouped[row['policy']].append((softmax(node['logits'], legal),
                                           [ACTIONS.index(c) for c in node['correct']],
                                           node['backward_given_legal']))
    return grouped, dead_leaf


def check_post_turn():
    """F2/F4: post-turn direction is at chance and explained by letter position (single fork)."""
    for cohort in ('retrace', 'prompt'):
        grouped, dead_leaf = direction_states(f'runs/direction-audit/results/{cohort}/per_graph.jsonl')
        print(f'--- {cohort}: post-turn prefixes (all variants)')
        print('policy       | n    | P(back|legal) % | prior-only % | R2    | letter prior A..D (%)      | dead leaf P(A),P(B),P(STOP) %')
        for policy in sorted(grouped, key=lambda k: (k != 'starting', k)):
            states = grouped[policy]
            prior, actual, predicted, r2, _ = letter_prior_fit([(p, c) for p, c, _ in states], range(4))
            stored = fmean(b for _, _, b in states)
            assert abs(stored - actual) < 1e-6
            leaf = dead_leaf[policy]
            leaf_mass = [100 * fmean(p[i] for p in leaf) for i in (0, 1, 6)]
            print(f'{policy:12s} | {len(states)} | {100 * actual:15.2f} | {100 * predicted:12.2f} | {r2:.3f} | '
                  f'{[round(100 * prior[i], 1) for i in range(4)]!s:26s} | {[round(x, 1) for x in leaf_mass]}')


def check_reward_schedule():
    """F4: in the reward and schedule experiments, trained arms move toward 50%, never above ~53%."""
    blocks = [(f'reward seed-{s}', f'runs/reward-direction/results/seed-{s}/per_graph.jsonl') for s in (72, 73, 74)]
    blocks += [(f'schedule block-{i}', f'runs/schedule-replication/results/block-{i}/per_graph.jsonl') for i in range(4)]
    print('block              | policy         | P(back|legal) % | prior-only % | content residual pp | R2 letter prior | letter prior A..D (%)')
    for name, path in blocks:
        grouped, _ = direction_states(path)
        for policy, states in grouped.items():
            prior, actual, predicted, r2, _ = letter_prior_fit([(p, c) for p, c, _ in states], range(4))
            print(f'{name:18s} | {policy:14s} | {100 * actual:15.2f} | {100 * predicted:12.2f} | '
                  f'{100 * (actual - predicted):19.2f} | {r2:15.3f} | {[round(100 * prior[i]) for i in range(4)]}')


def check_seed43():
    """F3: the anti-correlated letter layout plus a press-A prior reproduces the seed-43 reversal."""
    rows = [r for r in jsonl('runs/direction-audit/results/retrace/per_graph.jsonl')
            if r['goal_variant'] == 'recorded' and r['approach_variant'] == 'canonical']
    layouts = {}
    for r in rows:
        if r['policy'] == 'starting':
            first = r['nodes']['A']['correct']
            second = r['nodes']['A' + first[0]]['correct']
            layouts[r['seed']] = ([ACTIONS.index(c) for c in first], [ACTIONS.index(c) for c in second])
    seeds = sorted(layouts)
    pairs = Counter((''.join(ACTIONS[i] for i in a), ''.join(ACTIONS[i] for i in b)) for a, b in layouts.values())
    print(f'{len(seeds)} layouts; corr(sum of backward-letter indices, step1 vs step2) = '
          f'{pearson([sum(layouts[s][0]) for s in seeds], [sum(layouts[s][1]) for s in seeds]):.3f}')
    print('most common (step1, step2) backward-letter pairs:', pairs.most_common(4),
          '| AB,AB:', pairs[('AB', 'AB')], '| CD,CD:', pairs[('CD', 'CD')])
    print('policy       | letter prior A..D (%)      | prior-model exact % | mean(s1)*mean(s2) % | cov pp | actual exact % | corr(actual, model)')
    by_policy = defaultdict(list)
    for r in rows:
        by_policy[r['policy']].append(r)
    for policy in sorted(by_policy, key=lambda k: (k != 'starting', k)):
        letters = [0.] * 4
        cont = []
        actual = {}
        count = 0
        for r in by_policy[policy]:
            for prefix, node in r['nodes'].items():
                if not prefix:
                    continue
                p = softmax(node['logits'])
                legal_mass = sum(p[i] for i in range(4))
                for i in range(4):
                    letters[i] += p[i] / legal_mass
                cont.append(legal_mass)
                count += 1
            actual[r['seed']] = r['metrics']['canonical_exact']
        q = [x / count for x in letters]
        c = fmean(cont)
        s1 = [c * sum(q[i] for i in layouts[s][0]) for s in seeds]
        s2 = [c * sum(q[i] for i in layouts[s][1]) for s in seeds]
        model = [a * b for a, b in zip(s1, s2)]
        cov = fmean(model) - fmean(s1) * fmean(s2)
        print(f'{policy:12s} | {[round(100 * x, 1) for x in q]!s:26s} | {100 * fmean(model):19.2f} | '
              f'{100 * fmean(s1) * fmean(s2):19.2f} | {100 * cov:6.2f} | {100 * fmean(actual[s] for s in seeds):14.2f} | '
              f'{pearson([actual[s] for s in seeds], model):.3f}')


def check_neutral():
    """F6: the neutral-prompt control is at the 2-of-4 chance level under both prompts."""
    for label in ('starting', 'masked_42'):
        rows = json.load(open(f'{NESTED}/results/{label}/single-fork.json'))
        cells = defaultdict(list)
        for r in rows:
            p = softmax(r['logits'])
            correct = sum(p[ACTIONS.index(c)] for c in r['correct'])
            legal = sum(p[ACTIONS.index(c)] for c in r['legal'])
            cells[r['prompt'], r['step']].append((correct, correct / legal, len(r['legal'])))
        for prompt in ('neutral', 'original'):
            post = [x for step in (5, 6) for x in cells[prompt, step]]
            assert all(n == 4 for _, _, n in post)
            print(f'{label:10s} {prompt:8s} | step 4 (dead leaf, 2 legal, both correct) mass '
                  f'{100 * fmean(a for a, _, _ in cells[prompt, 4]):5.2f}% | steps 5-6 (4 legal, 2 correct) mass '
                  f'{100 * fmean(a for a, _, _ in post):5.2f}%, P(correct|legal) {100 * fmean(b for _, b, _ in post):5.2f}%')


def replay_dead_ends(label, manifest):
    """Replay the saved policy-chosen continuations from the matched dead ends."""
    rows = jsonl(f'{NESTED}/results/{label}/per_graph.jsonl')
    outcomes = Counter()
    menu_letters = defaultdict(Counter)
    interior = Counter()
    for layout, row in zip(manifest['layouts'], rows, strict=True):
        graph = NestedGraph(layout['seed'])
        for history in HISTORIES:
            for actions in row['actions'][history]:
                episode = at_dead_end(graph, layout['wrong_index'], history)
                reached_inner = False
                for code in actions:
                    options = episode.options()
                    menu_letters[len(options)][code] += 1
                    if len(options) == 4 and code in options and episode.node not in graph.leaves:
                        interior[options[code][1]] += 1
                    episode.step(code)
                    reached_inner |= episode.node == graph.inner
                assert episode.done, (label, layout['seed'], history, actions)
                outcome = ('goal' if episode.success else 'stop' if episode.trace[-1]['direction'] == 'stop'
                           else 'budget')
                outcomes[outcome] += 1
                outcomes['reached_inner_fork'] += reached_inner
                outcomes['n'] += 1
    return outcomes, menu_letters, interior


def blind_walker(manifest, menu_letters, reps, seed=0):
    """Content-blind, history-blind walker: samples each action from the policy's own empirical
    letter frequencies for that menu size (including STOP and invalid letters)."""
    rng = random.Random(seed)
    tables = {size: (list(c), list(c.values())) for size, c in menu_letters.items()}
    outcomes = Counter()
    for layout in manifest['layouts']:
        graph = NestedGraph(layout['seed'])
        for history in HISTORIES:
            for _ in range(reps):
                episode = at_dead_end(graph, layout['wrong_index'], history)
                reached_inner = False
                while not episode.done:
                    codes, weights = tables[len(episode.options())]
                    episode.step(rng.choices(codes, weights)[0])
                    reached_inner |= episode.node == graph.inner
                outcome = ('goal' if episode.success else 'stop' if episode.trace[-1]['direction'] == 'stop'
                           else 'budget')
                outcomes[outcome] += 1
                outcomes['reached_inner_fork'] += reached_inner
                outcomes['n'] += 1
    return outcomes


def check_nested_replay():
    """F5: the nested recovery gain is reproduced by a content-blind walker with the policy's STOP rate."""
    manifest = json.load(open(f'{NESTED}/manifest.json'))
    print('policy       | source         | goal %  | stop %  | budget % | reached inner fork % | P(back|legal) at 4-edge interior')
    for label in NESTED_LABELS:
        observed, menu_letters, interior = replay_dead_ends(label, manifest)
        simulated = blind_walker(manifest, menu_letters, reps=40)
        for source, o, extra in (('saved actions', observed, f'{100 * interior["backward"] / (interior["backward"] + interior["forward"]):.1f}%'),
                                 ('blind walker', simulated, '')):
            n = o['n']
            print(f'{label:12s} | {source:14s} | {100 * o["goal"] / n:7.2f} | {100 * o["stop"] / n:7.2f} | '
                  f'{100 * o["budget"] / n:8.2f} | {100 * o["reached_inner_fork"] / n:20.2f} | {extra}')
        stop_rate = {size: c['G'] / sum(c.values()) for size, c in sorted(menu_letters.items())}
        print(f'{"":12s} | per-step STOP rate by menu size: { {k: round(100 * v, 1) for k, v in stop_rate.items()} }')


def check_nested_attribution():
    """F3: swap only STOP rates or only letter frequencies in the blind walker (Shapley over 2 parts)."""
    manifest = json.load(open(f'{NESTED}/manifest.json'))

    def split(menu):
        stop = {s: c['G'] / sum(c.values()) for s, c in menu.items()}
        letters = {s: Counter({k: v for k, v in c.items() if k != 'G'}) for s, c in menu.items()}
        return stop, letters

    def combine(stop, letters):
        menu = {}
        for size, counter in letters.items():
            total = sum(counter.values())
            menu[size] = Counter({k: (1 - stop[size]) * v / total * 1e6 for k, v in counter.items()})
            menu[size]['G'] = stop[size] * 1e6
        return menu

    def goal(menu):
        o = blind_walker(manifest, menu, reps=40)
        return 100 * o['goal'] / o['n']

    stop_s, letters_s = split(replay_dead_ends('starting', manifest)[1])
    base = goal(combine(stop_s, letters_s))
    for label in NESTED_LABELS[1:]:
        stop_t, letters_t = split(replay_dead_ends(label, manifest)[1])
        trained = goal(combine(stop_t, letters_t))
        stop_only = goal(combine(stop_t, letters_s))
        letters_only = goal(combine(stop_s, letters_t))
        stop_part = ((stop_only - base) + (trained - letters_only)) / 2
        letter_part = ((letters_only - base) + (trained - stop_only)) / 2
        print(f'{label:12s} walker goal % start {base:5.2f} -> trained {trained:5.2f} | STOP-only swap {stop_only:5.2f} | '
              f'letters-only swap {letters_only:5.2f} | Shapley STOP {stop_part:+.2f}, letters {letter_part:+.2f} '
              f'({100 * stop_part / (trained - base):.0f}% STOP)')


def check_training():
    """F7: group statuses, retained successes and pre-clip gradient norms in the core grid."""
    for recipe in ('prompt', 'shortest', 'retrace-temp17'):
        for seed in (42, 43, 44):
            for arm in ('masked', 'standard'):
                rows = jsonl(f'runs/qwen-base-{recipe}-seed{seed}/{arm}/metrics.jsonl')
                groups = [r for r in rows if r['event'] == 'group']
                trajectories = [r for r in rows if r['event'] == 'trajectories']
                cells = []
                for group, traj in zip(groups, trajectories, strict=True):
                    wins = sum(traj['episodes'][i]['success'] for i in traj['retained'])
                    cells.append(f"{group['status'][0]}{len(traj['retained']):02d}/{wins}")
                norms = [g['grad_norm'] for g in groups if 'grad_norm' in g]
                backward = fmean(g['backward_rate'] for g in groups)
                active = sum(g['status'] == 'active' for g in groups)
                print(f'{recipe[:8]:8s} {seed} {arm:8s} active={active:2d} backward_rate={backward:.2f} '
                      f'grad_norm[min,max]=[{min(norms):.1f},{max(norms):.1f}] | ' + ' '.join(cells))
    print('cell = status initial (a=active, f=flat, t=too_few) + retained count / retained successes')


def check_sft_targets():
    """F8: retracing SFT targets always use the lower letter of a parallel pair (Episode.toward)."""
    from backtracking.env import Episode, Graph

    def task(seed):  # mirrors backtracking.env.task(seed, stop_at_goal=False)
        graph = Graph(seed, depth=3)
        return Episode(graph, random.Random(seed ^ 0x5ACDA).choice(graph.leaves), 14, stop_at_goal=False)

    counts = defaultdict(Counter)
    for seed in range(1_000_000 + 100 * 42, 1_000_000 + 100 * 42 + 256):  # sft_seed_start for seed 42
        episode = task(seed)
        goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
        for kind, targets in (('forward', goal_path[1:]), ('backward', goal_path[-2:0:-1])):
            for target in targets:
                code = episode.toward(target)
                counts[kind, len(episode.options())][code] += 1
                episode.step(code)
    for (kind, size), counter in sorted(counts.items()):
        total = sum(counter.values())
        print(f'{kind:8s} menu size {size}: n={total:4d} ' +
              ' '.join(f'{code}={100 * counter[code] / total:5.1f}%' for code in ACTIONS[:size]))


def check_tabular():
    """F8: the tabular positive control moves probabilities by ~1e-6."""
    summary = json.load(open('runs/tabular-control/results/summary.json'))
    for seed, arms in summary.items():
        for arm, values in arms.items():
            changes = values['changes']['training_depth_3']
            print(f'seed {seed} {arm:8s} post-turn keys learned={values["learned_post_turn_states"]:4d} '
                  + ' '.join(f'{k}={v:.2e}' for k, v in changes.items()))


CHECKS = dict(nested_fork=check_nested_fork, post_turn=check_post_turn, reward_schedule=check_reward_schedule,
              seed43=check_seed43, neutral=check_neutral, nested_replay=check_nested_replay,
              nested_attribution=check_nested_attribution,
              training=check_training, sft_targets=check_sft_targets, tabular=check_tabular)


if __name__ == '__main__':
    for name in sys.argv[1:] or CHECKS:
        print(f'\n===== {name}: {CHECKS[name].__doc__.strip()}')
        CHECKS[name]()
