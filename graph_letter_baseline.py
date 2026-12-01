"""Letter-position baseline for the direction, turn, and nested-recovery measures.

Every post-turn state in the seven-action audits has four legal letters, two of them
backward. Each policy is compared with its own average preference over letter positions,
applied identically at every state. That gives the letter-only prediction. The content
residual is the observed probability minus the letter-only prediction. It equals the sum
over letters of the covariance, across states, between the letter's probability and
whether the letter is correct. A policy whose letter distribution ignores the menu
content has a residual of zero.

The nested-search replays are compared with walkers that see only the number of edges at
the current node and sample from the policy's own action frequencies for that menu size.

CPU only. The script reads saved logits and action strings and never loads a model. Run
from the project root with Python 3.10+ and NumPy:

    python graph_letter_baseline.py

Outputs: runs/letter-baseline/summary.json and paper/letter-baseline-tables.tex.
"""
import argparse
import bisect
import json
import random
from collections import Counter, defaultdict
from itertools import accumulate
from math import exp, fsum, isclose
from pathlib import Path
from statistics import fmean

import numpy as np

from graph_confirm import digest, write_json
from graph_env import ACTIONS, STOP, Episode, Graph
from graph_nested import BUDGET, HISTORIES, RETURN_EDGES, NestedGraph, at_dead_end, at_inner_fork, exit_codes

BOOTSTRAP_SEED = 1_201_126
BOOTSTRAP_DRAWS = 10_000
WALKER_SEED = 1_201_127
WALKER_REPS = 200
NESTED = Path('runs/nested-search')
NESTED_LABELS = ('starting', 'masked_42', 'masked_43', 'masked_44', 'standard_42', 'standard_43', 'standard_44')
RETRACE_START = Path('runs/qwen-base-retrace-seed42/prep-final')
INPUTS = []


def read(path):
    path = Path(path)
    INPUTS.append(path)
    return path


def jsonl(path):
    with read(path).open() as handle:
        return [json.loads(line) for line in handle]


def load(path):
    return json.loads(read(path).read_text())


def softmax(logits, keep=None):
    keep = list(range(len(logits))) if keep is None else list(keep)
    top = max(logits[i] for i in keep)
    weights = [exp(logits[i] - top) for i in keep]
    total = fsum(weights)
    return {i: w / total for i, w in zip(keep, weights)}


def pearson(xs, ys):
    mx, my = fmean(xs), fmean(ys)
    cov = fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = fsum((x - mx) ** 2 for x in xs)
    vy = fsum((y - my) ** 2 for y in ys)
    return cov / (vx * vy) ** .5 if vx and vy else None


def draw_counts(n):
    """Layout bootstrap with the repository convention: 10,000 draws of n layouts."""
    index = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, (BOOTSTRAP_DRAWS, n))
    return np.stack([np.bincount(row, minlength=n) for row in index]).astype(float)


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


class LetterStates:
    """States grouped by layout: probabilities over legal letters and the correct letters."""

    def __init__(self, letters):
        self.letters = letters
        self.by_layout = defaultdict(list)

    def add(self, layout, probabilities, correct):
        self.by_layout[layout].append(([probabilities[i] for i in range(self.letters)], tuple(correct)))

    def arrays(self, layouts):
        k = self.letters
        n = np.array([len(self.by_layout[g]) for g in layouts], float)
        actual = np.array([fsum(fsum(p[i] for i in c) for p, c in self.by_layout[g]) for g in layouts])
        mass = np.array([[fsum(p[i] for p, _ in self.by_layout[g]) for i in range(k)] for g in layouts])
        hits = np.array([[sum(i in c for _, c in self.by_layout[g]) for i in range(k)] for g in layouts], float)
        return n, actual, mass, hits

    def point(self, layouts):
        states = [s for g in layouts for s in self.by_layout[g]]
        prior = [fmean(p[i] for p, _ in states) for i in range(self.letters)]
        actual = [fsum(p[i] for i in c) for p, c in states]
        predicted = [fsum(prior[i] for i in c) for _, c in states]
        r = pearson(actual, predicted)
        mean = fmean(actual)
        total = fsum((a - mean) ** 2 for a in actual)
        unexplained = fsum((a - b) ** 2 for a, b in zip(actual, predicted))
        tv = fmean(.5 * fsum(abs(p[i] - prior[i]) for i in range(self.letters)) for p, _ in states)
        # r2: share of across-state variance explained by the letter-only prediction itself
        # (1 - SSE/SST, no fitted slope or intercept; negative when it fits worse than a constant).
        return dict(states=len(states), layouts=len(layouts), letter_prior=prior,
                    letter_correct_frequency=[fmean(i in c for _, c in states) for i in range(self.letters)],
                    correct_given_legal=mean, letter_only=fmean(predicted),
                    residual=mean - fmean(predicted), r2=1 - unexplained / total if total else None,
                    squared_correlation=None if r is None else r * r, mean_total_variation=tv)


def letter_fit(arrays, weights):
    """Observed, letter-only, and residual means for layout weights of shape (L,) or (D, L)."""
    n, actual, mass, hits = arrays
    total = weights @ n
    observed = (weights @ actual) / total
    prior = (weights @ mass) / total[..., None]
    frequency = (weights @ hits) / total[..., None]
    predicted = (prior * frequency).sum(-1)
    return dict(correct_given_legal=observed, letter_only=predicted, residual=observed - predicted)


def with_intervals(states, layouts, draws):
    arrays = states.arrays(layouts)
    point = states.point(layouts)
    exact = letter_fit(arrays, np.ones(len(layouts)))
    for key, value in exact.items():
        assert isclose(float(value), point[key], abs_tol=1e-9), key
    boot = letter_fit(arrays, draws)
    point['intervals_95'] = {key: interval(values) for key, values in boot.items()}
    return point, boot


# ---------------------------------------------------------------- seven-action audits

def direction_blocks():
    blocks = [('audit_retrace', 'runs/direction-audit/results/retrace/per_graph.jsonl'),
              ('audit_prompt', 'runs/direction-audit/results/prompt/per_graph.jsonl')]
    blocks += [(f'reward_{seed}', f'runs/reward-direction/results/seed-{seed}/per_graph.jsonl')
               for seed in (72, 73, 74)]
    manifest = load('runs/schedule-replication/manifest.json')
    for index, block in enumerate(manifest['blocks']):
        name = f"{block['experiment']}_{block['rollout_seed']}"
        blocks.append((name, f'runs/schedule-replication/results/block-{index}/per_graph.jsonl'))
    return blocks


def contrast_pairs(policies):
    if 'tied_failures' in policies:
        return [('starting', 'masked'), ('starting', 'tied_failures'), ('masked', 'tied_failures')]
    seeds = sorted({int(p.split('_')[1]) for p in policies if p != 'starting'})
    return ([('starting', f'{arm}_{s}') for s in seeds for arm in ('masked', 'standard')]
            + [(f'standard_{s}', f'masked_{s}') for s in seeds])


def direction_block(path):
    states = defaultdict(lambda: LetterStates(4))
    leaf = defaultdict(lambda: defaultdict(list))
    post_full = defaultdict(list)
    stored = defaultdict(list)
    keys = defaultdict(dict)
    for row in jsonl(path):
        policy = row['policy']
        layout = row['seed']
        for prefix, node in row['nodes'].items():
            p = softmax(node['logits'])
            if not prefix:
                assert node['legal'] == ['A', 'B'] and node['correct'] == ['A', 'B'], node['legal']
                assert isclose(p[0] + p[1], node['correct_prob'], abs_tol=1e-9)
                leaf[policy][layout].append([p[i] for i in range(len(ACTIONS))])
                continue
            legal = [ACTIONS.index(c) for c in node['legal']]
            assert legal == [0, 1, 2, 3] and len(node['correct']) == 2, (node['legal'], node['correct'])
            given_legal = softmax(node['logits'], legal)
            correct = [ACTIONS.index(c) for c in node['correct']]
            states[policy].add(layout, given_legal, correct)
            stored[policy].append(node['backward_given_legal'])
            post_full[policy].append([p[i] for i in range(len(ACTIONS))])
            keys[policy].setdefault(layout, []).append((row['goal_variant'], row['approach_variant'], prefix,
                                                         tuple(node['correct'])))
    policies = sorted(states, key=lambda k: (k != 'starting', k))
    layouts = sorted(states['starting'].by_layout)
    for policy in policies:
        assert sorted(states[policy].by_layout) == layouts
        assert {g: sorted(v) for g, v in keys[policy].items()} == {g: sorted(v) for g, v in keys['starting'].items()}
        assert all(len(leaf[policy][g]) == len(leaf['starting'][g]) for g in layouts)
    draws = draw_counts(len(layouts))
    weights = np.ones(len(layouts))
    result, boots, leaf_layout = {}, {}, {}
    for policy in policies:
        point, boot = with_intervals(states[policy], layouts, draws)
        assert isclose(fmean(stored[policy]), point['correct_given_legal'], abs_tol=1e-9)
        rows = [p for g in layouts for p in leaf[policy][g]]
        full = [fmean(p[i] for p in rows) for i in range(len(ACTIONS))]
        off_menu_leaf = fmean(fsum(p[2:6]) / (1 - p[6]) for p in rows)
        off_menu_post = fmean(fsum(p[2:6]) / (1 - p[6]) for p in post_full[policy])
        point['dead_leaf'] = dict(A=full[0], B=full[1], invalid=fsum(full[2:6]), stop=full[6],
                                  turn=full[0] + full[1],
                                  letters_c_to_f_given_continue=off_menu_leaf,
                                  post_turn_letters_c_to_f_given_continue=off_menu_post)
        leaf_layout[policy] = {
            'turn': np.array([fmean(p[0] + p[1] for p in leaf[policy][g]) for g in layouts]),
            'leaf_off_menu': np.array([fmean(fsum(p[2:6]) for p in leaf[policy][g]) for g in layouts]),
            'leaf_stop': np.array([fmean(p[6] for p in leaf[policy][g]) for g in layouts])}
        result[policy] = point
        boots[policy] = boot
    contrasts = {}
    for before, after in contrast_pairs(policies):
        entry = {}
        for key in ('correct_given_legal', 'letter_only', 'residual'):
            delta = boots[after][key] - boots[before][key]
            entry[key] = dict(change=result[after][key] - result[before][key], interval_95=interval(delta))
        for key in ('turn', 'leaf_off_menu', 'leaf_stop'):
            delta = leaf_layout[after][key] - leaf_layout[before][key]
            entry[key] = dict(change=float(weights @ delta / len(layouts)),
                              interval_95=interval(draws @ delta / len(layouts)))
        contrasts[f'{after}_vs_{before}'] = entry
    return dict(layouts=len(layouts), policies=result, contrasts=contrasts)


def mean_contrasts(block, names):
    rows = [block['contrasts'][name] for name in names]
    return {key: dict(mean_change=fmean(r[key]['change'] for r in rows),
                      range=[min(r[key]['change'] for r in rows), max(r[key]['change'] for r in rows)])
            for key in rows[0]}


def cross_check_direction(blocks):
    """Tie the recomputed probabilities to the archived summaries the paper cites."""
    checks = {}
    audit = load('runs/direction-audit/results/summary.json')
    for cohort in ('retrace', 'prompt'):
        block = blocks[f'audit_{cohort}']
        contrasts = audit[cohort]['contrasts']['balanced']
        for name, values in contrasts.items():
            after, before = name.split('_vs_')
            for metric, key in (('post_turn_backward_given_legal', 'correct_given_legal'), ('turn', 'turn')):
                ours = block['contrasts'].get(name)
                if ours is None:
                    continue
                assert isclose(values[metric]['change'], ours[key]['change'], abs_tol=1e-9), (cohort, name, metric)
            assert isclose(values['post_turn_backward_given_legal']['after'],
                           block['policies'][after]['correct_given_legal'], abs_tol=1e-9)
        means = audit[cohort]['descriptive_seed_means']['balanced']
        checks[f'audit_{cohort}'] = {
            arm: {metric: means[arm][metric] for metric in (
                'turn', 'joint_turn_and_return', 'canonical_exact', 'post_turn_backward_given_legal',
                'canonical_exact_change_from_continue', 'canonical_exact_change_from_legal_given_continue',
                'canonical_exact_change_from_backward_given_legal', 'canonical_exact_change_from_edge_mix')}
            for arm in means}
        checks[f'audit_{cohort}']['per_seed_direction_term'] = {
            name: values['canonical_exact_change_from_backward_given_legal']['change']
            for name, values in contrasts.items()}
    reward = load('runs/reward-direction/results/summary.json')
    for seed, row in reward['per_seed'].items():
        ours = blocks[f'reward_{seed}']['contrasts']['tied_failures_vs_masked']['correct_given_legal']['change']
        theirs = row['contrasts']['tied_failures_vs_masked']['post_turn_backward_given_legal']['change']
        assert isclose(ours, theirs, abs_tol=1e-9), seed
    checks['reward_tied_vs_masked_backward_given_legal_mean'] = \
        reward['descriptive_seed_means']['tied_failures_vs_masked']['post_turn_backward_given_legal']['mean_change']
    schedule = load('runs/schedule-replication/results/summary.json')
    for row in schedule['per_block']:
        name = f"{row['block']['experiment']}_{row['block']['rollout_seed']}"
        ours = blocks[name]['contrasts']['tied_failures_vs_masked']['correct_given_legal']['change']
        theirs = row['contrasts']['tied_failures_vs_masked']['post_turn_backward_given_legal']['change']
        assert isclose(ours, theirs, abs_tol=1e-9), name
    return checks


# ---------------------------------------------------------------- seed-43 layout model

def layout_model():
    """A global letter preference and a continue rate, with no content, on the original prefixes."""
    rows = [r for r in jsonl('runs/direction-audit/results/retrace/per_graph.jsonl')
            if r['goal_variant'] == 'recorded' and r['approach_variant'] == 'canonical']
    layouts = {}
    for r in rows:
        if r['policy'] == 'starting':
            first = r['nodes']['A']['correct']
            second = r['nodes']['A' + first[0]]['correct']
            assert all(r['nodes']['A' + c]['correct'] == second for c in first)
            layouts[r['seed']] = ([ACTIONS.index(c) for c in first], [ACTIONS.index(c) for c in second])
    seeds = sorted(layouts)
    pairs = Counter((''.join(ACTIONS[i] for i in a), ''.join(ACTIONS[i] for i in b)) for a, b in layouts.values())
    by_policy = defaultdict(dict)
    for r in rows:
        by_policy[r['policy']][r['seed']] = r
    policies = {}
    for policy in sorted(by_policy, key=lambda k: (k != 'starting', k)):
        letters, legal_mass = [0.] * 4, []
        observed_first, observed_second, actual = [], [], []
        for seed in seeds:
            r = by_policy[policy][seed]
            for prefix, node in r['nodes'].items():
                if not prefix:
                    continue
                p = softmax(node['logits'])
                mass = fsum(p[i] for i in range(4))
                for i in range(4):
                    letters[i] += p[i] / mass
                legal_mass.append(mass)
            step1 = softmax(r['nodes']['A']['logits'])
            first = [ACTIONS.index(c) for c in r['nodes']['A']['correct']]
            s1 = fsum(step1[i] for i in first)
            s2 = fsum(step1[i] / s1 * r['nodes']['A' + ACTIONS[i]]['correct_prob'] for i in first)
            assert isclose(s1 * s2, r['metrics']['canonical_exact'], abs_tol=1e-9)
            observed_first.append(s1)
            observed_second.append(s2)
            actual.append(r['metrics']['canonical_exact'])
        q = [x / len(legal_mass) for x in letters]
        c = fmean(legal_mass)
        m1 = [c * fsum(q[i] for i in layouts[s][0]) for s in seeds]
        m2 = [c * fsum(q[i] for i in layouts[s][1]) for s in seeds]
        model = [a * b for a, b in zip(m1, m2)]
        policies[policy] = dict(
            letter_prior=q, legal_mass=c,
            model_exact=fmean(model), model_product_of_means=fmean(m1) * fmean(m2),
            model_covariance=fmean(model) - fmean(m1) * fmean(m2),
            observed_exact=fmean(actual), observed_product_of_means=fmean(observed_first) * fmean(observed_second),
            observed_covariance=fmean(actual) - fmean(observed_first) * fmean(observed_second),
            per_graph_correlation=pearson(actual, model))
    return dict(layouts=len(seeds),
                backward_letter_index_correlation=pearson([sum(layouts[s][0]) for s in seeds],
                                                          [sum(layouts[s][1]) for s in seeds]),
                letter_pairs={'CD_then_AB': pairs[('CD', 'AB')], 'AB_then_AB': pairs[('AB', 'AB')],
                              'CD_then_CD': pairs[('CD', 'CD')], 'AB_then_CD': pairs[('AB', 'CD')]},
                policies=policies)


# ---------------------------------------------------------------- nested search

def nested_fork(manifest):
    """Choice among legal letters at the matched inner fork."""
    summary = load(NESTED / 'results/summary.json')
    layouts = [layout['seed'] for layout in manifest['layouts']]
    draws = draw_counts(len(layouts))
    exits = {}
    for layout in manifest['layouts']:
        graph = NestedGraph(layout['seed'])
        for route in RETURN_EDGES:
            codes = [exit_codes(at_inner_fork(graph, layout['wrong_index'], h, route), layout['wrong_index'])
                     for h in HISTORIES]
            assert codes[0] == codes[1]  # identical letters in both histories: D = 0 for any letter-only policy
            exits[layout['seed'], route] = codes[0]
    result = {}
    for label in NESTED_LABELS:
        rows = jsonl(NESTED / f'results/{label}/per_graph.jsonl')
        states = LetterStates(6)
        split = defaultdict(lambda: defaultdict(list))
        for layout, row in zip(manifest['layouts'], rows, strict=True):
            assert layout['seed'] == row['seed']
            for history in HISTORIES:
                right = 'inner' if history == 'inner_available' else 'outer'
                for route, logits in zip(RETURN_EDGES, row['fork_logits'][history], strict=True):
                    p = softmax(logits, range(6))
                    codes = exits[layout['seed'], route]
                    states.add(layout['seed'], p, [ACTIONS.index(c) for c in codes[right]])
                    for name, letters in codes.items():
                        split[history][name].append(fsum(p[ACTIONS.index(c)] for c in letters))
        point, _ = with_intervals(states, layouts, draws)
        prior = point['letter_prior']
        means = summary['policies'][label]['means']
        for history in HISTORIES:
            for name in ('inner', 'outer', 'exhausted'):
                assert isclose(fmean(split[history][name]), means[f'{history}_fork_{name}_given_legal'], abs_tol=1e-9)
        history_score = .5 * ((fmean(split['inner_available']['inner']) - fmean(split['outer_available']['inner']))
                              + (fmean(split['outer_available']['outer']) - fmean(split['inner_available']['outer'])))
        assert isclose(history_score, means['history_score'], abs_tol=1e-9)
        letter_split = {name: fmean(fsum(prior[ACTIONS.index(c)] for c in codes[name]) for codes in exits.values())
                        for name in ('inner', 'outer', 'exhausted')}
        point.update(history_score=history_score, letter_only_exit_split=letter_split,
                     exit_split={name: fmean([*split['inner_available'][name], *split['outer_available'][name]])
                                 for name in ('inner', 'outer', 'exhausted')})
        result[label] = point
    return result


def menus(graph):
    """Menu at every node, from the frozen Episode.options (it depends only on the node)."""
    episode = Episode(graph, graph.leaves[0], BUDGET)
    out = {}
    for node in sorted({n for edge in graph.edges for n in edge}):
        episode.node = node
        out[node] = {code: (direction, target) for code, (_, direction, target) in episode.options().items()}
    return out


def walk(menu_at, inner, goal, node, used, choose):
    """Continue from `node` after `used` attempts, following Episode.step semantics."""
    reached = False
    step = 0
    while True:
        menu = menu_at[node]
        code = choose(menu, step)
        step += 1
        used += 1
        if code in menu:
            node = menu[code][1]
            reached |= node == inner
            if node == goal:
                return 'goal', reached, step
        elif code == STOP:
            return 'stop', reached, step
        if used >= BUDGET:
            return 'budget', reached, step


def nested_cases(manifest):
    cases = []
    for layout in manifest['layouts']:
        graph = NestedGraph(layout['seed'])
        menu_at = menus(graph)
        for history in HISTORIES:
            episode = at_dead_end(graph, layout['wrong_index'], history)
            cases.append(dict(seed=layout['seed'], history=history, graph=graph, menu_at=menu_at,
                              goal=episode.goal, node=episode.node, used=len(episode.trace)))
    return cases


def replay(label, manifest, cases):
    """Replay saved continuations; check the fast walker against the frozen Episode on each one."""
    rows = jsonl(NESTED / f'results/{label}/per_graph.jsonl')
    counts = load(NESTED / 'results/summary.json')['policies'][label]['counts']
    outcomes = {h: Counter() for h in HISTORIES}
    sizes = defaultdict(Counter)
    kinds = defaultdict(Counter)
    case_goals = np.zeros(len(cases))
    case_trials = np.zeros(len(cases))
    by_case = iter(enumerate(cases))
    for layout, row in zip(manifest['layouts'], rows, strict=True):
        for history in HISTORIES:
            index, case = next(by_case)
            assert (case['seed'], case['history']) == (layout['seed'], history)
            for actions in row['actions'][history]:
                episode = at_dead_end(case['graph'], layout['wrong_index'], history)
                reached = False
                for code in actions:
                    menu = case['menu_at'][episode.node]
                    sizes[len(menu)][code] += 1
                    kinds[len(menu)][menu[code][0] if code in menu else code] += 1
                    episode.step(code)
                    reached |= episode.node == case['graph'].inner
                assert episode.done
                outcome = ('goal' if episode.success else 'stop' if episode.trace[-1]['direction'] == 'stop'
                           else 'budget')
                fast = walk(case['menu_at'], case['graph'].inner, case['goal'], case['node'], case['used'],
                            lambda menu, step, a=actions: a[step])
                assert fast == (outcome, reached, len(actions)), (label, layout['seed'], history, actions)
                outcomes[history][outcome] += 1
                outcomes[history]['reached_inner'] += reached
                outcomes[history]['n'] += 1
                case_goals[index] += outcome == 'goal'
                case_trials[index] += 1
    for history in HISTORIES:
        saved = counts[history]
        assert (outcomes[history]['goal'], outcomes[history]['stop'], outcomes[history]['budget'],
                outcomes[history]['reached_inner'], outcomes[history]['n']) == (
            saved['success'], saved['stop'], saved['budget'], saved['reached_inner'], saved['trials'])
    return outcomes, sizes, kinds, case_goals / case_trials


def cumulative(weights):
    total = fsum(weights)
    return [x / total for x in accumulate(weights)]


def pick(codes, cum, u):
    return codes[min(bisect.bisect_right(cum, u), len(codes) - 1)]


def blind_tables(sizes):
    return {size: cumulative([counter[c] for c in ACTIONS]) for size, counter in sizes.items()}


def direction_tables(sizes, kinds):
    """Per menu size: P(STOP), P(each off-menu letter), P(backward), P(forward); letters within a direction
    follow the policy's own letter frequencies at that menu size."""
    tables = {}
    for size, counter in kinds.items():
        labels = [*ACTIONS[size:], 'backward', 'forward']
        tables[size] = (labels, cumulative([counter[k] for k in labels]), sizes[size])
    return tables


def run_walker(cases, uniforms, choose_for):
    """Simulate every case `uniforms.shape[2]` times with common random numbers."""
    goals = np.zeros(len(cases))
    totals = {h: Counter() for h in HISTORIES}
    for i, case in enumerate(cases):
        choose = choose_for(case)
        for u in uniforms[i].tolist():
            outcome, reached, _ = walk(case['menu_at'], case['graph'].inner, case['goal'], case['node'],
                                       case['used'], lambda menu, step: choose(menu, u[2 * step], u[2 * step + 1]))
            goals[i] += outcome == 'goal'
            totals[case['history']][outcome] += 1
            totals[case['history']]['reached_inner'] += reached
            totals[case['history']]['n'] += 1
    return goals, totals


def blind_choice(table):
    def choose(menu, u, _):
        return pick(ACTIONS, table[len(menu)], u)
    return lambda case: choose


def direction_choice(tables):
    def choose(menu, u, v):
        labels, cum, letters = tables[len(menu)]
        kind = pick(labels, cum, u)
        if kind not in ('backward', 'forward'):
            return kind
        options = [c for c, (direction, _) in menu.items() if direction == kind]
        weights = [letters[c] for c in options]
        if not fsum(weights):
            weights = [1.] * len(options)
        return pick(options, cumulative(weights), v)
    return lambda case: choose


def rates(totals):
    n = sum(totals[h]['n'] for h in HISTORIES)
    overall = {k: sum(totals[h][k] for h in HISTORIES) / n for k in ('goal', 'stop', 'budget', 'reached_inner')}
    by_history = {h: {k: totals[h][k] / totals[h]['n'] for k in ('goal', 'stop', 'budget', 'reached_inner')}
                  for h in HISTORIES}
    return dict(overall=overall, by_history=by_history, episodes=n)


def nested_recovery(manifest):
    cases = nested_cases(manifest)
    steps = BUDGET - min(case['used'] for case in cases)
    uniforms = np.random.default_rng(WALKER_SEED).random((len(cases), WALKER_REPS, 2 * steps))
    layouts = len(manifest['layouts'])
    per_layout = lambda goals: goals.reshape(layouts, len(HISTORIES)).sum(1)
    draws = draw_counts(layouts)
    trials = WALKER_REPS * len(HISTORIES)
    result, tables = {}, {}
    pool = lambda rate: rate.reshape(layouts, len(HISTORIES)).mean(1)
    for label in NESTED_LABELS:
        outcomes, sizes, kinds, saved_rate = replay(label, manifest, cases)
        assert set(sizes) == {1, 2, 4, 5, 6}, sorted(sizes)
        blind_goals, blind = run_walker(cases, uniforms, blind_choice(blind_tables(sizes)))
        labelled_goals, labelled = run_walker(cases, uniforms, direction_choice(direction_tables(sizes, kinds)))
        interior = kinds[4]
        saved_layout = pool(saved_rate)
        result[label] = dict(
            saved=rates(outcomes),
            blind_walker=rates(blind),
            labelled_walker=rates(labelled),
            # Across layouts: saved goal rate (16 runs per layout) against each walker's expected rate.
            per_layout_goal_correlation=dict(
                blind_walker=pearson(saved_layout.tolist(), pool(blind_goals / WALKER_REPS).tolist()),
                labelled_walker=pearson(saved_layout.tolist(), pool(labelled_goals / WALKER_REPS).tolist())),
            stop_rate_by_menu_size={str(s): sizes[s][STOP] / sum(sizes[s].values()) for s in sorted(sizes)},
            action_frequencies_by_menu_size={str(s): {c: sizes[s][c] / sum(sizes[s].values()) for c in ACTIONS}
                                             for s in sorted(sizes)},
            backward_given_legal_at_four_edge_nodes=interior['backward'] / (interior['backward'] + interior['forward']))
        tables[label] = sizes

    def split(sizes):
        stop = {s: c[STOP] / sum(c.values()) for s, c in sizes.items()}
        letters = {s: [c[a] if a != STOP else 0 for a in ACTIONS] for s, c in sizes.items()}
        return stop, letters

    def combine(stop, letters):
        out = {}
        for size, weights in letters.items():
            total = fsum(weights)
            mixed = [(1 - stop[size]) * w / total for w in weights]
            mixed[ACTIONS.index(STOP)] = stop[size]
            out[size] = cumulative(mixed)
        return out

    def goals(table):
        return per_layout(run_walker(cases, uniforms, blind_choice(table))[0])

    stop_s, letters_s = split(tables['starting'])
    base = goals(combine(stop_s, letters_s))
    for label in NESTED_LABELS[1:]:
        stop_t, letters_t = split(tables[label])
        variants = dict(start=base, trained=goals(combine(stop_t, letters_t)),
                        stop_only=goals(combine(stop_t, letters_s)), letters_only=goals(combine(stop_s, letters_t)))

        def shapley(weights):
            r = {k: (weights @ v) / (weights.sum(-1) * trials) for k, v in variants.items()}
            gain = r['trained'] - r['start']
            stop_part = ((r['stop_only'] - r['start']) + (r['trained'] - r['letters_only'])) / 2
            return r, gain, stop_part

        r, gain, stop_part = shapley(np.ones(layouts))
        _, gain_b, stop_b = shapley(draws)
        result[label]['attribution'] = dict(
            walker_goal={k: float(v) for k, v in r.items()}, gain=float(gain),
            stop_part=float(stop_part), letter_part=float(gain - stop_part),
            stop_share=float(stop_part / gain), stop_share_interval_95=interval(stop_b / gain_b),
            stop_only_swap_share=float((r['stop_only'] - r['start']) / gain))
    return result


def recovery_overview(recovery):
    """Fit gaps and masked-arm means quoted in the manuscript."""
    def gaps(source, scope):
        out = []
        for row in recovery.values():
            cells = [row[s]['overall'] if scope == 'overall' else row[s]['by_history'][scope]
                     for s in ('saved', source)]
            out.append(cells[1]['goal'] - cells[0]['goal'])
        return [min(out), max(out)]

    masked = [recovery[f'masked_{s}'] for s in (42, 43, 44)]
    trained = [row for label, row in recovery.items() if label != 'starting']
    other = {k: max(abs(row['blind_walker']['overall'][k] - row['saved']['overall'][k]) for row in recovery.values())
             for k in ('stop', 'budget', 'reached_inner')}
    return dict(
        blind_walker_goal_gap_range=gaps('blind_walker', 'overall'),
        blind_walker_goal_gap_range_by_history={h: gaps('blind_walker', h) for h in HISTORIES},
        blind_walker_largest_absolute_gap_other_outcomes=other,
        labelled_walker_goal_gap_range=gaps('labelled_walker', 'overall'),
        labelled_walker_goal_gap_range_by_history={h: gaps('labelled_walker', h) for h in HISTORIES},
        trained_per_layout_goal_correlation_range={
            source: [min(r['per_layout_goal_correlation'][source] for r in trained),
                     max(r['per_layout_goal_correlation'][source] for r in trained)]
            for source in ('blind_walker', 'labelled_walker')},
        masked_mean_saved_goal=fmean(r['saved']['overall']['goal'] for r in masked),
        masked_mean_blind_walker_goal=fmean(r['blind_walker']['overall']['goal'] for r in masked),
        masked_stop_share_range=[min(r['attribution']['stop_share'] for r in masked),
                                 max(r['attribution']['stop_share'] for r in masked)],
        trained_stop_share_range=[min(r['attribution']['stop_share'] for r in trained),
                                  max(r['attribution']['stop_share'] for r in trained)],
        trained_backward_given_legal_at_four_edge_nodes_range=[
            min(r['backward_given_legal_at_four_edge_nodes'] for r in recovery.values()),
            max(r['backward_given_legal_at_four_edge_nodes'] for r in recovery.values())])


def neutral_prompt():
    out = {}
    summary = load(NESTED / 'results/summary.json')
    for label in ('starting', 'masked_42'):
        cells = defaultdict(list)
        layouts = set()
        for r in load(NESTED / f'results/{label}/single-fork.json'):
            p = softmax(r['logits'])
            correct = fsum(p[ACTIONS.index(c)] for c in r['correct'])
            legal = fsum(p[ACTIONS.index(c)] for c in r['legal'])
            cells[r['prompt'], r['step']].append((correct, correct / legal, len(r['legal']), len(r['correct'])))
            layouts.add(r['seed'])
        out[label] = {}
        for prompt in ('neutral', 'original'):
            post = [x for step in (5, 6) for x in cells[prompt, step]]
            assert all((n, k) == (4, 2) for *_, n, k in post)
            assert all((n, k) == (2, 2) for *_, n, k in cells[prompt, 4])
            out[label][prompt] = dict(dead_leaf_correct=fmean(a for a, *_ in cells[prompt, 4]),
                                      post_turn_correct=fmean(a for a, *_ in post),
                                      post_turn_correct_given_legal=fmean(b for _, b, *_ in post))
            saved = summary['policies'][label]['single_fork'][prompt]
            assert isclose(saved['post_turn'], out[label][prompt]['post_turn_correct'], abs_tol=1e-9)
            assert isclose(saved['post_turn_given_legal'], out[label][prompt]['post_turn_correct_given_legal'],
                           abs_tol=1e-9)
        out[label]['layouts'] = len(layouts)
        out[label]['letter_blind_post_turn_given_legal'] = .5
    return out


# ---------------------------------------------------------------- supervised start

def sft_task(seed, *, stop_at_goal=True):
    """Mirror of graph_train.task at depth 3 (graph_train imports torch)."""
    graph = Graph(seed, depth=3)
    return Episode(graph, random.Random(seed ^ 0x5ACDA).choice(graph.leaves), 14, stop_at_goal=stop_at_goal)


def trace_targets(episode, targets):
    out = []
    for target in targets:
        code = episode.toward(target)
        out.append((len(episode.options()), code))
        episode.step(code)
    return out


def retrace_targets(seed, forward_weight, stop_example):
    """Mirror of graph_retrace.retracing_examples, recording (kind, menu size, target letter)."""
    episode = sft_task(seed, stop_at_goal=False)
    goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
    forward = trace_targets(episode, goal_path[1:])
    backward = trace_targets(episode, goal_path[-2:0:-1])
    assert episode.node == episode.graph.fork
    rows = [('forward', *item) for item in forward * forward_weight]
    rows += [('backward', *item) for item in backward]
    rows.append(('stop', len(episode.options()), STOP))
    if stop_example is not None:
        dead = sft_task(seed)
        dead_path, = [path for path in dead.graph.paths if path[-1] != dead.goal]
        targets = dead_path[1:] if stop_example == 'dead' else dead_path[1:-1]
        rows += [('forward', *item) for item in trace_targets(dead, targets)]
        rows.append(('stop', len(dead.options()), STOP))
    return rows


def sft_targets(manifest, recovery):
    config = load(RETRACE_START / 'config.json')
    assert manifest['checkpoints']['starting']['path'].endswith(f'{RETRACE_START}/starting_policy')
    assert config['demonstrations'] == 'post_goal_only'
    mode = 'dead' if config['dead_end_stops'] else 'early' if config['early_stops'] else None
    start = 1_000_000 + 100 * config['seed']
    assert start == config['sft_seed_start']
    pool = []
    for index in range(config['sft_graphs']):
        stop_example = mode if (mode and index % config['stop_stride'] == 0) else None
        pool += retrace_targets(start + index, config['forward_weight'], stop_example)
    by_size = defaultdict(Counter)
    letters = defaultdict(Counter)
    for kind, size, code in pool:
        by_size[size][kind] += 1
        letters[kind, size][code] += 1
    stop_rates = recovery['starting']['stop_rate_by_menu_size']
    return dict(
        config={k: config[k] for k in ('seed', 'sft_graphs', 'forward_weight', 'early_stops', 'dead_end_stops',
                                       'stop_stride', 'demonstrations')},
        examples=len(pool),
        by_menu_size={str(size): dict(targets=sum(c.values()), **{k: c[k] for k in ('forward', 'backward', 'stop')},
                                      stop_share=c['stop'] / sum(c.values()),
                                      starting_nested_stop_rate=stop_rates.get(str(size)))
                      for size, c in sorted(by_size.items())},
        letter_distribution={f'{kind}_{size}': {c: n / sum(counter.values()) for c, n in sorted(counter.items())}
                             for (kind, size), counter in sorted(letters.items()) if kind != 'stop'})


def readiness():
    rows = [json.loads(line) for line in read(RETRACE_START / 'metrics.jsonl').open()]
    passed, = [r for r in rows if r['event'] == 'checks' and all(
        r[k] for k in ('valid_actions', 'free_success', 'return_room', 'masked_signal'))]
    assert (RETRACE_START / 'PASSED').is_file()
    forced, = [r for r in rows if r['event'] == 'forced_return' and r['step'] == passed['step']]
    after, = [r for r in rows if r['event'] == 'after_sft' and r['step'] == passed['step']]
    depth3 = forced['depths']['3']
    return dict(step=passed['step'], forced_return_depth_3=depth3,
                forced_return_depth_3_rate=depth3['returned'] / sum(depth3.values()),
                return_room_rule='5% <= returned <= 95% at depth 3 or 6',
                free_success=after['free_success'], free_valid_action_rate=after['free_valid_action_rate'])


def tabular():
    summary = load('runs/tabular-control/results/summary.json')
    config = load('runs/tabular-control/results/config.json')
    out = {seed: {arm: values['changes']['training_depth_3'] for arm, values in arms.items()}
           for seed, arms in summary.items()}
    metrics = ('first_correct', 'continuation_correct', 'returned')
    largest = {metric: max(abs(out[s][arm][metric]) for s in out for arm in out[s]) for metric in metrics}
    per_graph = defaultdict(float)
    for row in jsonl('runs/tabular-control/results/per_graph.jsonl'):
        if row['suite'] == 'training_depth_3':
            for metric in metrics:
                key = f"{row['mode']}_{metric}"
                per_graph[key] = max(per_graph[key], abs(row['after'][metric] - row['before'][metric]))
    return dict(learning_rate=config['learning_rate'], training_depth_3_mean_change=out,
                largest_absolute_mean_change=largest, largest_absolute_change_on_any_graph=dict(sorted(per_graph.items())))


# ---------------------------------------------------------------- tables

def pct(x, digits=2):
    return f'{100 * x:.{digits}f}'


def signed(x, digits=2):
    return f'${100 * x:+.{digits}f}$'


def with_ci(entry, key=None):
    value, (lo, hi) = (entry['change'], entry['interval_95']) if key is None else (entry[key], entry['intervals_95'][key])
    return f'${100 * value:+.2f}$ [${100 * lo:+.2f}$, ${100 * hi:+.2f}$]'


def display(policy):
    if policy == 'starting':
        return 'Start'
    arm, seed = policy.rsplit('_', 1)
    return f'{arm.capitalize()} {seed}'


def tables(summary):
    blocks = summary['direction']
    yield '% Generated by graph_letter_baseline.py from runs/letter-baseline/summary.json. Do not edit.'
    yield r'\newcommand{\LetterAuditTable}{%'
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    yield (r"\caption{Post-turn choice in the seven-action audit, against each policy's own "
           r'letter-only prediction. Backward is the probability of a backward edge among legal moves, '
           r'averaged over 3,072 post-turn states (128 layouts). The letter-blind level is 50\%. '
           r'Residual is backward minus letter-only, in percentage points, with a 95\% layout-bootstrap '
           r'interval. $R^2$ is the share of across-state variance in the backward probability that the '
           r'letter-only prediction explains ($1-\mathrm{SSE}/\mathrm{SST}$, no fitted slope; negative when '
           r'it fits worse than a constant). At the dead leaf only A and B are legal and both are backward; turn is their summed '
           r'probability, and off-menu is the probability of letters C--F.}')
    yield r'\begin{tabular}{lrrrrrrr}'
    yield r'\toprule'
    yield (r'Policy & Backward & Letter-only & \shortstack{Residual\\95\% interval} & $R^2$ & '
           r'\shortstack{Turn at\\DEAD} & \shortstack{Off-menu\\at DEAD} & \shortstack{STOP at\\DEAD} \\')
    for cohort, title in (('audit_retrace', 'Retracing start and its GRPO policies'),
                          ('audit_prompt', 'Prompt-only start and its GRPO policies')):
        yield r'\midrule'
        yield rf'\multicolumn{{8}}{{l}}{{\emph{{{title}}}}} \\'
        for policy, row in blocks[cohort]['policies'].items():
            leaf = row['dead_leaf']
            yield ' & '.join((display(policy), pct(row['correct_given_legal']), pct(row['letter_only']),
                              with_ci(row, 'residual'), f"{row['r2']:.3f}", pct(leaf['turn'], 1),
                              pct(leaf['invalid'], 1), pct(leaf['stop'], 1))) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:letter-audit}'
    yield r'\end{table}}'
    yield ''
    yield r'\newcommand{\LetterRewardTable}{%'
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    reward_start = blocks['reward_72']['policies']['starting']
    schedule_start = blocks['schedule_a_82']['policies']['starting']
    yield (r'\caption{Prompt-only reward and schedule blocks against the letter-only prediction. Backward is '
           r'the probability of a backward edge among legal post-turn moves, in percent; the letter-blind level '
           r"is 50\%. Residual is backward minus the policy's letter-only prediction, in "
           rf'percentage points. The shared start scored {pct(reward_start["correct_given_legal"])}\% '
           rf'(residual {signed(reward_start["residual"])}) on the reward suite and '
           rf'{pct(schedule_start["correct_given_legal"])}\% ({signed(schedule_start["residual"])}) on the '
           r'schedule suite. The last column is the tied-minus-original change in the residual with a 95\% '
           r'layout-bootstrap interval.}')
    yield r'\begin{tabular}{llrrrrrr}'
    yield r'\toprule'
    yield (r' & & \multicolumn{3}{c}{Original-reward masking} & \multicolumn{2}{c}{Tied failures} & \\'
           r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}')
    yield r'Block & Seed & Backward & Letter-only & Residual & Backward & Residual & \shortstack{Residual change\\95\% interval} \\'
    yield r'\midrule'
    names = [('Reward', f'reward_{s}', s) for s in (72, 73, 74)]
    names += [(f'Schedule {n.split("_")[1].upper()}', n, n.split('_')[2]) for n in blocks if n.startswith('schedule_')]
    for block, name, seed in names:
        masked = blocks[name]['policies']['masked']
        tied = blocks[name]['policies']['tied_failures']
        change = blocks[name]['contrasts']['tied_failures_vs_masked']['residual']
        yield ' & '.join((block, str(seed), pct(masked['correct_given_legal']), pct(masked['letter_only']),
                          signed(masked['residual']), pct(tied['correct_given_legal']), signed(tied['residual']),
                          with_ci(change))) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:letter-reward}'
    yield r'\end{table}}'
    yield ''
    nested = summary['nested_fork']
    yield r'\newcommand{\LetterForkTable}{%'
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    yield (r'\caption{Choice at the matched inner fork against one fixed letter preference per policy. '
           r'The prior columns give the average probability of each letter among the six legal letters, in '
           r'percent (E and F are below 0.5\% for every policy). Correct exit pools both histories. '
           r'$R^2$ is the share of across-state variance in the correct-exit probability explained by the '
           r'letter-only prediction ($1-\mathrm{SSE}/\mathrm{SST}$), over 1,024 states per policy.}')
    yield r'\begin{tabular}{lrrrrrrrr}'
    yield r'\toprule'
    yield (r'Policy & A & B & C & D & \shortstack{Correct\\exit} & Letter-only & \shortstack{Residual\\95\% interval} & $R^2$ \\')
    yield r'\midrule'
    for policy, row in nested.items():
        prior = row['letter_prior']
        yield ' & '.join((display(policy), *(pct(prior[i], 1) for i in range(4)), pct(row['correct_given_legal']),
                          pct(row['letter_only']), with_ci(row, 'residual'), f"{row['r2']:.3f}")) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:letter-fork}'
    yield r'\end{table}}'
    yield ''
    recovery = summary['nested_recovery']
    yield r'\newcommand{\LetterWalkerTable}{%'
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    yield (r'\caption{Goal rates from the matched dead ends (percent) for the saved continuations and two '
           r"simulated walkers. The edge-count walker samples each action from the policy's own "
           r'action frequencies for the current number of edges and sees no labels or history. The labelled '
           r'walker uses the same STOP and off-menu rates but chooses backward or forward at the '
           r"policy's own rate for that number of edges, then a letter within that direction. "
           rf'Walkers run {WALKER_REPS} times per layout and history. The STOP share is the Shapley share of '
           r"the walker's gain over the start that comes from changing STOP rates alone, with a "
           r'95\% layout-bootstrap interval.}')
    yield r'\begin{tabular}{lrrrrrrr}'
    yield r'\toprule'
    yield (r' & \multicolumn{3}{c}{History $I$ (inner sibling is goal)} & '
           r'\multicolumn{3}{c}{History $O$ (outer leaf is goal)} & \\'
           r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}')
    yield r'Policy & Saved & Edge-count & Labelled & Saved & Edge-count & Labelled & \shortstack{STOP share\\95\% interval} \\'
    yield r'\midrule'
    for policy, row in recovery.items():
        cells = [display(policy)]
        for history in HISTORIES:
            cells += [pct(row[source]['by_history'][history]['goal'])
                      for source in ('saved', 'blind_walker', 'labelled_walker')]
        if 'attribution' in row:
            a = row['attribution']
            lo, hi = a['stop_share_interval_95']
            cells.append(f"{100 * a['stop_share']:.0f}\\% [{100 * lo:.0f}, {100 * hi:.0f}]")
        else:
            cells.append('--')
        yield ' & '.join(cells) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:letter-walker}'
    yield r'\end{table}}'
    yield ''
    sft = summary['sft_targets']
    yield r'\newcommand{\LetterSFTTable}{%'
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    yield (r"\caption{Targets in the retracing start's supervised pool by number of edges at the "
           r"current node, and the start's per-step STOP rate in the nested replays. The 6-edge "
           r'inner fork never appears in supervised training. Letter shares are among non-STOP targets; '
           r'wherever a move uses a pair of parallel edges, the target is the earlier of its two letters.}')
    yield r'\begin{tabular}{rrrrl}'
    yield r'\toprule'
    yield r'Edges & Targets & STOP share & Start STOP rate (nested) & Non-STOP target letters \\'
    yield r'\midrule'
    for size in ('1', '2', '4', '5', '6'):
        row = sft['by_menu_size'].get(size)
        rate = summary['nested_recovery']['starting']['stop_rate_by_menu_size'][size]
        if row is None:
            yield rf'{size} & 0 & -- & {pct(rate, 1)}\% & -- \\'
            continue
        mix = Counter()
        for kind in ('forward', 'backward'):
            for code, share in sft['letter_distribution'].get(f'{kind}_{size}', {}).items():
                mix[code] += share * row[kind]
        moves = row['forward'] + row['backward']
        letters = ', '.join(f'{c} {100 * n / moves:.0f}\\%' for c, n in sorted(mix.items()))
        yield rf"{size} & {row['targets']:,} & {pct(row['stop_share'], 1)}\% & {pct(rate, 1)}\% & {letters} \\"
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:letter-sft}'
    yield r'\end{table}}'


def run(output, tex):
    INPUTS.clear()
    manifest = load(NESTED / 'manifest.json')
    direction = {name: direction_block(path) for name, path in direction_blocks()}
    seeds = (42, 43, 44)
    audit_pairs = {'masked_vs_starting': [f'masked_{s}_vs_starting' for s in seeds],
                   'standard_vs_starting': [f'standard_{s}_vs_starting' for s in seeds],
                   'masked_vs_standard': [f'masked_{s}_vs_standard_{s}' for s in seeds]}
    direction_means = {cohort: {name: mean_contrasts(direction[cohort], pairs) for name, pairs in audit_pairs.items()}
                       for cohort in ('audit_retrace', 'audit_prompt')}
    for prefix, names in (('reward', [f'reward_{s}' for s in (72, 73, 74)]),
                          ('schedule_a', ['schedule_a_82', 'schedule_a_83']),
                          ('schedule_b', ['schedule_b_82', 'schedule_b_83']),
                          ('schedule', ['schedule_a_82', 'schedule_a_83', 'schedule_b_82', 'schedule_b_83'])):
        merged = {'contrasts': {name: direction[name]['contrasts']['tied_failures_vs_masked'] for name in names}}
        direction_means[prefix] = {'tied_failures_vs_masked': mean_contrasts(merged, names)}
        merged = {'contrasts': {name: direction[name]['contrasts']['tied_failures_vs_starting'] for name in names}}
        direction_means[prefix]['tied_failures_vs_starting'] = mean_contrasts(merged, names)
    checks = cross_check_direction(direction)
    recovery = nested_recovery(manifest)
    summary = dict(
        description=__doc__.strip().split('\n\n')[0],
        settings=dict(bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS, walker_seed=WALKER_SEED,
                      walker_reps_per_layout_and_history=WALKER_REPS, bootstrap_unit='layout'),
        direction=direction,
        direction_seed_means=direction_means,
        archived_cross_checks=checks,
        layout_model=layout_model(),
        nested_fork=nested_fork(manifest),
        nested_recovery=recovery,
        nested_recovery_overview=recovery_overview(recovery),
        neutral_prompt=neutral_prompt(),
        sft_targets=sft_targets(manifest, recovery),
        readiness_gate=readiness(),
        tabular_control=tabular(),
    )
    summary['inputs_sha256'] = {str(path): digest(path) for path in sorted(set(INPUTS))}
    summary['source_sha256'] = {name: digest(Path(name)) for name in (
        'graph_letter_baseline.py', 'graph_env.py', 'graph_nested.py', 'graph_confirm.py')}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'summary.json', summary)
    tex.write_text('\n'.join(tables(summary)) + '\n')
    print(output / 'summary.json')
    print(tex)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=Path('runs/letter-baseline'))
    parser.add_argument('--tex', type=Path, default=Path('paper/letter-baseline-tables.tex'))
    args = parser.parse_args()
    run(args.output, args.tex)
