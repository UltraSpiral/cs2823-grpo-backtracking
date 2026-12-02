"""Supervised starting model for the tree task, gated by a menu-shuffle score on trees.

Pool (the `canonical` recipe of backtracking.debiased, on trees). For each graph: the forward path
from the start to the goal leaf (weight 2), the walk back from the goal leaf to the root, STOP at the
root after that return, and for every STOP_STRIDE-th graph of each depth a forward path that halts
one node above a non-goal leaf and STOPs there. No example shows a dead leaf, a backward move after
DEAD, or a second descent after a return: those are left for GRPO to find.

At each check step, at temperature 1.0 and for each depth in TEST_DEPTHS:
  free search on fixed held-out trees with fixed uniform draws (free_search / free_summary);
  exact action probabilities at the reference searcher's forced states (forced_probabilities);
and the menu-shuffle score lambda (shuffle_lambda) on forward and post-GOAL return states.

Selection: the first check step with lambda on return states >= 0.7, valid-action rate >= 0.85 at
every training depth, and depth-1 free success >= 0.25. Its checkpoint and the final one are saved.

python -m backtracking.tree_start run --seed 42 --output DIR [options]     (GPU)
python -m backtracking.tree_start --self-test                              (CPU, no torch or numpy)
"""
import argparse
import copy
import json
import sys
import time
from collections import Counter, defaultdict
from math import fsum, log
from pathlib import Path
from random import Random
from statistics import fmean

from backtracking import tree
from backtracking.env import ACTIONS, Episode, STOP
from backtracking.permutation import full_probabilities, legal_probabilities, menu, ORDERS, reorder, transfer

try:
    from backtracking.policy import Policy
except ImportError as error:  # the CPU self-tests run without torch; TreePolicy re-raises this
    Policy, UNAVAILABLE = object, error


NEUTRAL = 'Find the hidden goal leaf. Choose exactly one letter from the current menu. G means STOP.'


PROMPTS = ('neutral', 'instructed')


BASE = Path('lab-storage/models/Qwen2.5-0.5B')


STEPS = 1920


CHECK_AT = (160, 320, 640, 960, 1280, 1600, 1920)


SFT_GRAPHS = 96


BATCH_SIZE = 4  # runs/debiased-start/manifest.json, sft.batch_size


FORWARD_WEIGHT = 2


STOP_STRIDE = 8


TEST_DEPTHS = (1, 2, 3)


FREE_START = 8_000_000


FORCED_START = 8_500_000


SHUFFLE_START = 9_200_000


EVAL_GRAPHS = 64


EVAL_REPLICATES = 4


FORCED_SEEDS = 128


SHUFFLE_GRAPHS = 128


EVAL_DRAW_SEED = 75_000


BOOTSTRAP_SEED = 1_202_001


BOOTSTRAP_DRAWS = 2000


GATE_LAMBDA = 0.70


GATE_VALID = 0.85


GATE_SUCCESS = 0.25


MASSES = ('backward', 'forward_open', 'forward_exhausted', 'stop', 'off_menu')


def system(name):
    if name == 'neutral':
        return NEUTRAL
    assert name == 'instructed'
    from backtracking.policy import SYSTEM

    return SYSTEM


def messages(episode, text):
    """The chat for the next action: system text, then every observation and letter so far.

    The replay keeps the episode's stop_at_goal, so a trace that walks through the goal replays.
    There is no 'Start s, fork f.' prefix.
    """
    replica = Episode(episode.graph, episode.goal, episode.budget, stop_at_goal=episode.stop_at_goal)
    out = [dict(role='system', content=text)]
    for move in episode.trace:
        out.append(dict(role='user', content=replica.observation()))
        out.append(dict(role='assistant', content=move['action']))
        replica.step(move['action'])
    assert (replica.node, replica.done, replica.success) == (episode.node, episode.done, episode.success)
    out.append(dict(role='user', content=replica.observation()))
    return out


class TreePolicy(Policy):
    def __init__(self, checkpoint, prompt='neutral'):
        if Policy is object:
            raise UNAVAILABLE
        super().__init__(checkpoint)
        self.system = system(prompt)

    def prompt(self, episode):
        return self.tokenizer.apply_chat_template(messages(episode, self.system), tokenize=False,
                                                  add_generation_prompt=True)


def graph_seed_start(seed):
    return 1_000_000 + 100 * seed  # the seeds policy.fit_format asks make_examples for


def trace(prompt, episode, targets, kind):
    rows = []
    for target in targets:
        code = episode.toward(target)
        rows.append(row(prompt, episode, code, kind))
        episode.step(code)
    return rows


def row(prompt, episode, code, kind):
    return dict(prompt=prompt(episode), action=ACTIONS.index(code), kind=kind, depth=episode.graph.depth,
                node=episode.node, dead=bool(tree.dead_leaves(episode)),
                history=''.join(move['direction'][0] for move in episode.trace))


def examples(prompt, graph_seed, k, depth, early_stop):
    """debiased.examples('canonical') on a tree; `prompt` maps an episode to its prompt text."""
    episode = tree.task(graph_seed, k=k, depth=depth, stop_at_goal=False)
    graph = episode.graph
    path = graph.path(episode.goal)
    forward = trace(prompt, episode, path[1:], 'forward')
    assert episode.node == episode.goal and episode.success and not episode.backward
    backward = trace(prompt, episode, path[-2:0:-1], 'backward')
    assert episode.node == graph.fork and len(backward) == depth
    rows = forward * FORWARD_WEIGHT + backward + [row(prompt, episode, STOP, 'stop')]
    if early_stop:
        halted = tree.task(graph_seed, k=k, depth=depth)
        leaf = Random(f'tree-start-early:{graph_seed}').choice(
            [leaf for leaf in graph.leaves if leaf != halted.goal])
        rows += trace(prompt, halted, graph.path(leaf)[1:-1], 'forward')
        assert halted.node == graph.parent[leaf] and not halted.success and not halted.backward
        rows.append(row(prompt, halted, STOP, 'stop'))
    return rows


def pool(prompt, seed, k, depths, graphs):
    """Graph seed -> rows. Depths alternate by index; every STOP_STRIDE-th graph of a depth stops early."""
    start = graph_seed_start(seed)
    return {start + index: examples(prompt, start + index, k, depths[index % len(depths)],
                                    early_stop=index // len(depths) % STOP_STRIDE == 0)
            for index in range(graphs)}


def check_pool(rows, text):
    """No example shows DEAD, moves after a dead leaf, or moves forward after a backward move."""
    for r in rows:
        assert 'DEAD' not in r['prompt'].replace(text, ''), 'a pool prompt shows DEAD'
        assert not r['dead'] and 'bf' not in r['history'] and set(r['history']) <= set('fb'), r['history']
        assert r['kind'] != 'backward' or ACTIONS[r['action']] != STOP
    return dict(examples=len(rows), kinds=dict(Counter(r['kind'] for r in rows)),
                by_depth={str(depth): dict(Counter(r['kind'] for r in rows if r['depth'] == depth))
                          for depth in sorted({r['depth'] for r in rows})})


def expected_kinds(k, depths, graphs):
    """Row counts by kind implied by the recipe, for the pool check."""
    counts = Counter()
    for index in range(graphs):
        depth = depths[index % len(depths)]
        early = index // len(depths) % STOP_STRIDE == 0
        counts.update(forward=FORWARD_WEIGHT * (depth + 1) + early * depth, backward=depth, stop=1 + early)
    return dict(counts)


def action_logits(policy, episodes, batch=32):
    """Logits over the seven action tokens at each episode's next decision."""
    import torch

    rows = []
    with torch.no_grad():
        for start in range(0, len(episodes), batch):
            rows += policy.logits([policy.prompt(e) for e in episodes[start:start + batch]]).tolist()
    return rows


def free_summary(episodes):
    """Free-search outcomes of finished rollouts on one tree shape, with the no-backtracking ceiling.

    The *_after_dead shares are over rollouts that entered a dead leaf: `turn` is any later backward
    move, `stop` is ending on STOP. `retreats` counts tree.classify_retreat labels over every retreat.
    """
    graph = episodes[0].graph
    totals, labels = Counter(), Counter()
    for episode in episodes:
        assert (episode.graph.k, episode.graph.depth) == (graph.k, graph.depth) and episode.done
        dead = set(episode.graph.leaves) - {episode.goal}
        at_dead = next((i for i, move in enumerate(episode.trace)
                        if move['direction'] == 'forward' and move['target'] in dead), None)
        stopped = episode.trace[-1]['direction'] == 'stop'
        totals['rollouts'] += 1
        totals['success'] += episode.success
        totals['moves'] += len(episode.trace)
        totals['invalid'] += sum(move['direction'] == 'invalid' for move in episode.trace)
        totals['stopped'] += stopped
        totals['budget'] += not episode.success and not stopped
        totals['backward_any'] += episode.backward
        labels.update(retreat['label'] for retreat in tree.classify_retreat(episode))
        if at_dead is not None:
            totals['dead'] += 1
            totals['dead_turned'] += any(move['direction'] == 'backward' for move in episode.trace[at_dead + 1:])
            totals['dead_success'] += episode.success
            totals['dead_stopped'] += stopped
    n, dead = totals['rollouts'], max(totals['dead'], 1)
    return dict(success=totals['success'] / n, ceiling=1 / graph.k ** graph.depth,
                valid_rate=1 - totals['invalid'] / totals['moves'], stop_rate=totals['stopped'] / n,
                budget_rate=totals['budget'] / n, mean_length=totals['moves'] / n,
                backward_rate=totals['backward_any'] / n, dead_rate=totals['dead'] / n,
                turn_after_dead=totals['dead_turned'] / dead, success_after_dead=totals['dead_success'] / dead,
                stop_after_dead=totals['dead_stopped'] / dead,
                retreats={label: labels[label] for label in tree.LABELS}, counts=dict(totals))


def free_search(policy, k, depth, graphs=EVAL_GRAPHS, replicates=EVAL_REPLICATES):
    """Sampled search at temperature 1.0 on held-out trees; the uniform draws are the same at every call."""
    import torch

    from backtracking.policy import rollout

    budget = tree.turn_cap(k, depth)
    generator = torch.Generator().manual_seed(EVAL_DRAW_SEED + depth)
    seeds = range(FREE_START + 10_000 * depth, FREE_START + 10_000 * depth + graphs)
    finished = []
    for start in range(0, graphs, 8):
        episodes = [tree.task(seed, k=k, depth=depth) for seed in seeds[start:start + 8]
                    for _ in range(replicates)]
        draws = torch.rand((len(episodes), budget), generator=generator).to(policy.codes.device)
        rollout(policy, episodes, uniforms=draws)
        finished += episodes
    return dict(free_summary(finished), budget=budget)


def masses(episode, p):
    """Split a probability vector over ACTIONS by what each letter does in the current state."""
    dead, out = tree.dead_leaves(episode), dict.fromkeys(MASSES, 0.)
    for code, (_, direction, target) in episode.options().items():
        name = ('backward' if direction == 'backward' else
                'forward_exhausted' if tree.exhausted(episode, target, dead) else 'forward_open')
        out[name] += p[ACTIONS.index(code)]
    out['stop'] = p[ACTIONS.index(STOP)]
    out['off_menu'] = max(0., 1 - fsum(out.values()))
    return out


def forced_probabilities(policy, k, depth, seeds, score=action_logits):
    """Mean exact action probabilities at each forced state of the reference search (tree.FORCED).

    Per kind: mass on backward letters, on forward letters to open children, on forward letters to
    exhausted children, on STOP, and on letters outside the menu; `n` counts the seeds whose search
    reaches the state (the others are skipped). The turn is `backward` at dead_leaf, the climb is
    `backward` at exhausted_fork, the resume is `forward_open` at open_fork_after_return, where
    `backward` is an overshoot and `forward_exhausted` a repeat.
    """
    out = {}
    for kind in tree.FORCED:
        states = [state for seed in seeds
                  if (state := tree.forced_state(seed, kind, k=k, depth=depth)) is not None]
        rows = [masses(state, full_probabilities(dict(logits=logits)))
                for state, logits in zip(states, score(policy, states) if states else [], strict=True)]
        out[kind] = dict(n=len(rows), **{name: fmean(r[name] for r in rows) if rows else None
                                         for name in MASSES})
    return out


def forced_seeds(depth, count=FORCED_SEEDS):
    return range(FORCED_START + 10_000 * depth, FORCED_START + 10_000 * depth + count)


def evaluate(policy, k, depths, graphs=EVAL_GRAPHS, replicates=EVAL_REPLICATES, forced=FORCED_SEEDS):
    """Free search and forced-state probabilities per depth; depth 3 and deeper use half the graphs."""
    return {str(depth): dict(
        free=free_search(policy, k, depth, graphs if depth < 3 else max(graphs // 2, 1), replicates),
        forced=forced_probabilities(policy, k, depth, forced_seeds(depth, forced))) for depth in depths}


def shuffle_states(k, depth, seeds):
    """Decision states of the supervised walk: down to the goal, then back toward the root.

    forward_root and forward_interior: on the way down (correct class: any forward edge).
    return_interior: after GOAL, at nodes strictly between the leaf and the root (correct class: the
    backward edge). The start and the leaves have a single edge and are left out; the root after the
    return is a STOP state and is left out. A depth-1 tree has no interior node.
    """
    for seed in seeds:
        episode = tree.task(seed, k=k, depth=depth, stop_at_goal=False)
        path = episode.graph.path(episode.goal)
        for phase, targets in (('forward', path[1:]), ('return', path[-2:0:-1])):
            for target in targets:
                level = episode.graph.depth_of[episode.node]
                if 0 <= level < depth and (level or phase == 'forward'):
                    yield dict(layout=seed, key=[k, depth, seed, phase, len(episode.trace)],
                               correct='forward' if phase == 'forward' else 'backward',
                               phase=f"{phase}_{'interior' if level else 'root'}"), copy.deepcopy(episode)
                episode.step(episode.toward(target))


def shuffle_items(states):
    """Every (state, order): the state replayed on a copy of its tree with the edge list reordered.

    permutation.reorder moves the edges, which changes the edge ids in the text and so the letter of
    every move at every node of the history; permutation.transfer replays the same physical moves.
    `menu` maps each legal letter to [edge id in the original order, direction, destination].
    """
    for info, episode in states:
        for order in ORDERS:
            graph, position = reorder(episode.graph, order)
            moved = transfer(episode, graph, position)
            inverse = {new: old for old, new in position.items()}
            yield dict(order=order, menu=menu(moved, inverse), **info), moved


def shuffle_lambda(rows, level='edge', draws=BOOTSTRAP_DRAWS):
    """Menu-shuffle score: 1 = probability follows the edges, 0 = it stays with the letters.

    The class-level least squares of permutation.analyse, in plain Python. All probabilities are
    conditional on the legal letters. For a state, write p0 for the original order and p_r for a
    reordering r, L0(e) for the letter naming physical edge e originally and Lr(e) for the letter
    naming it after r. For a class c of edges (level 'edge': a single edge, which on a tree is also a
    single destination; level 'direction': all backward or all forward edges at the node):
        a = sum over e in c of p0[L0(e)]    what a content-follower would give c after r
        b = sum over e in c of p0[Lr(e)]    what a letter-follower would give c after r
        y = sum over e in c of p_r[Lr(e)]   what the model gives c after r
        lambda = sum (y - b) * (a - b) / sum (a - b) ** 2
    summed over states, the non-original orders, and classes (terms with a == b carry no weight).
    A pure content-follower has y = a and scores 1; a pure letter-follower has y = b and scores 0.
    The interval resamples layouts (graphs). `correct` is the mean probability of the correct
    direction class given a legal letter, under the original order and under the reorderings.
    """
    states = defaultdict(dict)
    for r in rows:
        states[json.dumps(r['key'])][r['order']] = r
    sums, correct, terms = defaultdict(lambda: [0., 0.]), defaultdict(list), 0
    for orders in states.values():
        base = orders['original']
        p0 = legal_probabilities(base)
        letter0 = {edge: code for code, (edge, _, _) in base['menu'].items()}
        group = {edge: edge if level == 'edge' else direction for edge, direction, _ in base['menu'].values()}
        for order, r in orders.items():
            p = legal_probabilities(r)
            letter = {edge: code for code, (edge, _, _) in r['menu'].items()}
            assert set(letter) == set(letter0) and set(p) == set(p0)
            correct['original' if order == 'original' else 'reordered'].append(
                fsum(p[code] for code, (_, direction, _) in r['menu'].items() if direction == r['correct']))
            if order == 'original':
                continue
            for name in set(group.values()):
                members = [edge for edge in group if group[edge] == name]
                a = fsum(p0[letter0[edge]] for edge in members)
                b = fsum(p0[letter[edge]] for edge in members)
                y = fsum(p[letter[edge]] for edge in members)
                if abs(a - b) > 1e-12:
                    sums[base['layout']][0] += (y - b) * (a - b)
                    sums[base['layout']][1] += (a - b) ** 2
                    terms += 1
    table = [sums[layout] for layout in sorted(sums)]
    den = fsum(d for _, d in table)
    out = dict(estimate=fsum(n for n, _ in table) / den if den else None, interval_95=None,
               states=len(states), layouts=len({r['layout'] for r in rows}), terms=terms,
               correct={name: fmean(values) for name, values in correct.items()})
    if den and draws:
        rng, boot = Random(BOOTSTRAP_SEED), []
        for _ in range(draws):
            picked = rng.choices(table, k=len(table))
            if total := fsum(d for _, d in picked):
                boot.append(fsum(n for n, _ in picked) / total)
        boot.sort()
        assert boot
        out['interval_95'] = [boot[int(.025 * (len(boot) - 1))], boot[round(.975 * (len(boot) - 1))]]
    return out


def shuffle_depths(depths):
    """Depths scored by the shuffle test: the training depths, with depth 1 (no interior node) read as 2."""
    return sorted({max(depth, 2) for depth in depths})


def shuffle_rows(policy, k, depths, graphs=SHUFFLE_GRAPHS, score=action_logits):
    items = [item for depth in depths for item in shuffle_items(shuffle_states(
        k, depth, range(SHUFFLE_START + 10_000 * depth, SHUFFLE_START + 10_000 * depth + graphs)))]
    logits = score(policy, [episode for _, episode in items])
    return [dict(info, logits=values) for (info, _), values in zip(items, logits, strict=True)]


def shuffle_scores(rows, draws=BOOTSTRAP_DRAWS):
    """Phase -> level -> shuffle_lambda, separately for return and forward states."""
    return {phase: {level: shuffle_lambda([r for r in rows if r['phase'] == phase], level, draws)
                    for level in ('edge', 'direction')}
            for phase in sorted({r['phase'] for r in rows})}


def gate(shuffle, depths_eval, depths):
    lam = shuffle.get('return_interior', {}).get('edge', {}).get('estimate')
    return dict(lambda_return=lam is not None and lam >= GATE_LAMBDA,
                valid_actions=all(depths_eval[str(depth)]['free']['valid_rate'] >= GATE_VALID for depth in depths),
                depth1_success=depths_eval['1']['free']['success'] >= GATE_SUCCESS)


def run(args):
    import torch

    from backtracking.policy import fit_format, FORMAT_LR, save

    steps, check_at, graphs = (8, [4, 8], 8) if args.smoke else (args.steps, args.check_at, args.graphs)
    sizes = (dict(graphs=4, replicates=2, forced=8, shuffle=4) if args.smoke else
             dict(graphs=EVAL_GRAPHS, replicates=EVAL_REPLICATES, forced=FORCED_SEEDS, shuffle=SHUFFLE_GRAPHS))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(
        vars(args) | dict(steps=steps, check_at=check_at, graphs=graphs, eval_sizes=sizes,
                          learning_rate=FORMAT_LR, forward_weight=FORWARD_WEIGHT, early_stop_every=STOP_STRIDE,
                          test_depths=TEST_DEPTHS, shuffle_depths=shuffle_depths(args.depths),
                          gate=dict(lambda_return=GATE_LAMBDA, valid_rate=GATE_VALID, depth1_success=GATE_SUCCESS),
                          torch_version=torch.__version__, gpu=torch.cuda.get_device_name()),
        default=str, indent=2) + '\n')

    def emit(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        print(line[:600], flush=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    policy = TreePolicy(args.base, args.prompt)
    per_graph = pool(policy.prompt, args.seed, args.k, args.depths, graphs)
    rows = [r for group in per_graph.values() for r in group]
    counts = check_pool(rows, policy.system)
    assert counts['kinds'] == expected_kinds(args.k, args.depths, graphs)
    emit('pool', **counts)
    requested, results, saved = [], [], {}
    started = time.monotonic()

    def make_examples(model, graph_seed):
        requested.append(graph_seed)
        return [(r['prompt'], r['action']) for r in per_graph[graph_seed]]

    def keep(step):
        if step not in saved:
            path = args.output / f'step-{step}' / 'checkpoint'
            save(policy, path)
            saved[step] = str(path)

    def at_step(step):
        if step not in check_at:
            return False
        with torch.no_grad():
            depths_eval = evaluate(policy, args.k, TEST_DEPTHS, sizes['graphs'], sizes['replicates'], sizes['forced'])
            shuffle = shuffle_scores(shuffle_rows(policy, args.k, shuffle_depths(args.depths), sizes['shuffle']))
        checks = gate(shuffle, depths_eval, args.depths)
        passed = all(checks.values())
        selected = passed and not any(r['passed'] for r in results)
        results.append(dict(step=step, seconds=round(time.monotonic() - started), depths=depths_eval,
                            shuffle=shuffle, checks=checks, passed=passed, selected=selected))
        emit('check', **results[-1])
        print(f'step {step}: lambda ' + ', '.join(
            f'{phase} {levels["edge"]["estimate"]:.3f}' for phase, levels in shuffle.items()
            if levels['edge']['estimate'] is not None) + '; ' + '; '.join(
            f'depth {depth} success {d["free"]["success"]:.3f} (ceiling {d["free"]["ceiling"]:.3f}) '
            f'valid {d["free"]["valid_rate"]:.3f} stop {d["free"]["stop_rate"]:.3f} '
            f'backward {d["free"]["backward_rate"]:.3f}' for depth, d in depths_eval.items())
            + f'; checks {checks}; selected {selected}', flush=True)
        if selected:
            keep(step)
        return selected and args.stop_after_selected

    fit_format(policy, args.seed, steps, args.batch_size, make_examples=make_examples, graph_count=graphs,
               stop_after_step=at_step)
    assert requested == list(per_graph)
    passing = [r['step'] for r in results if r['passed']]
    stopped = bool(passing) and args.stop_after_selected
    final = passing[0] if stopped else steps
    keep(final)
    summary = dict(selected_step=passing[0] if passing else None, passing_steps=passing, final_step=final,
                   stopped_after_selected=stopped, checkpoints=saved, pool=counts, checks=results,
                   seconds=round(time.monotonic() - started))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    emit('summary', **{name: value for name, value in summary.items() if name != 'checks'})
    (args.output / 'PASSED').touch()


def stub_prompt(text):
    return lambda episode: '\n'.join(message['content'] for message in messages(episode, text))


def stub_logits(p):
    return [log(max(value, 1e-13)) for value in p]


def content_score(policy, episodes):
    """Stub that reads the menu: each move's logit depends on its direction and destination only."""
    return [[{code: 4 * Random(f'{direction}:{target}').random()
              for code, (_, direction, target) in e.options().items()}.get(code, -5.) for code in ACTIONS]
            for e in episodes]


def letter_score(policy, episodes):
    """Stub that ignores the menu: fixed logits per letter."""
    return [[3., 2., 1., .5, .2, .1, -1.] for _ in episodes]


def searcher_score(policy, episodes):
    """Stub with 0.9 spread over the reference searcher's correct letters and 0.1 on STOP."""
    out = []
    for e in episodes:
        right = tree.correct_actions(e)
        out.append(stub_logits([.9 / len(right) if code in right else .1 if code == STOP else 0.
                                for code in ACTIONS]))
    return out


def teacher_score(policy, episodes):
    """Stub that follows the supervised walk: 0.9 on backward letters once it has turned, else on forward."""
    out = []
    for e in episodes:
        want = 'backward' if e.backward else 'forward'
        right = [code for code, move in e.options().items() if move[1] == want]
        out.append(stub_logits([.9 / len(right) if code in right else .1 if code == STOP else 0.
                                for code in ACTIONS]))
    return out


def close(a, b, tolerance=1e-9):
    return abs(a - b) < tolerance


def self_test():
    # Prompt replay.
    for seed in range(40):
        episode = tree.task(seed, k=2 + seed % 2, depth=1 + seed % 3, stop_at_goal=False)
        path = episode.graph.path(episode.goal)
        first = episode.observation()
        tree.walk(episode, *path[1:], *path[-2:0:-1])
        chat = messages(episode, NEUTRAL)
        users = [m['content'] for m in chat if m['role'] == 'user']
        assert chat[0] == dict(role='system', content=NEUTRAL) and users[0] == first
        assert not first.startswith('Start') and users[-1] == episode.observation()
        assert [m['content'] for m in chat if m['role'] == 'assistant'] == [m['action'] for m in episode.trace]
        assert len(users) == len(episode.trace) + 1 and sum('GOAL' in u for u in users) == 1
        assert all(tree.OBSERVATION.fullmatch(u) for u in users) and not any('DEAD' in u for u in users)
    print('prompt replay   40 walks through the goal and back replay with stop_at_goal kept; no Start prefix')

    # Pool.
    for k, depths, graphs in ((2, (1, 2), 96), (2, (1,), 16), (3, (1, 2, 3), 48)):
        for text in (NEUTRAL, 'When you see DEAD, go back. G means STOP.'):
            per_graph = pool(stub_prompt(text), 42, k, depths, graphs)
            rows = [r for group in per_graph.values() for r in group]
            counts = check_pool(rows, text)
            assert counts['kinds'] == expected_kinds(k, depths, graphs)
            assert list(per_graph) == [graph_seed_start(42) + index for index in range(graphs)]
            share = graphs // len(depths)
            early = len(range(0, share, STOP_STRIDE))
            for depth in depths:
                assert counts['by_depth'][str(depth)] == dict(
                    forward=FORWARD_WEIGHT * (depth + 1) * share + depth * early, backward=depth * share,
                    stop=share + early), counts
            for r in rows:
                assert ACTIONS[r['action']] == STOP if r['kind'] == 'stop' else r['action'] < k + 1
                if r['kind'] == 'backward':
                    assert 'GOAL' in r['prompt'] and r['history'].count('f') == r['depth'] + 1
                if r['kind'] == 'stop':
                    assert r['history'] in ('f' * (r['depth'] + 1) + 'b' * r['depth'], 'f' * r['depth'])
                    assert ('GOAL' in r['prompt']) == ('b' in r['history'] or r['depth'] == 0)
        if (k, depths) == (2, (1, 2)):
            print('pool            ', counts)
    dead = tree.forced_state(next(s for s in range(99) if tree.forced_state(s, 'dead_leaf')), 'dead_leaf')
    planted = row(stub_prompt(NEUTRAL), dead, STOP, 'stop')
    for bad in (planted, dict(planted, prompt='', dead=False, history='ffbf'), dict(planted, prompt='', dead=True)):
        try:
            check_pool([bad], NEUTRAL)
        except AssertionError:
            continue
        raise AssertionError('bad pool row accepted')
    print('pool check       rejects a DEAD prompt, a dead-leaf history, and a descent after a return')

    # Menu-shuffle states and estimator.
    assert shuffle_depths((1, 2)) == [2] and shuffle_depths((1,)) == [2] and shuffle_depths((2, 3)) == [2, 3]
    assert [info['phase'] for info, _ in shuffle_states(2, 1, range(5))] == ['forward_root'] * 5
    for k in (2, 3):
        states = [s for depth in (2, 3) for s in shuffle_states(k, depth, range(100 * depth, 100 * depth + 32))]
        phases = Counter(info['phase'] for info, _ in states)
        assert phases == dict(forward_root=64, forward_interior=32 * 3, return_interior=32 * 3)
        moved_letters = 0
        for info, episode in states:
            assert len(episode.options()) == k + 1 and not episode.done
            assert ('GOAL' in stub_prompt(NEUTRAL)(episode)) == (info['phase'] == 'return_interior')
            assert episode.backward == (info['phase'] == 'return_interior')
        items = list(shuffle_items(states))
        assert len(items) == len(ORDERS) * len(states)
        for index, (info, moved) in enumerate(items):
            base, original = items[index - index % len(ORDERS)]
            assert base['order'] == 'original' and info['key'] == base['key']
            assert original.observation() == states[index // len(ORDERS)][1].observation()
            semantic = lambda item: {(direction, target) for _, direction, target in item['menu'].values()}
            assert semantic(info) == semantic(base) and list(info['menu']) == list(base['menu'])
            assert [m['target'] for m in moved.trace] == [m['target'] for m in original.trace]
            assert {code: edge[0] for code, edge in base['menu'].items()} == {
                code: edge for code, (edge, _, _) in original.options().items()}
            moved_letters += info['phase'] == 'return_interior' and (
                [d for _, d, _ in info['menu'].values()] != [d for _, d, _ in base['menu'].values()])
        assert moved_letters > 32
        rows = lambda score: [dict(info, logits=values) for (info, _), values in zip(
            items, score(None, [episode for _, episode in items]), strict=True)]
        mixed = lambda policy, episodes: [
            (content_score if e.graph.seed % 2 else letter_score)(policy, [e])[0] for e in episodes]
        table = {}
        for name, score, expected in (('content', content_score, 1.), ('letter', letter_score, 0.),
                                      ('teacher', teacher_score, 1.), ('mixed', mixed, None)):
            scores = shuffle_scores(rows(score), draws=200)
            assert set(scores) == {'forward_root', 'forward_interior', 'return_interior'}
            for phase, levels in scores.items():
                for level, result in levels.items():
                    value = result['estimate']
                    if expected is None:
                        assert .05 < value < .95 and result['interval_95'][0] <= value <= result['interval_95'][1]
                    else:
                        assert close(value, expected), (name, phase, level, value)
                        assert all(close(bound, expected) for bound in result['interval_95'])
                    assert result['terms'] > 0 and result['layouts'] == 64
                    table[name, phase, level] = value
            if name == 'teacher':
                assert all(close(levels['edge']['correct'][o], 1.) for levels in scores.values()
                           for o in ('original', 'reordered'))
        if k == 2:
            for name in ('content', 'letter', 'teacher', 'mixed'):
                print(f'lambda {name:9s}', ', '.join(
                    f'{phase} {table[name, phase, "edge"]:.3f}/{table[name, phase, "direction"]:.3f}'
                    for phase in ('return_interior', 'forward_interior', 'forward_root')), '(edge/direction)')
        try:
            import numpy  # noqa: F401
        except ModuleNotFoundError:
            reference = 'numpy missing, comparison with permutation.analyse skipped'
        else:
            from backtracking.permutation import analyse

            noisy = lambda policy, episodes: [[Random(f'{e.observation()}:{i}').gauss(0, 2)
                                               for i in range(len(ACTIONS))] for e in episodes]
            for score in (mixed, noisy):
                scored = rows(score)
                for phase in ('return_interior', 'forward_interior'):
                    part = [r for r in scored if r['phase'] == phase]
                    theirs = analyse([dict(r, correct=None) for r in part], draws=10)['lambda']
                    mine = shuffle_lambda(part, 'edge', draws=0)['estimate']
                    assert close(mine, theirs['edge']['estimate']) and close(mine, theirs['class']['estimate'])
            reference = 'equals permutation.analyse at the edge and class levels'
    print('lambda reference', reference)

    # Free-search aggregation.
    print('free search aggregation (400 graphs x 4): depth-first stub, forward-only stub against the ceiling')
    for k, depth in ((2, 1), (2, 2), (2, 3), (3, 2)):
        rng = Random(k * 10 + depth)
        found = [tree.search(tree.task(seed, k=k, depth=depth), rng) for seed in range(400) for _ in range(4)]
        blind = [tree.forward_only(tree.task(seed, k=k, depth=depth), rng) for seed in range(400) for _ in range(4)]
        a, b = free_summary(found), free_summary(blind)
        assert a['success'] == 1 and a['valid_rate'] == 1 and a['stop_rate'] == 0 == a['budget_rate']
        assert a['turn_after_dead'] == a['success_after_dead'] == 1 and a['stop_after_dead'] == 0
        assert close(a['dead_rate'], a['backward_rate']) and abs(a['dead_rate'] - (1 - 1 / k ** depth)) < .06
        assert a['retreats']['perfect'] == sum(a['retreats'].values()) >= a['counts']['dead']
        assert abs(a['mean_length'] - tree.expected_dfs_actions(k, depth)) < .5
        assert tree.within([e.success for e in blind], 1 / k ** depth) and b['ceiling'] == 1 / k ** depth
        assert b['backward_rate'] == 0 and not sum(b['retreats'].values()) and b['valid_rate'] == 1
        assert close(b['stop_rate'], 1 - b['success']) and close(b['dead_rate'], b['stop_rate'])
        assert b['stop_after_dead'] == 1 and b['turn_after_dead'] == 0 == b['success_after_dead']
        assert close(b['mean_length'], depth + 1 + b['stop_rate'])
        walkers = [tree.random_walk(tree.task(seed, k=k, depth=depth), rng) for seed in range(200)]
        c = free_summary(walkers)
        assert close(c['success'] + c['stop_rate'] + c['budget_rate'], 1) and 0 < c['valid_rate'] < 1
        assert close(c['valid_rate'], 1 - sum(e.record()['invalid_attempts'] for e in walkers)
                     / sum(len(e.trace) for e in walkers))
        print(f'  k={k} depth={depth}: depth-first {a["success"]:.3f} (length {a["mean_length"]:.2f}), '
              f'forward-only {b["success"]:.4f}, ceiling {b["ceiling"]:.4f}')

    # Forced-state probabilities.
    uniform = lambda policy, episodes: [[0.] * len(ACTIONS) for _ in episodes]
    for k, depth in ((2, 1), (2, 2), (2, 3), (3, 2)):
        seeds = forced_seeds(depth, 200)
        right = forced_probabilities(None, k, depth, seeds, searcher_score)
        flat = forced_probabilities(None, k, depth, seeds, uniform)
        for kind in tree.FORCED:
            n = sum(tree.forced_state(seed, kind, k=k, depth=depth) is not None for seed in seeds)
            assert right[kind]['n'] == flat[kind]['n'] == n
            if not n:
                assert kind == 'exhausted_fork' and depth == 1 and right[kind]['backward'] is None
                continue
            good = 'forward_open' if kind == 'open_fork_after_return' else 'backward'
            assert all(close(right[kind][name], .9 if name == good else .1 if name == 'stop' else 0., 1e-6)
                       for name in MASSES), right[kind]
            assert close(flat[kind]['backward'], 1 / 7) and close(flat[kind]['stop'], 1 / 7)
            assert close(sum(flat[kind][name] for name in MASSES), 1)
            menu_size = 1 if kind == 'dead_leaf' else k + 1
            assert close(flat[kind]['off_menu'], (6 - menu_size) / 7)
            if kind == 'dead_leaf':
                assert flat[kind]['forward_open'] == flat[kind]['forward_exhausted'] == 0
            elif kind == 'exhausted_fork':
                assert flat[kind]['forward_open'] == 0 and close(flat[kind]['forward_exhausted'], k / 7)
            else:
                assert flat[kind]['forward_open'] >= 1 / 7 - 1e-9 and flat[kind]['forward_exhausted'] >= 1 / 7 - 1e-9
    print('forced states    searcher stub: 0.9 on the correct class at every kind; uniform stub: 1/7 per letter')

    # Selection rule.
    free = lambda valid, success: dict(free=dict(valid_rate=valid, success=success))
    lam = lambda value: dict(return_interior=dict(edge=dict(estimate=value)))
    good = {'1': free(.9, .3), '2': free(.86, 0.), '3': free(.2, 0.)}
    assert all(gate(lam(.7), good, (1, 2)).values()) and not gate(lam(.69), good, (1, 2))['lambda_return']
    assert not gate(lam(None), good, (1, 2))['lambda_return'] and not gate({}, good, (1, 2))['lambda_return']
    assert not gate(lam(.9), good, (1, 2, 3))['valid_actions']
    assert not gate(lam(.9), good | {'1': free(.9, .24)}, (1, 2))['depth1_success']
    print('selection rule   lambda >= 0.7, valid >= 0.85 at training depths, depth-1 success >= 0.25')
    print('PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if '--self-test' in sys.argv[1:]:
        self_test()
        sys.exit()
    numbers = lambda text: [int(part) for part in text.split(',')]
    commands = parser.add_subparsers(dest='command', required=True)
    trained = commands.add_parser('run')
    trained.add_argument('--seed', type=int, default=42)
    trained.add_argument('--output', type=Path, required=True)
    trained.add_argument('--k', type=int, default=2)
    trained.add_argument('--depths', type=numbers, default=[1, 2])
    trained.add_argument('--steps', type=int, default=STEPS)
    trained.add_argument('--check-at', type=numbers, default=list(CHECK_AT))
    trained.add_argument('--graphs', type=int, default=SFT_GRAPHS)
    trained.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    trained.add_argument('--prompt', choices=PROMPTS, default='neutral')
    trained.add_argument('--base', type=Path, default=BASE)
    trained.add_argument('--stop-after-selected', action='store_true')
    trained.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
