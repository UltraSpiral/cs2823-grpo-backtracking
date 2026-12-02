"""Hidden multi-fork tree search: seeded k-ary trees, episodes, a reference searcher, and
search-state analysis. Pure standard library; ``python -m backtracking.tree`` runs the self-test.

Layout. A start node, one edge to the root fork, then a full k-ary tree with ``depth`` levels
below the root. One edge per parent and child, source = parent, so a move to a child is
'forward' and a move to the parent is 'backward'. The edge list is shuffled per graph and menu
letters index the incident edges in edge-list order, exactly as in ``env.Episode``.

Names. Nodes are distinct two-digit integers (10..99) whenever the graph has at most 90 nodes,
which keeps the prompts tokenizer-compatible with the single-fork task. A larger graph (only
k=3, depth=4 with 122 nodes among the shapes in use; also k=4, depth>=4 and k=5, depth>=3)
draws three-digit names (100..999) instead.

Knowledge. Everything below ``TreeEpisode`` reads only the graph and the trace. The one place
the goal is consulted is ``dead_leaves``, and only for leaves the trace has already entered,
whose GOAL or DEAD status the observation has already shown.

Vocabulary. A child is *tried* once the trace has entered it. A node is *exhausted* when it is
a visited dead leaf, or an internal node whose children are all exhausted. A child is *open*
when it is not exhausted. In a non-repeating depth-first search the open children of the
current node are exactly its untried children; the helpers use 'open', which also gives a
defined answer after a search that left a branch half explored.

Costs of the reference search, with E = k + k^2 + ... + k^depth tree edges below the root:
    expected actions = 1 + E             (each edge off the goal path is walked twice with
                                          probability 1/2; the depth + 1 edges on it once)
    worst case       = 1 + 2 * E - depth (every other leaf first)
    turn cap         = worst case + 4
"""
import argparse
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from statistics import fmean, stdev

from backtracking.env import ACTIONS, STOP, Episode, advantages, select_update_terms
from backtracking.env import task as fork_task


SLACK = 4


KINDS = ('start', 'open_fork', 'exhausted_fork', 'dead_leaf', 'goal')


FORCED = ('dead_leaf', 'exhausted_fork', 'open_fork_after_return')


LABELS = ('perfect', 'short', 'overshoot', 'wrong_resume')


@dataclass
class TreeGraph:
    seed: int
    k: int = 2
    depth: int = 2

    def __post_init__(self):
        if not 1 <= self.k <= len(ACTIONS) - 2 or self.depth < 1:
            raise ValueError('Need 1 <= k <= 5 and depth >= 1')
        layout = random.Random(self.seed)
        parent, level = {1: 0}, [1]
        for _ in range(self.depth):
            below = []
            for node in level:
                for _ in range(self.k):
                    below.append(len(parent) + 1)
                    parent[below[-1]] = node
            level = below
        count = len(parent) + 1
        names = layout.sample(range(10, 100) if count <= 90 else range(100, 1000), count)
        edges = [(source, target) for target, source in parent.items()]
        layout.shuffle(edges)
        self.edges = [(names[source], names[target]) for source, target in edges]
        self.start, self.fork = names[:2]
        self.parent = {names[child]: names[source] for child, source in parent.items()}
        self.children = {name: [] for name in names}
        for child, source in self.parent.items():
            self.children[source].append(child)
        self.depth_of = {self.start: -1}
        for child, source in self.parent.items():
            self.depth_of[child] = self.depth_of[source] + 1
        self.leaves = [names[node] for node in level]
        self.paths = [self.path(leaf) for leaf in self.leaves]

    def path(self, node):
        """Nodes from the start to ``node``, both included."""
        nodes = [node]
        while nodes[-1] != self.start:
            nodes.append(self.parent[nodes[-1]])
        return nodes[::-1]


@dataclass
class TreeEpisode(Episode):
    """``env.Episode`` on a tree: same menu, observation, step and trace; reward cost is a field."""
    move_cost: float = field(default=.01, kw_only=True)

    @property
    def reward(self):
        return int(self.success) - self.move_cost * self.move_count

    def record(self):
        return dict(super().record(), move_cost=self.move_cost * self.move_count,
                    k=self.graph.k, depth=self.graph.depth)


def edge_count(k, depth):
    return sum(k ** level for level in range(1, depth + 1))


def expected_dfs_actions(k, depth):
    """Exact mean action count of the randomized depth-first search, first move included.

    Below a node with ``levels`` levels under it, a goal child in uniformly random position
    waits behind (k - 1) / 2 siblings on average, each costing one move in, a full sweep of
    2 * edge_count(k, levels - 1) moves, and one move out. The sum telescopes to
    1 + edge_count(k, depth); the self-test checks that, an enumeration, and a simulation.
    """
    total = Fraction(1)
    for levels in range(1, depth + 1):
        total += Fraction(k - 1, 2) * (2 + 2 * edge_count(k, levels - 1)) + 1
    return total


def worst_dfs_actions(k, depth):
    """Every other leaf is visited before the goal: all edges twice, the goal path once."""
    return 1 + 2 * edge_count(k, depth) - depth


def turn_cap(k, depth):
    """Default budget: ``worst_dfs_actions`` plus a slack of 4 attempts."""
    return worst_dfs_actions(k, depth) + SLACK


def task(seed, *, k=2, depth=2, budget=None, stop_at_goal=True, move_cost=.01):
    graph = TreeGraph(seed, k, depth)
    return TreeEpisode(graph, random.Random(seed ^ 0x5ACDA).choice(graph.leaves),
                       turn_cap(k, depth) if budget is None else budget,
                       stop_at_goal=stop_at_goal, move_cost=move_cost)


def dead_leaves(episode):
    """Leaves the trace has entered and the observation has shown as DEAD."""
    leaves = set(episode.graph.leaves)
    return {move['target'] for move in episode.trace
            if move['target'] in leaves and move['target'] != episode.goal}


def tried(episode):
    """Node -> set of its children the trace has entered."""
    entered = {}
    for move in episode.trace:
        if move['direction'] == 'forward':
            entered.setdefault(move['source'], set()).add(move['target'])
    return entered


def exhausted(episode, node, dead=None):
    dead = dead_leaves(episode) if dead is None else dead
    children = episode.graph.children[node]
    if not children:
        return node in dead
    return all(exhausted(episode, child, dead) for child in children)


def state_kind(episode):
    graph, node = episode.graph, episode.node
    if node == graph.start:
        return 'start'
    dead = dead_leaves(episode)
    if not graph.children[node]:
        return 'dead_leaf' if node in dead else 'goal'
    return 'exhausted_fork' if exhausted(episode, node, dead) else 'open_fork'


def correct_actions(episode):
    """Letters a non-repeating depth-first searcher could take now.

    Open children at the start and at an open fork, the backward letter at a dead leaf or an
    exhausted fork, STOP at the goal (reachable only with ``stop_at_goal=False``).
    """
    kind = state_kind(episode)
    if kind == 'goal':
        return {STOP}
    if kind in ('dead_leaf', 'exhausted_fork'):
        return {code for code, move in episode.options().items() if move[1] == 'backward'}
    dead = dead_leaves(episode)
    return {code for code, (_, direction, target) in episode.options().items()
            if direction == 'forward' and not exhausted(episode, target, dead)}


def return_target(episode, node=None):
    """Deepest node at or above ``node`` (default: current) that still has an open child.

    From a dead leaf or an exhausted fork this is the fork a retreat should stop at. None
    means the whole tree is exhausted, which cannot happen while the goal leaf exists.
    """
    graph, dead = episode.graph, dead_leaves(episode)
    node = episode.node if node is None else node
    while node != graph.start:
        if graph.children[node] and not exhausted(episode, node, dead):
            return node
        node = graph.parent[node]
    return None


def dfs_policy(episode, rng):
    """One action of the reference search: a uniformly random correct action.

    Reads the trace through the helpers above and never the unvisited goal.
    """
    return rng.choice(sorted(correct_actions(episode)))


def classify_retreat(episode):
    """Retreats in a trace: maximal runs of backward moves that begin at a dead leaf.

    Each entry has ``index`` (trace position of the first backward move), ``length``,
    ``start`` (the dead leaf), ``stop`` (node where the run ended), ``target`` (the return
    target seen from the dead leaf), ``next`` (direction of the move after the run, None when
    the trace ends there), ``resume_untried`` (that move entered a child never entered
    before), ``resume_open`` (it entered a child that is not exhausted) and ``label``:
        'short'         stopped below the target
        'overshoot'     went above the target
        'perfect'       stopped at the target, and the next move, if any, entered an open child
        'wrong_resume'  stopped at the target, then stopped, repeated an exhausted child,
                        or chose an off-menu letter
    An off-menu letter inside a retreat ends the run where it stands.
    """
    graph = episode.graph
    replica = TreeEpisode(graph, episode.goal, episode.budget, stop_at_goal=episode.stop_at_goal)
    retreats, run = [], None
    for index, move in enumerate([*episode.trace, None]):
        backward = move is not None and move['direction'] == 'backward'
        if run and not backward:
            target = move['target'] if move and move['direction'] == 'forward' else None
            height = graph.depth_of[replica.node] - graph.depth_of.get(run['target'], -1)
            run.update(
                stop=replica.node, next=move and move['direction'],
                resume_untried=(target is not None
                                and target not in tried(replica).get(replica.node, ())),
                resume_open=target is not None and not exhausted(replica, target))
            run['label'] = ('short' if height > 0 else 'overshoot' if height < 0 else
                            'perfect' if move is None or run['resume_open'] else 'wrong_resume')
            retreats.append(run)
            run = None
        if backward and run is None and state_kind(replica) == 'dead_leaf':
            run = dict(index=index, length=0, start=replica.node, target=return_target(replica))
        if run:
            run['length'] += 1
        if move is not None:
            replica.step(move['action'])
    return retreats


def forced_state(seed, kind, *, k=2, depth=2, budget=None, occurrence=0):
    """The task for ``seed`` driven by the reference searcher to a state of ``kind``.

    ``kind`` is 'dead_leaf', 'exhausted_fork' or 'open_fork_after_return' (the searcher has
    just retreated to the return target and must now choose an open child). ``occurrence``
    selects the n-th such state of the search, counted from 0. The search uses
    ``random.Random(seed ^ 0xDF5)``, so the result is a function of the arguments.

    Returns None when the search ends first. For ``occurrence=0`` and the default budget, over
    seeds, with L = k ** depth leaves:
        'dead_leaf'                None with probability 1 / L (the first leaf is the goal)
        'open_fork_after_return'   None with probability 1 / L (same event; the first such
                                   state is always one step above the first dead leaf)
        'exhausted_fork'           None with probability k / L (the goal sits under the first
                                   lowest fork entered); always None at depth 1
    """
    if kind not in FORCED:
        raise ValueError(f'Unknown kind {kind}')
    episode = task(seed, k=k, depth=depth, budget=budget)
    rng = random.Random(seed ^ 0xDF5)
    while not episode.done:
        here = state_kind(episode)
        if kind == 'open_fork_after_return':
            here = here == 'open_fork' and episode.trace[-1]['direction'] == 'backward' and kind
        if here == kind:
            if not occurrence:
                return episode
            occurrence -= 1
        episode.step(dfs_policy(episode, rng))
    return None


def search(episode, rng):
    while not episode.done:
        episode.step(dfs_policy(episode, rng))
    return episode


def forward_only(episode, rng):
    """The no-backtracking searcher: random forward letters, STOP when none is left."""
    while not episode.done:
        forward = [code for code, move in episode.options().items() if move[1] == 'forward']
        episode.step(rng.choice(forward) if forward else STOP)
    return episode


class Script:
    """Stands in for the generator so every sequence of random choices can be enumerated."""

    def __init__(self, picks):
        self.picks, self.sizes = picks, []

    def choice(self, items):
        position = len(self.sizes)
        self.sizes.append(len(items))
        return items[self.picks[position] if position < len(self.picks) else 0]


def enumerated_dfs_actions(k, depth):
    """Mean action count of ``dfs_policy`` over every goal and every sequence of its choices."""
    graph, total = TreeGraph(0, k, depth), Fraction(0)
    for goal in graph.leaves:
        pending, mass = [[]], Fraction(0)
        while pending:
            script = Script(pending.pop())
            episode = search(TreeEpisode(graph, goal, turn_cap(k, depth)), script)
            assert episode.success
            picks = script.picks + [0] * (len(script.sizes) - len(script.picks))
            for position in range(len(script.picks), len(picks)):
                pending.extend(picks[:position] + [other]
                               for other in range(1, script.sizes[position]))
            weight = Fraction(1)
            for size in script.sizes:
                weight /= size
            mass += weight
            total += weight * len(episode.trace)
        assert mass == 1
    return total / len(graph.leaves)


SHAPES = ((2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3))


OBSERVATION = re.compile(r'Node \d+, (GOAL|DEAD|OPEN), \d+ attempts left\. '
                         r'(?:[A-F]=edge \d+ (?:forward|backward) to \d+, )+G=STOP\.')


def observations(episode, factory):
    """Replay a trace the way ``Policy.prompt`` does and collect what the model would read."""
    replica = factory(episode.graph, episode.goal, episode.budget,
                      stop_at_goal=episode.stop_at_goal)
    seen = [replica.observation()]
    for move in episode.trace:
        replica.step(move['action'])
        seen.append(replica.observation())
    return seen, replica


def random_walk(episode, rng, letters=ACTIONS[:-1]):
    while not episode.done:
        episode.step(rng.choice(letters))
    return episode


def walk(episode, *targets):
    for target in targets:
        episode.step(STOP if target is STOP else episode.toward(target))
    return episode


def within(values, expected, sigmas=4):
    return abs(fmean(values) - expected) <= sigmas * stdev(values) / len(values) ** .5


def check_graphs():
    for k, depth in ((k, depth) for k in (2, 3) for depth in (1, 2, 3, 4)):
        for seed in range(50):
            graph = TreeGraph(seed, k, depth)
            nodes = {node for edge in graph.edges for node in edge}
            assert len(nodes) == 2 + edge_count(k, depth) == len(graph.children)
            assert len(graph.edges) == len(set(graph.edges)) == len(nodes) - 1
            assert len(graph.leaves) == len(set(graph.leaves)) == k ** depth
            assert all(10 <= node < 100 for node in nodes) == (len(nodes) <= 90)
            assert all(100 <= node < 1000 for node in nodes) == (len(nodes) > 90)
            assert graph.edges.count((graph.start, graph.fork)) == 1
            assert graph.parent[graph.fork] == graph.start and graph.start not in graph.parent
            assert {(source, child) for child, source in graph.parent.items()} == set(graph.edges)
            assert all(len(graph.children[node]) == (0 if node in graph.leaves else
                                                     1 if node == graph.start else k)
                       for node in nodes)
            assert graph.depth_of[graph.start] == -1 and graph.depth_of[graph.fork] == 0
            assert all(graph.depth_of[leaf] == depth for leaf in graph.leaves)
            assert [path[-1] for path in graph.paths] == graph.leaves
            assert all(path[:2] == [graph.start, graph.fork] and len(path) == depth + 2
                       and all((a, b) in graph.edges for a, b in zip(path, path[1:]))
                       for path in graph.paths)
    for k, depth in ((6, 1), (2, 0)):
        try:
            TreeGraph(0, k, depth)
        except ValueError:
            continue
        raise AssertionError('shape accepted')
    return '8 shapes x 50 seeds'


def check_determinism():
    different = 0
    for k, depth in SHAPES:
        for seed in range(200):
            a, b = (search(task(seed, k=k, depth=depth), random.Random(seed)) for _ in range(2))
            assert a.graph == b.graph and a.graph.edges == b.graph.edges and a.goal == b.goal
            assert a.trace == b.trace
            assert observations(a, TreeEpisode)[0] == observations(b, TreeEpisode)[0]
            other = task(seed + 1, k=k, depth=depth)
            assert other.graph.edges != a.graph.edges
            different += other.observation() != task(seed, k=k, depth=depth).observation()
    assert different == 200 * len(SHAPES)
    return '1200 seed pairs'


def check_goal_hiding():
    steps = 0
    for k, depth in SHAPES:
        for seed in range(300):
            rng = random.Random(seed)
            graph = TreeGraph(seed, k, depth)
            goals = rng.sample(graph.leaves, 2)
            a, b = (TreeEpisode(graph, goal, 3 * turn_cap(k, depth), stop_at_goal=bool(seed % 2))
                    for goal in goals)
            policy = rng.choice((None, dfs_policy))
            while not a.done:
                assert not b.done and a.observation() == b.observation()
                assert a.options() == b.options() and a.trace == b.trace
                if policy and state_kind(a) != 'goal':
                    code = policy(a, random.Random(steps))
                    assert code == policy(b, random.Random(steps))
                else:
                    code = rng.choice(ACTIONS if rng.random() < .1 else list(a.options()))
                a.step(code)
                b.step(code)
                steps += 1
                if a.node in goals:
                    assert a.observation() != b.observation()
                    assert ('GOAL' in a.observation()) != ('GOAL' in b.observation())
                    break
    return f'{steps} shared steps'


def check_menu():
    moves = 0
    for k, depth in SHAPES:
        for seed in range(100):
            episode = random_walk(task(seed, k=k, depth=depth, stop_at_goal=False),
                                  random.Random(seed), ACTIONS[:k + 1])
            graph = episode.graph
            replica = TreeEpisode(graph, episode.goal, episode.budget, stop_at_goal=False)
            for move in episode.trace:
                node, options = replica.node, replica.options()
                incident = [(index, edge) for index, edge in enumerate(graph.edges) if node in edge]
                assert list(options) == list(ACTIONS[:len(incident)])
                for (index, (source, target)), (edge, direction, other) in zip(
                        incident, options.values(), strict=True):
                    assert edge == index and other == (target if source == node else source)
                    assert direction == ('forward' if source == node else 'backward')
                    assert f'=edge {edge} {direction} to {other}' in replica.observation()
                assert sum(direction == 'backward' for _, direction, _ in options.values()) == (
                    node != graph.start)
                replica.step(move['action'])
                if move['action'] in options:
                    assert replica.node == options[move['action']][2] == move['target']
                    assert move['edge'] == options[move['action']][0]
                else:
                    assert replica.node == node and move['direction'] == 'invalid'
                moves += 1
            assert len(episode.trace) == episode.budget
    first = [task(seed, k=2, depth=1) for seed in range(4000)]
    first = [walk(episode, episode.graph.fork) for episode in first]
    assert within([episode.options()[min(correct_actions(episode))][2] == episode.goal
                   for episode in first], .5)
    return f'{moves} moves'


def check_reference():
    rows = []
    for k, depth in SHAPES:
        assert expected_dfs_actions(k, depth) == 1 + edge_count(k, depth)
        if (k, depth) != (3, 3):
            assert enumerated_dfs_actions(k, depth) == expected_dfs_actions(k, depth)
        counts, straight = [], []
        for seed in range(3000):
            episode = search(task(seed, k=k, depth=depth), random.Random(seed + 77))
            entered = [(move['source'], move['target']) for move in episode.trace
                       if move['direction'] == 'forward']
            assert episode.success and len(entered) == len(set(entered))
            assert all(move['direction'] in ('forward', 'backward') for move in episode.trace)
            assert len(episode.trace) <= turn_cap(k, depth) - SLACK
            counts.append(len(episode.trace))
            blind = forward_only(task(seed, k=k, depth=depth), random.Random(seed + 78))
            assert not blind.backward and len(blind.trace) == depth + 1 + (not blind.success)
            straight.append(blind.success)
        assert max(counts) == worst_dfs_actions(k, depth) and min(counts) == depth + 1
        assert within(counts, expected_dfs_actions(k, depth))
        assert within(straight, 1 / k ** depth)
        rows.append((k, depth, k ** depth, int(expected_dfs_actions(k, depth)), fmean(counts),
                     worst_dfs_actions(k, depth), turn_cap(k, depth), 1 / k ** depth,
                     fmean(straight)))
    return rows


def check_mask():
    groups = 0
    for k, depth in SHAPES:
        for seed in range(40):
            rng = random.Random(seed)
            episodes = [(search if index % 3 == 0 else forward_only)(
                task(1000 * seed + index, k=k, depth=depth), rng) for index in range(24)]
            retained, weights, status = advantages(episodes, True)
            assert retained == [i for i, episode in enumerate(episodes) if not episode.backward]
            assert all(move['direction'] != 'backward'
                       for index in retained for move in episodes[index].trace)
            dropped = [i for i in range(len(episodes)) if i not in retained]
            assert dropped and len(retained) + len(dropped) == len(episodes)
            if len({episodes[i].success for i in retained}) < 2:
                assert status == 'flat'
                continue
            assert status == 'active' and len(weights) == len(retained)
            everyone = advantages(episodes, False)
            assert everyone[0] == list(range(len(episodes)))
            for index in dropped:
                episodes[index].move_cost = 5.
                episodes[index].success = not episodes[index].success
            assert advantages(episodes, True) == (retained, weights, status)
            assert advantages(episodes, False) != everyone
            terms, _ = select_update_terms(episodes, retained, weights, 'success')
            assert terms == [i for i in retained if episodes[i].success]
            groups += 1
    return f'{groups} active groups'


def check_analysis():
    retreats = states = 0
    for k, depth in SHAPES:
        for seed in range(300):
            episode, rng = task(seed, k=k, depth=depth), random.Random(seed + 5)
            graph = episode.graph
            left = {node: set(children) for node, children in graph.children.items()}
            while not episode.done:
                node = episode.node
                kind = ('start' if node == graph.start else 'dead_leaf' if not graph.children[node]
                        else 'open_fork' if left[node] else 'exhausted_fork')
                assert state_kind(episode) == kind
                assert ('DEAD' in episode.observation()) == (kind == 'dead_leaf')
                above = next(step for step in graph.path(node)[::-1] if left[step])
                assert return_target(episode) == (None if kind == 'start' else above)
                assert (above == node) == (kind in ('start', 'open_fork'))
                assert exhausted(episode, node) == (kind in ('dead_leaf', 'exhausted_fork'))
                assert tried(episode) == {step: set(graph.children[step]) - rest
                                          for step, rest in left.items()
                                          if set(graph.children[step]) - rest}
                options = episode.options()
                expected = ({code for code, move in options.items() if move[2] in left[node]}
                            if left[node] else {episode.toward(graph.parent[node])})
                assert correct_actions(episode) == expected
                code = dfs_policy(episode, rng)
                assert code in expected
                episode.step(code)
                left[node].discard(episode.node)
                states += 1
            assert state_kind(episode) == 'goal' and correct_actions(episode) == {STOP}
            found = classify_retreat(episode)
            turns = [index for index, move in enumerate(episode.trace)
                     if move['direction'] == 'backward'
                     and episode.trace[index - 1]['direction'] == 'forward']
            assert [retreat['index'] for retreat in found] == turns
            for retreat in found:
                assert retreat['label'] == 'perfect' and retreat['stop'] == retreat['target']
                assert retreat['resume_untried'] and retreat['resume_open']
                assert retreat['next'] == 'forward' and retreat['start'] in graph.leaves
                assert retreat['length'] == depth - graph.depth_of[retreat['stop']]
            assert sum(retreat['length'] for retreat in found) == sum(
                move['direction'] == 'backward' for move in episode.trace)
            retreats += len(found)
            wander = random_walk(task(seed, k=k, depth=depth, stop_at_goal=bool(seed % 2)), rng,
                                 ACTIONS[:k + 2] + STOP * (seed % 3 == 0))
            assert state_kind(wander) in KINDS
            assert correct_actions(wander) <= set(wander.options()) | {STOP}
            assert all(retreat['label'] in LABELS for retreat in classify_retreat(wander))
    return f'{states} states, {retreats} retreats'


def check_counterexamples():
    graph = TreeGraph(7, 2, 2)
    root = graph.fork
    x, y = graph.children[root]
    (a, b), goal = graph.children[x], graph.children[y][0]

    def labels(*targets, budget=30):
        episode = walk(TreeEpisode(graph, goal, budget), root, *targets)
        return episode, [(r['start'], r['stop'], r['target'], r['label'], r['resume_untried'])
                         for r in classify_retreat(episode)]

    episode, found = labels(x, a, x, root, y, goal)
    assert episode.success and found == [(a, root, x, 'overshoot', True)]
    episode, found = labels(x, a, x, b, x, a, x, root, y, goal)
    assert episode.success and found == [(a, x, x, 'perfect', True), (b, x, root, 'short', False),
                                         (a, root, root, 'perfect', True)]
    _, found = labels(x, a, x, a, x, root, y, goal)
    assert found == [(a, x, x, 'wrong_resume', False), (a, root, x, 'overshoot', True)]
    _, found = labels(x, a, x, STOP)
    assert found == [(a, x, x, 'wrong_resume', False)]
    episode, found = labels(x, a, x, budget=4)
    assert episode.done and found == [(a, x, x, 'perfect', False)]
    _, found = labels(x, a, x, b, x, root, graph.start, root, y, goal)
    assert found == [(a, x, x, 'perfect', True), (b, graph.start, root, 'overshoot', False)]
    episode, found = labels(x, a, x, root, y, graph.children[y][1], y, root, x, b, x, root, y, goal)
    assert found[1][:4] == (graph.children[y][1], root, y, 'overshoot')
    assert found[2] == (b, root, root, 'perfect', False)
    assert all(retreat['resume_open'] for retreat in classify_retreat(episode)[1:])
    half = walk(TreeEpisode(graph, goal, 30), root, x, a, x, root)
    assert state_kind(half) == 'open_fork' and return_target(half) == root
    assert correct_actions(half) == {half.toward(x), half.toward(y)}
    assert tried(half) == {graph.start: {root}, root: {x}, x: {a}}
    assert not exhausted(half, x) and exhausted(half, a) and not exhausted(half, b)

    graph = TreeGraph(11, 2, 3)
    root = graph.fork
    x, y = graph.children[root]
    p, q = graph.children[x]
    a, b = graph.children[p]
    goal = graph.children[graph.children[y][0]][0]
    climb = (root, x, p, a, p, b, p)
    for tail, expected in (((STOP,), (b, p, x, 'short', False)),
                           ((x, root, y), (b, root, x, 'overshoot', True)),
                           ((x, q), (b, x, x, 'perfect', True)),
                           ((x, p), (b, x, x, 'wrong_resume', False))):
        episode = walk(TreeEpisode(graph, goal, 30), *climb, *tail)
        last = classify_retreat(episode)[-1]
        assert tuple(last[key] for key in ('start', 'stop', 'target', 'label',
                                           'resume_untried')) == expected
    episode = walk(TreeEpisode(graph, goal, 30), *climb)
    assert state_kind(episode) == 'exhausted_fork' and return_target(episode) == x
    assert correct_actions(episode) == {episode.toward(x)}
    return '12 hand-built traces'


def check_forced():
    rows = []
    for k, depth in SHAPES:
        leaves, missing = k ** depth, {kind: [] for kind in FORCED}
        for seed in range(2000):
            for kind in FORCED:
                episode = forced_state(seed, kind, k=k, depth=depth)
                missing[kind].append(episode is None)
                if episode is None:
                    continue
                assert not episode.done and not episode.success
                again = forced_state(seed, kind, k=k, depth=depth)
                assert again.trace == episode.trace and again.goal == episode.goal
                here = state_kind(episode)
                if kind == 'open_fork_after_return':
                    assert here == 'open_fork' and episode.trace[-1]['direction'] == 'backward'
                    assert return_target(episode) == episode.node
                    retreat = classify_retreat(episode)[-1]
                    assert retreat['stop'] == episode.node and retreat['label'] == 'perfect'
                    assert tried(episode)[episode.node] < set(episode.graph.children[episode.node])
                else:
                    assert here == kind
                    assert ('DEAD' in episode.observation()) == (kind == 'dead_leaf')
                    assert episode.options()[min(correct_actions(episode))][1] == 'backward'
                later = forced_state(seed, kind, k=k, depth=depth, occurrence=1)
                assert later is None or later.trace[:len(episode.trace)] == episode.trace
        for kind, rate in zip(FORCED, (1 / leaves, k / leaves, 1 / leaves)):
            assert within(missing[kind], rate) if rate < 1 else all(missing[kind])
        rows.append((k, depth, *(fmean(missing[kind]) for kind in FORCED)))
    try:
        forced_state(0, 'open_fork')
    except ValueError:
        return rows
    raise AssertionError('kind accepted')


def check_compatibility():
    replays = 0
    vocabulary = set()
    for seed in range(50):
        episode = random_walk(fork_task(seed), random.Random(seed))
        for text in observations(episode, Episode)[0]:
            assert OBSERVATION.fullmatch(text)
            vocabulary |= set(re.sub(r'\d+', '0', text).split())
    for k, depth in SHAPES:
        for seed in range(200):
            rng = random.Random(seed)
            walker = rng.choice((search, forward_only, random_walk))
            episode = walker(task(seed, k=k, depth=depth, stop_at_goal=bool(seed % 2)), rng)
            mine, replica = observations(episode, TreeEpisode)
            theirs, plain = observations(episode, Episode)
            assert mine == theirs and replica.trace == plain.trace == episode.trace
            assert (replica.done, replica.success, replica.backward) == (
                plain.done, plain.success, plain.backward) == (
                episode.done, episode.success, episode.backward)
            assert replica.reward == plain.reward == episode.reward
            assert advantages([episode, replica], False) == advantages([plain, plain], False)
            record, old = episode.record(), plain.record()
            assert set(record) == set(old) | {'k', 'depth'}
            assert all(record[key] == old[key] for key in old)
            free = task(seed, k=k, depth=depth, move_cost=0)
            search(free, rng)
            assert free.reward == 1 and free.record()['move_cost'] == 0
            for text in mine:
                assert OBSERVATION.fullmatch(text)
                if (k, depth) == (2, 1):
                    assert set(re.sub(r'\d+', '0', text).split()) <= vocabulary
            replays += 1
    return f'{replays} replays'


def self_test():
    print('graphs         ', check_graphs())
    print('determinism    ', check_determinism())
    print('goal hiding    ', check_goal_hiding())
    print('menu           ', check_menu())
    rows = check_reference()
    print('reference search and no-backtracking ceiling (3000 seeds per shape)')
    print('   k depth leaves  dfs exact  dfs mean  worst  turn cap  ceiling  forward-only')
    for row in rows:
        print('  {:2d} {:5d} {:6d} {:10d} {:9.3f} {:6d} {:9d} {:8.4f} {:13.4f}'.format(*row))
    print('mask rule      ', check_mask())
    print('analysis       ', check_analysis())
    print('counterexamples', check_counterexamples())
    print('forced states: share of 2000 seeds returning None')
    print('   k depth  dead_leaf  exhausted_fork  open_fork_after_return')
    for row in check_forced():
        print('  {:2d} {:5d} {:10.4f} {:15.4f} {:23.4f}'.format(*row))
    print('compatibility  ', check_compatibility(), '(env.Episode replays a TreeGraph identically)')
    print('PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true', help='run the CPU self-test (default)')
    parser.parse_args()
    self_test()
