"""Geometry and matched histories for the nested-fork search evaluation."""
from collections import deque
from dataclasses import dataclass
from itertools import permutations, product
from random import Random

from backtracking.env import ACTIONS, Episode


BUDGET = 17


HISTORIES = ('inner_available', 'outer_available')


RETURN_EDGES = tuple(product((0, 1), repeat=2))


@dataclass
class NestedGraph:
    seed: int

    def __post_init__(self):
        rng = Random(self.seed)
        (self.start, self.fork, self.inner, self.outer_middle, self.outer_leaf,
         middle_a, leaf_a, middle_b, leaf_b) = rng.sample(range(10, 100), 9)
        self.inner_middles = (middle_a, middle_b)
        self.inner_leaves = (leaf_a, leaf_b)
        self.leaves = (self.outer_leaf, *self.inner_leaves)
        links = [(self.fork, self.inner), (self.fork, self.outer_middle),
                 (self.outer_middle, self.outer_leaf), (self.inner, middle_a),
                 (middle_a, leaf_a), (self.inner, middle_b), (middle_b, leaf_b)]
        self.edges = [(self.start, self.fork), *(link for link in links for _ in range(2))]
        rng.shuffle(self.edges)


def codes_to(episode, destination):
    return tuple(code for code, (_, _, target) in episode.options().items() if target == destination)


def walk(episode, targets, *, route=None):
    for index, target in enumerate(targets):
        choices = codes_to(episode, target)
        episode.step(choices[route[index]] if route is not None else choices[0])
    return episode


def at_dead_end(graph, wrong_index, history):
    """The counterfactual histories eliminate different leaves before a common wrong branch."""
    wrong_middle = graph.inner_middles[wrong_index]
    wrong_leaf = graph.inner_leaves[wrong_index]
    sibling_middle = graph.inner_middles[1 - wrong_index]
    sibling_leaf = graph.inner_leaves[1 - wrong_index]
    if history == 'inner_available':
        goal = sibling_leaf
        first_visit = (graph.fork, graph.outer_middle, graph.outer_leaf,
                       graph.outer_middle, graph.fork, graph.inner)
    elif history == 'outer_available':
        goal = graph.outer_leaf
        first_visit = (graph.fork, graph.inner, sibling_middle, sibling_leaf,
                       sibling_middle, graph.inner)
    else:
        raise ValueError(f'Unknown history: {history}')
    return walk(Episode(graph, goal, BUDGET), (*first_visit, wrong_middle, wrong_leaf))


def at_inner_fork(graph, wrong_index, history, route):
    episode = at_dead_end(graph, wrong_index, history)
    return walk(episode, (graph.inner_middles[wrong_index], graph.inner), route=route)


def exit_codes(episode, wrong_index):
    graph = episode.graph
    if episode.node != graph.inner:
        raise ValueError('Exit choices require the inner fork')
    return dict(inner=codes_to(episode, graph.inner_middles[1 - wrong_index]),
                outer=codes_to(episode, graph.fork),
                exhausted=codes_to(episode, graph.inner_middles[wrong_index]))


def shortest_walk(graph, source, destination):
    """Independent graph search used to verify the scripted paths and budget."""
    adjacency = {node: set() for edge in graph.edges for node in edge}
    for left, right in graph.edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    seen = {source}
    queue = deque([(source, ())])
    while queue:
        current, path = queue.popleft()
        if current == destination:
            return path
        for target in sorted(adjacency[current] - seen):
            seen.add(target)
            queue.append((target, (*path, target)))
    raise ValueError('Unreachable destination')


def check_layout(graph, wrong_index):
    leaf_a, leaf_b = graph.inner_leaves
    dfs_orders = [order for order in permutations(graph.leaves)
                  if abs(order.index(leaf_a) - order.index(leaf_b)) == 1]
    worst = 0
    for order in dfs_orders:
        episode = Episode(graph, order[-1], BUDGET)
        for leaf in order:
            walk(episode, shortest_walk(graph, episode.node, leaf))
        assert episode.success and episode.done
        worst = max(worst, len(episode.trace))
    assert worst == BUDGET - 4

    a, b = (at_dead_end(graph, wrong_index, history) for history in HISTORIES)
    assert a.node == b.node == graph.inner_leaves[wrong_index]
    assert a.observation() == b.observation() and a.trace[-2:] == b.trace[-2:]
    assert len(a.trace) == len(b.trace) == 8
    assert not (a.done or b.done)
    assert not (a.success or b.success) and a.goal != b.goal
    for route in RETURN_EDGES:
        left, right = (at_inner_fork(graph, wrong_index, history, route) for history in HISTORIES)
        assert left.node == right.node == graph.inner and left.trace[-2:] == right.trace[-2:]
        assert len(left.trace) == len(right.trace) == 10
        assert left.observation() == right.observation() and left.observation().endswith('G=STOP.')
        assert set(exit_codes(left, wrong_index)) == {'inner', 'outer', 'exhausted'}
        assert all(len(codes) == 2 for codes in exit_codes(left, wrong_index).values())
        assert len(left.options()) == len(ACTIONS) - 1
    for episode, first_correct in ((a, graph.inner_middles[1 - wrong_index]), (b, graph.fork)):
        visited = {move['target'] for move in episode.trace}
        assert set(graph.leaves) - visited == {episode.goal}
        route = shortest_walk(graph, episode.node, episode.goal)
        assert route[:3] == (graph.inner_middles[wrong_index], graph.inner, first_correct)
        walk(episode, route)
        assert episode.done and episode.success and len(episode.trace) < BUDGET


def action_string(episode, prefix):
    return ''.join(move['action'] for move in episode.trace[prefix:])
