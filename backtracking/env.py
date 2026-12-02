"""Single-fork graph search: seeded graphs, episodes, tasks, and group-relative advantages."""
import random
from dataclasses import dataclass, field
from statistics import fmean, pstdev


ACTIONS = "ABCDEFG"


STOP = ACTIONS[-1]


@dataclass
class Graph:
    seed: int
    width: int = 2
    depth: int = 3
    parallel: int = 2

    def __post_init__(self):
        layout = random.Random(self.seed)
        paths = [[0, 1] + list(range(2 + branch * self.depth,
                                     2 + (branch + 1) * self.depth))
                 for branch in range(self.width)]
        names = layout.sample(range(10, 100), 2 + self.width * self.depth)
        edges = [(0, 1)]
        for path in paths:
            for source, target in zip(path[1:], path[2:]):
                edges.extend([(source, target)] * self.parallel)
        layout.shuffle(edges)
        self.edges = [(names[source], names[target]) for source, target in edges]
        self.paths = [[names[node] for node in path] for path in paths]
        self.leaves = [path[-1] for path in self.paths]
        self.start, self.fork = self.paths[0][:2]


@dataclass
class Episode:
    graph: Graph
    goal: int
    budget: int = 14
    node: int = field(init=False)
    trace: list = field(default_factory=list)
    done: bool = False
    success: bool = False
    stop_at_goal: bool = field(default=True, kw_only=True)

    def __post_init__(self):
        self.node = self.graph.start

    def options(self):
        moves = {}
        for index, (source, target) in enumerate(self.graph.edges):
            if source == self.node:
                moves[ACTIONS[len(moves)]] = (index, 'forward', target)
            elif target == self.node:
                moves[ACTIONS[len(moves)]] = (index, 'backward', source)
        if len(moves) >= len(ACTIONS):
            raise ValueError('Too many incident edges for the action alphabet')
        return moves

    @property
    def backward(self):
        return any(move['direction'] == 'backward' for move in self.trace)

    @property
    def move_count(self):
        return sum(move['direction'] in ('forward', 'backward') for move in self.trace)

    @property
    def reward(self):
        return int(self.success) - .01 * self.move_count

    def observation(self):
        if self.node in self.graph.leaves:
            status = 'GOAL' if self.node == self.goal else 'DEAD'
        else:
            status = 'OPEN'
        moves = ', '.join(f'{code}=edge {edge} {direction} to {target}'
                          for code, (edge, direction, target) in self.options().items())
        return (f'Node {self.node}, {status}, {self.budget - len(self.trace)} attempts left. '
                f'{moves}, {STOP}=STOP.')

    def step(self, code):
        if self.done:
            raise ValueError('Episode already finished')
        edge, direction, target = self.options().get(
            code, (None, 'stop' if code == STOP else 'invalid', self.node))
        self.trace.append(dict(action=code, edge=edge, direction=direction,
                               source=self.node, target=target))
        self.node = target
        self.success |= self.node == self.goal
        self.done = ((self.stop_at_goal and self.success) or direction == 'stop'
                     or len(self.trace) >= self.budget)

    def toward(self, target):
        return next(code for code, move in self.options().items() if move[2] == target)

    def record(self):
        return dict(seed=self.graph.seed, edges=self.graph.edges, start=self.graph.start,
                    fork=self.graph.fork, leaves=self.graph.leaves, goal=self.goal,
                    actions=self.trace, success=self.success, backward=self.backward,
                    goal_bonus=int(self.success), move_cost=.01 * self.move_count,
                    invalid_attempts=sum(move['direction'] == 'invalid' for move in self.trace),
                    reward=self.reward)


def advantages(episodes, masked, *, tie_failures=False):
    retained = [i for i, episode in enumerate(episodes) if not (masked and episode.backward)]
    if len(retained) < 2:
        return retained, [], 'too_few'
    rewards = [training_reward(episodes[i], tie_failures) for i in retained]
    scale = pstdev(rewards)
    if not scale:
        return retained, [], 'flat'
    mean = fmean(rewards)
    return retained, [(reward - mean) / scale for reward in rewards], 'active'


def training_reward(episode, tie_failures):
    return 0. if tie_failures and not episode.success else episode.reward


def select_update_terms(episodes, retained, weights, subset=None):
    """Select loss terms after the full retained set defines the advantages."""
    if subset is None:
        return retained, weights
    if subset not in ('success', 'failure'):
        raise ValueError(f'Unknown loss subset {subset}')
    terms = [(index, weight) for index, weight in zip(retained, weights, strict=True)
             if episodes[index].success == (subset == 'success')]
    return [index for index, _ in terms], [weight for _, weight in terms]


def task(seed, *, depth=3, budget=14, stop_at_goal=True):
    graph = Graph(seed, depth=depth)
    return Episode(graph, random.Random(seed ^ 0x5ACDA).choice(graph.leaves), budget,
                   stop_at_goal=stop_at_goal)


def dead_end(seed, *, depth=3, budget=14):
    episode = task(seed, depth=depth, budget=budget)
    wrong, = [path for path in episode.graph.paths if path[-1] != episode.goal]
    for target in wrong[1:]:
        episode.step(episode.toward(target))
    return episode, wrong[-2:0:-1]
