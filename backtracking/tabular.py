"""Lookup-table control for masked GRPO (project outline, Phase 5). Pure standard library.

The policy is a table of independent softmax logits, one row per abstract state, with no shared
weights between rows. Masked GRPO drops every rollout with an executed backward move before the
group statistics and the loss, so a row that can only be visited after a backward move never
appears in the masked loss and receives no update at all; the dead-leaf row is visited by
retained rollouts only when they STOP there, so it can move only through that STOP term
("elimination"). Standard GRPO and the random-drop arm keep backward rollouts and do update
those rows.

State abstraction (the row key). The key is computed from the graph shape and the trace only,
never from the goal: a leaf is known to be dead only after the trace has entered it, and the
episode ends on entering the goal, so the policy never acts at the goal leaf.

    key = (kind, depth, after_back, (untried, partial, exhausted))

    kind        'start' (the start node), 'root' (the first fork), 'interior' (any other node
                with children), 'leaf_dead' (a leaf; necessarily a visited dead one)
    depth       distance below the root (start = -1, root = 0); None with --key-depth no
    after_back  True when the previous executed move was backward
    counts      how many distinct children of the current node are untried (never entered),
                partial (entered, not exhausted) and exhausted (a visited dead leaf, or a node
                whose children are all exhausted). Counts, not letters, so the key does not
                depend on the menu order or on node names.

Action abstraction. A row holds one logit per available action class:

    forward_untried    a forward letter into a child never entered
    forward_partial    a forward letter into a child entered but not exhausted (this class is
                       an addition to the four in the specification; it only arises after a
                       retreat that left a branch half explored)
    forward_exhausted  a forward letter into an exhausted child
    backward           a backward letter (absent at the start node)
    stop               the STOP letter

Classes with no letter on the current menu are absent from the row (masked out of the softmax);
which classes are available is a function of the key. A sampled class is turned into a concrete
letter uniformly at random among the letters of that class, so the table cannot tell the goal
branch from the other one and off-menu letters never occur.

Which rows are "post-backward". A history with no backward move walks straight down from the
start, so every key it visits has after_back False and no partial or exhausted child. Any other
key (after_back True, or a partial or exhausted child) is reachable only after a backward move;
``post_backward_only`` is that test and the self-test checks it against sampled rollouts. The
dead-leaf row itself is NOT post-backward, and because the key forgets everything but the
current node, a dead leaf reached after a retreat shares its row with the first dead leaf.

GRPO, as in backtracking.longrun and backtracking.policy: one graph per step, a group of 48
rollouts sampled from softmax(row / T) with T = 1.7, reward = episode.reward, retained set by
arm (standard: all; masked: env.advantages with the mask; random-drop: as many rollouts dropped
as the mask would drop, chosen uniformly), rewards standardized over the retained set
(population standard deviation; a group with fewer than two retained rollouts or equal rewards
is skipped), objective (1 / n_retained) * sum_i A_i * sum_t log softmax(row(s_it) / T)[a_it],
one plain SGD ascent step with a fixed learning rate. There is one update per freshly sampled
group, so the importance ratio of the clipped objective is exactly 1 and no clipping is needed;
there is also no gradient-norm clipping, weight decay or Adam, unlike the language-model runs.

Random-reward control (--reward random). Each rollout's reward is replaced by an independent
fair coin drawn from Random(f'random-reward:{seed}:{group}') before the retained-set statistics
are computed; the retained set still follows the arm's rule on the real trajectories (the
convention of coin_rewards / choose in backtracking.tree_run). Evaluation is unchanged.

Start table. Imitates the pre-trained language model without backtracking: forward to an
untried child with probability --p-forward, STOP at a dead leaf (backward with probability
--p-backward-at-dead), keep going backward after a backward move at an interior node
(--p-keep-backward) and STOP after returning to the root (--p-stop-after-return). Recovery
therefore requires changing rows that are reached only after a backward move.

python3 -m backtracking.tabular run --task fork|tree --depths 1,2 --arm standard|masked|random-drop
        --seeds 42,43,44 --groups 2000 --output runs/tabular/<name> [--reward task|random]
python3 -m backtracking.tabular --self-test
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean, pstdev

from backtracking import env, tree
from backtracking.env import STOP, advantages


ARMS = ('standard', 'masked', 'random-drop', 'resume-masked', 'random-drop-resume')


CLASSES = ('forward_untried', 'forward_partial', 'forward_exhausted', 'backward', 'stop')


EVAL_START = 7_000_000


EVAL_DRAW_SEED = 75_000


DEFAULTS = dict(task='fork', depths=(1, 2), eval_depths=None, arm='standard', groups=2000,
                rollouts=48, temperature=1.7, learning_rate=1., eval_every=100, eval_graphs=128,
                eval_replicates=4, p_forward=.99, p_backward_at_dead=.05, p_keep_backward=.8,
                p_stop_after_return=.8, key_depth='yes', reward='task')


REWARDS = ('task', 'random')


class Shape:
    """Parent, children and depth maps read from the edge list; works for both graph types."""

    def __init__(self, graph):
        self.start, self.root, self.leaves = graph.start, graph.fork, set(graph.leaves)
        self.parent, self.children = {}, {}
        for source, target in graph.edges:
            if target not in self.parent:
                self.parent[target] = source
                self.children.setdefault(source, []).append(target)
        self.depth = {self.start: -1}
        pending = [self.start]
        while pending:
            node = pending.pop()
            for child in self.children.get(node, ()):
                self.depth[child] = self.depth[node] + 1
                pending.append(child)

    def exhausted(self, node, dead):
        children = self.children.get(node)
        if not children:
            return node in dead
        return all(self.exhausted(child, dead) for child in children)


class Search:
    """What the trace has revealed so far: nodes entered and leaves seen dead. Never the goal."""

    def __init__(self, episode, key_depth=True):
        self.episode, self.shape, self.key_depth = episode, Shape(episode.graph), key_depth
        self.entered, self.dead = set(), set()

    def status(self, child):
        if child not in self.entered:
            return 'forward_untried'
        return 'forward_exhausted' if self.shape.exhausted(child, self.dead) else 'forward_partial'

    def observe(self):
        """The row key and, per available action class, the menu letters of that class."""
        episode, shape = self.episode, self.shape
        node = episode.node
        letters, children = {}, {}
        for code, (_, direction, target) in episode.options().items():
            name = 'backward' if direction == 'backward' else self.status(target)
            letters.setdefault(name, []).append(code)
            if direction == 'forward':
                children[target] = name
        letters['stop'] = [STOP]
        kind = ('start' if node == shape.start else 'root' if node == shape.root else
                'leaf_dead' if node in shape.leaves else 'interior')
        found = list(children.values())
        key = (kind, shape.depth[node] if self.key_depth else None,
               bool(episode.trace) and episode.trace[-1]['direction'] == 'backward',
               tuple(found.count(name) for name in CLASSES[:3]))
        return key, letters

    def step(self, code):
        episode = self.episode
        episode.step(code)
        move = episode.trace[-1]
        if move['direction'] == 'forward':
            self.entered.add(move['target'])
            if move['target'] in self.shape.leaves and not episode.success:
                self.dead.add(move['target'])


def available(key):
    """Action classes present on the menu in a state with this key, in CLASSES order."""
    kind, _, _, counts = key
    return tuple(name for name, present in zip(
        CLASSES, (*counts, kind != 'start', True), strict=True) if present)


def post_backward_only(key):
    """True when no backward-free history can visit this key (see the module docstring)."""
    _, _, after_back, (_, partial, exhausted) = key
    return after_back or partial > 0 or exhausted > 0


def label(key):
    kind, depth, after_back, (untried, partial, exhausted) = key
    return (f'{kind}|depth={depth}|{"after-back" if after_back else "after-forward"}'
            f'|untried={untried},partial={partial},exhausted={exhausted}')


def start_row(key, config):
    """Start logits (log-probabilities at temperature 1) of the no-backtracking policy."""
    kind, _, after_back, (untried, partial, _) = key
    classes = available(key)
    if kind == 'leaf_dead':
        favourite, share = 'stop', 1 - config['p_backward_at_dead']
    elif after_back:
        favourite, share = (('backward', config['p_keep_backward']) if kind == 'interior' else
                            ('stop', config['p_stop_after_return']))
    else:
        favourite = ('forward_untried' if untried else 'forward_partial' if partial else 'stop')
        share = config['p_forward']
    if len(classes) == 1:
        return [0.]
    rest = (1 - share) / (len(classes) - 1)
    return [math.log(share if name == favourite else rest) for name in classes]


def softmax(logits, temperature=1.):
    top = max(logits)
    weights = [math.exp((value - top) / temperature) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


class Table:
    """Independent logit rows keyed by abstract state, created at the start values on first use."""

    def __init__(self, config):
        self.config, self.rows = config, {}

    def row(self, key):
        if key not in self.rows:
            self.rows[key] = start_row(key, self.config)
        return self.rows[key]

    def probabilities(self, key, temperature=1.):
        return dict(zip(available(key), softmax(self.row(key), temperature), strict=True))


def rollout(table, episode, rng, temperature, key_depth=True):
    """Sample one episode from the table; returns its (key, class index) steps."""
    search, steps = Search(episode, key_depth), []
    while not episode.done:
        key, letters = search.observe()
        classes = available(key)
        assert set(classes) == set(letters), (key, letters)
        index = rng.choices(range(len(classes)), softmax(table.row(key), temperature))[0]
        search.step(rng.choice(letters[classes[index]]))
        steps.append((key, index))
    return steps


def coin_rewards(seed, group, count):
    """tree_run.coin_rewards: one fair coin per rollout, fixed by the run seed and the group."""
    coin = Random(f'random-reward:{seed}:{group}')
    return [coin.randrange(2) for _ in range(count)]


def retained_advantages(episodes, retained, substitute=None):
    """longrun.retained_advantages, copied because importing longrun imports torch.

    With ``substitute`` the reward of rollout i is substitute[i] instead of the episode's own.
    """
    if len(retained) < 2:
        return retained, [], 'too_few'
    rewards = [episodes[i].reward if substitute is None else substitute[i] for i in retained]
    scale = pstdev(rewards)
    if not scale:
        return retained, [], 'flat'
    mean = fmean(rewards)
    return retained, [(reward - mean) / scale for reward in rewards], 'active'


def resumed(episode):
    """longrun.resumed: the attempt moved from the fork into a branch after entering the other one."""
    fork, entered = episode.graph.fork, set()
    for move in episode.trace:
        if move['direction'] == 'forward' and move['source'] == fork:
            if entered and move['target'] not in entered:
                return True
            entered.add(move['target'])
    return False


def select(episodes, arm, rng, rewards=None):
    """longrun.select: the retained set and its standardized advantages for one arm.

    ``rewards`` (the random-reward control) replaces the episode rewards in the statistics only;
    the retained set follows the arm's rule on the real trajectories and never reads a reward.
    """
    if arm == 'resume-masked':
        return retained_advantages(episodes, [i for i, e in enumerate(episodes) if not resumed(e)], rewards)
    if arm == 'random-drop-resume':
        dropped = sum(resumed(episode) for episode in episodes)
        return retained_advantages(
            episodes, sorted(rng.sample(range(len(episodes)), len(episodes) - dropped)), rewards)
    if arm != 'random-drop':
        if rewards is None:
            return advantages(episodes, arm == 'masked')
        retained = [i for i, episode in enumerate(episodes)
                    if not (arm == 'masked' and episode.backward)]
        return retained_advantages(episodes, retained, rewards)
    dropped = sum(episode.backward for episode in episodes)
    retained = sorted(rng.sample(range(len(episodes)), len(episodes) - dropped))
    return retained_advantages(episodes, retained, rewards)


def objective(table, trajectories, retained, weights, temperature):
    """(1 / n) * sum_i A_i * sum_t log softmax(row / T)[a], over the retained rollouts."""
    total = 0.
    for index, weight in zip(retained, weights, strict=True):
        for key, action in trajectories[index]:
            total += weight * math.log(softmax(table.row(key), temperature)[action])
    return total / len(retained)


def gradient(table, trajectories, retained, weights, temperature):
    """Gradient of ``objective`` in the logits; only rows visited by retained rollouts appear."""
    grads = {}
    scale = 1 / (len(retained) * temperature)
    for index, weight in zip(retained, weights, strict=True):
        for key, action in trajectories[index]:
            probabilities = softmax(table.row(key), temperature)
            grad = grads.setdefault(key, [0.] * len(probabilities))
            for position, probability in enumerate(probabilities):
                grad[position] += weight * scale * ((position == action) - probability)
    return grads


def sgd_step(table, grads, learning_rate):
    for key, grad in grads.items():
        row = table.row(key)
        for position, value in enumerate(grad):
            row[position] += learning_rate * value


def make_task(config, seed, depth=None):
    if config['task'] == 'fork':
        return env.task(seed)
    return tree.task(seed, k=2, depth=depth)


def ceiling(config, depth=None):
    """Success of a searcher that never moves backward: one over the number of leaves."""
    return .5 if config['task'] == 'fork' else 1 / 2 ** depth


def suites(config):
    """Evaluation suites as (name, depth)."""
    if config['task'] == 'fork':
        return [('fork', None)]
    return [(f'depth{depth}', depth) for depth in config['eval_depths'] or config['depths']]


def probe(config, depth):
    """Keys along a depth-first search that meets every dead leaf before the goal.

    Returns the key at the first dead leaf ('turn'), the after-back keys from there up to and
    including the first node with an untried child ('retreat' rows, then the 'resume' row), and
    the first after-back key of a node whose children are all exhausted ('exhausted_fork',
    trees of depth 2 or more). The goal is used only to steer this scripted walk.
    """
    episode = make_task(config, EVAL_START - 1, depth)
    search = Search(episode, config['key_depth'] == 'yes')
    shape = search.shape
    goal_path, node = set(), episode.goal
    while node != shape.start:
        goal_path.add(node)
        node = shape.parent[node]
    found = dict(turn=None, retreat=[], resume=None, exhausted_fork=None)
    while not episode.done:
        key, letters = search.observe()
        kind, _, after_back, (untried, partial, _) = key
        if kind == 'leaf_dead' and found['turn'] is None:
            found['turn'] = key
        elif after_back and found['resume'] is None:
            if untried:
                found['resume'] = key
            else:
                found['retreat'].append(key)
        if after_back and not untried and not partial and found['exhausted_fork'] is None \
                and len(shape.children[episode.node]) > 1:
            found['exhausted_fork'] = key
        options = episode.options()
        open_children = [(target in goal_path, code) for code, (_, direction, target)
                         in options.items() if direction == 'forward'
                         and not shape.exhausted(target, search.dead)]
        code = min(open_children)[1] if open_children else letters['backward'][0]
        search.step(code)
    assert episode.success and found['turn'] and found['resume']
    return found


def row_changes(table):
    """Largest absolute change from the start values, by row group, in logits and in
    temperature-1 probabilities; ``identical`` is a bit-for-bit comparison of the logits."""
    groups = dict(post_backward={}, dead_leaf={}, other={})
    for key, row in table.rows.items():
        name = ('dead_leaf' if key[0] == 'leaf_dead' else
                'post_backward' if post_backward_only(key) else 'other')
        groups[name][key] = row
    result = {}
    for name, rows in groups.items():
        logit = probability = 0.
        identical = True
        for key, row in rows.items():
            start = start_row(key, table.config)
            identical &= row == start
            logit = max(logit, *(abs(a - b) for a, b in zip(row, start, strict=True)))
            probability = max(probability, *(abs(a - b) for a, b in zip(
                softmax(row), softmax(start), strict=True)))
        result[name] = dict(rows=len(rows), identical=identical, max_abs_logit=logit,
                            max_abs_probability=probability)
    return result


def free_search(table, config, depth):
    """Sampled free search at temperature 1 on held-out graphs with fixed random draws."""
    rng, totals = Random(EVAL_DRAW_SEED), Counter()
    for seed in range(EVAL_START, EVAL_START + config['eval_graphs']):
        for _ in range(config['eval_replicates']):
            episode = make_task(config, seed, depth)
            rollout(table, episode, rng, 1., config['key_depth'] == 'yes')
            dead = set(episode.graph.leaves) - {episode.goal}
            at_dead = next((i for i, move in enumerate(episode.trace) if move['target'] in dead
                            and move['direction'] == 'forward'), None)
            totals['rollouts'] += 1
            totals['success'] += episode.success
            totals['moves'] += len(episode.trace)
            totals['stopped'] += episode.trace[-1]['direction'] == 'stop'
            totals['backward_any'] += episode.backward
            if at_dead is None:
                continue
            totals['dead'] += 1
            totals['dead_turned'] += (len(episode.trace) > at_dead + 1 and
                                      episode.trace[at_dead + 1]['direction'] == 'backward')
            totals['dead_success'] += episode.success
    n, dead = totals['rollouts'], max(totals['dead'], 1)
    return dict(success=totals['success'] / n, ceiling=ceiling(config, depth),
                backward_rate=totals['backward_any'] / n, stop_rate=totals['stopped'] / n,
                mean_actions=totals['moves'] / n, dead_rate=totals['dead'] / n,
                turn_after_dead=totals['dead_turned'] / dead,
                success_after_dead=totals['dead_success'] / dead, rollouts=n)


def key_rows(table, config, depth):
    """Exact temperature-1 probabilities of the rows a recovery from the first dead leaf uses."""
    found = probe(config, depth)
    turn = table.probabilities(found['turn'])
    retreat = [table.probabilities(key) for key in found['retreat']]
    resume = table.probabilities(found['resume'])
    recover = turn['backward'] * resume['forward_untried']
    for row in retreat:
        recover *= row['backward']
    result = dict(turn_key=label(found['turn']), turn=turn,
                  retreat_keys=[label(key) for key in found['retreat']], retreat=retreat,
                  resume_key=label(found['resume']), resume=resume,
                  recover_from_first_dead_leaf=recover)
    if found['exhausted_fork']:
        result.update(exhausted_fork_key=label(found['exhausted_fork']),
                      exhausted_fork=table.probabilities(found['exhausted_fork']))
    return result


def evaluate(table, config):
    return dict(free={name: free_search(table, config, depth) for name, depth in suites(config)},
                rows={name: key_rows(table, config, depth) for name, depth in suites(config)},
                change=row_changes(table))


def train(config, seed, log=None):
    """One run. Returns the table and the list of evaluation records (step 0 first)."""
    table = Table(config)
    sampler, dropper = Random(f'tabular-rollout:{seed}'), Random(f'longrun-drop:{seed}')
    key_depth = config['key_depth'] == 'yes'
    random_reward = config.get('reward', 'task') == 'random'
    evaluations, window, started = [], Counter(), time.monotonic()

    def record(step):
        groups = max(window['groups'], 1)
        entry = dict(event='eval', seed=seed, arm=config['arm'], step=step,
                     seconds=round(time.monotonic() - started, 1),
                     since_last_eval=dict(
                         groups=window['groups'], active=window['active'], flat=window['flat'],
                         too_few=window['too_few'],
                         kept_share=window['retained'] / (groups * config['rollouts']),
                         train_success=window['success'] / (groups * config['rollouts']),
                         train_backward=window['backward'] / (groups * config['rollouts'])),
                     **evaluate(table, config))
        if random_reward:
            entry['reward'] = 'random'
        evaluations.append(entry)
        window.clear()
        if log:
            log(entry)

    record(0)
    for group in range(1, config['groups'] + 1):
        graph_seed = seed * 100_000 + group
        depth = config['depths'][group % len(config['depths'])]
        episodes = [make_task(config, graph_seed, depth) for _ in range(config['rollouts'])]
        trajectories = [rollout(table, episode, sampler, config['temperature'], key_depth)
                        for episode in episodes]
        rewards = coin_rewards(seed, group, len(episodes)) if random_reward else None
        retained, weights, status = select(episodes, config['arm'], dropper, rewards)
        if status == 'active':
            sgd_step(table, gradient(table, trajectories, retained, weights,
                                     config['temperature']), config['learning_rate'])
        window.update({'groups': 1, status: 1, 'retained': len(retained),
                       'success': sum(episode.success for episode in episodes),
                       'backward': sum(episode.backward for episode in episodes)})
        if group % config['eval_every'] == 0 or group == config['groups']:
            record(group)
    return table, evaluations


def final_row(entry):
    """The numbers of one evaluation that go into the summary table."""
    change = entry['change']
    row = dict(step=entry['step'], kept_share=entry['since_last_eval']['kept_share'],
               post_backward_identical=change['post_backward']['identical'],
               post_backward_rows=change['post_backward']['rows'],
               post_backward_max_abs_logit=change['post_backward']['max_abs_logit'],
               post_backward_max_abs_probability=change['post_backward']['max_abs_probability'],
               dead_leaf_max_abs_logit=change['dead_leaf']['max_abs_logit'],
               dead_leaf_max_abs_probability=change['dead_leaf']['max_abs_probability'],
               other_max_abs_logit=change['other']['max_abs_logit'])
    for name, free in entry['free'].items():
        rows = entry['rows'][name]
        row[name] = dict(success=free['success'], ceiling=free['ceiling'],
                         backward_rate=free['backward_rate'],
                         turn_at_dead_leaf=rows['turn']['backward'],
                         resume_forward_untried=rows['resume']['forward_untried'],
                         resume_stop=rows['resume']['stop'],
                         resume_backward=rows['resume']['backward'],
                         recover_from_first_dead_leaf=rows['recover_from_first_dead_leaf'])
    return row


def mean_rows(rows):
    result = {}
    for name, value in rows[0].items():
        values = [row[name] for row in rows]
        if isinstance(value, dict):
            result[name] = mean_rows(values)
        elif isinstance(value, bool):
            result[name] = all(values)
        else:
            result[name] = fmean(values)
    return result


def run(args):
    config = {name: getattr(args, name) for name in DEFAULTS}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(
        config | dict(seeds=args.seeds, eval_start=EVAL_START, eval_draw_seed=EVAL_DRAW_SEED,
                      classes=CLASSES, move_cost=.01, optimizer='plain SGD, no clipping'),
        indent=2) + '\n')

    def log(entry):
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(json.dumps(entry, allow_nan=False) + '\n')
        free = ' '.join(f'{name}={value["success"]:.3f}' for name, value in entry['free'].items())
        change = entry['change']
        print(f'{config["arm"]}{" random-reward" if config["reward"] == "random" else ""} '
              f'seed {entry["seed"]} step {entry["step"]:5d} success {free} '
              f'kept {entry["since_last_eval"]["kept_share"]:.2f} '
              f'post-back dlogit {change["post_backward"]["max_abs_logit"]:.3g} '
              f'dead-leaf dlogit {change["dead_leaf"]["max_abs_logit"]:.3g}', flush=True)

    summary = dict(config=config, seeds={})
    for seed in args.seeds:
        table, evaluations = train(config, seed, log)
        summary['seeds'][str(seed)] = dict(
            start=final_row(evaluations[0]), final=final_row(evaluations[-1]),
            best_success={name: max(entry['free'][name]['success'] for entry in evaluations)
                          for name in evaluations[0]['free']},
            final_rows=evaluations[-1]['rows'],
            table={label(key): table.probabilities(key) for key in sorted(
                table.rows, key=label)},
            changed_rows=sorted(label(key) for key, row in table.rows.items()
                                if row != start_row(key, config)))
    summary['mean_start'] = mean_rows([entry['start'] for entry in summary['seeds'].values()])
    summary['mean_final'] = mean_rows([entry['final'] for entry in summary['seeds'].values()])
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    (args.output / 'PASSED').touch()
    print(json.dumps(summary['mean_final'], indent=2))


def check_abstraction():
    """Keys hide the goal, match the menu, and ``post_backward_only`` is exact on samples."""
    uniform = dict(DEFAULTS, p_forward=.34, p_backward_at_dead=.5, p_keep_backward=.34,
                   p_stop_after_return=.25)
    steps, seen_before, seen_after = 0, set(), set()
    for config, depth in ((dict(uniform, task='fork'), None), (dict(uniform, task='tree'), 1),
                          (dict(uniform, task='tree'), 2), (dict(uniform, task='tree'), 3)):
        for seed in range(300):
            first = make_task(config, seed, depth)
            other = next(leaf for leaf in first.graph.leaves if leaf != first.goal)
            second = type(first)(first.graph, other, first.budget)
            a, b, rng = Search(first), Search(second), Random(seed)
            while not first.done and not second.done:
                (key, letters), (key_b, letters_b) = a.observe(), b.observe()
                assert key == key_b and letters == letters_b
                assert set(available(key)) == set(letters)
                assert post_backward_only(key) <= first.backward
                (seen_after if first.backward else seen_before).add(key)
                name = rng.choice(available(key))
                code = rng.choice(letters[name])
                a.step(code)
                b.step(code)
                steps += 1
    assert not any(post_backward_only(key) for key in seen_before)
    only_after = seen_after - seen_before
    assert only_after and all(post_backward_only(key) or key[0] == 'leaf_dead'
                              for key in only_after), only_after
    return f'{steps} shared steps, {len(seen_before)} backward-free keys, ' \
           f'{len(only_after)} keys seen only after a backward move'


def check_gradient():
    """Analytic REINFORCE gradient against central finite differences of the objective."""
    config = dict(DEFAULTS, task='tree', p_forward=.5, p_backward_at_dead=.5,
                  p_keep_backward=.4, p_stop_after_return=.4)
    table, rng, worst, entries = Table(config), Random(3), 0., 0
    for key in [key for seed in range(6) for key, _ in rollout(
            Table(config), make_task(config, seed, 2), Random(seed), 3.)]:
        table.rows[key] = [rng.gauss(0, .5) for _ in available(key)]
    episodes = [make_task(config, 11, 2) for _ in range(12)]
    trajectories = [rollout(table, episode, rng, 1.7) for episode in episodes]
    assert any(episode.backward for episode in episodes)
    assert not all(episode.backward for episode in episodes)
    for arm in ARMS:
        retained, weights, status = select(episodes, arm, Random(5))
        assert status == 'active', (arm, status)
        grads = gradient(table, trajectories, retained, weights, 1.7)
        assert set(grads) == {key for index in retained for key, _ in trajectories[index]}
        if arm == 'masked':
            assert not any(post_backward_only(key) for key in grads)
        for key, row in table.rows.items():
            for position in range(len(row)):
                original, step = row[position], 1e-5
                row[position] = original + step
                above = objective(table, trajectories, retained, weights, 1.7)
                row[position] = original - step
                below = objective(table, trajectories, retained, weights, 1.7)
                row[position] = original
                numeric = (above - below) / (2 * step)
                analytic = grads.get(key, [0.] * len(row))[position]
                worst = max(worst, abs(numeric - analytic))
                entries += 1
                if key not in grads:
                    assert above == below
    assert worst < 1e-8, worst
    return f'{entries} logits x 3 arms, largest |analytic - numeric| = {worst:.2e}'


def check_arm(task, arm, groups, learning_rate, depths=(1, 2)):
    config = dict(DEFAULTS, task=task, arm=arm, groups=groups, learning_rate=learning_rate,
                  depths=depths, eval_every=groups)
    table, evaluations = train(config, 42)
    return config, table, evaluations


def check_random_reward():
    """Coin rewards are deterministic, leave the retained set alone and replace the statistics."""
    flips = [flip for group in range(1, 201) for flip in coin_rewards(42, group, 48)]
    assert set(flips) == {0, 1} and abs(fmean(flips) - .5) < .02
    assert coin_rewards(42, 7, 48) == coin_rewards(42, 7, 48) != coin_rewards(42, 8, 48)
    assert coin_rewards(43, 7, 48) != coin_rewards(42, 7, 48)
    config = dict(DEFAULTS, task='tree', p_forward=.5, p_backward_at_dead=.5,
                  p_keep_backward=.4, p_stop_after_return=.4)
    table, groups, active, dropped = Table(config), 0, 0, 0
    for seed in range(120):
        rng = Random(seed)
        episodes = [make_task(config, seed, 1 + seed % 3) for _ in range(24)]
        for episode in episodes:
            rollout(table, episode, rng, 1.7)
        before = [(episode.reward, episode.success, len(episode.trace)) for episode in episodes]
        backward = [i for i, episode in enumerate(episodes) if episode.backward]
        coins = coin_rewards(seed, 5, len(episodes))
        for arm in ('standard', 'masked', 'random-drop'):  # the counts below hold for the turn-mask arms
            real = select(episodes, arm, Random(f'drop:{seed}'))
            fake = select(episodes, arm, Random(f'drop:{seed}'), coins)
            retained = real[0]
            assert fake[0] == retained, 'random reward changed the retained set'
            assert len(retained) == len(episodes) - (len(backward) if arm != 'standard' else 0)
            if arm == 'masked':
                assert not set(retained) & set(backward)
            if arm != 'random-drop':
                assert real == advantages(episodes, arm == 'masked')
            kept = [coins[i] for i in retained]
            expected = 'too_few' if len(kept) < 2 else 'flat' if len(set(kept)) == 1 else 'active'
            assert fake[2] == expected
            if expected == 'active':
                mean, scale = fmean(kept), pstdev(kept)
                assert fake[1] == [(coin - mean) / scale for coin in kept]
                active += 1
            groups += 1
        dropped += len(backward)
        assert before == [(episode.reward, episode.success, len(episode.trace))
                          for episode in episodes]
    assert active and dropped
    return f'retained set unchanged by coin rewards in {groups} arm-groups ({active} active, ' \
           f'{dropped} backward rollouts); mean coin {fmean(flips):.3f}'


def check_task_reward_unchanged(groups=300):
    """--reward task reproduces the saved runs/tabular/fork-standard evaluations bit for bit."""
    saved = Path(__file__).resolve().parent.parent / 'runs/tabular/fork-standard'
    if not (saved / 'metrics.jsonl').exists():
        return f'skipped: {saved} not found'
    stored = json.loads((saved / 'config.json').read_text())
    config = dict(DEFAULTS, groups=groups)
    for name, value in config.items():
        if name in ('groups', 'reward'):
            continue
        other = stored[name]
        assert (tuple(other) if isinstance(other, list) else other) == value, (name, other, value)
    reference = [entry for entry in map(json.loads, (saved / 'metrics.jsonl').read_text()
                                        .splitlines()) if entry['seed'] == 42
                 and entry['step'] <= groups]
    _, evaluations = train(config, 42)
    explicit = train(dict(config, reward='task', groups=100), 42)[1]
    assert len(reference) == len(evaluations) == groups // config['eval_every'] + 1
    for old, new in zip(reference, evaluations, strict=True):
        new = json.loads(json.dumps(new, allow_nan=False))
        old.pop('seconds'), new.pop('seconds')
        assert old == new, (old['step'], 'task-reward run differs from the saved metrics')
    for old, new in zip(evaluations, explicit, strict=False):
        assert {**old, 'seconds': 0} == {**new, 'seconds': 0}
    different = train(dict(config, reward='random', groups=100), 42)[1][-1]
    assert different['change'] != evaluations[1]['change'] and different['reward'] == 'random'
    return f'{len(evaluations)} evaluations (steps 0..{groups}, seed 42) equal to the saved ' \
           f'fork-standard metrics.jsonl bit for bit; random reward differs'


def self_test():
    print('abstraction   ', check_abstraction())
    print('gradient      ', check_gradient())
    print('random reward ', check_random_reward())
    print('task reward   ', check_task_reward_unchanged())
    for task in ('fork', 'tree'):
        suite = 'fork' if task == 'fork' else 'depth2'
        config, table, evaluations = check_arm(task, 'masked', 600, DEFAULTS['learning_rate'])
        start, final = evaluations[0], evaluations[-1]
        post = [key for key in table.rows if post_backward_only(key)]
        assert len(post) >= 3
        assert all(table.rows[key] == start_row(key, config) for key in post)
        assert final['change']['post_backward'] == dict(
            rows=len(post), identical=True, max_abs_logit=0., max_abs_probability=0.)
        assert all(not post_backward_only(key) for key, row in table.rows.items()
                   if row != start_row(key, config))
        assert final['rows'][suite]['resume'] == start['rows'][suite]['resume']
        assert final['rows'][suite]['retreat'] == start['rows'][suite]['retreat']
        turn = (start['rows'][suite]['turn']['backward'], final['rows'][suite]['turn']['backward'])
        assert turn[1] != turn[0]
        print(f'masked {task:5s}  {len(post)} post-backward rows bit-for-bit unchanged after 600 '
              f'groups; turn at dead leaf {turn[0]:.3f} -> {turn[1]:.3f}; success '
              f'{start["free"][suite]["success"]:.3f} -> {final["free"][suite]["success"]:.3f}')
        config, table, evaluations = check_arm(task, 'standard', 600, DEFAULTS['learning_rate'])
        start, final = evaluations[0], evaluations[-1]
        change = final['change']['post_backward']
        assert not change['identical'] and change['max_abs_logit'] > .5
        success, top = final['free'][suite]['success'], ceiling(config, 2)
        assert success > top + .2, success
        assert final['rows'][suite]['resume']['forward_untried'] > \
            start['rows'][suite]['resume']['forward_untried'] + .2
        print(f'standard {task:5s} post-backward rows changed (max |dlogit| '
              f'{change["max_abs_logit"]:.2f}); success {start["free"][suite]["success"]:.3f} -> '
              f'{success:.3f} against a no-backtracking ceiling of {top:.2f}; resume '
              f'{start["rows"][suite]["resume"]["forward_untried"]:.3f} -> '
              f'{final["rows"][suite]["resume"]["forward_untried"]:.3f}')
    print('PASS')


def integers(text):
    return tuple(int(part) for part in text.split(','))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true', help='run the CPU self-test')
    commands = parser.add_subparsers(dest='command')
    runner = commands.add_parser('run')
    runner.add_argument('--task', choices=('fork', 'tree'), default=DEFAULTS['task'])
    runner.add_argument('--depths', type=integers, default=DEFAULTS['depths'],
                        help='tree training depths, cycled one per group')
    runner.add_argument('--eval-depths', type=integers, help='tree evaluation depths')
    runner.add_argument('--arm', choices=ARMS, default=DEFAULTS['arm'])
    runner.add_argument('--seeds', type=integers, default=(42, 43, 44))
    runner.add_argument('--reward', choices=REWARDS, default=DEFAULTS['reward'],
                        help='random: each rollout reward is an independent fair coin')
    runner.add_argument('--output', type=Path, required=True)
    runner.add_argument('--key-depth', choices=('yes', 'no'), default=DEFAULTS['key_depth'],
                        help='whether the node depth is part of the row key')
    for name in ('groups', 'rollouts', 'eval_every', 'eval_graphs', 'eval_replicates'):
        runner.add_argument('--' + name.replace('_', '-'), type=int, default=DEFAULTS[name])
    for name in ('temperature', 'learning_rate', 'p_forward', 'p_backward_at_dead',
                 'p_keep_backward', 'p_stop_after_return'):
        runner.add_argument('--' + name.replace('_', '-'), type=float, default=DEFAULTS[name])
    arguments = parser.parse_args()
    if arguments.command == 'run':
        run(arguments)
    elif arguments.self_test:
        self_test()
    else:
        parser.error('give --self-test or the run command')
