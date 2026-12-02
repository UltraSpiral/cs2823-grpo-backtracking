"""Long GRPO runs on the single-fork graph from a content-reading start, with learning curves.

Three arms share the rollout and update code of backtracking.policy:
  standard     every rollout enters the group statistics and the loss;
  masked       every rollout with an executed backward move is dropped first (env.advantages);
  random-drop  the same number of rollouts as the mask would drop in this group is dropped, chosen
               uniformly at random, so the arm matches the mask's batch size but not its content.

Every `--eval-every` groups the policy is scored at temperature 1.0 on fixed held-out graphs:
free search (success, and what happens after a dead end), the exact action probabilities at the
dead leaf (backward, STOP, off-menu), and the forced-return suite. With `--permutation` the
menu-permutation test is scored before and after training.

python -m backtracking.longrun train <arm> --checkpoint C --output O [options]
"""
import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean, pstdev

import torch

from backtracking.env import ACTIONS, advantages, dead_end, STOP, task
from backtracking.fast import fast_update
from backtracking.policy import group_metrics, Policy, rollout, save, update


ARMS = ('standard', 'masked', 'random-drop', 'resume-masked', 'random-drop-resume')


EVAL_START = 7_000_000


EVAL_GRAPHS = 128


EVAL_REPLICATES = 4


EVAL_DRAW_SEED = 75_000


def retained_advantages(episodes, retained, rewards=None):
    """env.advantages for a given retained set: population-standardized rewards, or a skip status.

    `rewards` (one per episode) replaces the task reward, for the random-reward control."""
    if len(retained) < 2:
        return retained, [], 'too_few'
    rewards = [episodes[i].reward if rewards is None else rewards[i] for i in retained]
    scale = pstdev(rewards)
    if not scale:
        return retained, [], 'flat'
    mean = fmean(rewards)
    return retained, [(reward - mean) / scale for reward in rewards], 'active'


def resumed(episode):
    """True if the attempt enters a branch of the fork after having entered the other one.

    That move is the resume of backtracking: back at the fork, take the branch not yet tried."""
    fork, entered = episode.graph.fork, set()
    for move in episode.trace:
        if move['direction'] == 'forward' and move['source'] == fork:
            if entered and move['target'] not in entered:
                return True
            entered.add(move['target'])
    return False


def select(episodes, arm, rng, rewards=None):
    if arm == 'resume-masked':  # drop every attempt that contains a resume, successful or not
        return retained_advantages(episodes, [i for i, e in enumerate(episodes) if not resumed(e)], rewards)
    if arm == 'random-drop-resume':  # the same number dropped, chosen at random
        dropped = sum(map(resumed, episodes))
        return retained_advantages(episodes, sorted(rng.sample(range(len(episodes)), len(episodes) - dropped)),
                                   rewards)
    if arm != 'random-drop':
        if rewards is None:
            return advantages(episodes, arm == 'masked')
        retained = [i for i, episode in enumerate(episodes) if arm != 'masked' or not episode.backward]
        return retained_advantages(episodes, retained, rewards)
    dropped = sum(episode.backward for episode in episodes)
    retained = sorted(rng.sample(range(len(episodes)), len(episodes) - dropped))
    return retained_advantages(episodes, retained, rewards)


STEP_MASKS = ('none', 'before', 'after', 'random')


def step_multipliers(episode, mode, rng):
    """One 0/1 multiplier per move of a rollout: which moves may enter the update.

    'before' keeps the moves before the first executed backward move (all moves if there is none);
    'after' keeps the first backward move and everything after it (nothing if there is none);
    'random' keeps as many moves as 'before' would, at random positions of the same rollout."""
    count = len(episode.trace)
    first = next((i for i, move in enumerate(episode.trace) if move['direction'] == 'backward'), count)
    if mode == 'before':
        return [1.] * first + [0.] * (count - first)
    if mode == 'after':
        return [0.] * first + [1.] * (count - first)
    assert mode == 'random', mode
    kept = set(rng.sample(range(count), first))
    return [float(i in kept) for i in range(count)]


def coin_rewards(seed, group, count):
    """Random-reward control: an independent fair coin per rollout, unrelated to what it did."""
    coin = Random(f'random-reward:{seed}:{group}')
    return [coin.randint(0, 1) for _ in range(count)]


def dead_leaf_probabilities(policy, seeds):
    """Exact probability of a backward letter, STOP, and an off-menu letter at the dead leaf."""
    states = [dead_end(seed)[0] for seed in seeds]
    rows = []
    for start in range(0, len(states), 32):
        chunk = states[start:start + 32]
        probabilities = policy.logits([policy.prompt(e) for e in chunk]).softmax(dim=-1).tolist()
        for episode, p in zip(chunk, probabilities, strict=True):
            options = episode.options()
            backward = sum(p[ACTIONS.index(code)] for code, move in options.items()
                           if move[1] == 'backward')
            forward = sum(p[ACTIONS.index(code)] for code, move in options.items()
                          if move[1] == 'forward')
            stop = p[ACTIONS.index(STOP)]
            rows.append(dict(backward=backward, forward=forward, stop=stop,
                             invalid=1 - backward - forward - stop))
    return {name: fmean(row[name] for row in rows) for name in rows[0]}


def fork_return_probabilities(policy, seeds):
    """Exact probabilities at the fork after a dead end and the walk back (canonical letters):
    the untried branch, the branch just searched, the backward edge, STOP, an off-menu letter."""
    states = []
    for seed in seeds:
        episode, back = dead_end(seed)
        for target in back:
            episode.step(episode.toward(target))
        assert episode.node == episode.graph.fork and not episode.done
        states.append((episode, episode.trace[1]['target']))
    rows = []
    for start in range(0, len(states), 32):
        chunk = states[start:start + 32]
        probabilities = policy.logits([policy.prompt(e) for e, _ in chunk]).softmax(dim=-1).tolist()
        for (episode, tried), p in zip(chunk, probabilities, strict=True):
            mass = Counter()
            for code, (_, direction, target) in episode.options().items():
                kind = 'backward' if direction == 'backward' else 'tried' if target == tried else 'untried'
                mass[kind] += p[ACTIONS.index(code)]
            assert set(mass) == {'backward', 'tried', 'untried'}, mass
            stop = p[ACTIONS.index(STOP)]
            rows.append(dict(mass, stop=stop, invalid=1 - sum(mass.values()) - stop))
    return {name: fmean(row[name] for row in rows) for name in rows[0]}


def free_search(policy, seeds):
    """Sampled free search with fixed uniform draws; outcomes split by whether a dead leaf was reached."""
    generator = torch.Generator().manual_seed(EVAL_DRAW_SEED)
    totals = Counter()
    for start in range(0, len(seeds), 8):
        episodes = [task(seed) for seed in seeds[start:start + 8] for _ in range(EVAL_REPLICATES)]
        draws = torch.rand((len(episodes), 14), generator=generator).to(policy.codes.device)
        rollout(policy, episodes, uniforms=draws)
        for episode in episodes:
            dead = [leaf for leaf in episode.graph.leaves if leaf != episode.goal]
            at_dead = next((i for i, move in enumerate(episode.trace) if move['target'] in dead
                            and move['direction'] == 'forward'), None)
            totals['rollouts'] += 1
            totals['success'] += episode.success
            totals['moves'] += len(episode.trace)
            totals['invalid'] += sum(move['direction'] == 'invalid' for move in episode.trace)
            totals['stopped'] += episode.trace[-1]['direction'] == 'stop'
            totals['backward_any'] += episode.backward
            if at_dead is None:
                continue
            after = episode.trace[at_dead + 1:]
            totals['dead'] += 1
            totals['dead_turned'] += any(move['direction'] == 'backward' for move in after)
            totals['dead_returned'] += any(move['direction'] == 'backward'
                                           and move['target'] == episode.graph.fork for move in after)
            totals['dead_success'] += episode.success
            totals['dead_stopped'] += episode.trace[-1]['direction'] == 'stop'
    n, dead = totals['rollouts'], max(totals['dead'], 1)
    return dict(free_success=totals['success'] / n, valid_rate=1 - totals['invalid'] / totals['moves'],
                stop_rate=totals['stopped'] / n, backward_rate=totals['backward_any'] / n,
                dead_rate=totals['dead'] / n, turn_after_dead=totals['dead_turned'] / dead,
                fork_after_dead=totals['dead_returned'] / dead,
                success_after_dead=totals['dead_success'] / dead,
                stop_after_dead=totals['dead_stopped'] / dead, counts=dict(totals))


@torch.no_grad()
def evaluate(policy):
    from backtracking.pilot import CALIBRATION_START, forced_suite

    seeds = list(range(EVAL_START, EVAL_START + EVAL_GRAPHS))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        forced = forced_suite(policy, 3, 14, CALIBRATION_START)
        return dict(free=free_search(policy, seeds), dead_leaf=dead_leaf_probabilities(policy, seeds),
                    fork_return=fork_return_probabilities(policy, seeds),
                    forced_return={name: count / sum(forced.values()) for name, count in forced.items()})


def permutation_lambdas(policy, manifest_path, output, suites=None):
    """Menu-permutation lambdas. `suites` limits the test (('post_goal',) takes a sixth of the time)."""
    from backtracking import debiased
    from backtracking.debiased import lambdas, score

    manifest = json.loads(manifest_path.read_text())
    every = debiased.SUITES
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        with gzip.open(output, 'wt') as handle:
            try:
                debiased.SUITES = tuple(suites or every)
                rows = score(policy, manifest, handle)
                result = lambdas(rows)
            finally:
                debiased.SUITES = every
    out = dict(post_goal_return=result['post_goal']['backward_interior']['lambda']['class'],
               post_goal_forward=result['post_goal']['forward_interior']['lambda']['class'])
    if 'audit' in result:
        out.update(audit=result['audit']['all']['lambda']['class'])
    if 'nested' in result:
        out.update(nested=result['nested']['all']['lambda']['class'])
    return out


def train(args):
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(
        vars(args) | dict(kl=0, move_cost=.01, clip=[.8, 1.2], grad_clip=1., weight_decay=.01,
                          eval_start=EVAL_START, eval_graphs=EVAL_GRAPHS,
                          eval_replicates=EVAL_REPLICATES, torch_version=torch.__version__,
                          gpu=torch.cuda.get_device_name()), default=str, indent=2) + '\n')

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        if event != 'trajectories':
            print(line[:600], flush=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    from backtracking.neutral import load
    policy = load(args.checkpoint, args.system)
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=args.learning_rate, fused=True)
    rng = Random(f'longrun-drop:{args.seed}')
    step_rng = Random(f'longrun-steps:{args.seed}')
    started = time.monotonic()
    suites = None if args.permutation_suites == 'all' else ('post_goal',)
    if args.permutation and not args.permutation_end_only:
        log('permutation', step=0, **permutation_lambdas(policy, args.permutation,
                                                         args.output / 'permutation-start.jsonl.gz', suites))
    def checked():
        result = evaluate(policy)
        if args.probe_turned:  # success of free search after one forced backward move at the dead leaf
            from backtracking.fork_start import turned_success
            with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                result['turned'] = turned_success(policy)
        return result

    log('eval', step=0, seconds=0, **checked())
    counts = Counter()
    for group in range(1, args.groups + 1):
        graph_seed = args.seed * 100_000 + group
        episodes = [task(graph_seed) for _ in range(args.rollouts)]
        actions, _ = rollout(policy, episodes, temperature=args.temperature)
        rewards = coin_rewards(args.seed, group, len(episodes)) if args.reward == 'random' else None
        retained, weights, status = select(episodes, args.arm, rng, rewards)
        metrics = group_metrics(episodes, retained, status)
        if status == 'active':
            step = fast_update if args.update == 'fast' else update
            extra = dict(token_budget=args.token_budget) if args.update == 'fast' else {}
            if args.step_mask != 'none':
                assert args.update == 'fast', 'the step mask needs --update fast'
                assert all(len(actions[i]) == len(episodes[i].trace) for i in retained)
                extra['step_weights'] = {i: step_multipliers(episodes[i], args.step_mask, step_rng)
                                         for i in retained}
                moves = sum(len(m) for m in extra['step_weights'].values())
                metrics['kept_moves'] = sum(map(sum, extra['step_weights'].values())) / moves
                if metrics['kept_moves'] == 0:
                    # No move left to update: skip the optimizer step (it would still apply decay and momentum).
                    status = metrics['status'] = 'no_moves'
            if status == 'active':
                metrics.update(step(policy, optimizer, actions, retained, weights, args.batch_size,
                                    temperature=args.temperature, normalizer=len(retained), **extra))
        counts[status] += 1
        retained_set = set(retained)
        log('group', arm=args.arm, group=group, seconds=round(time.monotonic() - started),
            retained_success=sum(episodes[i].success for i in retained),
            mean_length=fmean(len(episode.trace) for episode in episodes), **metrics)
        log('trajectories', group=group, graph_seed=graph_seed, episodes=[
            dict(actions=''.join(move['action'] for move in episode.trace), success=episode.success,
                 backward=episode.backward, resumed=resumed(episode), retained=i in retained_set)
            for i, episode in enumerate(episodes)])
        if group % args.eval_every == 0 or group == args.groups:
            log('eval', step=group, seconds=round(time.monotonic() - started), **checked())
    if args.permutation:
        log('permutation', step=args.groups, **permutation_lambdas(
            policy, args.permutation, args.output / 'permutation-end.jsonl.gz', suites))
    log('summary', arm=args.arm, groups=args.groups, seconds=round(time.monotonic() - started),
        **{f'{status}_groups': counts[status] for status in ('active', 'flat', 'too_few', 'no_moves')})
    if args.save_checkpoint:
        save(policy, args.output / 'checkpoint')
    (args.output / 'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    trained = commands.add_parser('train')
    trained.add_argument('arm', choices=ARMS)
    trained.add_argument('--checkpoint', type=Path, required=True)
    trained.add_argument('--output', type=Path, required=True)
    trained.add_argument('--seed', type=int, default=42)
    trained.add_argument('--groups', type=int, default=300)
    trained.add_argument('--rollouts', type=int, default=48)
    trained.add_argument('--batch-size', type=int, default=16)
    trained.add_argument('--temperature', type=float, default=1.7)
    trained.add_argument('--learning-rate', type=float, default=3e-6)
    trained.add_argument('--eval-every', type=int, default=25)
    trained.add_argument('--permutation', type=Path)
    trained.add_argument('--permutation-suites', choices=('all', 'post_goal'), default='all')
    trained.add_argument('--permutation-end-only', action='store_true')
    trained.add_argument('--reward', choices=('task', 'random'), default='task')
    trained.add_argument('--update', choices=('fast', 'reference'), default='fast')
    trained.add_argument('--token-budget', type=int, default=3000)
    trained.add_argument('--save-checkpoint', action='store_true')
    trained.add_argument('--step-mask', choices=STEP_MASKS, default='none',
                         help='which moves of each retained rollout enter the update (see step_multipliers)')
    trained.add_argument('--system', choices=('instructed', 'neutral'), default='instructed',
                         help='system prompt: the original one, or one that does not mention dead ends')
    trained.add_argument('--probe-turned', action='store_true',
                         help='also log success after a forced turn at the dead leaf at every evaluation')
    train(parser.parse_args())
