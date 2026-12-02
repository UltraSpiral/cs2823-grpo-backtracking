"""GRPO on hidden trees with a depth curriculum: backtracking.longrun on backtracking.tree.

Each group is 48 rollouts on one tree. The depth cycles through --depths by group index and the
graph seed is seed * 100_000 + group. Arms, as in longrun:
  standard     every rollout enters the group statistics and the loss;
  masked       every rollout with an executed backward move is dropped first;
  random-drop  the same number of rollouts as the mask would drop in this group is dropped, chosen
               uniformly at random.
With `--reward random` every rollout's reward is replaced by an independent coin flip before the
group statistics are computed; the arm's drop rule still reads the real trajectories.

Every `--eval-every` groups, and at step 0, the policy is scored at temperature 1.0 at each depth in
--eval-depths: free search on fixed held-out trees (success against the no-backtracking ceiling,
what happens after a dead leaf, retreat labels) and the exact action probabilities at the forced
states (turn at a dead leaf, climb from an exhausted fork, resume at the fork after a return).

python -m backtracking.tree_run train <arm> --checkpoint C --output O [options]     (GPU)
python -m backtracking.tree_run --self-test                                         (CPU, no torch)
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean, pstdev

from backtracking import tree
from backtracking.env import advantages
from backtracking.tree_start import EVAL_GRAPHS, evaluate, free_summary, PROMPTS, TreePolicy


ARMS = ('standard', 'masked', 'random-drop')


REWARDS = ('task', 'random')


def depth_for(group, depths):
    """Depth of a group (numbered from 1): the listed depths in order, repeated."""
    return depths[(group - 1) % len(depths)]


def coin_rewards(seed, group, count):
    """The random-reward control: one fair coin per rollout, fixed by the run seed and the group."""
    coin = Random(f'random-reward:{seed}:{group}')
    return [coin.randrange(2) for _ in range(count)]


def choose(episodes, arm, rng, rewards=None):
    """longrun.select with an optional substitute reward: retained rollouts, their weights, a status.

    The retained set follows the arm's rule on the real trajectories and never reads a reward. The
    weights are the rewards (each episode's own, or `rewards[i]` when given) standardized over the
    retained set, as env.advantages does. Nothing in the episodes is changed.
    """
    if arm == 'random-drop':
        dropped = sum(episode.backward for episode in episodes)
        retained = sorted(rng.sample(range(len(episodes)), len(episodes) - dropped))
    else:
        retained = [i for i, episode in enumerate(episodes) if not (arm == 'masked' and episode.backward)]
    if len(retained) < 2:
        return retained, [], 'too_few'
    values = [episodes[i].reward if rewards is None else rewards[i] for i in retained]
    scale = pstdev(values)
    if not scale:
        return retained, [], 'flat'
    mean = fmean(values)
    return retained, [(value - mean) / scale for value in values], 'active'


def train(args):
    import torch

    from backtracking.fast import fast_update
    from backtracking.policy import group_metrics, rollout, save, update

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(
        vars(args) | dict(kl=0, move_cost=.01, clip=[.8, 1.2], grad_clip=1., weight_decay=.01,
                          budgets={str(depth): tree.turn_cap(args.k, depth)
                                   for depth in sorted({*args.depths, *args.eval_depths})},
                          eval_replicates=4, torch_version=torch.__version__,
                          gpu=torch.cuda.get_device_name()), default=str, indent=2) + '\n')

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        if event != 'trajectories':
            print(line[:2000 if event == 'eval' else 600], flush=True)

    def score():
        with torch.no_grad():
            return evaluate(policy, args.k, args.eval_depths, args.eval_graphs)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    policy = TreePolicy(args.checkpoint, args.prompt)
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=args.learning_rate, fused=True)
    rng = Random(f'tree-drop:{args.seed}')
    started = time.monotonic()
    log('eval', step=0, seconds=0, depths=score())
    counts = Counter()
    for group in range(1, args.groups + 1):
        depth = depth_for(group, args.depths)
        graph_seed = args.seed * 100_000 + group
        episodes = [tree.task(graph_seed, k=args.k, depth=depth) for _ in range(args.rollouts)]
        actions, _ = rollout(policy, episodes, temperature=args.temperature)
        rewards = coin_rewards(args.seed, group, args.rollouts) if args.reward == 'random' else None
        retained, weights, status = choose(episodes, args.arm, rng, rewards)
        metrics = group_metrics(episodes, retained, status)
        if status == 'active':
            step = fast_update if args.update == 'fast' else update
            metrics.update(step(policy, optimizer, actions, retained, weights, args.batch_size,
                                temperature=args.temperature, normalizer=len(retained),
                                **(dict(token_budget=args.token_budget) if args.update == 'fast' else {})))
        counts[status] += 1
        retained_set = set(retained)
        log('group', arm=args.arm, reward=args.reward, group=group, depth=depth,
            seconds=round(time.monotonic() - started), kept=len(retained) / args.rollouts,
            successes=sum(episode.success for episode in episodes),
            retained_success=sum(episodes[i].success for i in retained),
            backward_rollouts=sum(episode.backward for episode in episodes),
            mean_length=fmean(len(episode.trace) for episode in episodes), **metrics)
        log('trajectories', group=group, graph_seed=graph_seed, depth=depth, episodes=[
            dict(actions=''.join(move['action'] for move in episode.trace), success=episode.success,
                 backward=episode.backward, retained=i in retained_set,
                 **({} if rewards is None else dict(reward=rewards[i])))
            for i, episode in enumerate(episodes)])
        if group % args.eval_every == 0 or group == args.groups:
            log('eval', step=group, seconds=round(time.monotonic() - started), depths=score())
    log('summary', arm=args.arm, reward=args.reward, groups=args.groups,
        seconds=round(time.monotonic() - started),
        **{f'{status}_groups': counts[status] for status in ('active', 'flat', 'too_few')})
    if args.save_checkpoint:
        save(policy, args.output / 'checkpoint')
    (args.output / 'PASSED').touch()


def self_test():
    assert [depth_for(group, (1, 2)) for group in range(1, 7)] == [1, 2, 1, 2, 1, 2]
    assert [depth_for(group, (2,)) for group in range(1, 4)] == [2, 2, 2]
    assert [depth_for(group, (1, 2, 3)) for group in range(1, 8)] == [1, 2, 3, 1, 2, 3, 1]
    assert Counter(depth_for(group, (1, 2)) for group in range(1, 301)) == {1: 150, 2: 150}
    print('depth cycling    groups 1.. take the listed depths in order')

    flips = [flip for group in range(1, 201) for flip in coin_rewards(42, group, 48)]
    assert set(flips) == {0, 1} and abs(fmean(flips) - .5) < .02
    assert coin_rewards(42, 7, 48) == coin_rewards(42, 7, 48) != coin_rewards(42, 8, 48)
    assert coin_rewards(43, 7, 48) != coin_rewards(42, 7, 48) and coin_rewards(42, 7, 48)[:8] == coin_rewards(42, 7, 8)
    print(f'coin rewards     deterministic in (seed, group); mean {fmean(flips):.3f} over 9600 flips')

    try:
        from backtracking.longrun import select
    except ImportError:
        select = None
    seen, masked_dropped = Counter(), 0
    for k, depth in tree.SHAPES:
        for seed in range(60):
            mix = Random(seed)
            walkers = (tree.search, tree.forward_only, tree.forward_only, tree.random_walk)
            episodes = [mix.choice(walkers)(tree.task(1000 * seed + depth, k=k, depth=depth), mix)
                        for _ in range(24)]
            if seed % 10 == 0:
                episodes = [tree.forward_only(tree.task(seed, k=k, depth=depth), Script()) for _ in range(24)]
            before = [(episode.reward, episode.success, len(episode.trace)) for episode in episodes]
            backward = [i for i, episode in enumerate(episodes) if episode.backward]
            coins = coin_rewards(seed, depth, len(episodes))
            for arm in ARMS:
                real = choose(episodes, arm, Random(f'drop:{seed}'))
                fake = choose(episodes, arm, Random(f'drop:{seed}'), coins)
                retained = real[0]
                assert fake[0] == retained, 'random reward changed the retained set'
                assert len(retained) == len(episodes) - (len(backward) if arm != 'standard' else 0)
                if arm != 'random-drop':
                    assert real == advantages(episodes, arm == 'masked')
                if arm == 'masked':
                    assert not set(retained) & set(backward)
                    assert all(move['direction'] != 'backward' for i in retained for move in episodes[i].trace)
                    masked_dropped += len(backward)
                if arm == 'random-drop':
                    assert retained == sorted(set(retained)) and set(retained) <= set(range(len(episodes)))
                    other = choose(episodes, arm, Random(f'drop:{seed + 1}'))[0]
                    seen['random-drop differs from mask'] += bool(backward) and set(retained) & set(backward) != set()
                    seen['random-drop draws differ'] += bool(backward) and other != retained
                if select is not None:
                    assert real == select(episodes, arm, Random(f'drop:{seed}'))
                kept = [coins[i] for i in retained]
                expected = ('too_few' if len(kept) < 2 else 'flat' if len(set(kept)) == 1 else 'active')
                assert fake[2] == expected
                if expected == 'active':
                    mean, scale = fmean(kept), pstdev(kept)
                    assert fake[1] == [(coin - mean) / scale for coin in kept]
                    assert abs(fmean(fake[1])) < 1e-9 and abs(pstdev(fake[1]) - 1) < 1e-9
                    assert len({round(w, 9) for w in fake[1]}) == 2
                    assert all((w > 0) == bool(coin) for w, coin in zip(fake[1], kept))
                else:
                    assert fake[1] == []
                seen[arm, 'task', real[2]] += 1
                seen[arm, 'random', fake[2]] += 1
            assert before == [(episode.reward, episode.success, len(episode.trace)) for episode in episodes]
    assert masked_dropped and seen['random-drop differs from mask'] and seen['random-drop draws differ']
    assert all(seen[arm, 'task', 'active'] and seen[arm, 'random', 'active'] for arm in ARMS)
    assert seen['standard', 'task', 'flat'] or seen['masked', 'task', 'flat']
    few = [tree.search(tree.task(seed, k=2, depth=3), Random(seed)) for seed in range(40)]
    few = [episode for episode in few if episode.backward][:6]
    assert choose(few, 'masked', None) == ([], [], 'too_few') == choose(few, 'masked', None, [0, 1] * 3)
    assert choose(few, 'standard', None, [1] * 6)[2] == 'flat'
    assert choose(few, 'standard', None, [0, 1] * 3)[2] == 'active'
    print('selection        360 groups x 3 arms: standard and masked equal env.advantages; masked keeps no '
          'backward rollout;')
    print('                 random-drop keeps the same number; coin rewards keep each arm\'s retained set and')
    print('                 standardize over it; episodes unchanged;',
          'longrun.select agrees' if select else 'longrun.select not compared (no torch)')
    print('                 statuses', {f'{arm}/{reward}': {status: seen[arm, reward, status]
                                                           for status in ('active', 'flat', 'too_few')}
                                        for arm in ARMS for reward in REWARDS})

    print('eval aggregation (tree_start.free_summary, 300 graphs x 4)')
    for k, depth in ((2, 1), (2, 2), (2, 3)):
        rng = Random(depth)
        tasks = lambda: (tree.task(seed, k=k, depth=depth) for seed in range(300) for _ in range(4))
        found = free_summary([tree.search(episode, rng) for episode in tasks()])
        blind = free_summary([tree.forward_only(episode, rng) for episode in tasks()])
        halting = free_summary([halt_after_turn(episode, rng) for episode in tasks()])
        assert found['success'] == 1 and found['turn_after_dead'] == 1 and found['stop_after_dead'] == 0
        assert found['retreats']['perfect'] == sum(found['retreats'].values()) > 0
        assert abs(blind['success'] - 1 / k ** depth) < .05 and blind['ceiling'] == 1 / k ** depth
        assert blind['turn_after_dead'] == 0 and blind['stop_after_dead'] == 1 and blind['backward_rate'] == 0
        assert abs(halting['success'] - 1 / k ** depth) < .05 and halting['turn_after_dead'] == 1
        assert halting['stop_after_dead'] == 1 and halting['success_after_dead'] == 0
        assert halting['retreats'] == dict.fromkeys(tree.LABELS, 0) | dict(wrong_resume=halting['counts']['dead'])
        print(f'  k={k} depth={depth}: depth-first {found["success"]:.3f}, forward-only {blind["success"]:.4f} '
              f'(ceiling {blind["ceiling"]:.4f}), turn-then-stop retreats {halting["retreats"]}')
    print('PASS')


class Script:
    """A generator stand-in that always takes the first choice."""

    def choice(self, items):
        return items[0]


def halt_after_turn(episode, rng):
    """Forward to a leaf, one backward move at a dead leaf, then STOP: a turn with no retreat or resume."""
    tree.forward_only(episode, Script() if rng is None else rng)
    if not episode.success:
        episode.trace.pop()
        episode.done = False
        episode.step(next(code for code, move in episode.options().items() if move[1] == 'backward'))
        episode.step(tree.STOP)
    return episode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if '--self-test' in sys.argv[1:]:
        self_test()
        sys.exit()
    numbers = lambda text: [int(part) for part in text.split(',')]
    commands = parser.add_subparsers(dest='command', required=True)
    trained = commands.add_parser('train')
    trained.add_argument('arm', choices=ARMS)
    trained.add_argument('--checkpoint', type=Path, required=True)
    trained.add_argument('--output', type=Path, required=True)
    trained.add_argument('--k', type=int, default=2)
    trained.add_argument('--depths', type=numbers, default=[1, 2])
    trained.add_argument('--seed', type=int, default=42)
    trained.add_argument('--groups', type=int, default=300)
    trained.add_argument('--rollouts', type=int, default=48)
    trained.add_argument('--batch-size', type=int, default=16)
    trained.add_argument('--temperature', type=float, default=1.7)
    trained.add_argument('--learning-rate', type=float, default=3e-6)
    trained.add_argument('--eval-every', type=int, default=25)
    trained.add_argument('--reward', choices=REWARDS, default='task')
    trained.add_argument('--prompt', choices=PROMPTS, default='neutral')
    trained.add_argument('--save-checkpoint', action='store_true')
    trained.add_argument('--eval-depths', type=numbers, default=[1, 2, 3])
    trained.add_argument('--eval-graphs', type=int, default=EVAL_GRAPHS)
    trained.add_argument('--update', choices=('fast', 'reference'), default='fast')
    trained.add_argument('--token-budget', type=int, default=3000)
    train(parser.parse_args())
