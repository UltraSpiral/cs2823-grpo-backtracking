"""Leaky turn mask: the turn mask of longrun, but each attempt it would drop is kept with probability --leak.

The turn mask (`longrun train masked`) drops every attempt with an executed backward move before the
group statistics and the loss. Here each such attempt is instead kept with probability `leak`, decided
by an independent coin per attempt. leak 0 is the turn mask; leak 1 is standard GRPO. Attempts without
a backward move are always kept. Everything else (rollouts, advantages, update, evaluation, logging) is
longrun.train unchanged; only longrun.select is replaced for the run.

The coin uses its own random stream, Random('leaky-turn:<seed>'), so it does not touch the streams of
the rollouts or of the other arms.

python -m backtracking.leaky train --leak 0.05 --checkpoint C --output O [longrun train options]
"""
import argparse
from pathlib import Path
from random import Random

from backtracking import longrun


def leaky_select(leak, seed):
    """A replacement for longrun.select: keep attempts without a backward move, and the rest with P = leak."""
    coin = Random(f'leaky-turn:{seed}')

    def select(episodes, arm, rng, rewards=None):
        assert arm == 'masked', arm
        retained = [i for i, episode in enumerate(episodes) if not episode.backward or coin.random() < leak]
        return longrun.retained_advantages(episodes, retained, rewards)

    return select


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    trained = commands.add_parser('train')
    trained.add_argument('--leak', type=float, required=True,
                         help='probability of keeping an attempt that contains a backward move')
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
    trained.add_argument('--save-checkpoint', action='store_true')
    args = parser.parse_args()
    assert 0 <= args.leak <= 1, args.leak
    # The options below are fixed at the values every fork run of the project used.
    args.arm, args.reward, args.update, args.token_budget = 'masked', 'task', 'fast', 3000
    args.step_mask, args.system, args.probe_turned = 'none', 'instructed', False
    longrun.select = leaky_select(args.leak, args.seed)
    longrun.train(args)
