"""A start that prefers re-entering the searched branch (Phase 8).

Short extra SFT from an existing plain start on one new kind of example: back at the fork after a
dead end and the walk back, take a letter into the branch just searched. The start's own SFT pool
of the same graphs is sampled beside it (as `fork_start patch --mix`), so the rest is rehearsed.
The state is the one the longrun fork probe measures (`fork_return`): dead_end(seed), then the
canonical walk back to the fork.

Checked and saved at every step in --check-at with the same measurements as fork_start.patch:
longrun.evaluate (free search, dead-leaf and fork probabilities, forced return), success after a
forced turn, and the menu-permutation lambdas (post-goal suite).

python -m backtracking.searched_start patch --init C --seed 43 --output O --check-at 8,16,32
"""
import argparse
import json
from pathlib import Path
from random import Random


def habit_row(model, graph_seed, letter):
    """(prompt, action index) for "at the fork after a dead end, re-enter the searched branch"."""
    from backtracking.env import ACTIONS, dead_end

    episode, back = dead_end(graph_seed)
    for target in back:
        episode.step(episode.toward(target))
    assert episode.node == episode.graph.fork and not episode.done and not episode.success
    tried = episode.trace[1]['target']
    codes = [code for code, move in episode.options().items() if move[1] == 'forward' and move[2] == tried]
    assert len(codes) == 2, codes
    code = codes[0] if letter == 'canonical' else Random(f'searched-habit:{graph_seed}').choice(codes)
    return model.prompt(episode), ACTIONS.index(code)


def patch(args):
    import torch

    from backtracking.debiased import examples, graph_seed_start, STOP_STRIDE
    from backtracking.fork_start import turned_success
    from backtracking.longrun import evaluate, permutation_lambdas
    from backtracking.neutral import load
    from backtracking.policy import fit_format, save

    sft = json.loads(args.manifest.read_text())['sft']
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(
        vars(args) | dict(torch_version=torch.__version__, gpu=torch.cuda.get_device_name()),
        default=str, indent=2) + '\n')

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        print(line[:900], flush=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    policy = load(args.init, args.system)
    start = graph_seed_start(args.seed)

    def rows(model, graph_seed):
        out = [habit_row(model, graph_seed, args.letter)] * args.repeat
        pool = examples(model, 'canonical', graph_seed, early_stop=(graph_seed - start) % STOP_STRIDE == 0)
        return out + [(row['prompt'], row['action']) for row in pool]

    def check(step):
        if step not in args.check_at:
            return False
        out = args.output / f'step-{step}'
        out.mkdir()
        with torch.no_grad():
            result = evaluate(policy)
            result['turned'] = turned_success(policy)
            lambdas = permutation_lambdas(policy, args.permutation, out / 'permutation.jsonl.gz', ('post_goal',))
        save(policy, out / 'checkpoint')
        log('check', step=step, permutation=lambdas, **result)
        return False

    fit_format(policy, args.seed, max(args.check_at), sft['batch_size'], make_examples=rows,
               graph_count=sft['sft_graphs'], stop_after_step=check)
    (args.output / 'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    patched = commands.add_parser('patch')
    patched.add_argument('--init', type=Path, required=True)
    patched.add_argument('--seed', type=int, required=True)
    patched.add_argument('--output', type=Path, required=True)
    patched.add_argument('--check-at', type=lambda text: [int(x) for x in text.split(',')], required=True)
    patched.add_argument('--repeat', type=int, default=1, help='copies of the habit row per graph')
    patched.add_argument('--letter', choices=('canonical', 'random'), default='canonical',
                         help='which of the two letters into the searched branch is the target')
    patched.add_argument('--system', choices=('instructed', 'neutral'), default='instructed')
    patched.add_argument('--manifest', type=Path, default=Path('runs/debiased-start/manifest.json'))
    patched.add_argument('--permutation', type=Path, default=Path('runs/permutation-test/manifest.json'))
    patch(parser.parse_args())
