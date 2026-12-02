"""The debiased-start recipe with light checks, to build more single-fork starts quickly.

Same pool (debiased.examples, canonical or random letter rule, early stop on every 8th graph), same
optimizer and sampling (policy.fit_format), same base model as `debiased run`. What differs is the
checking: `debiased run` spends about ten minutes per check on scouts and suites this project does
not use and saves a checkpoint only at a "selected" step or the last one. Here every step in
--save-at gets the longrun evaluation (free search, dead-leaf probabilities, forced return), the
menu-permutation lambdas, and a saved checkpoint.

python -m backtracking.fork_start run --seed 45 --output runs/runpod/fork-starts/canonical-seed45
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path


def turned_success(policy, graphs=128, replicates=4):
    """Success of free search continued from the dead leaf after one forced backward move.

    This is what an induced turn would unlock: the model's own retreat and resume, given the turn.
    Same held-out graphs as the longrun evaluation; fixed draws."""
    import torch

    from backtracking.env import dead_end
    from backtracking.longrun import EVAL_DRAW_SEED, EVAL_START
    from backtracking.policy import rollout

    generator = torch.Generator().manual_seed(EVAL_DRAW_SEED + 1)
    wins = total = stops = 0
    for start in range(0, graphs, 8):
        episodes = []
        for seed in range(EVAL_START + start, EVAL_START + min(start + 8, graphs)):
            for _ in range(replicates):
                episode, back = dead_end(seed)
                episode.step(episode.toward(back[0]))
                assert episode.backward and not episode.done
                episodes.append(episode)
        draws = torch.rand((len(episodes), 14), generator=generator).to(policy.codes.device)
        rollout(policy, episodes, uniforms=draws)
        wins += sum(e.success for e in episodes)
        stops += sum(e.trace[-1]['direction'] == 'stop' for e in episodes)
        total += len(episodes)
    return dict(success=wins / total, stop=stops / total, rollouts=total)


def run(args):
    import torch

    from backtracking.debiased import digest, examples, graph_seed_start, STOP_STRIDE
    from backtracking.longrun import evaluate, permutation_lambdas
    from backtracking.policy import fit_format, Policy, save

    manifest = json.loads(args.manifest.read_text())
    sft = manifest['sft']
    base = Path(sft['base'])
    assert digest(base / 'model.safetensors') == sft['base_model_sha256'], 'Base checkpoint changed'
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(
        vars(args) | dict(sft={k: sft[k] for k in ('sft_graphs', 'batch_size', 'forward_weight',
                                                    'early_stop_every')},
                          torch_version=torch.__version__, gpu=torch.cuda.get_device_name()),
        default=str, indent=2) + '\n')

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        print(line[:900], flush=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    from backtracking.neutral import load
    policy = load(base, args.system)
    start = graph_seed_start(args.seed)
    per_graph = {start + index: examples(policy, args.arm, start + index,
                                         early_stop=index % STOP_STRIDE == 0)
                 for index in range(sft['sft_graphs'])}
    if args.dead_stop_every:
        assert args.arm == 'canonical', 'dead-stop rows use the canonical letter rule'
        # A give-up habit: on every Nth graph, walk the wrong branch to its dead leaf and STOP there.
        from backtracking.debiased import trace
        from backtracking.env import ACTIONS, STOP, task
        for index in range(args.dead_stop_offset, sft['sft_graphs'], args.dead_stop_every):
            if index % STOP_STRIDE == 0:
                continue  # early-stop graphs label a wrong-branch prompt STOP; keep the two habits apart
            dead = task(start + index)
            wrong, = [path for path in dead.graph.paths if path[-1] != dead.goal]
            rows = [dict(row, kind='forward') for row in trace(policy, dead, wrong[1:], None)]
            assert dead.node == wrong[-1] and not dead.success and not dead.backward and not dead.done
            rows.append(dict(prompt=policy.prompt(dead), action=ACTIONS.index(STOP), kind='dead_stop'))
            per_graph[start + index] = per_graph[start + index] + rows
    if args.post_turn_every:
        # After a turn at the dead leaf (the turn itself is never a target): retreat to the fork, then the goal.
        from backtracking.debiased import trace
        from backtracking.env import dead_end, task
        for index in range(args.post_turn_offset, sft['sft_graphs'], args.post_turn_every):
            episode, back = dead_end(start + index)
            goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
            episode.step(episode.toward(back[0]))
            rows = trace(policy, episode, list(back[1:]) + list(goal_path[2:]), None)
            assert episode.success and episode.backward
            per_graph[start + index] = per_graph[start + index] + [dict(row, kind='post_turn') for row in rows]
    log('pool', examples=sum(map(len, per_graph.values())),
        kinds=dict(Counter(row['kind'] for rows in per_graph.values() for row in rows)))
    started = time.monotonic()
    saved = {}

    def at_step(step):
        if step not in args.save_at:
            return False
        out = args.output / f'step-{step}'
        out.mkdir()
        with torch.no_grad():
            result = evaluate(policy)
            result['turned'] = turned_success(policy)
            lambdas = permutation_lambdas(policy, args.permutation, out / 'permutation.jsonl.gz',
                                             None if args.permutation_suites == 'all' else ('post_goal',))
        save(policy, out / 'checkpoint')
        saved[step] = str(out / 'checkpoint')
        log('check', step=step, seconds=round(time.monotonic() - started), permutation=lambdas, **result)
        return False

    fit_format(policy, args.seed, args.steps, sft['batch_size'],
               make_examples=lambda model, graph_seed: [(r['prompt'], r['action']) for r in per_graph[graph_seed]],
               graph_count=sft['sft_graphs'], stop_after_step=at_step)
    log('summary', checkpoints=saved, seconds=round(time.monotonic() - started))
    (args.output / 'PASSED').touch()


def patch(args):
    """Short extra SFT on "at the dead leaf, STOP" only, from an existing start: a give-up habit
    added to a model that can already search. Checked and saved at every step in --check-at."""
    import torch

    from backtracking.debiased import graph_seed_start
    from backtracking.env import ACTIONS, dead_end, STOP
    from backtracking.longrun import evaluate, permutation_lambdas
    from backtracking.policy import fit_format, Policy, save

    manifest = json.loads(args.manifest.read_text())
    sft = manifest['sft']
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        print(line[:900], flush=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    from backtracking.neutral import load
    policy = load(args.init, args.system)
    start = graph_seed_start(args.seed)

    def rows(model, graph_seed):
        episode, _ = dead_end(graph_seed)
        out = [(model.prompt(episode), ACTIONS.index(STOP))] * args.repeat
        if args.mix:  # the start's own SFT pool beside the new habit, so the rest is rehearsed
            from backtracking.debiased import examples, STOP_STRIDE
            pool = examples(model, 'canonical', graph_seed, early_stop=(graph_seed - start) % STOP_STRIDE == 0)
            out += [(row['prompt'], row['action']) for row in pool]
        return out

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
    probe = commands.add_parser('probe', help='turned_success for an existing checkpoint')
    probe.add_argument('--checkpoint', type=Path, required=True)
    started = commands.add_parser('run')
    started.add_argument('--seed', type=int, required=True)
    started.add_argument('--arm', choices=('canonical', 'random'), default='canonical')
    started.add_argument('--output', type=Path, required=True)
    started.add_argument('--steps', type=int, default=1920)
    started.add_argument('--save-at', type=lambda text: [int(x) for x in text.split(',')],
                         default=[960, 1280, 1920])
    started.add_argument('--permutation-suites', choices=('all', 'post_goal'), default='all')
    started.add_argument('--dead-stop-every', type=int, default=0,
                         help='add a "walk to the dead leaf, then STOP" example on every Nth graph (0 = none)')
    started.add_argument('--dead-stop-offset', type=int, default=1)
    started.add_argument('--post-turn-every', type=int, default=0,
                         help='add "after a turn at the dead leaf: retreat, then reach the goal" rows on every Nth graph')
    started.add_argument('--post-turn-offset', type=int, default=1)
    started.add_argument('--manifest', type=Path, default=Path('runs/debiased-start/manifest.json'))
    started.add_argument('--permutation', type=Path, default=Path('runs/permutation-test/manifest.json'))
    patched = commands.add_parser('patch', help='add a give-up habit to an existing start')
    patched.add_argument('--init', type=Path, required=True)
    patched.add_argument('--seed', type=int, required=True)
    patched.add_argument('--output', type=Path, required=True)
    patched.add_argument('--check-at', type=lambda text: [int(x) for x in text.split(',')], required=True)
    patched.add_argument('--mix', action='store_true', help='also sample the SFT pool of the same graphs')
    patched.add_argument('--repeat', type=int, default=1, help='copies of the dead-stop row per graph')
    patched.add_argument('--manifest', type=Path, default=Path('runs/debiased-start/manifest.json'))
    patched.add_argument('--permutation', type=Path, default=Path('runs/permutation-test/manifest.json'))
    for sub in (probe, started, patched):
        sub.add_argument('--system', choices=('instructed', 'neutral'), default='instructed')
    parsed = parser.parse_args()
    if parsed.command == 'probe':
        import torch

        from backtracking.policy import Policy
        with torch.no_grad():
            from backtracking.neutral import load
            print(json.dumps(turned_success(load(parsed.checkpoint, parsed.system))))
    elif parsed.command == 'patch':
        patch(parsed)
    else:
        run(parsed)
