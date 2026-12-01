"""Test tied failure rewards on two fresh, goal-balanced training schedules."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from random import Random

from graph_confirm import MODEL_FILES, digest, write_json
from graph_direction import VARIANTS
from graph_reward_direction import save_rows, score, suite

REFERENCE = Path('runs/reward-direction/manifest.json')
SOURCES = ('graph_schedule_replication.py', 'graph_schedule_replication_job.sh')
ARMS = ('masked', 'tied_failures')


def balanced_schedule(pool_start, groups):
    from graph_train import task

    assert groups % 4 == 0 and groups >= 4
    selected = []
    counts = Counter()
    for seed in range(pool_start, pool_start + 1000):
        episode = task(seed)
        goal_branch, = [i for i, path in enumerate(episode.graph.paths) if path[-1] == episode.goal]
        goal = episode.goal
        episode.step(episode.toward(episode.graph.fork))
        first_forward = next(target for _, direction, target in episode.options().values()
                             if direction == 'forward')
        goal_first = episode.graph.paths[goal_branch][2] == first_forward
        stratum = goal_branch, goal_first
        if counts[stratum] == groups // 4:
            continue
        selected.append(dict(seed=seed, goal=goal, goal_branch=goal_branch,
                             goal_first_forward=goal_first))
        counts[stratum] += 1
        if len(selected) == groups:
            assert len(counts) == 4 and set(counts.values()) == {groups // 4}
            Random(pool_start).shuffle(selected)
            return selected
    raise ValueError('Goal-balance strata did not fill within the designated seed pool')


def freeze(output, smoke):
    old = json.loads(REFERENCE.read_text())
    starts = {'smoke': 626_000} if smoke else {'schedule_a': 622_000, 'schedule_b': 624_000}
    schedules = {name: balanced_schedule(start, 4 if smoke else 12) for name, start in starts.items()}
    seeds = [82] if smoke else [82, 83]
    settings = {key: old[key] for key in (
        'training_budget', 'training_depth', 'rollouts', 'temperature', 'evaluation_temperature',
        'learning_rate', 'batch_size', 'eval_graph_batch', 'tree_batch_size', 'checkpoint',
        'primary_endpoint')}
    settings.update(
        source_manifest_sha256=digest(REFERENCE),
        source_sha256=old['source_sha256'] | {code: digest(Path(code)) for code in SOURCES},
        schedule_pools=starts, schedule_designs=schedules,
        training_graphs={name: [row['seed'] for row in rows] for name, rows in schedules.items()},
        blocks=[dict(experiment=name, rollout_seed=seed, probe_updates=0)
                for name in schedules for seed in seeds],
        suite=suite(8_219_000 if smoke else 8_210_000, 8 if smoke else 128),
        goal_and_approach_variants=VARIANTS,
        primary_contrast='tied-failure minus original-reward masking within schedule and rollout seed',
        smallest_effect_of_interest_pp=1.,
        secondary_endpoints=['canonical_exact', 'canonical_fixed_stop_and_legality',
                             'joint_turn_and_return'],
        smoke=smoke,
    )
    with output.open('x') as handle:
        json.dump(settings, handle, indent=2, allow_nan=False)
        handle.write('\n')


def run(path, index, root):
    import torch

    from graph_confirm import train
    from graph_train import Policy

    manifest = json.loads(path.read_text())
    block = manifest['blocks'][index]
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen source mismatch: {name}')
    checkpoint = Path(manifest['checkpoint']['path'])
    for name in MODEL_FILES:
        if digest(checkpoint/name) != manifest['checkpoint']['files_sha256'][name]:
            raise ValueError(f'Checkpoint fingerprint mismatch: {name}')
    output = root/f'block-{index}'
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', dict(block=block, manifest_sha256=digest(path),
               slurm_job_id=os.environ.get('SLURM_JOB_ID'), gpu=torch.cuda.get_device_name(),
               torch_version=torch.__version__))
    torch.set_float32_matmul_precision('high')
    starting = score(Policy(checkpoint), manifest)
    print(f'Scored starting policy for {block}', flush=True)
    with (output/'per_graph.jsonl').open('x') as handle:
        save_rows(handle, 'starting', starting)
        for arm in ARMS:
            policy = Policy(checkpoint)
            train(policy, manifest, block, arm, output/f'{arm}.jsonl', dose=None)
            save_rows(handle, arm, score(policy, manifest, baseline=starting))
            del policy
            print(f'Scored final {arm} policy', flush=True)
    (output/'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    design = commands.add_parser('freeze')
    design.add_argument('--output', type=Path, required=True)
    design.add_argument('--smoke', action='store_true')
    experiment = commands.add_parser('run')
    experiment.add_argument('--manifest', type=Path, required=True)
    experiment.add_argument('--index', type=int, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output, args.smoke)
    else:
        run(args.manifest, args.index, args.output)
