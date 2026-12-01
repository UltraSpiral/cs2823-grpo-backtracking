"""Freeze and run the review's dose, reward, and optimizer-step comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from random import Random

SOURCES = (
    'graph_env.py', 'graph_train.py', 'graph_followup.py', 'graph_free_eval.py',
    'graph_stop.py', 'graph_confirm.py', 'graph_confirm_eval.py', 'graph_step_probe.py',
    'graph_confirm_job.sh',
)
STARTING = {
    'retrace': Path('runs/qwen-base-retrace-temp17-seed42/return-eval/config.json'),
    'prompt': Path('runs/qwen-base-prompt-seed42/return-eval/config.json'),
}
MODEL_FILES = ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')
ARMS = {'dose': ('masked', 'standard_dose', 'standard'), 'reward': ('masked', 'tied_failures')}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def digest(path):
    with path.open('rb') as handle:
        sha = hashlib.sha256()
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def design(smoke):
    groups, rollouts, graphs, replicates = (4, 24, 3, 2) if smoke else (12, 48, 128, 8)
    offset = 90_000 if smoke else 0
    blocks = [dict(experiment=experiment, recipe=recipe, rollout_seed=seed,
                   probe_updates=2 if experiment == 'dose' and seed in (52, 54) else 0)
              for experiment, recipe, seeds in (
                  ('dose', 'retrace', (52,) if smoke else (52, 53, 54, 55)),
                  ('reward', 'prompt', (52,) if smoke else (52, 53, 54)))
              for seed in seeds]
    return dict(
        smoke=smoke, blocks=blocks, arms=ARMS, groups=groups, rollouts=rollouts,
        training_graphs={experiment: list(range(start + offset, start + offset + groups))
                         for experiment, start in [('dose', 610_000), ('reward', 611_000)]},
        training_depth=3, training_budget=14, temperature=1.7, evaluation_temperature=1.,
        learning_rate=3e-6, kl=0., gradient_clip=1., batch_size=4,
        eval_graph_batch=8, tree_batch_size=24,
        primary_endpoint='mean depth-3 exact return conditional on the canonical first backward edge',
        primary_contrast='masked minus standard_dose for each rollout seed',
        stress_test='depth 6; alternate initial edge and fixed-STOP also exploratory',
        dose_rule=('Use the masked arm optimizer-step schedule and target its per-group count '
                   'of action tokens. Normalize advantages on all standard rollouts. Select at '
                   'least two whole trajectories by attempt count using a seeded permutation '
                   'and subset sum, minimizing absolute token mismatch and favoring fewer tokens '
                   'on a tie. Selection uses lengths only.'),
        reward_rule='All failures receive zero; successes retain 1 minus move cost.',
        diagnostic_graphs=list(range(7_900_000 + offset, 7_900_000 + offset + (4 if smoke else 12))),
        suites=[
            dict(depth=depth, budget=budget, seeds=list(range(start+offset, start+offset+graphs)),
                 unforced_replicates=replicates if depth == 3 else 0,
                 unforced_sampling_seed=723_910+depth+offset)
            for depth, budget, start in ((3, 14, 7_300_000), (6, 20, 7_400_000))],
    )


def freeze(output, smoke):
    settings = design(smoke)
    settings['source_sha256'] = {name: digest(Path(name)) for name in SOURCES}
    settings['checkpoints'] = {}
    for label, config_path in STARTING.items():
        checkpoint = Path(json.loads(config_path.read_text())['checkpoints']['starting'])
        checkpoint = checkpoint.resolve(strict=True)
        settings['checkpoints'][label] = dict(
            path=str(checkpoint), files_sha256={name: digest(checkpoint / name) for name in MODEL_FILES})
    with output.open('x') as handle:
        json.dump(settings, handle, indent=2, allow_nan=False)
        handle.write('\n')


def select_dose(lengths, target, seed):
    """Use only action counts and independent random order to select whole trajectories."""
    order = list(range(len(lengths)))
    Random(seed).shuffle(order)
    limit = max(target + max(lengths), sum(sorted(lengths)[:2]))
    attainable = {(0, 0): ()}
    for index in order:
        for (tokens, count), indices in list(attainable.items()):
            total = tokens + lengths[index]
            if total <= limit:
                attainable.setdefault((total, min(2, count + 1)), indices + (index,))
        if (target, 2) in attainable:
            return list(attainable[target, 2])
    candidates = [tokens for tokens, count in attainable if count == 2]
    closest = min(candidates, key=lambda tokens: (abs(tokens - target), tokens))
    return list(attainable[closest, 2])


def train(policy, manifest, block, mode, output, dose):
    import torch

    from graph_env import advantages, training_reward
    from graph_step_probe import probe_step
    from graph_train import rollout, task, update

    graph_seeds = manifest['training_graphs'][block['experiment']]
    budget = manifest['training_budget']
    raw = manifest['rollouts']
    temperature = manifest['temperature']
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=manifest['learning_rate'], fused=True)
    generator = torch.Generator().manual_seed(block['rollout_seed'])
    uniforms = torch.rand((len(graph_seeds), raw, budget), generator=generator).to(policy.codes.device)
    history = []
    optimizer_steps = 0
    tie_failures = mode == 'tied_failures'
    with output.open('x') as handle:
        for group, seed in enumerate(graph_seeds):
            episodes = [task(seed, depth=manifest['training_depth'], budget=budget) for _ in range(raw)]
            actions, _ = rollout(policy, episodes, uniforms=uniforms[group], temperature=temperature)
            retained, weights, status = advantages(
                episodes, masked=mode in ('masked', 'tied_failures'), tie_failures=tie_failures)
            selected = retained if status == 'active' else []
            selected_weights = weights
            target = None
            if mode == 'standard_dose':
                target = dose[group]['optimized_action_tokens']
                selected = []
                selected_weights = []
                if target and status == 'active':
                    selected = select_dose([len(trace) for trace in actions], target,
                                           seed=1000 * block['rollout_seed'] + group)
                    selected_weights = [weights[index] for index in selected]
                elif status == 'active':
                    status = 'dose_skip'
            row = dict(group=group + 1, seed=seed, status=status, mode=mode, retained=retained,
                       advantages=weights, selected=selected, target_action_tokens=target,
                       optimized_action_tokens=sum(len(actions[i]) for i in selected),
                       nonzero_advantage_tokens=sum(len(actions[i]) for i, weight in
                                                    zip(selected, selected_weights, strict=True)
                                                    if weight != 0))
            if selected:
                options = dict(batch_size=manifest['batch_size'], temperature=temperature,
                               normalizer=len(selected))
                if mode == 'masked' and optimizer_steps < block['probe_updates']:
                    metrics, probe = probe_step(policy, optimizer, episodes, actions, selected,
                                                selected_weights, **options,
                                                target_seeds=manifest['diagnostic_graphs'])
                    row['step_probe'] = probe
                else:
                    metrics = update(policy, optimizer, actions, selected, selected_weights, **options)
                row.update(metrics)
                optimizer_steps += 1
            row['optimizer_steps'] = optimizer_steps
            summary = {k: v for k, v in row.items() if k not in ('retained', 'advantages', 'selected')}
            print(json.dumps(summary, allow_nan=False), flush=True)
            records = [dict(episode.record(), training_reward=training_reward(episode, tie_failures))
                       for episode in episodes]
            handle.write(json.dumps(dict(row, episodes=records), allow_nan=False) + '\n')
            handle.flush()
            history.append(row)
    return history


def run(path, index, output):
    import torch

    from graph_confirm_eval import evaluate
    from graph_train import Policy

    manifest = json.loads(path.read_text())
    block = manifest['blocks'][index]
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen code has changed: {name}')
    checkpoint = manifest['checkpoints'][block['recipe']]
    starting = Path(checkpoint['path'])
    for name, expected in checkpoint['files_sha256'].items():
        if digest(starting / name) != expected:
            raise ValueError(f'Starting checkpoint hash mismatch: {name}')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json',
               dict(block=block, manifest_sha256=digest(path), checkpoint_files_sha256=checkpoint['files_sha256'],
                    slurm_job_id=os.environ.get('SLURM_JOB_ID'), gpu=torch.cuda.get_device_name(),
                    torch_version=torch.__version__))
    torch.set_float32_matmul_precision('high')
    baseline = None
    histories = {}
    with (output / 'per_graph.jsonl').open('x') as handle:
        for mode in ('starting', *manifest['arms'][block['experiment']]):
            print(f'Evaluating {block} {mode}', flush=True)
            policy = Policy(starting)
            if mode != 'starting':
                histories[mode] = train(policy, manifest, block, mode, output / f'{mode}.jsonl',
                                        dose=histories.get('masked'))
            rows, nodes = evaluate(policy, manifest, baseline)
            if mode == 'starting':
                baseline = nodes
            for row in rows:
                handle.write(json.dumps(dict(policy=mode, **row), allow_nan=False) + '\n')
            handle.flush()
            del policy
    write_json(output / 'training-summary.json', {
        mode: dict(optimizer_steps=rows[-1]['optimizer_steps'],
                   optimized_action_tokens=sum(row['optimized_action_tokens'] for row in rows),
                   nonzero_advantage_tokens=sum(row['nonzero_advantage_tokens'] for row in rows),
                   groups=[{k: row[k] for k in ('group', 'seed', 'status', 'target_action_tokens',
                                               'optimized_action_tokens', 'optimizer_steps')}
                           for row in rows],
                   step_probes=[dict(group=row['group'], **row['step_probe'])
                                for row in rows if 'step_probe' in row])
        for mode, rows in histories.items()})
    (output / 'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    frozen = sub.add_parser('freeze')
    frozen.add_argument('--output', type=Path, required=True)
    frozen.add_argument('--smoke', action='store_true')
    experiment = sub.add_parser('run')
    experiment.add_argument('--manifest', type=Path, required=True)
    experiment.add_argument('--index', type=int, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output, args.smoke)
    else:
        run(args.manifest, args.index, args.output)
