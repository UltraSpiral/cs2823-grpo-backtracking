"""Replicate the tied-failure comparison and test failure rewards on fixed batches."""
import argparse
import json
import os
from pathlib import Path

from graph_confirm import MODEL_FILES, digest, write_json
from graph_direction import VARIANTS

ORIGINAL = Path('runs/review-experiments/manifest.json')
SOURCES = ('graph_direction.py', 'graph_reward_direction.py', 'graph_reward_direction_job.sh')


def suite(start, count):
    return dict(depth=3, budget=14, seeds=list(range(start, start+count)))


def freeze(output, smoke):
    old = json.loads(ORIGINAL.read_text())
    offset = 90_000 if smoke else 0
    settings = {key: old[key] for key in ('training_budget', 'training_depth', 'rollouts',
                                        'temperature', 'learning_rate', 'batch_size',
                                        'eval_graph_batch', 'tree_batch_size')}
    settings.update(
        rollout_seeds=[72] if smoke else [72, 73, 74],
        training_graphs={'reward': old['training_graphs']['reward']},
        suite=suite(8_100_000+offset, 8 if smoke else 128),
        diagnostic_suite=suite(8_110_000+offset, 4 if smoke else 16),
        checkpoint=old['checkpoints']['prompt'], source_manifest_sha256=digest(ORIGINAL),
        source_sha256=old['source_sha256'] | {name: digest(Path(name)) for name in SOURCES},
        primary_endpoint='post-turn probability of backward conditional on a legal action',
        primary_contrast='tied-failure minus original-reward masking, paired by rollout and graph seed',
        step_selection='first active all-failure and mixed retained groups at the untrained start',
        step_controls=['original_reward', 'tied_failures', 'weight_decay_only', 'no_step'],
        step_optimizer=dict(name='AdamW', weight_decay=.01, initial_moments='empty'),
        goal_and_approach_variants=VARIANTS, evaluation_temperature=1., smoke=smoke,
    )
    with output.open('x') as handle:
        json.dump(settings, handle, indent=2, allow_nan=False)
        handle.write('\n')


def save_rows(handle, label, rows):
    for entry in rows.values():
        handle.write(json.dumps(dict(policy=label, **entry), allow_nan=False)+'\n')
    handle.flush()


def score(policy, manifest, *, baseline=None, diagnostic=False):
    import torch

    from graph_direction import evaluate

    selected = manifest['diagnostic_suite' if diagnostic else 'suite']
    with torch.inference_mode():
        return evaluate(policy, selected, manifest['tree_batch_size'],
                        manifest['eval_graph_batch'], baseline)


def probe_batches(policy, manifest, seed):
    import torch

    from graph_env import advantages
    from graph_train import rollout, task

    raw = manifest['rollouts']
    budget = manifest['training_budget']
    schedule = manifest['training_graphs']['reward']
    generator = torch.Generator().manual_seed(seed)
    uniforms = torch.rand((len(schedule), raw, budget), generator=generator).to(policy.codes.device)
    found = {}
    searched = []
    for i, graph_seed in enumerate(schedule):
        episodes = [task(graph_seed, depth=manifest['training_depth'], budget=budget) for _ in range(raw)]
        actions, _ = rollout(policy, episodes, uniforms=uniforms[i], temperature=manifest['temperature'])
        retained, weights, status = advantages(episodes, masked=True)
        survivors, ties, tie_status = advantages(episodes, masked=True, tie_failures=True)
        assert retained == survivors
        wins = sum(episodes[j].success for j in retained)
        searched.append(dict(group=i+1, graph_seed=graph_seed, wins=wins,
                             retained=len(retained), original_status=status, tied_status=tie_status))
        if status != 'active':
            continue
        category = 'mixed' if wins else 'all_failure'
        if category == 'mixed' and tie_status != 'active':
            continue
        if category in found:
            continue
        details = searched[-1] | dict(indices=retained, original_advantages=weights,
                                      tied_advantages=ties, raw_episodes=[e.record() for e in episodes],
                                      sampled_logp=[[action[2] for action in trace] for trace in actions])
        found[category] = (actions, details)
        if len(found) == 2:
            break
    return found, searched


def paired_steps(policy, manifest, seed, output):
    import torch

    from graph_train import update

    selected, searched = probe_batches(policy, manifest, seed)
    write_json(output/'screened-groups.json', searched)
    starting = score(policy, manifest, diagnostic=True)
    state = {name: tensor.detach().clone() for name, tensor in policy.model.state_dict().items()}
    with (output/'step-scores.jsonl').open('x') as handle:
        save_rows(handle, 'starting', starting)
        for category, (actions, details) in selected.items():
            retained = details['indices']
            changes = {}
            for arm, weights in (
                    ('original_reward', details['original_advantages']),
                    ('tied_failures', details['tied_advantages']),
                    ('weight_decay_only', [0.]*len(retained))):
                policy.model.load_state_dict(state)
                if not weights:
                    save_rows(handle, f'{category}_{arm}', starting)
                    changes[arm] = dict(stepped=False, action_tokens=0)
                    continue
                optimizer = torch.optim.AdamW(policy.model.parameters(),
                                              lr=manifest['learning_rate'], fused=True,
                                              weight_decay=manifest['step_optimizer']['weight_decay'])
                metrics = update(policy, optimizer, actions, retained, weights, manifest['batch_size'],
                                 temperature=manifest['temperature'])
                del optimizer
                scored = score(policy, manifest, baseline=starting, diagnostic=True)
                save_rows(handle, f'{category}_{arm}', scored)
                changes[arm] = dict(stepped=True, action_tokens=sum(len(actions[j]) for j in retained),
                                    **metrics)
                print(f'Scored {category} {arm}', flush=True)
            write_json(output/f'{category}.json', details | dict(arms=changes))


def run(manifest_path, seed, output):
    import torch

    from graph_confirm import train
    from graph_train import Policy

    manifest = json.loads(manifest_path.read_text())
    assert seed in manifest['rollout_seeds']
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Source hash mismatch: {name}')
    path = Path(manifest['checkpoint']['path'])
    for name in MODEL_FILES:
        if digest(path/name) != manifest['checkpoint']['files_sha256'][name]:
            raise ValueError(f'Checkpoint hash mismatch: {name}')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', dict(seed=seed, manifest_sha256=digest(manifest_path),
               slurm_job_id=os.environ.get('SLURM_JOB_ID'), gpu=torch.cuda.get_device_name(),
               torch_version=torch.__version__))
    torch.set_float32_matmul_precision('high')
    policy = Policy(path)
    starting = score(policy, manifest)
    print('Scored starting policy', flush=True)
    paired_steps(policy, manifest, seed, output)
    del policy
    with (output/'per_graph.jsonl').open('x') as handle:
        save_rows(handle, 'starting', starting)
        for arm in ('masked', 'tied_failures'):
            policy = Policy(path)
            train(policy, manifest, dict(experiment='reward', rollout_seed=seed, probe_updates=0),
                  arm, output/f'{arm}.jsonl', dose=None)
            scored = score(policy, manifest, baseline=starting)
            save_rows(handle, arm, scored)
            print(f'Scored final {arm} policy', flush=True)
            del policy
    (output/'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    design = commands.add_parser('freeze')
    design.add_argument('--output', required=True, type=Path)
    design.add_argument('--smoke', action='store_true')
    experiment = commands.add_parser('run')
    experiment.add_argument('--manifest', required=True, type=Path)
    experiment.add_argument('--seed', required=True, type=int)
    experiment.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output, args.smoke)
    else:
        run(args.manifest, args.seed, args.output)
