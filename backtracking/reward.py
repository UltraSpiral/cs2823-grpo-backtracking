"""Tied-failure reward comparison, its fixed-batch controls, and the crossed training schedules.

python -m backtracking.reward {reward-freeze,reward-run,schedule-freeze,schedule-run,reward-report,schedule-report} ...
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from random import Random
from types import SimpleNamespace

from backtracking.audit import aggregate, compare_policies, factors, index_rows, VARIANTS
from backtracking.common import digest, MODEL_FILES, write_json
from backtracking.env import ACTIONS, advantages, training_reward


ORIGINAL = Path('runs/review-experiments/manifest.json')


REWARD_SOURCES = ('backtracking/audit.py', 'backtracking/reward.py', 'jobs/gpu.sh')


def suite(start, count):
    return dict(depth=3, budget=14, seeds=list(range(start, start+count)))


def reward_freeze(output, smoke):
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
        source_sha256=old['source_sha256'] | {name: digest(Path(name)) for name in REWARD_SOURCES},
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

    from backtracking.audit import evaluate

    selected = manifest['diagnostic_suite' if diagnostic else 'suite']
    with torch.inference_mode():
        return evaluate(policy, selected, manifest['tree_batch_size'],
                        manifest['eval_graph_batch'], baseline)


def probe_batches(policy, manifest, seed):
    import torch

    from backtracking.env import advantages, task
    from backtracking.policy import rollout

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

    from backtracking.policy import update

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


def reward_run(manifest_path, seed, output):
    import torch

    from backtracking.review import train
    from backtracking.policy import Policy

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


def _reward(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    design = commands.add_parser('freeze')
    design.add_argument('--output', required=True, type=Path)
    design.add_argument('--smoke', action='store_true')
    experiment = commands.add_parser('run')
    experiment.add_argument('--manifest', required=True, type=Path)
    experiment.add_argument('--seed', required=True, type=int)
    experiment.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        reward_freeze(args.output, args.smoke)
    else:
        reward_run(args.manifest, args.seed, args.output)


REFERENCE = Path('runs/reward-direction/manifest.json')


SCHEDULE_SOURCES = ('backtracking/reward.py', 'jobs/gpu.sh')


ARMS = ('masked', 'tied_failures')


def balanced_schedule(pool_start, groups):
    from backtracking.env import task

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


def schedule_freeze(output, smoke):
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
        source_sha256=old['source_sha256'] | {code: digest(Path(code)) for code in SCHEDULE_SOURCES},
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


def schedule_run(path, index, root):
    import torch

    from backtracking.review import train
    from backtracking.policy import Policy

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


def _schedule(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    design = commands.add_parser('freeze')
    design.add_argument('--output', type=Path, required=True)
    design.add_argument('--smoke', action='store_true')
    experiment = commands.add_parser('run')
    experiment.add_argument('--manifest', type=Path, required=True)
    experiment.add_argument('--index', type=int, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        schedule_freeze(args.output, args.smoke)
    else:
        schedule_run(args.manifest, args.index, args.output)


def load(path):
    return json.loads(path.read_text())


def compare(records, arms, suite):
    return compare_policies(records, arms, suite['seeds'], bootstrap_seed=810_125)


def training(directory, arm, manifest, *, schedule='reward', goals=None):
    with (directory/f'{arm}.jsonl').open() as handle:
        rows = [json.loads(line) for line in handle]
    assert [row['seed'] for row in rows] == manifest['training_graphs'][schedule]
    steps = tokens = 0
    for row in rows:
        tie = arm == 'tied_failures'
        episodes = [SimpleNamespace(**record) for record in row['episodes']]
        assert len(episodes) == manifest['rollouts']
        if goals is not None:
            assert all((e.seed, e.goal) == (row['seed'], goals[row['seed']]) for e in episodes)
        assert all(e.training_reward == training_reward(e, tie) for e in episodes)
        retained, weights, status = advantages(episodes, masked=True, tie_failures=tie)
        assert (retained, weights, status) == (row['retained'], row['advantages'], row['status'])
        chosen = retained if status == 'active' else []
        assert chosen == row['selected']
        steps += bool(chosen)
        total = sum(len(episodes[index].actions) for index in chosen)
        assert (steps, total) == (row['optimizer_steps'], row['optimized_action_tokens'])
        tokens += total
    return dict(optimizer_steps=steps, action_tokens=tokens)


def same_batch(directory, manifest):
    records = index_rows(directory, 'step-scores.jsonl')
    screened = load(directory/'screened-groups.json')
    pairs = {}
    for category in ('all_failure', 'mixed'):
        qualifies = [row for row in screened if row['original_status'] == 'active'
                     and bool(row['wins']) == (category == 'mixed')
                     and (category == 'all_failure' or row['tied_status'] == 'active')]
        path = directory/f'{category}.json'
        if not qualifies:
            assert not path.exists()
            pairs[category] = None
            continue
        details = load(path)
        assert details['group'] == qualifies[0]['group']
        assert details['wins'] == qualifies[0]['wins']
        assert details['arms']['original_reward']['stepped']
        assert details['arms']['weight_decay_only']['stepped']
        assert details['arms']['weight_decay_only']['grad_norm'] == 0.
        original = f'{category}_original_reward'
        tied = f'{category}_tied_failures'
        decay = f'{category}_weight_decay_only'
        if category == 'mixed':
            assert details['arms']['original_reward']['action_tokens'] == details['arms']['tied_failures']['action_tokens']
        else:
            assert not details['arms']['tied_failures']['stepped']
            assert all(row['nodes'] == records['starting'][key]['nodes']
                       for key, row in records[tied].items())
        scores = compare(records, [('starting', original), ('starting', tied), ('starting', decay),
                                   (original, tied)], manifest['diagnostic_suite'])
        pairs[category] = dict(group=details['group'], graph_seed=details['graph_seed'],
                               retained=details['retained'], wins=details['wins'],
                               arms=details['arms'], contrasts=scores)
    return pairs


def reward_report(root, manifest_path):
    manifest = load(manifest_path)
    outputs = {}
    for seed in manifest['rollout_seeds']:
        directory = root/f'seed-{seed}'
        if not (directory/'PASSED').is_file():
            raise ValueError(f'Incomplete rollout seed: {seed}')
        config = load(directory/'config.json')
        assert config['seed'] == seed and config['manifest_sha256'] == digest(manifest_path)
        records = index_rows(directory)
        contrasts = compare(records, [('starting','masked'), ('starting','tied_failures'),
                                      ('masked','tied_failures')], manifest['suite'])
        outputs[seed] = dict(job=config['slurm_job_id'], contrasts=contrasts,
                             training={arm:training(directory, arm, manifest)
                                       for arm in ('masked','tied_failures')},
                             same_batch=same_batch(directory, manifest))
    keys = next(iter(outputs.values()))['contrasts']
    means = {contrast: aggregate([row['contrasts'][contrast] for row in outputs.values()])
             for contrast in keys}
    write_json(root/'summary.json', dict(manifest_sha256=digest(manifest_path),
                                        per_seed=outputs, descriptive_seed_means=means))
    with (root/'per-seed.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('seed','contrast','metric','before','after','change','lower_95','upper_95'))
        for seed, row in outputs.items():
            for label, scores in row['contrasts'].items():
                for metric, values in scores.items():
                    writer.writerow((seed,label,metric,values['before'],values['after'],values['change'],
                                     *values['graph_bootstrap_95']))
    print(root/'summary.json')


def _reward_report(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args(argv)
    reward_report(args.root, args.manifest)


PRIMARY = 'post_turn_backward_given_legal'


def schedule_report(path, root):
    manifest = load(path)
    fingerprint = digest(path)
    results = []
    reference = None
    for index, block in enumerate(manifest['blocks']):
        directory = root / f'block-{index}'
        if not (directory / 'PASSED').is_file():
            raise ValueError(f'Incomplete replication block: {directory}')
        config = load(directory / 'config.json')
        assert config['block'] == block and config['manifest_sha256'] == fingerprint
        schedule = block['experiment']
        design = manifest['schedule_designs'][schedule]
        assert [row['seed'] for row in design] == manifest['training_graphs'][schedule]
        balance = Counter((row['goal_branch'], row['goal_first_forward']) for row in design)
        assert len(balance) == 4 and set(balance.values()) == {len(design) // 4}
        records = index_rows(directory)
        assert set(records) == {'starting', *ARMS}
        for rows in records.values():
            for row in rows.values():
                for node in row['nodes'].values():
                    assert len(node['logits']) == len(ACTIONS)
                    derived = factors(node['logits'], node['legal'], node['correct'])
                    assert all(node[field] == value for field, value in derived.items())
        if reference is None:
            reference = records['starting']
        else:
            assert records['starting'] == reference
        contrasts = compare(records, [('starting', arm) for arm in ARMS]
                            + [ARMS], manifest['suite'])
        assert PRIMARY in contrasts['tied_failures_vs_masked']
        stats = {
            arm: training(directory, arm, manifest, schedule=schedule,
                          goals={row['seed']: row['goal'] for row in design})
            for arm in ARMS
        }
        results.append(dict(block=block, job=config['slurm_job_id'], contrasts=contrasts,
                            training=stats))
    names = results[0]['contrasts']
    by_schedule = {
        schedule: {name: aggregate([row['contrasts'][name] for row in results
                                    if row['block']['experiment'] == schedule])
                   for name in names}
        for schedule in manifest['training_graphs']
    }
    means = {name: aggregate([row['contrasts'][name] for row in results]) for name in names}
    write_json(root / 'summary.json', dict(manifest_sha256=fingerprint, primary_metric=PRIMARY,
                                          per_block=results, descriptive_by_schedule=by_schedule,
                                          descriptive_across_blocks=means))
    with (root / 'per-block.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('schedule', 'seed', 'job', 'contrast', 'metric', 'before', 'after',
                         'change', 'lower_95', 'upper_95'))
        for row in results:
            block = row['block']
            for name, metrics in row['contrasts'].items():
                for metric, values in metrics.items():
                    writer.writerow((block['experiment'], block['rollout_seed'], row['job'], name,
                                     metric, values['before'], values['after'], values['change'],
                                     *values['graph_bootstrap_95']))
    print(root / 'summary.json')


def _schedule_report(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args(argv)
    schedule_report(args.manifest, args.root)


COMMANDS = {
    'reward-freeze': lambda argv: _reward(['freeze', *argv]),
    'reward-run': lambda argv: _reward(['run', *argv]),
    'schedule-freeze': lambda argv: _schedule(['freeze', *argv]),
    'schedule-run': lambda argv: _schedule(['run', *argv]),
    'reward-report': _reward_report,
    'schedule-report': _schedule_report,
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: python -m backtracking.reward {{{",".join(COMMANDS)}}} [options]')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
