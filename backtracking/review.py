"""Frozen review experiments: dose-matched and tied-failure comparisons, realized optimizer
steps, and repeated matched SFT pairs.

python -m backtracking.review {freeze,run,sft-freeze,sft-run,sft-report,report} ...
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from math import isclose
from pathlib import Path
from random import Random
from statistics import fmean, stdev
from types import SimpleNamespace

import numpy as np

from backtracking.common import digest, MODEL_FILES, write_json
from backtracking.env import advantages, training_reward


SOURCES = ('backtracking/env.py', 'backtracking/policy.py', 'backtracking/pilot.py',
           'backtracking/followups.py', 'backtracking/returns.py', 'backtracking/common.py',
           'backtracking/review.py', 'jobs/gpu.sh')


STARTING = {
    'retrace': Path('runs/qwen-base-retrace-temp17-seed42/return-eval/config.json'),
    'prompt': Path('runs/qwen-base-prompt-seed42/return-eval/config.json'),
}


ARMS = {'dose': ('masked', 'standard_dose', 'standard'), 'reward': ('masked', 'tied_failures')}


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

    from backtracking.env import advantages, training_reward, task
    from backtracking.followups import probe_step
    from backtracking.policy import rollout, update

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

    from backtracking.followups import review_evaluate as evaluate
    from backtracking.policy import Policy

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


def _confirm(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    frozen = sub.add_parser('freeze')
    frozen.add_argument('--output', type=Path, required=True)
    frozen.add_argument('--smoke', action='store_true')
    experiment = sub.add_parser('run')
    experiment.add_argument('--manifest', type=Path, required=True)
    experiment.add_argument('--index', type=int, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        freeze(args.output, args.smoke)
    else:
        run(args.manifest, args.index, args.output)


EXTRA_SOURCES = ('backtracking/pilot.py', 'backtracking/review.py', 'jobs/gpu.sh')


def sft_freeze(core, output):
    manifest = json.loads(core.read_text())
    assert not manifest['smoke']
    for key in ('dose_rule', 'reward_rule', 'stress_test', 'diagnostic_graphs'):
        del manifest[key]
    manifest.update(
        arms={'sft': ['backward_target_loss_off', 'backward_target_loss_on']},
        primary_endpoint='mean depth-3 exact return conditional on the canonical first backward edge',
        primary_contrast='backward-target SFT loss on minus off at the starting checkpoint',
        secondary_contrasts=[
            'backward-target SFT loss on minus off after matched masked GRPO',
            'masked GRPO change with backward-target SFT loss on minus change with it off',
        ],
        blocks=[dict(sft_seed=seed, sft_graph_seed_start=1_600_000 + 1000 * i)
                for i, seed in enumerate((62, 63))],
        grpo_rollout_seed=52,
        training_graphs={'sft': list(range(612_000, 612_000 + manifest['groups']))},
        source_sha256={name: digest(Path(name)) for name in (*SOURCES, *EXTRA_SOURCES)},
        checkpoints={'prompt': manifest['checkpoints']['prompt']},
        reference_manifest_sha256=digest(core),
    )
    manifest['suites'] = [manifest['suites'][0] | dict(unforced_replicates=0)]
    with output.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')


def sft_run(path, index, output):
    import torch

    from backtracking.followups import review_evaluate as evaluate
    from backtracking.pilot import fit_backward_targets
    from backtracking.policy import Policy

    manifest = json.loads(path.read_text())
    block = manifest['blocks'][index]
    for filename, fingerprint in manifest['source_sha256'].items():
        if digest(Path(filename)) != fingerprint:
            raise ValueError(f'Frozen code has changed: {filename}')
    checkpoint = manifest['checkpoints']['prompt']
    starting = Path(checkpoint['path'])
    for filename, fingerprint in checkpoint['files_sha256'].items():
        if digest(starting / filename) != fingerprint:
            raise ValueError(f'Checkpoint hash mismatch: {filename}')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', dict(block=block, manifest_sha256=digest(path),
                                         slurm_job_id=os.environ.get('SLURM_JOB_ID')))
    torch.set_float32_matmul_precision('high')
    designs = {}
    with (output/'per_graph.jsonl').open('x') as handle:
        for label, loss_enabled in [('off', False), ('on', True)]:
            print(f'SFT seed {block["sft_seed"]}, backward loss {label}', flush=True)
            torch.manual_seed(block['sft_seed'])
            policy = Policy(starting)
            designs[label] = fit_backward_targets(policy, block['sft_seed'],
                                                  block['sft_graph_seed_start'], loss_enabled)
            rows, reference = evaluate(policy, manifest)
            for row in rows:
                handle.write(json.dumps(dict(backward_target_loss=label, policy='starting', **row))+'\n')
            handle.flush()
            histories = train(policy, manifest, dict(experiment='sft',
                                                     rollout_seed=manifest['grpo_rollout_seed'],
                                                     probe_updates=0),
                              'masked', output/f'{label}-masked.jsonl', dose=None)
            designs[label]['masked_optimizer_steps'] = histories[-1]['optimizer_steps']
            designs[label]['masked_action_tokens'] = sum(r['optimized_action_tokens'] for r in histories)
            rows, _ = evaluate(policy, manifest, reference)
            for row in rows:
                handle.write(json.dumps(dict(backward_target_loss=label, policy='masked', **row))+'\n')
            handle.flush()
            del policy
    for key in ('data_sha256', 'schedule_sha256', 'sampled_target_slots'):
        assert designs['on'][key] == designs['off'][key]
    for kind in ('forward', 'stop'):
        assert designs['on']['supervised_target_slots'][kind] == designs['off']['supervised_target_slots'][kind]
    write_json(output/'sft-designs.json', designs)
    (output/'PASSED').touch()


def summarize(path, root):
    import numpy as np

    manifest = json.loads(path.read_text())
    seeds = manifest['suites'][0]['seeds']
    draws = np.random.default_rng(1_623_000).integers(0, len(seeds), (5000, len(seeds)))
    report = []
    for index, block in enumerate(manifest['blocks']):
        directory = root/f'replicate-{index}'
        if not (directory/'PASSED').is_file():
            raise RuntimeError(f'Incomplete SFT replicate: {directory}')
        config = json.loads((directory/'config.json').read_text())
        assert config['manifest_sha256'] == digest(path) and config['block'] == block
        rows = [json.loads(line) for line in (directory/'per_graph.jsonl').read_text().splitlines()]
        rates = {}
        arrays = {}
        for arm in ('on', 'off'):
            for stage in ('starting', 'masked'):
                selected = [r for r in rows if r['policy']==stage and r['backward_target_loss']==arm]
                assert [row['seed'] for row in selected] == seeds
                arrays[arm, stage] = np.array([r['canonical']['actual']['returned'] for r in selected])
            rates[arm] = {stage: fmean(arrays[arm, stage]) for stage in ('starting', 'masked')}
            rates[arm]['masked_change'] = rates[arm]['masked'] - rates[arm]['starting']
        comparison = {}
        for label, values in (
                ('sft_start_on_minus_off', arrays['on','starting']-arrays['off','starting']),
                ('final_on_minus_off', arrays['on','masked']-arrays['off','masked']),
                ('masked_change_on_minus_off', (arrays['on','masked']-arrays['on','starting']) -
                 (arrays['off','masked']-arrays['off','starting']))):
            comparison[label] = dict(change=fmean(values),
                                     graph_bootstrap_95=np.quantile(values[draws].mean(axis=1),
                                                                   [.025,.975]).tolist())
        report.append(dict(block=block, job=config['slurm_job_id'], rates=rates,
                           paired_contrasts=comparison,
                           designs=json.loads((directory/'sft-designs.json').read_text())))
    write_json(root/'summary.json', dict(manifest_sha256=digest(path), per_sft_seed=report))
    print(root/'summary.json')


def _sft_repeat(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--core', type=Path, required=True)
    frozen.add_argument('--output', type=Path, required=True)
    experiment = commands.add_parser('run')
    experiment.add_argument('--manifest', type=Path, required=True)
    experiment.add_argument('--index', type=int, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    report = commands.add_parser('report')
    report.add_argument('--manifest', type=Path, required=True)
    report.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        sft_freeze(args.core, args.output)
    elif args.command == 'run':
        sft_run(args.manifest, args.index, args.output)
    else:
        summarize(args.manifest, args.root)


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def audit_training(manifest, block, directory):
    methods = manifest['arms'][block['experiment']]
    summary = json.loads((directory / 'training-summary.json').read_text())
    training = {}
    for mode in methods:
        rows = read_rows(directory / f'{mode}.jsonl')
        assert [row['seed'] for row in rows] == manifest['training_graphs'][block['experiment']]
        assert all(len(row['episodes']) == manifest['rollouts'] for row in rows)
        active = 0
        for i, row in enumerate(rows):
            episodes = [SimpleNamespace(**e) for e in row['episodes']]
            tie_failures = mode == 'tied_failures'
            assert all(e.training_reward == training_reward(e, tie_failures) for e in episodes)
            retained, weights, status = advantages(
                episodes, masked=mode in ('masked', 'tied_failures'), tie_failures=tie_failures)
            selected = retained if status == 'active' else []
            if mode == 'standard_dose':
                target = training['masked']['tokens_by_group'][i]
                assert row['target_action_tokens'] == target
                if target and status == 'active':
                    selected = select_dose([len(e.actions) for e in episodes], target,
                                           seed=1000 * block['rollout_seed'] + i)
                else:
                    selected = []
                    status = 'dose_skip' if status == 'active' else status
            assert selected == row['selected'] and retained == row['retained'] and status == row['status']
            assert all(isclose(a, b, abs_tol=1e-12)
                       for a, b in zip(weights, row['advantages'], strict=True))
            assert row['optimized_action_tokens'] == sum(len(episodes[j].actions) for j in selected)
            weight_by_index = dict(zip(retained, weights)) if weights else {}
            assert row['nonzero_advantage_tokens'] == sum(
                len(episodes[j].actions) for j in selected if weight_by_index[j] != 0)
            if mode in ('masked', 'tied_failures'):
                assert all(not episodes[j].backward for j in selected)
            active += bool(selected)
            assert row['optimizer_steps'] == active
        total = summary[mode]
        tokens = [r['optimized_action_tokens'] for r in rows]
        assert (total['optimizer_steps'], total['optimized_action_tokens']) == (active, sum(tokens))
        expected_probes = min(active, block['probe_updates']) if mode == 'masked' else 0
        assert len(total['step_probes']) == expected_probes
        training[mode] = dict(
            optimizer_steps=active, tokens_by_group=tokens, optimized_action_tokens=sum(tokens),
            nonzero_advantage_tokens=total['nonzero_advantage_tokens'],
            group_status=dict(Counter(row['status'] for row in rows)),
            selected_trajectories=sum(len(row['selected']) for row in rows),
            selected_backward=sum(row['episodes'][j]['backward'] for row in rows for j in row['selected']),
            step_probes=total['step_probes'])
    if 'standard_dose' in training:
        a, b = training['masked'], training['standard_dose']
        b['token_difference_vs_masked'] = [y-x for x, y in
                                          zip(a['tokens_by_group'], b['tokens_by_group'], strict=True)]
        b['same_step_schedule'] = [bool(n) for n in a['tokens_by_group']] == [
            bool(n) for n in b['tokens_by_group']]
    return training


def per_graph_metrics(row):
    canonical = row['canonical']
    metrics = dict(
        exact=canonical['actual']['returned'], forced_stop=canonical['actual']['stop'],
        alternate_exact=row['alternate']['actual']['returned'],
        fixed_stop_exact=canonical.get('baseline_stop', canonical['actual'])['returned'],
        stop_only_exact=canonical.get('baseline_choices', canonical['actual'])['returned'],
        two_edge=row['two_edge'], first_correct=row['first_correct'],
        single_edge_full_logp=row['single_edge_full_logp'],
    )
    if row['free']:
        trials = row['free']
        metrics.update(
            goals=fmean(e['success'] for e in trials),
            stop=fmean(e['stopped'] for e in trials),
            wrong_leaf=fmean(e['wrong_leaf_attempt'] is not None for e in trials),
            retreat=fmean(e['retreat_attempt'] is not None for e in trials),
            returned_after_retreat=fmean(e['returned_after_retreat'] for e in trials),
            capped_attempts=fmean(e['attempts'] if e['success'] else row['budget'] for e in trials),
        )
    return metrics


def free_counts(records):
    trials = [e for row in records for e in row['free']]
    if not trials:
        return None
    assert all(e['wrong_leaf_attempt'] is not None and e['retreat_attempt'] is not None
               for e in trials if e['returned_after_retreat'])
    return dict(episodes=len(trials), goals=sum(e['success'] for e in trials),
                wrong_leaf=sum(e['wrong_leaf_attempt'] is not None for e in trials),
                retreat=sum(e['retreat_attempt'] is not None for e in trials),
                returned_after_retreat=sum(e['returned_after_retreat'] for e in trials),
                stopped=sum(e['stopped'] for e in trials),
                early_stop=sum(e['stopped'] and e['wrong_leaf_attempt'] is None for e in trials),
                budget_exhausted=sum(not e['success'] and not e['stopped'] for e in trials))


def suite_results(rows, suite, block, manifest):
    arms = ('starting', *manifest['arms'][block['experiment']])
    records = {arm: [row for row in rows if row['policy']==arm and row['depth']==suite['depth']]
               for arm in arms}
    for selected in records.values():
        assert [row['seed'] for row in selected] == suite['seeds']
        assert all(len(row['free']) == suite['unforced_replicates'] for row in selected)
    values = {arm: [per_graph_metrics(row) for row in selected] for arm, selected in records.items()}
    means = {arm: {key: fmean(row[key] for row in data) for key in data[0]}
             for arm, data in values.items()}
    comparisons = [('masked', 'starting')]
    if block['experiment'] == 'dose':
        comparisons.extend([('masked', 'standard_dose'), ('standard_dose', 'starting'),
                            ('standard', 'starting'), ('masked', 'standard')])
    else:
        comparisons.extend([('tied_failures', 'starting'), ('tied_failures', 'masked')])
    n = len(suite['seeds'])
    sample = np.random.default_rng(871_200 + suite['depth']).integers(0, n, (5_000, n))
    effects = {}
    for arm, from_arm in comparisons:
        estimates = {}
        for key in means[arm]:
            differences = np.array([after[key]-before[key] for after, before
                                    in zip(values[arm], values[from_arm], strict=True)])
            estimates[key] = dict(
                change=float(differences.mean()),
                graph_bootstrap_95=np.quantile(differences[sample].mean(axis=1), [.025,.975]).tolist())
        effects[f'{arm}_vs_{from_arm}'] = estimates
    return dict(graphs=n, means=means, contrasts=effects,
                unforced_counts={arm: free_counts(selected) for arm, selected in records.items()})


def combine(blocks):
    groups = {}
    for experiment, comparison in [('dose', 'masked_vs_standard_dose'),
                                   ('reward', 'tied_failures_vs_masked')]:
        entries = [entry for entry in blocks if entry['block']['experiment'] == experiment]
        if not entries:
            continue
        suite_results = {}
        for depth in ('3', '6'):
            suite = [entry['depths'][depth]['contrasts'][comparison] for entry in entries]
            metrics = {}
            for name in suite[0]:
                by_seed = {entry['block']['rollout_seed']: unit[name]['change']
                           for entry, unit in zip(entries, suite, strict=True)}
                values = list(by_seed.values())
                metrics[name] = dict(by_rollout_seed=by_seed, mean=fmean(values),
                                     range=[min(values), max(values)],
                                     sample_sd=stdev(values) if len(values) > 1 else None)
            suite_results[depth] = metrics
        groups[experiment] = dict(comparison=comparison, rollout_seeds=len(entries), depths=suite_results)
    return groups


def report_run(args):
    manifest = json.loads(args.manifest.read_text())
    checksum = digest(args.manifest)
    blocks = []
    for index, block in enumerate(manifest['blocks']):
        directory = args.root / f'block-{index}'
        if not (directory/'PASSED').is_file():
            raise RuntimeError(f'Incomplete experiment block: {directory}')
        config = json.loads((directory/'config.json').read_text())
        assert config['manifest_sha256'] == checksum and config['block'] == block
        rows = read_rows(directory/'per_graph.jsonl')
        training = audit_training(manifest, block, directory)
        depths = {str(suite['depth']): suite_results(rows, suite, block, manifest)
                  for suite in manifest['suites']}
        blocks.append(dict(block=block, job=config['slurm_job_id'], training=training, depths=depths))
    result = dict(manifest_sha256=checksum, per_block=blocks, across_rollout_seeds=combine(blocks))
    write_json(args.root/'summary.json', result)
    with (args.root/'per-seed.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('experiment', 'seed', 'depth', 'arm', 'exact_return', 'alternate_exact_return',
                         'fixed_stop_exact_return', 'two_edge_prob', 'single_edge_full_logp',
                         'optimizer_steps', 'action_tokens'))
        for entry in blocks:
            block = entry['block']
            for depth, results in entry['depths'].items():
                for arm, metrics in results['means'].items():
                    training = entry['training'].get(arm, {})
                    writer.writerow((block['experiment'], block['rollout_seed'], depth, arm,
                                     metrics['exact'], metrics['alternate_exact'],
                                     metrics['fixed_stop_exact'], metrics['two_edge'],
                                     metrics['single_edge_full_logp'], training.get('optimizer_steps', 0),
                                     training.get('optimized_action_tokens', 0)))
    print(args.root/'summary.json')


def _report(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    report_run(parser.parse_args(argv))


COMMANDS = {
    'freeze': lambda argv: _confirm(['freeze', *argv]),
    'run': lambda argv: _confirm(['run', *argv]),
    'sft-freeze': lambda argv: _sft_repeat(['freeze', *argv]),
    'sft-run': lambda argv: _sft_repeat(['run', *argv]),
    'sft-report': lambda argv: _sft_repeat(['report', *argv]),
    'report': _report,
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: python -m backtracking.review {{{",".join(COMMANDS)}}} [options]')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
