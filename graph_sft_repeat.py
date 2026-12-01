"""Repeat matched backward-target SFT on independent seeds at a fixed GRPO seed."""
import argparse
import json
import os
from pathlib import Path
from statistics import fmean

from graph_confirm import SOURCES, digest, train, write_json

EXTRA_SOURCES = ('graph_retrace.py', 'graph_sft_ablation.py', 'graph_sft_repeat.py', 'graph_sft_repeat_job.sh')


def freeze(core, output):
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


def run(path, index, output):
    import torch

    from graph_confirm_eval import evaluate
    from graph_sft_ablation import fit_backward_targets
    from graph_train import Policy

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


if __name__ == '__main__':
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
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.core, args.output)
    elif args.command == 'run':
        run(args.manifest, args.index, args.output)
    else:
        summarize(args.manifest, args.root)
