"""Scale replication: the label-reading start study and the transfer test with Qwen2.5-1.5B.

Every 0.5B result in the paper comes from Qwen2.5-0.5B. This module repeats the two studies that carry
the paper's conclusion with Qwen2.5-1.5B base, changing nothing but the model:

  1. Starts. runs/transfer-starts with the retracing SFT recipe, steps, checks, start rule, and selection
     unchanged. Twelve SFT seeds (42-53) are frozen up front, and the starts are the first three qualifying
     seeds in seed order, so no extension is chosen after seeing results. Run with starts.run.
  2. Grid. runs/resume/new-starts with the GRPO settings, evaluation (seven-action audit, permutation
     test, nested search, free search, fork probe), primary endpoint, and decision rules unchanged: each
     start x {original, tied} reward x {standard, masked} x 3 GRPO seeds. Run with resume.run_grid and
     reported with resume report-grid (transfer.report).

The manifests are copies of their 0.5B counterparts with only these keys replaced: the model path,
revision, and hash; the SFT seeds; the starts; the task list; the checkpoint archive; and the source
hashes. `check` asserts that every other key is identical. No hyperparameter was retuned for 1.5B.

Jobs request H100 or H200 GPUs (80 GB or more): full-parameter AdamW in fp32 needs about 25 GB for the
1.5B weights, gradients, and moments before activations, and the A100s in the partition have 40 GB.
`pilot` measures memory and step times for both model sizes on one GPU before any study is submitted.

python -m backtracking.scale pilot --output runs/scale/pilot                 (GPU)
python -m backtracking.scale freeze-starts [--smoke]                          (CPU)
python -m backtracking.scale freeze-grid --starts runs/scale/starts/starts.json [--smoke]   (CPU)
python -m backtracking.scale check --manifest M                               (CPU)
"""
import argparse
import copy
import json
import time
from pathlib import Path

from backtracking import resume
from backtracking.common import digest, MODEL_FILES, write_json


MODEL = Path('lab-storage/models/Qwen2.5-1.5B')


MODEL_REVISION = '8faed761d45a263340a0528343f099c05c9a4323'


SMALL = Path('lab-storage/models/Qwen2.5-0.5B')


SEEDS = tuple(range(42, 54))


REWARDS = ('original', 'tied')


STARTS_TEMPLATE = dict(full=Path('runs/transfer-starts/manifest.json'), smoke=Path('runs/transfer-starts/smoke.json'))


GRID_TEMPLATE = dict(full=Path('runs/resume/new-starts.json'), smoke=Path('runs/resume/old-tied-smoke.json'))


ARCHIVE = Path('lab-storage/rl-checkpoints/cs2823_final/runs/scale')


SOURCES = resume.SOURCES + ('backtracking/scale.py',)


STARTS_REPLACED = ('tasks', 'sft.base', 'sft.base_revision', 'sft.base_model_sha256', 'archive', 'source_sha256', 'scale')


GRID_REPLACED = ('name', 'starts', 'starts_source', 'starts_sha256', 'tasks', 'archive', 'source_sha256', 'scale')


def model_record(path):
    """Path, revision, and the weights' hash, checked against the hash Hugging Face recorded at download."""
    weights = digest(path / 'model.safetensors')
    metadata = (path / '.cache/huggingface/download/model.safetensors.metadata').read_text().split()
    if metadata[1] != weights:
        raise ValueError(f'{path}: weights do not match the downloaded file hash')
    return dict(path=str(path), revision=metadata[0], model_sha256=weights)


def kind(smoke):
    return 'smoke' if smoke else 'full'


def freeze_starts(output, smoke):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'starts-{kind(smoke)}.json'
    if path.exists():
        raise FileExistsError(path)
    record = model_record(MODEL)
    if record['revision'] != MODEL_REVISION:
        raise ValueError(f"unexpected revision {record['revision']}")
    manifest = json.loads(STARTS_TEMPLATE[kind(smoke)].read_text())
    seeds = SEEDS[:1] if smoke else SEEDS
    manifest['tasks'] = [dict(label=f'canonical-seed{seed}', arm='canonical', seed=seed) for seed in seeds]
    manifest['sft'].update(base=record['path'], base_revision=record['revision'], base_model_sha256=record['model_sha256'])
    manifest['archive'] = str(ARCHIVE / 'starts' / kind(smoke))
    manifest['source_sha256'] = {name: digest(Path(name)) for name in SOURCES}
    manifest['scale'] = dict(template=str(STARTS_TEMPLATE[kind(smoke)]), replaced=list(STARTS_REPLACED),
                             seeds=f'{seeds[0]}-{seeds[-1]}, all frozen before any run; starts are the first '
                                   f"{manifest['selection']['max_starts']} qualifying in seed order",
                             runner='python -m backtracking.starts run', selection='python -m backtracking.starts select')
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path, f"{len(manifest['tasks'])} SFT seeds")


def freeze_grid(output, starts_path, smoke):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'grid-{kind(smoke)}.json'
    if path.exists():
        raise FileExistsError(path)
    template = json.loads(GRID_TEMPLATE[kind(smoke)].read_text())
    if smoke:
        record = model_record(MODEL)
        chosen = [dict(label='smoke-qwen1.5b-base', checkpoint=dict(
            path=record['path'], files_sha256={n: digest(MODEL / n) for n in MODEL_FILES}))]
        starts_sha = None
    else:
        chosen, starts_sha = json.loads(starts_path.read_text())['starts'], digest(starts_path)
        if not chosen:
            raise ValueError('No start qualified')
    entries = [dict(start, label=f"{start['label']}-{reward}", source_label=start['label'], reward=reward)
               for start in chosen for reward in REWARDS]
    seeds = sorted({t['seed'] for t in template['tasks']})
    manifest = copy.deepcopy(template)
    manifest.update(
        name='scale-grid', starts=entries, starts_source=None if smoke else str(starts_path), starts_sha256=starts_sha,
        tasks=[dict(label=f"{e['label']}-{arm}-{seed}", start=e['label'], arm=arm, seed=seed)
               for e in entries for arm in ('standard', 'masked') for seed in seeds],
        archive=str(ARCHIVE / 'grid' / kind(smoke)),
        source_sha256={n: digest(Path(n)) for n in SOURCES},
        scale=dict(template=str(GRID_TEMPLATE[kind(smoke)]), replaced=list(GRID_REPLACED),
                   runner='python -m backtracking.resume run-grid', report='python -m backtracking.resume report-grid'))
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path, f"{len(manifest['tasks'])} tasks")


def flatten(data, prefix=''):
    out = {}
    for key, value in data.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict) and name in ('sft',):
            out.update(flatten(value, name + '.'))
        else:
            out[name] = value
    return out


def check(manifest_path):
    """CPU: model integrity, identical tokenizer, and every key but the replaced ones equal to the 0.5B template."""
    manifest = json.loads(manifest_path.read_text())
    template = json.loads(Path(manifest['scale']['template']).read_text())
    replaced = set(manifest['scale']['replaced'])
    a, b = flatten(manifest), flatten(template)
    differing = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    unexpected = [k for k in differing if k not in replaced]
    if unexpected:
        raise AssertionError(f'keys differ from the 0.5B template: {unexpected}')
    print(f'{manifest_path}: differs from {manifest["scale"]["template"]} only in {differing}')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        assert digest(MODEL / name) == digest(SMALL / name), name
    print('tokenizer files identical to Qwen2.5-0.5B')
    for name, expected in manifest['source_sha256'].items():
        assert digest(Path(name)) == expected, name
    if 'sft' in manifest:
        record = model_record(Path(manifest['sft']['base']))
        assert record['model_sha256'] == manifest['sft']['base_model_sha256']
        assert record['revision'] == manifest['sft']['base_revision'] == MODEL_REVISION
        from backtracking import starts

        starts.check(manifest_path)
    else:
        resume.check_grid(manifest_path)
        for start in manifest['starts']:
            for name, expected in start['checkpoint']['files_sha256'].items():
                assert digest(Path(start['checkpoint']['path']) / name) == expected, (start['label'], name)
        print('start checkpoints match their recorded hashes')


def pilot(output, sft_steps=20, groups=3):
    """GPU: memory and wall time per SFT step, per GRPO group, and per full evaluation, for 0.5B and 1.5B."""
    import shutil

    import torch
    import torch.nn.functional as F

    from backtracking import debiased, transfer
    from backtracking.env import advantages, task
    from backtracking.policy import FORMAT_LR, Policy, rollout, update

    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path('runs/transfer/manifest.json').read_text())
    torch.set_float32_matmul_precision('high')
    results = dict(gpu=torch.cuda.get_device_name(), memory_gb=torch.cuda.get_device_properties(0).total_memory / 2**30)
    for label, path in (('0.5B', SMALL), ('1.5B', MODEL)):
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        policy = Policy(path)
        rows = [r for i in range(16) for r in debiased.examples(policy, 'canonical', 1_004_200 + i, early_stop=i % 8 == 0)]
        optimizer = torch.optim.AdamW(policy.model.parameters(), lr=FORMAT_LR, fused=True)
        import random
        rng = random.Random(0)
        torch.cuda.synchronize()
        started = time.monotonic()
        for _ in range(sft_steps):
            batch = rng.sample(rows, 4)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(policy.logits([r['prompt'] for r in batch], full=True),
                                   policy.codes[[r['action'] for r in batch]])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.)
            optimizer.step()
        torch.cuda.synchronize()
        sft_step = (time.monotonic() - started) / sft_steps
        sft_peak = torch.cuda.max_memory_allocated() / 2**30
        del optimizer
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        optimizer = torch.optim.AdamW(policy.model.parameters(), lr=3e-6, fused=True)
        started = time.monotonic()
        for group in range(groups):
            episodes = [task(42_000 + group) for _ in range(48)]
            actions, _ = rollout(policy, episodes, temperature=1.7)
            retained, weights, status = advantages(episodes, False)
            if status == 'active':
                update(policy, optimizer, actions, retained, weights, 4, temperature=1.7, normalizer=len(retained))
        torch.cuda.synchronize()
        grpo_group = (time.monotonic() - started) / groups
        grpo_peak = torch.cuda.max_memory_allocated() / 2**30
        out = output / f'eval-{label}'
        if out.exists():
            shutil.rmtree(out)
        started = time.monotonic()
        summary, _ = transfer.evaluate(policy, manifest, out, None)
        evaluation = time.monotonic() - started
        started = time.monotonic()
        resume.probe(policy)
        probe = time.monotonic() - started
        shutil.rmtree(out)
        results[label] = dict(sft_step_seconds=sft_step, sft_peak_gb=sft_peak, grpo_group_seconds=grpo_group,
                              grpo_peak_gb=grpo_peak, evaluation_seconds=evaluation, probe_seconds=probe,
                              base_free_success=summary['free_calibration']['free_success'],
                              base_valid=summary['free_calibration']['free_valid_action_rate'])
        print(label, json.dumps({k: round(v, 3) for k, v in results[label].items()}), flush=True)
        del policy, optimizer
        torch.cuda.empty_cache()
    small, large = results['0.5B'], results['1.5B']
    results['ratio'] = {k: large[k] / small[k] for k in ('sft_step_seconds', 'grpo_group_seconds', 'evaluation_seconds')}
    write_json(output / 'pilot.json', results)
    print('ratios', json.dumps({k: round(v, 2) for k, v in results['ratio'].items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    piloted = commands.add_parser('pilot')
    piloted.add_argument('--output', type=Path, default=Path('runs/scale/pilot'))
    frozen = commands.add_parser('freeze-starts')
    frozen.add_argument('--output', type=Path, default=Path('runs/scale'))
    frozen.add_argument('--smoke', action='store_true')
    grid = commands.add_parser('freeze-grid')
    grid.add_argument('--output', type=Path, default=Path('runs/scale'))
    grid.add_argument('--starts', type=Path, default=Path('runs/scale/starts/starts.json'))
    grid.add_argument('--smoke', action='store_true')
    checked = commands.add_parser('check')
    checked.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'pilot':
        pilot(args.output)
    elif args.command == 'freeze-starts':
        freeze_starts(args.output, args.smoke)
    elif args.command == 'freeze-grid':
        freeze_grid(args.output, args.starts, args.smoke)
    else:
        check(args.manifest)
