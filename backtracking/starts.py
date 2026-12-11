"""Starting policies for the transfer test: label-reading retracing starts with room after DEAD.

runs/debiased-start showed that the original retracing SFT recipe (earliest-letter targets) reads the
menu once it trains past the letter-position phase (permutation lambda 0.80-1.00 by step 640 in
seeds 42-44), and that the probability of continuing backward after DEAD is not constrained by the
supervised data: it ranged from 0.3% to 97% across seeds and steps. This module reruns that recipe
for six SFT seeds and keeps the checkpoints that qualify as starts for the masked-GRPO transfer test.

The rule was fixed before any GRPO run. A checkpoint qualifies when all of these hold:
  lambda (destination level) on post-GOAL return interior states >= 0.80;
  probability of the return edges among legal letters on those states >= 0.90;
  probability of continuing backward among legal letters after the turn at DEAD (the seven-action
    audit's post-turn states) between 0.10 and 0.80, so that both arms have room to move it;
  the original competence checks (valid actions >= 0.85, free success >= 0.25, forced-return room);
  a masked-GRPO training signal in the scout at temperature 1.7, the temperature of the GRPO runs.
Per SFT seed, the qualifying checkpoint whose backward-after-DEAD probability is closest to 0.45
(the middle of the range) is that seed's start, with ties going to the earlier step. The starts are
the first three qualifying SFT seeds in seed order.

Subcommands: freeze and check (CPU), run (GPU, one SFT seed per array index), select (CPU).
"""
import argparse
import gzip
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

from backtracking.common import digest, MODEL_FILES, write_json
from backtracking import debiased


SEEDS = (42, 43, 44, 45, 46, 47)


RULE = dict(lambda_return_min=0.80, return_accuracy_min=0.90, backward_after_dead=(0.10, 0.80),
            valid_min=0.85, free_success_min=0.25, scout_temperature=1.7)


TARGET = 0.45


MAX_STARTS = 3


ARCHIVE = Path('lab-storage/rl-checkpoints/cs2823_final/runs/transfer-starts')


SOURCES = debiased.SOURCES + ('backtracking/starts.py',)


def freeze(output, smoke):
    output.mkdir(parents=True, exist_ok=True)
    path = output / ('smoke.json' if smoke else 'manifest.json')
    if path.exists():
        raise FileExistsError(path)
    permutation = Path('runs/permutation-test/smoke.json' if smoke else 'runs/permutation-test/manifest.json')
    seeds = SEEDS[:1] if smoke else SEEDS
    manifest = dict(
        smoke=smoke,
        tasks=[dict(label=f'canonical-seed{seed}', arm='canonical', seed=seed) for seed in seeds],
        sft=dict(base=str(debiased.BASE), base_revision=debiased.BASE_REVISION,
                 base_model_sha256=digest(debiased.BASE / 'model.safetensors'),
                 steps=8 if smoke else debiased.STEPS, check_at=[4, 8] if smoke else list(debiased.CHECK_AT),
                 sft_graphs=8 if smoke else debiased.SFT_GRAPHS, forward_weight=debiased.FORWARD_WEIGHT,
                 early_stop_every=debiased.STOP_STRIDE, batch_size=debiased.BATCH_SIZE,
                 learning_rate='policy.FORMAT_LR (2e-5)', target_rule='earliest letter reaching the target, as prep-final'),
        readiness=dict(scout_groups=2 if smoke else debiased.SCOUT_GROUPS, rollouts=4 if smoke else debiased.ROLLOUTS,
                       scout_temperatures=list(debiased.SCOUT_TEMPERATURES)),
        rule=RULE | dict(backward_after_dead=list(RULE['backward_after_dead']),
                         competence='valid actions, free success, and forced-return room as in pilot.sft_run'),
        selection=dict(per_seed=f'qualifying checkpoint with backward-after-DEAD closest to {TARGET}; ties to the earlier step',
                       starts=f'first {MAX_STARTS} qualifying SFT seeds in seed order', target=TARGET, max_starts=MAX_STARTS),
        permutation_manifest=str(permutation), permutation_manifest_sha256=digest(permutation),
        archive=str(ARCHIVE / ('smoke' if smoke else 'full')),
        source_sha256={name: digest(Path(name)) for name in SOURCES})
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path)


def check(manifest_path):
    """CPU check: the pools equal pilot.retracing_examples, and the permutation states rebuild."""
    from backtracking.pilot import retracing_examples

    manifest = json.loads(manifest_path.read_text())
    policy = debiased.PromptOnly(manifest['sft']['base'])
    graphs = manifest['sft']['sft_graphs']
    for task in manifest['tasks']:
        rows = debiased.pool(policy, 'canonical', task['seed'], graphs)
        start = debiased.graph_seed_start(task['seed'])
        original = [example for index in range(graphs)
                    for example in retracing_examples(policy, start + index, debiased.FORWARD_WEIGHT,
                                                      'early' if index % debiased.STOP_STRIDE == 0 else None)]
        assert [(r['prompt'], r['action']) for r in rows] == original
        print(f"{task['label']}: {len(rows)} examples equal pilot.retracing_examples; "
              f'target letters {debiased.letter_table(rows)}')
    assert digest(Path(manifest['permutation_manifest'])) == manifest['permutation_manifest_sha256']
    from backtracking import permutation

    permutation.check(Path(manifest['permutation_manifest']))
    synthetic = dict(lam=0.9, ret=0.95, back=0.5, valid=0.9, free=0.3, room=True, signal=True)
    assert all(qualifies(**synthetic, rule=manifest['rule']).values())
    assert not all(qualifies(**synthetic | dict(back=0.85), rule=manifest['rule']).values())
    assert not all(qualifies(**synthetic | dict(lam=0.79), rule=manifest['rule']).values())
    print('start rule accepts and rejects synthetic checkpoints as specified')


def qualifies(lam, ret, back, valid, free, room, signal, rule):
    low, high = rule['backward_after_dead']
    return dict(lambda_return=lam is not None and lam >= rule['lambda_return_min'],
                return_accuracy=ret >= rule['return_accuracy_min'],
                backward_after_dead_in_range=low <= back <= high,
                valid_actions=valid >= rule['valid_min'], free_success=free >= rule['free_success_min'],
                return_room=room, masked_signal=signal)


def observed(analysis):
    return analysis['correct_destination_given_legal']['original']['observed']


def run(manifest_path, index, root):
    import torch

    from backtracking.pilot import CALIBRATION_START, forced_suite, free_calibration, scout
    from backtracking.policy import fit_format, Policy, save

    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen code has changed: {name}')
    if digest(Path(manifest['permutation_manifest'])) != manifest['permutation_manifest_sha256']:
        raise ValueError('Permutation manifest changed')
    permutation_manifest = json.loads(Path(manifest['permutation_manifest']).read_text())
    spec, sft, rule = manifest['tasks'][index], manifest['sft'], manifest['rule']
    final = root / spec['label']
    if (final / 'PASSED').is_file():
        print(f'{spec["label"]} already complete', flush=True)
        return
    partial = root / f'{spec["label"]}.partial'
    archive = Path(manifest['archive']) / spec['label']
    for stale in (partial, archive):
        if stale.exists():
            shutil.rmtree(stale)
    partial.mkdir(parents=True)
    base = Path(sft['base'])
    if digest(base / 'model.safetensors') != sft['base_model_sha256']:
        raise ValueError('Base checkpoint changed')
    write_json(partial / 'config.json', dict(
        task=spec, manifest=str(manifest_path), manifest_sha256=digest(manifest_path),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), slurm_array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
        slurm_restart_count=os.environ.get('SLURM_RESTART_COUNT'), gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__))

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (partial / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        print(line[:400], flush=True)

    torch.manual_seed(spec['seed'])
    torch.set_float32_matmul_precision('high')
    policy = Policy(base)
    start = debiased.graph_seed_start(spec['seed'])
    per_graph = {start + i: debiased.examples(policy, 'canonical', start + i, early_stop=i % debiased.STOP_STRIDE == 0)
                 for i in range(sft['sft_graphs'])}
    rows = [row for i in range(sft['sft_graphs']) for row in per_graph[start + i]]
    log('pool', examples=len(rows), kinds=dict(Counter(r['kind'] for r in rows)),
        target_letters=debiased.letter_table(rows))
    requested = []

    def make_examples(model, graph_seed):
        requested.append(graph_seed)
        return [(r['prompt'], r['action']) for r in per_graph[graph_seed]]

    readiness = manifest['readiness']
    results = []
    started = time.monotonic()

    def at_step(step):
        if step not in sft['check_at']:
            return False
        out = partial / f'step-{step}'
        out.mkdir()
        device = [torch.cuda.current_device()]
        with torch.random.fork_rng(devices=device):
            calibration = free_calibration(policy)
            forced = {str(depth): forced_suite(policy, depth, budget, CALIBRATION_START + offset)
                      for depth, budget, offset in ((3, 14, 0), (6, 20, 1000))}
        scouts = {}
        for temperature in readiness['scout_temperatures']:
            with torch.random.fork_rng(devices=device):
                groups = scout(policy, spec['seed'], readiness['scout_groups'], readiness['rollouts'], temperature)
            scouts[str(temperature)] = dict(debiased.scout_signal(groups), groups=groups)
        with gzip.open(out / 'states.jsonl.gz', 'wt') as handle:
            scored = debiased.score(policy, permutation_manifest, handle)
        permutation = debiased.lambdas(scored)
        lam = permutation['post_goal']['backward_interior']['lambda']['class']['estimate']
        ret = observed(permutation['post_goal']['backward_interior'])
        back = observed(permutation['audit']['all'])
        checks = qualifies(lam, ret, back, calibration['free_valid_action_rate'], calibration['free_success'],
                           any(.05 <= r['returned'] / sum(r.values()) <= .95 for r in forced.values()),
                           scouts[str(rule['scout_temperature'])]['signal'], rule)
        result = dict(step=step, seconds=round(time.monotonic() - started), free_calibration=calibration,
                      forced_return=forced, scouts=scouts, permutation=permutation, lambda_return=lam,
                      return_accuracy=ret, backward_after_dead=back, checks=checks, qualifies=all(checks.values()))
        if result['qualifies']:
            path = out / 'checkpoint'
            save(policy, path, archive=archive / f'step-{step}')
            result['checkpoint'] = dict(path=str(archive / f'step-{step}'),
                                        files_sha256={n: digest(path / n) for n in MODEL_FILES})
        write_json(out / 'checks.json', result)
        results.append(result)
        log('check', step=step, lambda_return=lam, return_accuracy=ret, backward_after_dead=back,
            free_success=calibration['free_success'], valid=calibration['free_valid_action_rate'],
            qualifies=result['qualifies'], failed=[k for k, v in checks.items() if not v])
        return False

    fit_format(policy, spec['seed'], sft['steps'], sft['batch_size'], make_examples=make_examples,
               graph_count=sft['sft_graphs'], stop_after_step=at_step)
    assert requested == [start + i for i in range(sft['sft_graphs'])]
    write_json(partial / 'summary.json', dict(task=spec, steps=[
        {k: v for k, v in r.items() if k not in ('scouts', 'permutation')}
        | dict(scouts={t: {k: v for k, v in s.items() if k != 'groups'} for t, s in r['scouts'].items()},
               permutation={suite: {phase: dict(states=a['states'], layouts=a['layouts'], **{'lambda': a['lambda']},
                                                correct_destination_given_legal=a['correct_destination_given_legal'])
                                    for phase, a in phases.items()}
                            for suite, phases in r['permutation'].items()})
        for r in results]))
    (partial / 'PASSED').touch()
    partial.rename(final)
    print(f'{spec["label"]}: done in {time.monotonic() - started:.0f} s; qualifying steps '
          f'{[r["step"] for r in results if r["qualifies"]]}', flush=True)


def select(manifest_path, root):
    manifest = json.loads(manifest_path.read_text())
    target, chosen, table = manifest['selection']['target'], [], []
    for spec in manifest['tasks']:
        data = json.loads((root / spec['label'] / 'summary.json').read_text())
        qualifying = [r for r in data['steps'] if r['qualifies']]
        for r in data['steps']:
            table.append(dict(label=spec['label'], step=r['step'], lambda_return=r['lambda_return'],
                              return_accuracy=r['return_accuracy'], backward_after_dead=r['backward_after_dead'],
                              qualifies=r['qualifies'], failed=[k for k, v in r['checks'].items() if not v]))
        if not qualifying:
            continue
        best = min(qualifying, key=lambda r: (abs(r['backward_after_dead'] - target), r['step']))
        if len(chosen) < manifest['selection']['max_starts']:
            chosen.append(dict(label=f"{spec['label']}-step{best['step']}", sft_seed=spec['seed'], step=best['step'],
                               lambda_return=best['lambda_return'], return_accuracy=best['return_accuracy'],
                               backward_after_dead=best['backward_after_dead'], checkpoint=best['checkpoint']))
    for row in table:
        print(f"{row['label']:20s} step {row['step']:5d}  lambda {row['lambda_return']:.3f}  return "
              f"{row['return_accuracy']:.3f}  back-after-DEAD {row['backward_after_dead']:.3f}  "
              f"{'QUALIFIES' if row['qualifies'] else 'fails ' + ','.join(row['failed'])}")
    print('selected starts:', [c['label'] for c in chosen])
    write_json(root / 'starts.json', dict(manifest_sha256=digest(manifest_path), rule=manifest['rule'],
                                          selection=manifest['selection'], starts=chosen, checkpoints=table))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--output', type=Path, default=Path('runs/transfer-starts'))
    frozen.add_argument('--smoke', action='store_true')
    checked = commands.add_parser('check')
    checked.add_argument('--manifest', type=Path, required=True)
    trained = commands.add_parser('run')
    trained.add_argument('--manifest', type=Path, required=True)
    trained.add_argument('--index', type=int, required=True)
    trained.add_argument('--output', type=Path, required=True)
    selected = commands.add_parser('select')
    selected.add_argument('--manifest', type=Path, required=True)
    selected.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output, args.smoke)
    elif args.command == 'check':
        check(args.manifest)
    elif args.command == 'run':
        run(args.manifest, args.index, args.output)
    else:
        select(args.manifest, args.root)
