"""Transfer test: does masked GRPO improve the continuation of a retreat after DEAD, from starts that
read the direction labels?

The starts come from runs/transfer-starts (backtracking/starts.py): retracing SFT checkpoints that read
the menu on the post-GOAL return states they were trained on (permutation lambda >= 0.8, return
accuracy >= 90%) and continue backward after DEAD with probability between 10% and 80%. From each
start, standard GRPO (positive control) and masked GRPO (every trajectory with a backward move removed
before group statistics) run for three seeds, with the core runs' settings: 48 rollouts per group at
temperature 1.7, one AdamW step at learning rate 3e-6 per active group, move cost 0.01, no KL. Groups
run 192 instead of 12.

Masked updates never contain a state after a backward move, so the post-turn states of the
seven-action audit are states the masked arm never trains on. The primary endpoint, fixed before any
GRPO run, is the probability of continuing backward among legal letters at those states
(post_turn_backward_given_legal), averaged over the 128 audit layouts and 4 history variants, as the
change from the start to group 192. Decision rules, per start:
  positive control: standard GRPO's seed-averaged change >= +5 pp with a 95% layout interval above 0;
  transfer: masked change with a 95% layout interval above 0;
  no meaningful transfer: masked interval upper bound below a quarter of the standard change;
  otherwise inconclusive. Without the positive control, the masked result is inconclusive.
Secondary: exact forced return with STOP fixed at the start, its Shapley split, permutation lambda
(do the trained policies still read the labels?), the nested search (goal rate from matched dead ends,
history score), and free success.

Subcommands: freeze, check (CPU), run (GPU, one start x arm x seed per index), report (CPU).
"""
import argparse
import gzip
import json
import os
import shutil
import time
from pathlib import Path
from statistics import fmean

from backtracking.common import digest, MODEL_FILES, write_json


ARMS = ('standard', 'masked')


SEEDS = (42, 43, 44)


GROUPS = 192


EVAL_AT = (0, 48, 96, 144, 192)


ROLLOUTS = 48


TEMPERATURE = 1.7


LEARNING_RATE = 3e-6


BATCH_SIZE = 4


PERMUTATION_SUITES = ('audit', 'post_goal')


AUDIT_FIELDS = ('post_turn_backward_given_legal', 'post_turn_stop', 'post_turn_invalid', 'turn',
                'canonical_exact', 'canonical_fixed_stop', 'joint_turn_and_return',
                'canonical_exact_change_from_continue', 'canonical_exact_change_from_legal_given_continue',
                'canonical_exact_change_from_backward_given_legal', 'canonical_exact_change_from_edge_mix')


PRIMARY = 'post_turn_backward_given_legal'


ARCHIVE = Path('lab-storage/rl-checkpoints/cs2823_final/runs/transfer')


SOURCES = ('backtracking/env.py', 'backtracking/policy.py', 'backtracking/pilot.py',
           'backtracking/followups.py', 'backtracking/returns.py', 'backtracking/nested.py',
           'backtracking/nested_search.py', 'backtracking/audit.py', 'backtracking/permutation.py',
           'backtracking/common.py', 'backtracking/debiased.py', 'backtracking/transfer.py', 'jobs/gpu.sh')


def freeze(output, starts_path, smoke):
    output.mkdir(parents=True, exist_ok=True)
    path = output / ('smoke.json' if smoke else 'manifest.json')
    if path.exists():
        raise FileExistsError(path)
    if smoke:
        checkpoint = Path('lab-storage/rl-checkpoints/cs2823_final/runs/debiased-start/full/canonical-seed44/step-1920')
        starts = [dict(label='smoke-canonical-seed44-step1920', checkpoint=dict(
            path=str(checkpoint), files_sha256={n: digest(checkpoint / n) for n in MODEL_FILES}))]
        starts_sha = None
    else:
        selection = json.loads(starts_path.read_text())
        starts, starts_sha = selection['starts'], digest(starts_path)
        if not starts:
            raise ValueError('No start qualified')
    audit_config = json.loads(Path('runs/direction-audit/results/retrace/config.json').read_text())
    audit_suite = dict(audit_config['suite'])
    nested = Path('runs/nested-search/manifest.json')
    permutation = Path('runs/permutation-test/smoke.json' if smoke else 'runs/permutation-test/manifest.json')
    if smoke:
        audit_suite['seeds'] = audit_suite['seeds'][:8]
    tasks = [dict(label=f"{start['label']}-{arm}-{seed}", start=start['label'], arm=arm, seed=seed)
             for start in starts for arm in ARMS for seed in (SEEDS[:1] if smoke else SEEDS)]
    manifest = dict(
        smoke=smoke, starts=starts, starts_source=None if smoke else str(starts_path), starts_sha256=starts_sha,
        tasks=tasks,
        grpo=dict(groups=4 if smoke else GROUPS, eval_at=[0, 4] if smoke else list(EVAL_AT),
                  rollouts=8 if smoke else ROLLOUTS, temperature=TEMPERATURE, learning_rate=LEARNING_RATE,
                  batch_size=BATCH_SIZE, move_cost=0.01, kl=0, clip=[0.8, 1.2],
                  group_seeds='1000 * seed + group, as pilot.train', torch_seed='seed, as pilot.train',
                  masked='env.advantages(masked=True): drop any trajectory with a backward move before statistics'),
        evaluation=dict(audit_suite=audit_suite, audit_batch_size=24, audit_graph_batch=8,
                        permutation_manifest=str(permutation), permutation_manifest_sha256=digest(permutation),
                        permutation_suites=list(PERMUTATION_SUITES),
                        nested_manifest=str(nested), nested_manifest_sha256=digest(nested),
                        nested_layouts=4 if smoke else None, nested_replicates=2 if smoke else None),
        primary=dict(metric=PRIMARY, states='post-turn states of the seven-action audit (prefix non-empty)',
                     contrast='group 192 minus group 0, averaged over GRPO seeds; 95% interval resamples the 128 layouts',
                     positive_control='standard change >= +0.05 with interval above 0',
                     transfer='masked interval above 0',
                     no_meaningful_transfer='masked upper bound below 0.25 x standard change',
                     otherwise='inconclusive; without the positive control, masked is inconclusive'),
        bootstrap=dict(seed=2_120_501, draws=10_000),
        archive=str(ARCHIVE / ('smoke' if smoke else 'full')),
        source_sha256={name: digest(Path(name)) for name in SOURCES})
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path, f'{len(tasks)} tasks')


class Neutral:
    """A policy view that renders the nested search's neutral prompt."""

    def __init__(self, policy, system):
        self.policy, self.system = policy, system
        self.tokenizer, self.codes = policy.tokenizer, policy.codes

    def prompt(self, episode):
        from backtracking.nested_search import render

        return render(self, episode, self.system)

    def logits(self, prompts, full=False):
        return self.policy.logits(prompts, full)


def nested_manifest(manifest):
    data = json.loads(Path(manifest['evaluation']['nested_manifest']).read_text())
    if manifest['evaluation']['nested_layouts']:
        data['layouts'] = data['layouts'][:manifest['evaluation']['nested_layouts']]
        data['replicates'] = manifest['evaluation']['nested_replicates']
    return data


def audit_layouts(results, seeds):
    """Average the audit fields over the four history variants of each layout."""
    by_seed = {seed: [entry for key, entry in results.items() if key[0] == seed] for seed in seeds}
    return {field: [fmean(entry['metrics'][field] for entry in by_seed[seed]) for seed in seeds]
            for field in AUDIT_FIELDS}


def score_permutation(policy, permutation_manifest, handle):
    import torch

    from backtracking.permutation import scored_items

    rows = []
    with torch.inference_mode():
        for suite in PERMUTATION_SUITES:
            batch = []

            def flush():
                logits = policy.logits([policy.prompt(episode) for _, episode in batch]).tolist()
                for (item, _), values in zip(batch, logits, strict=True):
                    row = dict(item, logits=[round(v, 6) for v in values])
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
                    rows.append(row)
                batch.clear()

            for item in scored_items(permutation_manifest, suite):
                batch.append(item)
                if len(batch) == permutation_manifest['batch_size']:
                    flush()
            if batch:
                flush()
    return rows


def evaluate(policy, manifest, out, baseline):
    """Every evaluation at one checkpoint. Returns (summary, audit results for use as a baseline)."""
    import torch

    from backtracking import audit, nested_search
    from backtracking.permutation import analyse
    from backtracking.pilot import free_calibration

    evaluation = manifest['evaluation']
    out.mkdir()
    device = [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=device), torch.inference_mode():
        results = audit.evaluate(policy, evaluation['audit_suite'], evaluation['audit_batch_size'],
                                 evaluation['audit_graph_batch'], baseline)
    with gzip.open(out / 'audit.jsonl.gz', 'wt') as handle:
        for entry in results.values():
            handle.write(json.dumps(entry, allow_nan=False) + '\n')
    layouts = audit_layouts(results, evaluation['audit_suite']['seeds'])
    permutation_manifest = json.loads(Path(evaluation['permutation_manifest']).read_text())
    with gzip.open(out / 'permutation.jsonl.gz', 'wt') as handle:
        rows = score_permutation(policy, permutation_manifest, handle)
    permutation = {}
    for suite in PERMUTATION_SUITES:
        selected = [r for r in rows if r['suite'] == suite]
        permutation[suite] = {'all': analyse(selected)}
        for phase in sorted({r['phase'] for r in selected}):
            permutation[suite][phase] = analyse([r for r in selected if r['phase'] == phase])
    nested = nested_manifest(manifest)
    with torch.random.fork_rng(devices=device), torch.inference_mode():
        nested_rows = list(nested_search.evaluate(Neutral(policy, nested['system']), nested))
    with gzip.open(out / 'nested.jsonl.gz', 'wt') as handle:
        for row in nested_rows:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    nested_layouts = [nested_search.metrics(layout, row, nested['replicates'])[0]
                      for layout, row in zip(nested['layouts'], nested_rows, strict=True)]
    with torch.random.fork_rng(devices=device), torch.inference_mode():
        calibration = free_calibration(policy)
    summary = dict(
        audit_layouts=layouts, audit_means={k: fmean(v) for k, v in layouts.items()},
        permutation={suite: {phase: dict(states=a['states'], **{'lambda': a['lambda']},
                                         correct_destination_given_legal=a['correct_destination_given_legal'])
                             for phase, a in phases.items()} for suite, phases in permutation.items()},
        nested_layouts={k: [m[k] for m in nested_layouts] for k in nested_layouts[0]},
        nested_means={k: fmean(m[k] for m in nested_layouts) for k in nested_layouts[0]},
        free_calibration=calibration)
    write_json(out / 'summary.json', summary)
    return summary, results


def run(manifest_path, index, root):
    import torch

    from backtracking.env import advantages, task
    from backtracking.policy import group_metrics, Policy, rollout, save, update

    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen code has changed: {name}')
    evaluation = manifest['evaluation']
    for key in ('permutation', 'nested'):
        if digest(Path(evaluation[f'{key}_manifest'])) != evaluation[f'{key}_manifest_sha256']:
            raise ValueError(f'{key} manifest changed')
    spec, grpo = manifest['tasks'][index], manifest['grpo']
    start, = [s for s in manifest['starts'] if s['label'] == spec['start']]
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
    checkpoint = Path(start['checkpoint']['path'])
    for name, expected in start['checkpoint']['files_sha256'].items():
        if digest(checkpoint / name) != expected:
            raise ValueError(f'Start checkpoint changed: {name}')
    write_json(partial / 'config.json', dict(
        task=spec, start=start, manifest=str(manifest_path), manifest_sha256=digest(manifest_path),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), slurm_array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
        slurm_restart_count=os.environ.get('SLURM_RESTART_COUNT'), gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__))

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (partial / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        print(line[:300], flush=True)

    torch.set_float32_matmul_precision('high')
    policy = Policy(checkpoint)
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=grpo['learning_rate'], fused=True)
    torch.manual_seed(spec['seed'])
    started = time.monotonic()
    baseline = None
    evaluations = {}

    def checkpoint_eval(group):
        nonlocal baseline
        summary, results = evaluate(policy, manifest, partial / f'group-{group}', baseline)
        if baseline is None:
            baseline = results
        evaluations[group] = summary
        lam = summary['permutation']
        log('evaluation', group=group, seconds=round(time.monotonic() - started),
            backward_after_turn=summary['audit_means'][PRIMARY],
            canonical_exact=summary['audit_means']['canonical_exact'],
            canonical_fixed_stop=summary['audit_means']['canonical_fixed_stop'],
            post_turn_stop=summary['audit_means']['post_turn_stop'],
            lambda_audit=lam['audit']['all']['lambda']['class']['estimate'],
            lambda_return=lam['post_goal']['backward_interior']['lambda']['class']['estimate'],
            nested_success=summary['nested_means']['matched_success'],
            history_score=summary['nested_means']['history_score'],
            free_success=summary['free_calibration']['free_success'])

    trajectories = gzip.open(partial / 'trajectories.jsonl.gz', 'wt')
    for group in range(grpo['groups']):
        if group in grpo['eval_at']:
            checkpoint_eval(group)
        seed = 1000 * spec['seed'] + group
        episodes = [task(seed) for _ in range(grpo['rollouts'])]
        actions, _ = rollout(policy, episodes, temperature=grpo['temperature'])
        retained, weights, status = advantages(episodes, spec['arm'] == 'masked')
        metrics = group_metrics(episodes, retained, status)
        if status == 'active':
            metrics.update(update(policy, optimizer, actions, retained, weights, grpo['batch_size'],
                                  temperature=grpo['temperature'], normalizer=len(retained)))
        log('group', group=group + 1, graph_seed=seed, **metrics)
        trajectories.write(json.dumps(dict(group=group + 1, retained=retained, advantages=weights,
                                           episodes=[e.record() for e in episodes]), allow_nan=False) + '\n')
    trajectories.close()
    if grpo['groups'] in grpo['eval_at']:
        checkpoint_eval(grpo['groups'])
    path = partial / 'checkpoint'
    save(policy, path, archive=archive)
    write_json(partial / 'summary.json', dict(
        task=spec, start=start['label'], groups=grpo['groups'],
        checkpoint=dict(path=str(archive), files_sha256={n: digest(path / n) for n in MODEL_FILES}),
        evaluations={str(g): {k: v for k, v in s.items() if k not in ('audit_layouts', 'nested_layouts')}
                     for g, s in evaluations.items()}))
    (partial / 'PASSED').touch()
    partial.rename(final)
    print(f'{spec["label"]}: done in {time.monotonic() - started:.0f} s', flush=True)


def check(manifest_path):
    """CPU check: settings match the core runs, tasks are complete, and the masked arm drops backward moves."""
    from backtracking.env import advantages, task

    manifest = json.loads(manifest_path.read_text())
    core = json.loads(Path('runs/qwen-base-retrace-temp17-seed42/masked/config.json').read_text())
    grpo = manifest['grpo']
    assert (core['rollouts'], core['temperature'], core['learning_rate'], core['batch_size'], core['move_cost'],
            core['kl']) == (ROLLOUTS, grpo['temperature'], grpo['learning_rate'], grpo['batch_size'],
                            grpo['move_cost'], grpo['kl'])
    labels = [t['label'] for t in manifest['tasks']]
    assert len(labels) == len(set(labels)) == len(manifest['starts']) * len(ARMS) * (1 if manifest['smoke'] else len(SEEDS))
    assert grpo['eval_at'][0] == 0 and grpo['eval_at'][-1] == grpo['groups']
    for start in manifest['starts']:
        for name, expected in start['checkpoint']['files_sha256'].items():
            assert digest(Path(start['checkpoint']['path']) / name) == expected, (start['label'], name)
    episodes = [task(42_000) for _ in range(4)]
    for episode, actions in zip(episodes, ('AG', 'AAG', 'AAAAG', 'G')):
        for code in actions:
            if not episode.done:
                episode.step(code)
    kept, _, _ = advantages(episodes, True)
    assert all(not episodes[i].backward for i in kept)
    assert set(range(4)) - set(kept) == {i for i, e in enumerate(episodes) if e.backward}
    print(f'{len(labels)} tasks from {len(manifest["starts"])} starts; settings match the core retracing runs; '
          f'masked advantages drop exactly the trajectories with backward moves')


def contrast(before, after, draws):
    """Mean change and 95% layout interval for seed-averaged per-layout vectors."""
    import numpy as np

    change = np.asarray(after) - np.asarray(before)
    return dict(before=float(np.mean(before)), after=float(np.mean(after)), change=float(change.mean()),
                interval_95=np.quantile(change[draws].mean(axis=1), [.025, .975]).tolist())


def report(manifest_path, root):
    import numpy as np

    manifest = json.loads(manifest_path.read_text())
    groups = [str(g) for g in manifest['grpo']['eval_at']]
    final = groups[-1]
    data = {}
    for spec in manifest['tasks']:
        directory = root / spec['label']
        if not (directory / 'PASSED').is_file():
            print(f"{spec['label']}: incomplete")
            continue
        data[spec['label']] = {g: json.loads((directory / f'group-{g}' / 'summary.json').read_text()) for g in groups}
    n = len(manifest['evaluation']['audit_suite']['seeds'])
    draws = np.random.default_rng(manifest['bootstrap']['seed']).integers(0, n, (manifest['bootstrap']['draws'], n))
    out = dict(manifest_sha256=digest(manifest_path), starts={})
    seeds = SEEDS[:1] if manifest['smoke'] else SEEDS
    for start in manifest['starts']:
        runs = {arm: [data.get(f"{start['label']}-{arm}-{seed}") for seed in seeds] for arm in ARMS}
        if any(r is None for arm in ARMS for r in runs[arm]):
            print(f"{start['label']}: incomplete arms")
            continue

        def averaged(arm, group, field, source='audit_layouts'):
            return np.mean([r[group][source][field] for r in runs[arm]], axis=0)

        entry = dict(curves={}, contrasts={}, per_seed={}, lambda_final={}, nested={}, free={})
        for arm in ARMS:
            entry['curves'][arm] = {g: float(averaged(arm, g, PRIMARY).mean()) for g in groups}
            entry['per_seed'][arm] = [r[final]['audit_means'][PRIMARY] - r['0']['audit_means'][PRIMARY] for r in runs[arm]]
            for field in AUDIT_FIELDS:
                entry['contrasts'][f'{arm}:{field}'] = contrast(averaged(arm, '0', field), averaged(arm, final, field), draws)
            entry['lambda_final'][arm] = {
                suite: [r[final]['permutation'][suite][phase]['lambda']['class']['estimate'] for r in runs[arm]]
                for suite, phase in (('audit', 'all'), ('post_goal', 'backward_interior'))}
            entry['nested'][arm] = {k: [r[final]['nested_means'][k] - r['0']['nested_means'][k] for r in runs[arm]]
                                    for k in ('matched_success', 'history_score', 'matched_first_backward',
                                              'matched_correct_first_exit', 'matched_stop', 'free_goal_after_dead')}
            entry['free'][arm] = [r[final]['free_calibration']['free_success'] - r['0']['free_calibration']['free_success']
                                  for r in runs[arm]]
        entry['contrasts']['masked_minus_standard:' + PRIMARY] = contrast(
            averaged('standard', final, PRIMARY), averaged('masked', final, PRIMARY), draws)
        standard, masked = entry['contrasts'][f'standard:{PRIMARY}'], entry['contrasts'][f'masked:{PRIMARY}']
        control = standard['change'] >= .05 and standard['interval_95'][0] > 0
        if not control:
            verdict = 'inconclusive: positive control failed'
        elif masked['interval_95'][0] > 0:
            verdict = 'transfer'
        elif masked['interval_95'][1] < .25 * standard['change']:
            verdict = 'no meaningful transfer'
        else:
            verdict = 'inconclusive'
        entry.update(positive_control=control, verdict=verdict)
        out['starts'][start['label']] = entry
        print(f"\n== {start['label']}: {verdict}")
        for arm in ARMS:
            c = entry['contrasts'][f'{arm}:{PRIMARY}']
            print(f"  {arm:8s} backward after turn {c['before']:.3f} -> {c['after']:.3f} "
                  f"({c['change']:+.3f} [{c['interval_95'][0]:+.3f}, {c['interval_95'][1]:+.3f}]); "
                  f"per seed {[round(x, 3) for x in entry['per_seed'][arm]]}; curve "
                  f"{[round(v, 3) for v in entry['curves'][arm].values()]}")
            for field in ('canonical_exact', 'canonical_fixed_stop', 'post_turn_stop'):
                c = entry['contrasts'][f'{arm}:{field}']
                print(f"    {field:22s} {c['before']:.3f} -> {c['after']:.3f} ({c['change']:+.3f} "
                      f"[{c['interval_95'][0]:+.3f}, {c['interval_95'][1]:+.3f}])")
            print(f"    lambda at {final}: {entry['lambda_final'][arm]}; nested changes "
                  f"{ {k: [round(x, 3) for x in v] for k, v in entry['nested'][arm].items()} }")
        c = entry['contrasts']['masked_minus_standard:' + PRIMARY]
        print(f"  masked - standard at {final}: {c['change']:+.3f} [{c['interval_95'][0]:+.3f}, {c['interval_95'][1]:+.3f}]")
    write_json(root / 'summary.json', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--output', type=Path, default=Path('runs/transfer'))
    frozen.add_argument('--starts', type=Path, default=Path('runs/transfer-starts/results/starts.json'))
    frozen.add_argument('--smoke', action='store_true')
    checked = commands.add_parser('check')
    checked.add_argument('--manifest', type=Path, required=True)
    trained = commands.add_parser('run')
    trained.add_argument('--manifest', type=Path, required=True)
    trained.add_argument('--index', type=int, required=True)
    trained.add_argument('--output', type=Path, required=True)
    reported = commands.add_parser('report')
    reported.add_argument('--manifest', type=Path, required=True)
    reported.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output, args.starts, args.smoke)
    elif args.command == 'check':
        check(args.manifest)
    elif args.command == 'run':
        run(args.manifest, args.index, args.output)
    else:
        report(args.manifest, args.root)
