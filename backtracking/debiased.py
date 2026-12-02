"""Debiased retracing start: supervised targets that favor no letter position, gated by the
menu-permutation test.

The original retracing start (runs/qwen-base-retrace-seed42/prep-final) was trained on targets from
Episode.toward, which always names the earlier letter of a pair of parallel edges. Its choices follow
letter positions even on the post-GOAL return states it was trained on (permutation lambda about 0.01).
This module repeats that recipe with one change. In the `random` arm each target letter is drawn
uniformly from the letters that reach the target node, so no letter position predicts the target
better than the menu does. The `canonical` arm keeps the earlier-letter rule through the same code
path, as a matched control. Both arms use the same graphs, example count, sampling schedule, learning
rate, and checks.

At each check step the job runs the original readiness checks and scores the three suites of the
menu-permutation test on the states fixed by runs/permutation-test/manifest.json. The gate, fixed in
the manifest before any run, requires all of:
  lambda (destination level) on post-GOAL return interior states >= 0.70;
  the original competence checks (valid actions, free success, forced-return room);
  a masked-GRPO training signal in the scout at temperature 1.0 or 1.7.
The earliest passing step is the selected start, and its checkpoint is saved with the final one.

Subcommands: freeze and check (CPU), run (GPU, one arm x seed per array index), report (CPU).
"""
import argparse
import gzip
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from backtracking.common import digest, MODEL_FILES, write_json
from backtracking.env import ACTIONS, STOP, task


ARMS = ('random', 'canonical')


SEEDS = (42, 43, 44)


STEPS = 1920


CHECK_AT = (40, 80, 160, 320, 640, 960, 1280, 1600, 1920)


SFT_GRAPHS = 256


FORWARD_WEIGHT = 2


STOP_STRIDE = 8


BATCH_SIZE = 4


SCOUT_GROUPS = 16


ROLLOUTS = 48


SCOUT_TEMPERATURES = (1.0, 1.7)


GATE_LAMBDA = 0.70


SUITES = ('audit', 'nested', 'post_goal')


BASE = Path('lab-storage/models/Qwen2.5-0.5B')


BASE_REVISION = '060db6499f32faf8b98477b0a26969ef7d8b9987'


ARCHIVE = Path('lab-storage/rl-checkpoints/cs2823_final/runs/debiased-start')


REFERENCE = Path('runs/permutation-test/results/summary.json')


SOURCES = ('backtracking/env.py', 'backtracking/policy.py', 'backtracking/pilot.py',
           'backtracking/followups.py', 'backtracking/returns.py', 'backtracking/nested.py',
           'backtracking/nested_search.py', 'backtracking/audit.py', 'backtracking/permutation.py',
           'backtracking/common.py', 'backtracking/debiased.py', 'jobs/gpu.sh')


def graph_seed_start(seed):
    return 1_000_000 + 100 * seed


def trace(policy, episode, targets, rng):
    """policy.target_trace, except that with `rng` the letter is drawn from every letter reaching the target."""
    rows = []
    for target in targets:
        codes = [code for code, move in episode.options().items() if move[2] == target]
        code = codes[0] if rng is None else rng.choice(codes)
        rows.append(dict(prompt=policy.prompt(episode), action=ACTIONS.index(code), node=episode.node,
                         target=target, edges=len(episode.options()), candidates=codes))
        episode.step(code)
    return rows


def examples(policy, arm, graph_seed, early_stop):
    """pilot.retracing_examples(forward_weight=2, stop_example='early' or None) with the arm's letter rule."""
    rng = None if arm == 'canonical' else Random(f'debiased-targets:{graph_seed}')
    episode = task(graph_seed, stop_at_goal=False)
    goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
    forward = trace(policy, episode, goal_path[1:], rng)
    assert episode.node == episode.goal and episode.success and not episode.backward
    backward = trace(policy, episode, goal_path[-2:0:-1], rng)
    assert episode.node == episode.graph.fork and episode.backward
    rows = [dict(row, kind='forward') for row in forward] * FORWARD_WEIGHT
    rows += [dict(row, kind='backward') for row in backward]
    rows.append(dict(prompt=policy.prompt(episode), action=ACTIONS.index(STOP), node=episode.node,
                     target=None, edges=len(episode.options()), candidates=[STOP], kind='stop'))
    if early_stop:
        dead = task(graph_seed)
        dead_path, = [path for path in dead.graph.paths if path[-1] != dead.goal]
        rows += [dict(row, kind='forward') for row in trace(policy, dead, dead_path[1:-1], rng)]
        assert dead.node == dead_path[-2] and not dead.success and not dead.backward
        rows.append(dict(prompt=policy.prompt(dead), action=ACTIONS.index(STOP), node=dead.node,
                         target=None, edges=len(dead.options()), candidates=[STOP], kind='stop'))
    return rows


def pool(policy, arm, seed, graphs=SFT_GRAPHS):
    start = graph_seed_start(seed)
    return [row for index in range(graphs)
            for row in examples(policy, arm, start + index, early_stop=index % STOP_STRIDE == 0)]


def freeze(output, smoke):
    output.mkdir(parents=True, exist_ok=True)
    path = output / ('smoke.json' if smoke else 'manifest.json')
    if path.exists():
        raise FileExistsError(path)
    permutation = Path('runs/permutation-test/smoke.json' if smoke else 'runs/permutation-test/manifest.json')
    reference = json.loads(REFERENCE.read_text())['policies']['retrace_starting']
    tasks = [dict(label=f'{arm}-seed{seed}', arm=arm, seed=seed) for arm in ARMS for seed in SEEDS]
    if smoke:
        tasks = [t for t in tasks if t['seed'] == 42]
    manifest = dict(
        smoke=smoke,
        tasks=tasks,
        sft=dict(base=str(BASE), base_revision=BASE_REVISION, base_model_sha256=digest(BASE / 'model.safetensors'),
                 steps=8 if smoke else STEPS, check_at=[4, 8] if smoke else list(CHECK_AT),
                 sft_graphs=8 if smoke else SFT_GRAPHS, forward_weight=FORWARD_WEIGHT,
                 early_stop_every=STOP_STRIDE, batch_size=BATCH_SIZE, learning_rate='policy.FORMAT_LR (2e-5)',
                 graph_seeds='1,000,000 + 100 * seed + index', sampling='random.Random(seed).sample, as fit_format',
                 target_rule=dict(canonical='earliest letter reaching the target (Episode.toward), as prep-final',
                                  random="uniform over letters reaching the target, Random('debiased-targets:<graph seed>')")),
        readiness=dict(scout_groups=2 if smoke else SCOUT_GROUPS, rollouts=4 if smoke else ROLLOUTS,
                       scout_temperatures=list(SCOUT_TEMPERATURES),
                       competence='valid actions >= 0.85, free success >= 0.25, forced return 5-95% at depth 3 or 6',
                       masked_signal='>= 2 active groups, >= 12 contributing rollouts, a retained success'),
        gate=dict(lambda_min=GATE_LAMBDA, suite='post_goal', phase='backward_interior', level='class',
                  also_required=['valid_actions', 'free_success', 'return_room', 'masked_signal at any temperature'],
                  selection='earliest check step that passes every criterion'),
        permutation_manifest=str(permutation), permutation_manifest_sha256=digest(permutation),
        reference=dict(label='retrace_starting (prep-final)', source=str(REFERENCE), source_sha256=digest(REFERENCE),
                       lambda_post_goal_return=reference['suites']['post_goal']['backward_interior']['lambda']['class']),
        archive=str(ARCHIVE / ('smoke' if smoke else 'full')),
        source_sha256={name: digest(Path(name)) for name in SOURCES})
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path)


class PromptOnly:
    """The tokenizer and prompt of policy.Policy, without loading the model (for CPU checks)."""

    def __init__(self, checkpoint):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)

    def prompt(self, episode):
        from backtracking.policy import Policy

        return Policy.prompt(self, episode)


def letter_table(rows):
    """Share of each target letter among non-STOP targets, by number of edges at the node."""
    counts = defaultdict(Counter)
    for row in rows:
        if row['kind'] != 'stop':
            counts[row['edges']][ACTIONS[row['action']]] += 1
    return {edges: {code: round(n / sum(c.values()), 3) for code, n in sorted(c.items())}
            for edges, c in sorted(counts.items())}


def check(manifest_path):
    """CPU check of the supervised pools; no training."""
    from backtracking.pilot import retracing_examples

    manifest = json.loads(manifest_path.read_text())
    policy = PromptOnly(manifest['sft']['base'])
    graphs = manifest['sft']['sft_graphs']
    for seed in sorted({t['seed'] for t in manifest['tasks']}):
        canonical = pool(policy, 'canonical', seed, graphs)
        randomized = pool(policy, 'random', seed, graphs)
        start = graph_seed_start(seed)
        original = [example for index in range(graphs)
                    for example in retracing_examples(policy, start + index, FORWARD_WEIGHT,
                                                      'early' if index % STOP_STRIDE == 0 else None)]
        assert [(r['prompt'], r['action']) for r in canonical] == original, 'canonical arm differs from prep-final'
        assert len(randomized) == len(canonical)
        for a, b in zip(canonical, randomized, strict=True):
            assert (a['kind'], a['node'], a['target'], a['edges']) == (b['kind'], b['node'], b['target'], b['edges'])
            assert ACTIONS[b['action']] in b['candidates'] and set(a['candidates']) == set(b['candidates'])
        changed = sum(a['action'] != b['action'] for a, b in zip(canonical, randomized))
        pairs = sum(len(r['candidates']) > 1 for r in randomized)
        print(f'seed {seed}: {len(canonical)} examples; canonical arm equals pilot.retracing_examples; '
              f'random arm keeps every node and target and changes {changed} of {pairs} letters with a choice')
        for arm, rows in (('canonical', canonical), ('random', randomized)):
            print(f'  {arm} target letters by edge count: {letter_table(rows)}')
    from backtracking import permutation

    assert digest(Path(manifest['permutation_manifest'])) == manifest['permutation_manifest_sha256']
    permutation.check(Path(manifest['permutation_manifest']))


def scout_signal(groups):
    active = [g for g in groups if g['status'] == 'active']
    return dict(active_groups=len(active), contributing=sum(g['contributing'] for g in active),
                active_groups_with_retained_success=sum(g['retained_success'] > 0 for g in active),
                signal=len(active) >= 2 and sum(g['contributing'] for g in active) >= 12
                and any(g['retained_success'] for g in active))


def score(policy, permutation_manifest, handle):
    """Score every permutation state as permutation.run does; return the rows."""
    import torch

    from backtracking.nested_search import render
    from backtracking.permutation import scored_items

    rows = []
    neutral = lambda episode: render(policy, episode, permutation_manifest['neutral_system'])
    with torch.inference_mode():
        for suite in SUITES:
            prompt = neutral if suite == 'nested' else policy.prompt
            batch = []

            def flush():
                logits = policy.logits([prompt(episode) for _, episode in batch]).tolist()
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


def lambdas(rows):
    from backtracking.permutation import analyse

    out = {}
    for suite in SUITES:
        selected = [r for r in rows if r['suite'] == suite]
        out[suite] = dict(all=analyse(selected))
        for phase in sorted({r['phase'] for r in selected}):
            out[suite][phase] = analyse([r for r in selected if r['phase'] == phase])
    return out


def run(manifest_path, index, root):
    import torch

    from backtracking.pilot import CALIBRATION_START, forced_suite, free_calibration, scout
    from backtracking.policy import fit_format, Policy, save

    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen code has changed: {name}')
    permutation_manifest = json.loads(Path(manifest['permutation_manifest']).read_text())
    if digest(Path(manifest['permutation_manifest'])) != manifest['permutation_manifest_sha256']:
        raise ValueError('Permutation manifest changed')
    spec = manifest['tasks'][index]
    sft = manifest['sft']
    final = root / spec['label']
    if (final / 'PASSED').is_file():
        print(f'{spec["label"]} already complete', flush=True)
        return
    # A requeued task restarts from the beginning: discard its partial outputs and checkpoints.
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
    start = graph_seed_start(spec['seed'])
    per_graph = {start + index: examples(policy, spec['arm'], start + index, early_stop=index % STOP_STRIDE == 0)
                 for index in range(sft['sft_graphs'])}
    rows = [row for index in range(sft['sft_graphs']) for row in per_graph[start + index]]
    log('pool', examples=len(rows), kinds=dict(Counter(r['kind'] for r in rows)),
        target_letters=letter_table(rows))
    requested = []

    def make_examples(model, graph_seed):
        # fit_format asks for graphs start, start + 1, ... and samples from the concatenated pool.
        requested.append(graph_seed)
        return [(r['prompt'], r['action']) for r in per_graph[graph_seed]]

    readiness = manifest['readiness']
    gate = manifest['gate']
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
            scouts[str(temperature)] = dict(scout_signal(groups), groups=groups)
        with gzip.open(out / 'states.jsonl.gz', 'wt') as handle:
            scored = score(policy, permutation_manifest, handle)
        permutation = lambdas(scored)
        lam = permutation[gate['suite']][gate['phase']]['lambda'][gate['level']]['estimate']
        checks = dict(
            lambda_post_goal_return=lam is not None and lam >= gate['lambda_min'],
            valid_actions=calibration['free_valid_action_rate'] >= .85,
            free_success=calibration['free_success'] >= .25,
            return_room=any(.05 <= row['returned'] / sum(row.values()) <= .95 for row in forced.values()),
            masked_signal=any(s['signal'] for s in scouts.values()))
        result = dict(step=step, seconds=round(time.monotonic() - started), free_calibration=calibration,
                      forced_return=forced, scouts=scouts, permutation=permutation, checks=checks,
                      passed=all(checks.values()))
        write_json(out / 'checks.json', result)
        selected = not any(r['passed'] for r in results) and result['passed']
        results.append(result)
        log('check', step=step, lambda_return=lam, **checks,
            free_success_rate=calibration['free_success'], valid_rate=calibration['free_valid_action_rate'],
            lambda_audit=permutation['audit']['all']['lambda']['class']['estimate'],
            lambda_nested=permutation['nested']['all']['lambda']['class']['estimate'],
            selected=selected)
        if selected or step == sft['steps']:
            path = out / 'checkpoint'
            save(policy, path, archive=archive / f'step-{step}')
            result['checkpoint'] = dict(path=str(archive / f'step-{step}'),
                                        files_sha256={n: digest(path / n) for n in MODEL_FILES})
            write_json(out / 'checks.json', result)
        return False

    fit_format(policy, spec['seed'], sft['steps'], sft['batch_size'], make_examples=make_examples,
               graph_count=sft['sft_graphs'], stop_after_step=at_step)
    assert requested == [start + index for index in range(sft['sft_graphs'])]
    passing = [r['step'] for r in results if r['passed']]
    write_json(partial / 'summary.json', dict(
        task=spec, selected_step=passing[0] if passing else None, passing_steps=passing,
        steps=[{k: v for k, v in r.items() if k not in ('scouts', 'permutation')}
               | dict(scouts={t: {k: v for k, v in s.items() if k != 'groups'} for t, s in r['scouts'].items()},
                      permutation={suite: {phase: dict(states=a['states'], layouts=a['layouts'],
                                                       **{'lambda': a['lambda']},
                                                       correct_destination_given_legal=a['correct_destination_given_legal'])
                                           for phase, a in phases.items()}
                                   for suite, phases in r['permutation'].items()})
               for r in results]))
    (partial / 'PASSED').touch()
    partial.rename(final)
    print(f'{spec["label"]}: done in {time.monotonic() - started:.0f} s; passing steps {passing}', flush=True)


def report(manifest_path, root):
    manifest = json.loads(manifest_path.read_text())
    reference = manifest['reference']['lambda_post_goal_return']
    print(f"reference {manifest['reference']['label']}: lambda on post-GOAL return "
          f"{reference['estimate']:.3f} [{reference['interval_95'][0]:.3f}, {reference['interval_95'][1]:.3f}]")
    header = ('task', 'step', 'lam_return', '95% CI', 'lam_fwd', 'lam_audit', 'lam_nested',
              'valid', 'free_succ', 'ret_d3', 'signal_1.0', 'signal_1.7', 'gate')
    print(' | '.join(header))
    summary = dict(manifest_sha256=digest(manifest_path), reference=manifest['reference'], tasks={})
    for spec in manifest['tasks']:
        path = root / spec['label'] / 'summary.json'
        if not path.is_file():
            print(f"{spec['label']} | incomplete")
            continue
        data = json.loads(path.read_text())
        summary['tasks'][spec['label']] = data
        for r in data['steps']:
            p = r['permutation']
            ret = p['post_goal']['backward_interior']['lambda']['class']
            d3 = r['forced_return']['3']
            print(' | '.join(str(x) for x in (
                spec['label'], r['step'], f"{ret['estimate']:.3f}",
                f"[{ret['interval_95'][0]:.2f}, {ret['interval_95'][1]:.2f}]",
                f"{p['post_goal']['forward_interior']['lambda']['class']['estimate']:.3f}",
                f"{p['audit']['all']['lambda']['class']['estimate']:.3f}",
                f"{p['nested']['all']['lambda']['class']['estimate']:.3f}",
                f"{r['free_calibration']['free_valid_action_rate']:.3f}",
                f"{r['free_calibration']['free_success']:.3f}",
                f"{d3['returned'] / sum(d3.values()):.3f}",
                r['scouts']['1.0']['signal'], r['scouts']['1.7']['signal'],
                'PASS' + (' (selected)' if r['step'] == data['selected_step'] else '') if r['passed'] else
                'fail: ' + ','.join(k for k, v in r['checks'].items() if not v))))
    write_json(root / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--output', type=Path, default=Path('runs/debiased-start'))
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
        freeze(args.output, args.smoke)
    elif args.command == 'check':
        check(args.manifest)
    elif args.command == 'run':
        run(args.manifest, args.index, args.output)
    else:
        report(args.manifest, args.root)
