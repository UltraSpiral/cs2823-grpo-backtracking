"""Follow-up to the transfer test: the fork decision after a retreat, a tied-failure reward, and starts
that resume at the untried branch.

In runs/transfer, standard GRPO learned recovery only from the start whose rollouts sometimes took the
untried branch at the fork after walking back from DEAD. The other two starts stopped there, as every
supervised retrace taught (each ends with STOP at the fork), so no retreat ever succeeded. With the
original reward (goal bonus minus 0.01 per executed move, for failures too), a group in which every
rollout fails gives STOP at DEAD a positive advantage, since it is the cheapest failure.

1. Probe. Force the policy along the failed branch to DEAD, walk it back to the fork with backward
   letters, and read its action probabilities at the fork: the untried branch, the failed branch, back
   toward the start, STOP, or an illegal letter. Each of 128 layouts is used with its recorded and
   swapped goal and with the first or last letter of each parallel pair on the way in (512 histories).

2. Resume starts. The retracing SFT recipe of runs/transfer-starts, except that each post-GOAL retrace
   ends by moving into the untried branch (earliest letter) instead of STOP. The supervised data still
   contain no state after DEAD. Six SFT seeds, the same steps and checks, plus the fork probe. A
   checkpoint qualifies under the runs/transfer-starts rule plus a probability of at least 0.10 on the
   untried branch (over all actions) at the probe's fork at temperature 1.7. The probe on the
   runs/transfer starts gave 0.000-0.005 there, with STOP at 0.988-1.000; GRPO checkpoints that had
   learned recovery gave 0.55-0.88.

3. Grid. Standard and masked GRPO, three seeds, the runs/transfer settings, evaluation, primary endpoint,
   and decision rules, with the reward either original or tied (every failure scores 0; a success scores
   1 - 0.01 x moves; env.advantages(tie_failures=True)). The fork probe is added at each evaluation.

Subcommands:
  probe --checkpoint LABEL=PATH ... --output OUT          (GPU)
  freeze-starts / run-starts / select-starts              (resume SFT study)
  freeze-grid / check-grid / run-grid / report-grid       (GRPO grid; report uses transfer.report)
"""
import argparse
import gzip
import json
import os
import shutil
import time
from collections import Counter
from math import exp, fsum
from pathlib import Path
from statistics import fmean

from backtracking import debiased, starts, transfer
from backtracking.common import digest, MODEL_FILES, write_json


PROBE_SEEDS = tuple(range(5_300_000, 5_300_128))


PROBE_TEMPERATURES = (1.0, 1.7)


FORK_CHOICES = ('untried', 'failed', 'back', 'stop', 'invalid')


START_RULE = starts.RULE | dict(fork_untried_min=0.10)


REWARDS = ('original', 'tied')


SOURCES = transfer.SOURCES + ('backtracking/starts.py', 'backtracking/resume.py')


STARTS_ARCHIVE = Path('lab-storage/rl-checkpoints/cs2823_final/runs/resume-starts')


GRID_ARCHIVE = Path('lab-storage/rl-checkpoints/cs2823_final/runs/resume-grid')


def fork_histories(seeds=PROBE_SEEDS):
    """Episodes standing at the fork after DEAD and a full backward retrace, plus what each letter does there."""
    from backtracking.env import ACTIONS, STOP, task

    for seed in seeds:
        for goal_variant in ('recorded', 'swapped'):
            for approach in ('first', 'last'):
                episode = task(seed)
                if goal_variant == 'swapped':
                    episode.goal, = set(episode.graph.leaves) - {episode.goal}
                wrong, = [path for path in episode.graph.paths if path[-1] != episode.goal]
                right, = [path for path in episode.graph.paths if path[-1] == episode.goal]
                for target in wrong[1:]:
                    codes = [c for c, (_, d, t) in episode.options().items() if d == 'forward' and t == target]
                    episode.step(codes[-1] if approach == 'last' else codes[0])
                assert episode.node == wrong[-1] and not episode.success
                for target in wrong[-2:0:-1]:
                    codes = [c for c, (_, d, t) in episode.options().items() if d == 'backward' and t == target]
                    episode.step(codes[0])
                assert episode.node == episode.graph.fork and not episode.done
                kinds = {}
                for code in ACTIONS:
                    if code == STOP:
                        kinds[code] = 'stop'
                        continue
                    move = episode.options().get(code)
                    if move is None:
                        kinds[code] = 'invalid'
                    elif move[1] == 'backward':
                        kinds[code] = 'back'
                    elif move[2] == right[2]:
                        kinds[code] = 'untried'
                    else:
                        assert move[2] == wrong[2]
                        kinds[code] = 'failed'
                yield dict(seed=seed, goal_variant=goal_variant, approach=approach), episode, kinds


def fork_probabilities(logits, kinds, temperature):
    from backtracking.env import ACTIONS

    weights = [exp((x - max(logits)) / temperature) for x in logits]
    total = fsum(weights)
    probs = {kind: fsum(w / total for w, code in zip(weights, ACTIONS) if kinds[code] == kind)
             for kind in FORK_CHOICES}
    legal = probs['untried'] + probs['failed'] + probs['back']
    return probs | {'untried_given_legal': probs['untried'] / legal, 'failed_given_legal': probs['failed'] / legal}


def probe(policy, batch_size=32, seeds=PROBE_SEEDS):
    import torch

    items = list(fork_histories(seeds))
    rows = []
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            logits = policy.logits([policy.prompt(episode) for _, episode, _ in batch]).tolist()
            for (key, _, kinds), values in zip(batch, logits, strict=True):
                rows.append(dict(key, kinds=kinds, logits=[round(v, 6) for v in values]))
    summary = {}
    for temperature in PROBE_TEMPERATURES:
        per = [fork_probabilities(r['logits'], r['kinds'], temperature) for r in rows]
        summary[str(temperature)] = {k: fmean(p[k] for p in per) for k in per[0]}
    return summary, rows


def run_probe(checkpoints, output):
    import torch

    from backtracking.policy import Policy

    torch.set_float32_matmul_precision('high')
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for item in checkpoints:
        label, path = item.split('=', 1)
        policy = Policy(Path(path))
        summary, rows = probe(policy)
        results[label] = dict(checkpoint=path, summary=summary)
        print(label, json.dumps({t: {k: round(v, 4) for k, v in s.items()} for t, s in summary.items()}), flush=True)
        del policy
        torch.cuda.empty_cache()
    (output / 'probe.json').write_text(json.dumps(results, indent=1) + '\n')


# Resume starts ---------------------------------------------------------------------------------------

def early_stop_rows(policy, graph_seed):
    """The early-STOP demonstration of debiased.examples (forward along the dead path, STOP before DEAD)."""
    from backtracking.env import ACTIONS, STOP, task

    dead = task(graph_seed)
    dead_path, = [path for path in dead.graph.paths if path[-1] != dead.goal]
    rows = [dict(row, kind='forward') for row in debiased.trace(policy, dead, dead_path[1:-1], None)]
    assert dead.node == dead_path[-2] and not dead.success and not dead.backward
    rows.append(dict(prompt=policy.prompt(dead), action=ACTIONS.index(STOP), node=dead.node, target=None,
                     edges=len(dead.options()), candidates=[STOP], kind='stop'))
    return rows


def pool_examples(policy, graph_seed, early_stop):
    """debiased.examples(arm='canonical'), except that the retrace ends by entering the untried branch, not STOP."""
    from backtracking.env import task

    episode = task(graph_seed, stop_at_goal=False)
    goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
    other, = [path for path in episode.graph.paths if path[-1] != episode.goal]
    forward = debiased.trace(policy, episode, goal_path[1:], None)
    assert episode.node == episode.goal and episode.success and not episode.backward
    backward = debiased.trace(policy, episode, goal_path[-2:0:-1], None)
    assert episode.node == episode.graph.fork and episode.backward
    resume = debiased.trace(policy, episode, [other[2]], None)
    rows = [dict(row, kind='forward') for row in forward] * debiased.FORWARD_WEIGHT
    rows += [dict(row, kind='backward') for row in backward]
    rows += [dict(row, kind='resume') for row in resume]
    if early_stop:
        rows += early_stop_rows(policy, graph_seed)
    return rows


def freeze_starts(output, smoke):
    output.mkdir(parents=True, exist_ok=True)
    path = output / ('starts-smoke.json' if smoke else 'starts-manifest.json')
    if path.exists():
        raise FileExistsError(path)
    permutation = Path('runs/permutation-test/smoke.json' if smoke else 'runs/permutation-test/manifest.json')
    seeds = starts.SEEDS[:1] if smoke else starts.SEEDS
    manifest = dict(
        smoke=smoke,
        tasks=[dict(label=f'resume-seed{seed}', arm='resume', seed=seed) for seed in seeds],
        sft=dict(base=str(debiased.BASE), base_revision=debiased.BASE_REVISION,
                 base_model_sha256=digest(debiased.BASE / 'model.safetensors'),
                 steps=8 if smoke else debiased.STEPS, check_at=[4, 8] if smoke else list(debiased.CHECK_AT),
                 sft_graphs=8 if smoke else debiased.SFT_GRAPHS, forward_weight=debiased.FORWARD_WEIGHT,
                 early_stop_every=debiased.STOP_STRIDE, batch_size=debiased.BATCH_SIZE,
                 learning_rate='policy.FORMAT_LR (2e-5)',
                 target_rule='earliest letter reaching the target, as prep-final',
                 change='each post-GOAL retrace ends with a move into the untried branch instead of STOP'),
        readiness=dict(scout_groups=2 if smoke else debiased.SCOUT_GROUPS, rollouts=4 if smoke else debiased.ROLLOUTS,
                       scout_temperatures=list(debiased.SCOUT_TEMPERATURES)),
        probe=dict(seeds=[PROBE_SEEDS[0], PROBE_SEEDS[-1]] if not smoke else [PROBE_SEEDS[0], PROBE_SEEDS[7]],
                   histories='recorded and swapped goal x first or last letter in; backward letters out',
                   temperatures=list(PROBE_TEMPERATURES)),
        rule=START_RULE | dict(backward_after_dead=list(START_RULE['backward_after_dead']),
                               competence='valid actions, free success, and forced-return room as in pilot.sft_run',
                               fork='probe probability of the untried branch (all actions, STOP included) at temperature 1.7 >= fork_untried_min'),
        selection=dict(per_seed=f'qualifying checkpoint with backward-after-DEAD closest to {starts.TARGET}; ties to the earlier step',
                       starts=f'first {starts.MAX_STARTS} qualifying SFT seeds in seed order',
                       target=starts.TARGET, max_starts=starts.MAX_STARTS),
        permutation_manifest=str(permutation), permutation_manifest_sha256=digest(permutation),
        archive=str(STARTS_ARCHIVE / ('smoke' if smoke else 'full')),
        source_sha256={name: digest(Path(name)) for name in SOURCES})
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path)


def check_frozen(manifest):
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen code has changed: {name}')


def probe_range(manifest):
    low, high = manifest['probe']['seeds']
    return tuple(range(low, high + 1))


def run_starts(manifest_path, index, root):
    import torch

    from backtracking.pilot import CALIBRATION_START, forced_suite, free_calibration, scout
    from backtracking.policy import fit_format, Policy, save

    manifest = json.loads(manifest_path.read_text())
    check_frozen(manifest)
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
    per_graph = {start + i: pool_examples(policy, start + i, early_stop=i % debiased.STOP_STRIDE == 0)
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
        fork, fork_rows = probe(policy, seeds=probe_range(manifest))
        with gzip.open(out / 'fork.jsonl.gz', 'wt') as handle:
            for row in fork_rows:
                handle.write(json.dumps(row, allow_nan=False) + '\n')
        lam = permutation['post_goal']['backward_interior']['lambda']['class']['estimate']
        ret = starts.observed(permutation['post_goal']['backward_interior'])
        back = starts.observed(permutation['audit']['all'])
        untried = fork[str(rule['scout_temperature'])]['untried']
        checks = starts.qualifies(lam, ret, back, calibration['free_valid_action_rate'], calibration['free_success'],
                                  any(.05 <= r['returned'] / sum(r.values()) <= .95 for r in forced.values()),
                                  scouts[str(rule['scout_temperature'])]['signal'], rule)
        checks['fork_untried'] = untried >= rule['fork_untried_min']
        result = dict(step=step, seconds=round(time.monotonic() - started), free_calibration=calibration,
                      forced_return=forced, scouts=scouts, permutation=permutation, fork=fork, lambda_return=lam,
                      return_accuracy=ret, backward_after_dead=back, fork_untried=untried, checks=checks,
                      qualifies=all(checks.values()))
        if result['qualifies']:
            path = out / 'checkpoint'
            save(policy, path, archive=archive / f'step-{step}')
            result['checkpoint'] = dict(path=str(archive / f'step-{step}'),
                                        files_sha256={n: digest(path / n) for n in MODEL_FILES})
        write_json(out / 'checks.json', result)
        results.append(result)
        log('check', step=step, lambda_return=lam, return_accuracy=ret, backward_after_dead=back,
            fork_untried=untried, free_success=calibration['free_success'],
            valid=calibration['free_valid_action_rate'], qualifies=result['qualifies'],
            failed=[k for k, v in checks.items() if not v])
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


def select_starts(manifest_path, root):
    manifest = json.loads(manifest_path.read_text())
    target, chosen, table = manifest['selection']['target'], [], []
    for spec in manifest['tasks']:
        data = json.loads((root / spec['label'] / 'summary.json').read_text())
        qualifying = [r for r in data['steps'] if r['qualifies']]
        for r in data['steps']:
            table.append(dict(label=spec['label'], step=r['step'], lambda_return=r['lambda_return'],
                              return_accuracy=r['return_accuracy'], backward_after_dead=r['backward_after_dead'],
                              fork_untried=r['fork_untried'], qualifies=r['qualifies'],
                              failed=[k for k, v in r['checks'].items() if not v]))
        if not qualifying:
            continue
        best = min(qualifying, key=lambda r: (abs(r['backward_after_dead'] - target), r['step']))
        if len(chosen) < manifest['selection']['max_starts']:
            chosen.append(dict(label=f"{spec['label']}-step{best['step']}", sft_seed=spec['seed'], step=best['step'],
                               lambda_return=best['lambda_return'], return_accuracy=best['return_accuracy'],
                               backward_after_dead=best['backward_after_dead'], fork_untried=best['fork_untried'],
                               checkpoint=best['checkpoint']))
    for row in table:
        print(f"{row['label']:18s} step {row['step']:5d}  lambda {row['lambda_return']:.3f}  return "
              f"{row['return_accuracy']:.3f}  back-after-DEAD {row['backward_after_dead']:.3f}  fork-untried "
              f"{row['fork_untried']:.3f}  {'QUALIFIES' if row['qualifies'] else 'fails ' + ','.join(row['failed'])}")
    print('selected starts:', [c['label'] for c in chosen])
    write_json(root / 'starts.json', dict(manifest_sha256=digest(manifest_path), rule=manifest['rule'],
                                          selection=manifest['selection'], starts=chosen, checkpoints=table))


# GRPO grid -------------------------------------------------------------------------------------------

def freeze_grid(output, name, starts_path, rewards, smoke):
    """A manifest in runs/transfer's format, so transfer.report applies the same decision rules.

    Each (start, reward) pair is a 'start' entry labelled '<start>-<reward>'."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{name}{"-smoke" if smoke else ""}.json'
    if path.exists():
        raise FileExistsError(path)
    base = json.loads(Path('runs/transfer/smoke.json' if smoke else 'runs/transfer/manifest.json').read_text())
    if smoke:
        chosen = [dict(base['starts'][0], label=base['starts'][0]['label'])]
        starts_sha = None
    else:
        chosen, starts_sha = json.loads(starts_path.read_text())['starts'], digest(starts_path)
    entries = [dict(start, label=f"{start['label']}-{reward}", source_label=start['label'], reward=reward)
               for start in chosen for reward in rewards]
    seeds = transfer.SEEDS[:1] if smoke else transfer.SEEDS
    tasks = [dict(label=f"{entry['label']}-{arm}-{seed}", start=entry['label'], arm=arm, seed=seed)
             for entry in entries for arm in transfer.ARMS for seed in seeds]
    grpo = dict(base['grpo'], reward=dict(
        original='goal bonus 1 minus 0.01 per executed move, for successes and failures (env.Episode.reward)',
        tied='successes as original; every failure scores 0 (env.advantages(tie_failures=True))'))
    manifest = dict(
        smoke=smoke, name=name, starts=entries, starts_source=None if smoke else str(starts_path),
        starts_sha256=starts_sha, tasks=tasks, grpo=grpo, evaluation=base['evaluation'],
        fork_probe=dict(seeds=[PROBE_SEEDS[0], PROBE_SEEDS[7] if smoke else PROBE_SEEDS[-1]],
                        temperatures=list(PROBE_TEMPERATURES), role='secondary'),
        primary=base['primary'], bootstrap=base['bootstrap'],
        archive=str(GRID_ARCHIVE / name / ('smoke' if smoke else 'full')),
        source_sha256={n: digest(Path(n)) for n in SOURCES})
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path, f'{len(tasks)} tasks')


def check_grid(manifest_path):
    """CPU check: settings and evaluation equal runs/transfer, and the tied reward ties exactly the failures."""
    from backtracking.env import advantages, task

    manifest = json.loads(manifest_path.read_text())
    base = json.loads(Path('runs/transfer/smoke.json' if manifest['smoke'] else 'runs/transfer/manifest.json').read_text())
    assert manifest['evaluation'] == base['evaluation'] and manifest['primary'] == base['primary']
    assert {k: v for k, v in manifest['grpo'].items() if k != 'reward'} == base['grpo']
    from backtracking.env import STOP

    episodes = [task(42_000) for _ in range(6)]
    goal, = [p for p in episodes[0].graph.paths if p[-1] == episodes[0].goal]
    dead, = [p for p in episodes[0].graph.paths if p[-1] != episodes[0].goal]
    plans = [goal[1:], goal[1:], dead[1:] + dead[-2:0:-1] + goal[2:],  # two direct successes, one recovery
             dead[1:2], dead[1:], dead[1:] + dead[-2:0:-1]]  # failures of 1, 4, and 7 moves
    for episode, plan in zip(episodes, plans, strict=True):
        for target in plan:
            episode.step(episode.toward(target))
        if not episode.done:
            episode.step(STOP)
    rewards = [e.reward for e in episodes]
    _, original, _ = advantages(episodes, False)
    _, tied, _ = advantages(episodes, False, tie_failures=True)
    failures = [i for i, e in enumerate(episodes) if not e.success]
    assert len({round(tied[i], 12) for i in failures}) == 1, 'tied failures must share one advantage'
    print('rewards', rewards, 'original advantages', [round(a, 3) for a in original],
          'tied', [round(a, 3) for a in tied])
    labels = [t['label'] for t in manifest['tasks']]
    assert len(labels) == len(set(labels))
    print(f"{manifest_path}: {len(labels)} tasks; rewards {sorted({s['reward'] for s in manifest['starts']})}; "
          'evaluation identical to runs/transfer')


def run_grid(manifest_path, index, root):
    import torch

    from backtracking.env import advantages, task
    from backtracking.policy import group_metrics, Policy, rollout, save, update

    manifest = json.loads(manifest_path.read_text())
    check_frozen(manifest)
    evaluation = manifest['evaluation']
    for key in ('permutation', 'nested'):
        if digest(Path(evaluation[f'{key}_manifest'])) != evaluation[f'{key}_manifest_sha256']:
            raise ValueError(f'{key} manifest changed')
    spec, grpo = manifest['tasks'][index], manifest['grpo']
    start, = [s for s in manifest['starts'] if s['label'] == spec['start']]
    tie = start['reward'] == 'tied'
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
    low, high = manifest['fork_probe']['seeds']

    def checkpoint_eval(group):
        nonlocal baseline
        out = partial / f'group-{group}'
        summary, results = transfer.evaluate(policy, manifest, out, baseline)
        if baseline is None:
            baseline = results
        fork, rows = probe(policy, seeds=range(low, high + 1))
        with gzip.open(out / 'fork.jsonl.gz', 'wt') as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + '\n')
        write_json(out / 'fork.json', fork)
        evaluations[group] = dict(summary, fork=fork)
        lam = summary['permutation']
        log('evaluation', group=group, seconds=round(time.monotonic() - started),
            backward_after_turn=summary['audit_means'][transfer.PRIMARY],
            turn=summary['audit_means']['turn'],
            canonical_exact=summary['audit_means']['canonical_exact'],
            post_turn_stop=summary['audit_means']['post_turn_stop'],
            fork_untried=fork['1.7']['untried_given_legal'], fork_stop=fork['1.7']['stop'],
            lambda_audit=lam['audit']['all']['lambda']['class']['estimate'],
            lambda_return=lam['post_goal']['backward_interior']['lambda']['class']['estimate'],
            nested_success=summary['nested_means']['matched_success'],
            free_success=summary['free_calibration']['free_success'])

    trajectories = gzip.open(partial / 'trajectories.jsonl.gz', 'wt')
    for group in range(grpo['groups']):
        if group in grpo['eval_at']:
            checkpoint_eval(group)
        seed = 1000 * spec['seed'] + group
        episodes = [task(seed) for _ in range(grpo['rollouts'])]
        actions, _ = rollout(policy, episodes, temperature=grpo['temperature'])
        retained, weights, status = advantages(episodes, spec['arm'] == 'masked', tie_failures=tie)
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
        task=spec, start=start['label'], reward=start['reward'], groups=grpo['groups'],
        checkpoint=dict(path=str(archive), files_sha256={n: digest(path / n) for n in MODEL_FILES}),
        evaluations={str(g): {k: v for k, v in s.items() if k not in ('audit_layouts', 'nested_layouts')}
                     for g, s in evaluations.items()}))
    (partial / 'PASSED').touch()
    partial.rename(final)
    print(f'{spec["label"]}: done in {time.monotonic() - started:.0f} s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    probed = commands.add_parser('probe')
    probed.add_argument('--checkpoint', action='append', required=True)
    probed.add_argument('--output', type=Path, required=True)
    frozen = commands.add_parser('freeze-starts')
    frozen.add_argument('--output', type=Path, default=Path('runs/resume'))
    frozen.add_argument('--smoke', action='store_true')
    trained = commands.add_parser('run-starts')
    trained.add_argument('--manifest', type=Path, required=True)
    trained.add_argument('--index', type=int, required=True)
    trained.add_argument('--output', type=Path, required=True)
    selected = commands.add_parser('select-starts')
    selected.add_argument('--manifest', type=Path, required=True)
    selected.add_argument('--root', type=Path, required=True)
    grid = commands.add_parser('freeze-grid')
    grid.add_argument('--output', type=Path, default=Path('runs/resume'))
    grid.add_argument('--name', required=True)
    grid.add_argument('--starts', type=Path, required=True)
    grid.add_argument('--reward', action='append', choices=REWARDS, required=True)
    grid.add_argument('--smoke', action='store_true')
    checked = commands.add_parser('check-grid')
    checked.add_argument('--manifest', type=Path, required=True)
    ran = commands.add_parser('run-grid')
    ran.add_argument('--manifest', type=Path, required=True)
    ran.add_argument('--index', type=int, required=True)
    ran.add_argument('--output', type=Path, required=True)
    reported = commands.add_parser('report-grid')
    reported.add_argument('--manifest', type=Path, required=True)
    reported.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'probe':
        run_probe(args.checkpoint, args.output)
    elif args.command == 'freeze-starts':
        freeze_starts(args.output, args.smoke)
    elif args.command == 'run-starts':
        run_starts(args.manifest, args.index, args.output)
    elif args.command == 'select-starts':
        select_starts(args.manifest, args.root)
    elif args.command == 'freeze-grid':
        freeze_grid(args.output, args.name, args.starts, args.reward, args.smoke)
    elif args.command == 'check-grid':
        check_grid(args.manifest)
    elif args.command == 'run-grid':
        run_grid(args.manifest, args.index, args.output)
    else:
        transfer.report(args.manifest, args.root)
