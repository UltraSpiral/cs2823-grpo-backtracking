"""Nested-fork evaluation: freeze and score matched histories, reconstruct the metrics, and
render the manuscript tables.

python -m backtracking.nested_search {freeze,run,check,report,tables} ...
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from copy import deepcopy
from math import exp, fsum, isclose, isfinite
from pathlib import Path
from random import Random
from statistics import fmean
from types import SimpleNamespace

from backtracking.common import digest, MODEL_FILES, write_json
from backtracking.env import ACTIONS, advantages, Episode, STOP
from backtracking.nested import (
    action_string,
    at_dead_end,
    at_inner_fork,
    BUDGET,
    check_layout,
    codes_to,
    exit_codes,
    HISTORIES,
    NestedGraph,
    RETURN_EDGES,
    shortest_walk)


NEUTRAL = 'Find the hidden goal leaf. Choose exactly one letter from the current menu. G means STOP.'


SEEDS = (42, 43, 44)


POLICIES = ('starting', *(f'{arm}_{seed}' for seed in SEEDS for arm in ('standard', 'masked')))


SOURCES = ('backtracking/env.py', 'backtracking/policy.py', 'backtracking/pilot.py',
           'backtracking/followups.py', 'backtracking/nested.py', 'backtracking/nested_search.py',
           'jobs/gpu.sh')


def check_masks(root):
    """Audit the loss set from archived rollouts, including the saved reward statistics."""
    counts = {}
    for seed in SEEDS:
        study = root / f'qwen-base-retrace-temp17-seed{seed}'
        for arm in ('standard', 'masked'):
            log = study / arm / 'metrics.jsonl'
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            groups = {row['group']: row for row in rows if row['event'] == 'group'}
            samples = [row for row in rows if row['event'] == 'trajectories']
            assert [row['group'] for row in samples] == list(range(1, 13))
            sampled = sampled_back = retained_back = updated_back = updated = 0
            for row in samples:
                assert row['mode'] == arm
                episodes = [SimpleNamespace(**episode) for episode in row['episodes']]
                for episode in episodes:
                    actual = any(action['direction'] == 'backward' for action in episode.actions)
                    assert episode.backward == actual
                retained, weights, status = advantages(episodes, masked=arm == 'masked')
                assert retained == row['retained']
                assert all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                           for a, b in zip(weights, row['advantages'], strict=True))
                active = retained if status == 'active' else []
                group = groups[row['group']]
                assert (status, len(retained), len(active)) == (
                    group['status'], group['retained'], group['contributing'])
                sampled += len(episodes)
                sampled_back += sum(e.backward for e in episodes)
                retained_back += sum(episodes[i].backward for i in retained)
                updated_back += sum(episodes[i].backward for i in active)
                updated += len(active)
            assert sampled == 576 and sampled_back > 0 and updated > 0
            if arm == 'masked':
                assert retained_back == updated_back == 0
            else:
                assert updated_back > 0
            counts[f'{arm}_{seed}'] = dict(sampled=sampled, sampled_backward=sampled_back,
                                           retained_backward=retained_back, used=updated,
                                           used_backward=updated_back, archive_sha256=digest(log))
    return counts


def check_disjoint(root, seeds):
    def integers(value):
        if type(value) is int:
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from integers(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from integers(item)

    inspected = 0
    for path in root.rglob('*.json'):
        if 'nested-search' in path.parts or not any(
                word in path.name for word in ('config', 'manifest', 'settings', 'smoke')):
            continue
        overlap = seeds.intersection(integers(json.loads(path.read_text())))
        if overlap:
            raise ValueError(f'New graph seeds overlap with {path}: {sorted(overlap)}')
        inspected += 1
    return inspected


def design(start, count):
    wrong = [i % 2 for i in range(count)]
    goals = [i % 3 for i in range(count)]
    rng = Random(start)
    rng.shuffle(wrong)
    rng.shuffle(goals)
    layouts = [dict(seed=start + i, wrong_index=wrong[i], free_goal=goals[i]) for i in range(count)]
    for layout in layouts:
        check_layout(NestedGraph(layout['seed']), layout['wrong_index'])
    return layouts


def freeze(root, output):
    output.mkdir(parents=True, exist_ok=True)
    targets = [output/'manifest.json', output/'smoke.json']
    if any(path.exists() for path in targets):
        raise FileExistsError('Nested evaluation manifests already exist')
    main, smoke = design(8_300_000, 128), design(8_301_000, 16)
    controls = list(range(8_302_000, 8_302_016))
    seeds = {row['seed'] for row in main + smoke} | set(controls)
    assert len(seeds) == 160
    checked = check_disjoint(root, seeds)
    exposures = check_masks(root)
    paths = {}
    archive_configs = {}
    for seed in SEEDS:
        config = root / f'qwen-base-retrace-temp17-seed{seed}/return-eval/config.json'
        row = json.loads(config.read_text())
        assert row['alphabet'] == ACTIONS
        archive_configs[str(config)] = digest(config)
        checkpoints = {label: Path(path).resolve(strict=True) for label, path in row['checkpoints'].items()}
        assert checkpoints['starting'].samefile(paths.setdefault('starting', checkpoints['starting']))
        for arm in ('standard', 'masked'):
            paths[f'{arm}_{seed}'] = checkpoints[arm]
    assert tuple(paths) == POLICIES
    checkpoints = {}
    for label, path in paths.items():
        checkpoints[label] = dict(path=str(path), files_sha256={name: digest(path/name)
                                                               for name in MODEL_FILES})
        print(f'Verified checkpoint {label}: {path}', flush=True)
    common = dict(
        budget=BUDGET, alphabet=ACTIONS, system=NEUTRAL, temperature=1., graph_batch=8,
        sampling_seed=8_311_021, bootstrap_seed=8_311_121, bootstrap_draws=10_000,
        return_edges=RETURN_EDGES, histories=HISTORIES, training_seeds=SEEDS,
        single_fork_control=dict(seeds=controls, depth=3, budget=BUDGET),
        primary_outcome='mean history-sensitive exit score at the matched inner fork',
        primary_contrast='masked minus shared start, shown for each of three saved training seeds',
        primary_formula='((p(inner|inner_available)-p(inner|outer_available)) + '
                        '(p(outer|outer_available)-p(outer|inner_available)))/2, '
                        'with probabilities conditional on legal action and averaged over 4 fixed return routes',
        secondary_outcomes=['correct exit in each history', 'raw exit, STOP and invalid probabilities',
                            'matched-dead-end goal success', 'unforced goal success after DEAD'],
        reference_effect_pp=1., interpretation=('Inspect each history and seed alongside the mean. '
                                                'A near-floor sampled result does not resolve transfer. '
                                                'Graph intervals condition on the saved checkpoints.'),
        audited_archived_configs=checked, checkpoint_source_configs=archive_configs, mask_audit=exposures,
        source_sha256={name: digest(Path(name)) for name in SOURCES},
    )
    for path, layouts, labels, samples, is_smoke in (
            (targets[0], main, POLICIES, 8, False),
            (targets[1], smoke, ('starting', 'standard_42', 'masked_42'), 2, True)):
        with path.open('x') as handle:
            json.dump(common | dict(smoke=is_smoke, layouts=layouts, labels=labels, replicates=samples,
                                    checkpoints={label: checkpoints[label] for label in labels}),
                      handle, indent=2, allow_nan=False)
            handle.write('\n')


def render(policy, episode, system):
    replica = Episode(episode.graph, episode.goal, episode.budget)
    messages = [{'role': 'system', 'content': system}]
    for action in episode.trace:
        messages.append({'role': 'user', 'content': replica.observation()})
        messages.append({'role': 'assistant', 'content': action['action']})
        replica.step(action['action'])
    assert replica.node == episode.node and replica.done == episode.done
    messages.append({'role': 'user', 'content': replica.observation()})
    return policy.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def evaluate(policy, manifest):
    import torch

    from backtracking.policy import rollout

    rng = torch.Generator().manual_seed(manifest['sampling_seed'])
    batch_size = manifest['graph_batch']
    repeats = manifest['replicates']
    layouts = manifest['layouts']
    for start in range(0, len(layouts), batch_size):
        scores, episodes, rows = [], [], []
        for layout in layouts[start:start+batch_size]:
            graph = NestedGraph(layout['seed'])
            index = layout['wrong_index']
            row = dict(seed=graph.seed, fork_logits={}, dead_logits={}, actions={})
            rows.append(row)
            for history in manifest['histories']:
                dead = at_dead_end(graph, index, history)
                scores.append((dead, row['dead_logits'], history))
                row['fork_logits'][history] = [None] * len(manifest['return_edges'])
                for i, route in enumerate(manifest['return_edges']):
                    fork = at_inner_fork(graph, index, history, route)
                    scores.append((fork, row['fork_logits'][history], i))
                episodes.extend((row, history, deepcopy(dead), len(dead.trace)) for _ in range(repeats))
            episodes.extend((row, 'free', Episode(graph, graph.leaves[layout['free_goal']], BUDGET), 0)
                            for _ in range(repeats))
        logits = policy.logits([policy.prompt(episode) for episode, _, _ in scores]).tolist()
        for (_, container, key), values in zip(scores, logits, strict=True):
            container[key] = values
        uniforms = torch.rand((len(episodes), BUDGET), generator=rng).to(policy.codes.device)
        rollout(policy, [episode for _, _, episode, _ in episodes], uniforms=uniforms,
                temperature=manifest['temperature'])
        for row, name, episode, prefix in episodes:
            assert episode.done and len(episode.trace) > prefix
            row['actions'].setdefault(name, []).append(action_string(episode, prefix))
        print(f'Completed {start+len(rows)}/{len(layouts)} nested layouts', flush=True)
        yield from rows


def single_fork_scores(policy, manifest):
    """Diagnose the shared neutral prompt on the familiar single-fork topology."""
    from backtracking.followups import forced_trace
    from backtracking.policy import Policy

    suite = manifest['single_fork_control']
    rows = []
    items = [item for seed in suite['seeds']
             for item in forced_trace(seed, suite['depth'], suite['budget'])]
    for name, prompt in (('neutral', policy.prompt), ('original', lambda ep: Policy.prompt(policy, ep))):
        logits = policy.logits([prompt(ep) for ep, _, _ in items]).tolist()
        for (episode, _, codes), row in zip(items, logits, strict=True):
            rows.append(dict(prompt=name, seed=episode.graph.seed, step=len(episode.trace),
                             correct=list(codes), legal=list(episode.options()), logits=row))
    return rows


def run(path, index, root):
    import torch

    from backtracking.policy import Policy

    manifest = json.loads(path.read_text())
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen source changed: {name}')
    label = manifest['labels'][index]
    spec = manifest['checkpoints'][label]
    model = Path(spec['path'])
    for name, expected in spec['files_sha256'].items():
        if digest(model/name) != expected:
            raise ValueError(f'Checkpoint changed: {label}/{name}')
    output = root/label
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', dict(label=label, manifest_sha256=digest(path),
               slurm_job_id=os.environ.get('SLURM_JOB_ID'), checkpoint=spec, dtype='bfloat16 autocast',
               gpu=torch.cuda.get_device_name(), torch_version=torch.__version__))

    class NeutralPolicy(Policy):
        def prompt(self, episode):
            return render(self, episode, manifest['system'])

    print(f'Loading {label} from {model}', flush=True)
    torch.set_float32_matmul_precision('high')
    with torch.inference_mode():
        policy = NeutralPolicy(model)
        write_json(output/'single-fork.json', single_fork_scores(policy, manifest))
        with (output/'per_graph.jsonl').open('x') as handle:
            for row in evaluate(policy, manifest):
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
    (output/'PASSED').touch()


def _eval(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--runs', type=Path, default=Path('runs'))
    frozen.add_argument('--output', type=Path, required=True)
    experiment = commands.add_parser('run')
    experiment.add_argument('--manifest', type=Path, required=True)
    experiment.add_argument('--index', type=int, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'freeze':
        freeze(args.runs, args.output)
    else:
        run(args.manifest, args.index, args.output)


MATCHED = ('success', 'first_backward', 'reached_inner', 'correct_first_exit',
           'goal_branch', 'stop', 'budget', 'revisited_dead')


FREE = ('success', 'visited_dead', 'goal_after_dead', 'goal_without_dead', 'stop',
        'budget', 'revisited_dead')


def load(path):
    return json.loads(path.read_text())


def probabilities(logits):
    assert len(logits) == len(ACTIONS) and all(isfinite(x) for x in logits)
    weights = [exp(x-max(logits)) for x in logits]
    total = fsum(weights)
    return {code: weight/total for code, weight in zip(ACTIONS, weights, strict=True)}


def distribution(logits, options, groups):
    raw = probabilities(logits)
    legal = fsum(raw[code] for code in options)
    result = {name: fsum(raw[code] for code in codes) for name, codes in groups.items()}
    return result | {f'{key}_given_legal': value/legal for key, value in result.items()} | dict(
        stop=raw[STOP], invalid=fsum(raw[code] for code in ACTIONS if code != STOP and code not in options))


def replay(episode, actions):
    assert actions and set(actions) <= set(ACTIONS)
    assert not episode.done
    for code in actions:
        episode.step(code)
    assert episode.done and len(episode.trace) <= episode.budget
    return episode


def outcomes(episode):
    dead = [move['target'] for move in episode.trace if move['target'] != move['source']
            and move['target'] in episode.graph.leaves and move['target'] != episode.goal]
    stop = episode.trace[-1]['direction'] == 'stop'
    return dict(success=episode.success, stop=stop, budget=not (episode.success or stop),
                revisited_dead=len(set(dead)) != len(dead), visited_dead=bool(dead))


def evaluate_actions(graph, layout, history, actions):
    wrong = layout['wrong_index']
    if history == 'free':
        final = replay(Episode(graph, graph.leaves[layout['free_goal']], BUDGET), actions)
        result = outcomes(final)
        return result | dict(goal_after_dead=final.success and result['visited_dead'],
                             goal_without_dead=final.success and not result['visited_dead'])
    initial = at_dead_end(graph, wrong, history)
    prefix = len(initial.trace)
    final = replay(initial, actions)
    suffix = final.trace[prefix:]
    arrived = next((i for i, move in enumerate(suffix) if move['target'] == graph.inner
                    and move['target'] != move['source']), None)
    right = graph.inner_middles[1-wrong] if history == 'inner_available' else graph.fork
    good_exit = arrived is not None and arrived+1 < len(suffix) and suffix[arrived+1]['target'] == right
    toward_goal = shortest_walk(graph, graph.start, final.goal)
    parent, child = toward_goal[-3:-1]
    return outcomes(final) | dict(first_backward=suffix[0]['direction'] == 'backward',
                                  reached_inner=arrived is not None, correct_first_exit=good_exit,
                                  goal_branch=any((step['source'], step['target']) == (parent, child)
                                                  for step in suffix))


def discrimination(inner_available, outer_available):
    return ((inner_available['inner_given_legal'] - outer_available['inner_given_legal'])
            + (outer_available['outer_given_legal'] - inner_available['outer_given_legal'])) / 2


def metrics(layout, row, repeats):
    graph = NestedGraph(layout['seed'])
    wrong = layout['wrong_index']
    assert graph.seed == row['seed']
    measurements = {}
    fork = {}
    raw_counts = {}
    for history in HISTORIES:
        dead = at_dead_end(graph, wrong, history)
        dead_scores = distribution(row['dead_logits'][history], dead.options(),
                                   {'backward': codes_to(dead, graph.inner_middles[wrong])})
        measurements.update({f'{history}_dead_{name}': value for name, value in dead_scores.items()})
        paths = []
        for route, logits in zip(RETURN_EDGES, row['fork_logits'][history], strict=True):
            episode = at_inner_fork(graph, wrong, history, route)
            paths.append(distribution(logits, episode.options(), exit_codes(episode, wrong)))
        fork[history] = paths
        values = {name: fmean(path[name] for path in paths) for name in paths[0]}
        measurements.update({f'{history}_fork_{name}': value for name, value in values.items()})
    scores = [discrimination(a, b) for a, b in zip(*(fork[name] for name in HISTORIES), strict=True)]
    measurements.update(history_score=fmean(scores), canonical_history_score=scores[0])
    for name, scores_for_route in enumerate(scores):
        measurements[f'history_score_route_{name}'] = scores_for_route
    for case in (*HISTORIES, 'free'):
        actions = row['actions'][case]
        assert len(actions) == repeats
        episodes = [evaluate_actions(graph, layout, case, action) for action in actions]
        fields = FREE if case == 'free' else MATCHED
        counts = {key: sum(result[key] for result in episodes) for key in fields}
        counts['trials'] = repeats
        assert counts['success'] + counts['stop'] + counts['budget'] == repeats
        raw_counts[case] = counts
        measurements.update({f'{case}_{key}': counts[key]/repeats for key in fields})
    for key in MATCHED:
        measurements[f'matched_{key}'] = fmean(measurements[f'{case}_{key}'] for case in HISTORIES)
    return measurements, raw_counts


def single_fork_summary(path, manifest):
    rows = load(path)
    suite = manifest['single_fork_control']
    expected = {(prompt, seed, offset)
                for prompt in ('neutral', 'original') for seed in suite['seeds']
                for offset in range(suite['depth']+1, 2*suite['depth']+1)}
    assert len(rows) == len(expected)
    assert {(r['prompt'], r['seed'], r['step']) for r in rows} == expected
    scores = {}
    for prompt in ('neutral', 'original'):
        subsets = dict(turn=[], post_turn=[], post_turn_given_legal=[])
        for row in rows:
            if row['prompt'] != prompt:
                continue
            assert len(row['correct']) == 2 and set(row['correct']) <= set(row['legal'])
            values = distribution(row['logits'], row['legal'], {'correct': row['correct']})
            if row['step'] == suite['depth'] + 1:
                subsets['turn'].append(values['correct'])
            else:
                subsets['post_turn'].append(values['correct'])
                subsets['post_turn_given_legal'].append(values['correct_given_legal'])
        scores[prompt] = {key: fmean(vals) for key, vals in subsets.items()}
    return scores


def inventory(path, root):
    manifest = load(path)
    fingerprint = digest(path)
    assert tuple(manifest['return_edges']) == tuple(list(edge) for edge in RETURN_EDGES)
    assert manifest['budget'] == BUDGET and manifest['alphabet'] == ACTIONS
    assert tuple(manifest['histories']) == HISTORIES
    required = set(manifest['labels'])
    assert {p.name for p in root.iterdir() if p.is_dir()} == required
    records, policies = {}, {}
    for label in manifest['labels']:
        directory = root/label
        if not (directory/'PASSED').is_file():
            raise ValueError(f'Incomplete checkpoint evaluation: {label}')
        config = load(directory/'config.json')
        assert config['label'] == label and config['manifest_sha256'] == fingerprint
        assert config['checkpoint'] == manifest['checkpoints'][label]
        with (directory/'per_graph.jsonl').open() as handle:
            rows = [json.loads(line) for line in handle]
        labels = (*HISTORIES, 'free')
        counts = {name: Counter() for name in labels}
        units = []
        for layout, row in zip(manifest['layouts'], rows, strict=True):
            unit, outcomes_by_case = metrics(layout, row, manifest['replicates'])
            for name, details in outcomes_by_case.items():
                counts[name].update(details)
            units.append(unit)
        records[label] = units
        policies[label] = dict(
            job=config['slurm_job_id'], means={key: fmean(r[key] for r in units) for key in units[0]},
            counts={name: dict(values) for name, values in counts.items()},
            single_fork=single_fork_summary(directory/'single-fork.json', manifest),
        )
    return manifest, fingerprint, records, policies


def contrast_metrics(before, after, indices):
    import numpy as np

    result = {}
    for metric in before[0]:
        a = np.array([row[metric] for row in before])
        b = np.array([row[metric] for row in after])
        change = b - a
        result[metric] = dict(before=float(a.mean()), after=float(b.mean()), change=float(change.mean()),
                              graph_bootstrap_95=np.quantile(change[indices].mean(axis=1),
                                                            [.025, .975]).tolist())
    return result


def summarize(path, root):
    import numpy as np

    manifest, fingerprint, records, policies = inventory(path, root)
    n = len(manifest['layouts'])
    draws = np.random.default_rng(manifest['bootstrap_seed']).integers(
        0, n, (manifest['bootstrap_draws'], n))
    seeds = [seed for seed in manifest['training_seeds'] if f'masked_{seed}' in records]
    names = ('masked_vs_starting', 'standard_vs_starting', 'masked_vs_standard')
    pairs = {seed: dict(zip(names, (
        ('starting', f'masked_{seed}'), ('starting', f'standard_{seed}'),
        (f'standard_{seed}', f'masked_{seed}')), strict=True)) for seed in seeds}
    paired = {seed: {name: contrast_metrics(records[left], records[right], draws)
                     for name, (left, right) in labels.items()} for seed, labels in pairs.items()}

    def seed_average(side, name):
        return [{metric: fmean(records[pairs[seed][name][side]][graph][metric] for seed in seeds)
                 for metric in records['starting'][0]} for graph in range(n)]

    average = {name: contrast_metrics(seed_average(0, name), seed_average(1, name), draws)
               for name in names}
    report = dict(manifest_sha256=fingerprint, layouts=n, policies=policies, paired_by_seed=paired,
                  paired_descriptive_seed_average=average,
                  uncertainty='Intervals pair and resample layouts, conditional on these training seeds.')
    write_json(root/'summary.json', report)
    with (root/'paired.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('training_seed', 'comparison', 'metric', 'before', 'after', 'change',
                         'lower_95', 'upper_95'))
        for seed, scores in paired.items():
            for name, measures in scores.items():
                for metric, values in measures.items():
                    writer.writerow((seed, name, metric, values['before'], values['after'],
                                     values['change'], *values['graph_bootstrap_95']))
    print(root/'summary.json')


def check():
    layout = dict(seed=8_303_000, wrong_index=0, free_goal=0)
    graph = NestedGraph(layout['seed'])
    uniform = [0.] * len(ACTIONS)
    row = dict(seed=graph.seed, fork_logits={history: [uniform] * 4 for history in HISTORIES},
               dead_logits=dict.fromkeys(HISTORIES, uniform), actions={'free': [STOP]})
    for history in HISTORIES:
        episode = at_dead_end(graph, 0, history)
        solution = []
        for target in shortest_walk(graph, episode.node, episode.goal):
            code = codes_to(episode, target)[0]
            solution.append(code)
            episode.step(code)
        row['actions'][history] = [''.join(solution)]
    observed, counts = metrics(layout, row, 1)
    assert observed['history_score'] == 0 and observed['matched_success'] == 1
    assert observed['matched_correct_first_exit'] == 1 and counts['free']['stop'] == 1
    for history, target in zip(HISTORIES, ('inner', 'outer'), strict=True):
        episode = at_inner_fork(graph, 0, history, RETURN_EDGES[0])
        right = exit_codes(episode, 0)[target]
        row['fork_logits'][history] = [[10. if action in right else -10. for action in ACTIONS]] * 4
    oracle, _ = metrics(layout, row, 1)
    assert oracle['history_score'] > .999
    for history in HISTORIES:
        row['fork_logits'][history] = [[10. if action == STOP else value
                                      for action, value in zip(ACTIONS, logits, strict=True)]
                                     for logits in row['fork_logits'][history]]
    stop_shifted, _ = metrics(layout, row, 1)
    assert abs(stop_shifted['history_score'] - oracle['history_score']) < 1e-12
    print('PASS graph replay, correct exits, history-independent null, and STOP invariance')


def _report(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('check')
    report = sub.add_parser('report')
    report.add_argument('manifest', type=Path)
    report.add_argument('root', type=Path)
    args = parser.parse_args(argv)
    if args.mode == 'check':
        check()
    else:
        summarize(args.manifest, args.root)


def pct(value):
    return f'{100*value:.2f}'


def change(values):
    lo, hi = values['graph_bootstrap_95']
    return f"{100*values['change']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def policy_rows(report):
    yield 'Shared start', 'starting', None
    for arm in ('standard', 'masked'):
        for seed, row in report['paired_by_seed'].items():
            yield f'{arm.capitalize()} {seed}', f'{arm}_{seed}', row[f'{arm}_vs_starting']['history_score']


def tables(report):
    policies = report['policies']
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    yield (r'\caption{Choices at the matched inner fork. Correct-exit rates are percentages. '
           r'The history score and changes are in percentage points. The intervals resample layouts.}')
    yield r'\begin{tabular}{lrrrr}'
    yield r'\toprule'
    yield (r'Policy & \shortstack{Try sibling\\when correct} & \shortstack{Go outward\\when correct} & '
           r'\shortstack{History\\score} & Change [95\% interval] \\')
    yield r'\midrule'
    for display, label, delta in policy_rows(report):
        means = policies[label]['means']
        cells = [display, pct(means['inner_available_fork_inner_given_legal']),
                 pct(means['outer_available_fork_outer_given_legal']), pct(means['history_score']),
                 change(delta) if delta is not None else '--']
        yield ' & '.join(cells) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:nested-choices}'
    yield r'\end{table}'
    yield ''
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    start_counts = policies['starting']['counts']
    trials = sum(start_counts[case]['trials'] for case in ('inner_available', 'outer_available'))
    free_trials = start_counts['free']['trials']
    yield (r'\caption{Raw counts with every recovery move chosen by the policy. Each policy '
           rf'has {trials:,} runs from matched dead ends and {free_trials:,} free runs from the start. '
           r'The first three columns count runs from matched dead ends.}')
    yield r'\begin{tabular}{lrrrrr}'
    yield r'\toprule'
    yield (r'Policy & \shortstack{Reached\\inner fork} & \shortstack{Correct\\first exit} & '
           r'\shortstack{Reached\\goal} & \shortstack{Free goals\\after DEAD} & '
           r'\shortstack{Free goals\\without DEAD} \\')
    yield r'\midrule'
    for display, label, _ in policy_rows(report):
        counts = policies[label]['counts']
        matched = [counts[case] for case in ('inner_available', 'outer_available')]
        assert sum(row['trials'] for row in matched) == trials and counts['free']['trials'] == free_trials
        values = [sum(row[key] for row in matched) for key in ('reached_inner', 'correct_first_exit', 'success')]
        values.extend(counts['free'][key] for key in ('goal_after_dead', 'goal_without_dead'))
        yield ' & '.join((display, *(f'{value:,}' for value in values))) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:nested-recovery}'
    yield r'\end{table}'


def _tables(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args(argv)
    result = json.loads(args.summary.read_text())
    args.output.write_text('\n'.join(tables(result)) + '\n')


COMMANDS = {
    'freeze': lambda argv: _eval(['freeze', *argv]),
    'run': lambda argv: _eval(['run', *argv]),
    'check': lambda argv: _report(['check', *argv]),
    'report': lambda argv: _report(['report', *argv]),
    'tables': _tables,
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: python -m backtracking.nested_search {{{",".join(COMMANDS)}}} [options]')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
