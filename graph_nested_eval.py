"""Freeze and score saved policies on matched nested-fork histories."""
import argparse
from copy import deepcopy
import json
from math import isclose
import os
from pathlib import Path
from random import Random
from types import SimpleNamespace

from graph_confirm import MODEL_FILES, digest, write_json
from graph_env import ACTIONS, Episode, advantages
from graph_nested import (BUDGET, HISTORIES, RETURN_EDGES, NestedGraph, action_string,
                          at_dead_end, at_inner_fork, check_layout)

NEUTRAL = 'Find the hidden goal leaf. Choose exactly one letter from the current menu. G means STOP.'
SEEDS = (42, 43, 44)
POLICIES = ('starting', *(f'{arm}_{seed}' for seed in SEEDS for arm in ('standard', 'masked')))
SOURCES = ('graph_env.py', 'graph_train.py', 'graph_followup.py', 'graph_nested.py',
           'graph_nested_eval.py', 'graph_nested_report.py', 'graph_nested_job.sh')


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

    from graph_train import rollout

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


def single_fork(policy, manifest):
    """Diagnose the shared neutral prompt on the familiar single-fork topology."""
    from graph_followup import forced_trace
    from graph_train import Policy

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

    from graph_train import Policy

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
        write_json(output/'single-fork.json', single_fork(policy, manifest))
        with (output/'per_graph.jsonl').open('x') as handle:
            for row in evaluate(policy, manifest):
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
    (output/'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--runs', type=Path, default=Path('runs'))
    frozen.add_argument('--output', type=Path, required=True)
    experiment = commands.add_parser('run')
    experiment.add_argument('--manifest', type=Path, required=True)
    experiment.add_argument('--index', type=int, required=True)
    experiment.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.runs, args.output)
    else:
        run(args.manifest, args.index, args.output)
