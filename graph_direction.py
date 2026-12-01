"""Separate STOP, action legality, and direction on shared depth-3 retreat histories."""
import argparse
import json
import os
from itertools import product
from math import factorial, fsum, isclose
from pathlib import Path
from statistics import fmean

from graph_confirm import digest, write_json
from graph_env import ACTIONS, STOP
from graph_stop import return_tree

COMPONENTS = ('continue', 'legal_given_continue', 'backward_given_legal', 'edge_mix')
VARIANTS = tuple(product(('recorded', 'swapped'), ('canonical', 'alternate')))
RECIPES = {'retrace': 'retrace-temp17', 'prompt': 'prompt'}
SEEDS = (42, 43, 44)


def cases(seed, depth, budget, goal_variant, approach):
    from graph_train import task

    episode = task(seed, depth=depth, budget=budget)
    if goal_variant == 'swapped':
        episode.goal, = set(episode.graph.leaves) - {episode.goal}
    wrong, = [path for path in episode.graph.paths if path[-1] != episode.goal]
    actions = []
    for target in wrong[1:]:
        choices = [code for code, (_, direction, destination) in episode.options().items()
                   if direction == 'forward' and destination == target]
        code = choices[-1] if approach == 'alternate' else choices[0]
        episode.step(code)
        actions.append(code)
    assert not episode.success and not episode.done
    tree = list(return_tree(episode, wrong[-2:0:-1]))
    assert len(tree) == 2**depth - 1
    return dict(seed=seed, goal=episode.goal, wrong_leaf=episode.node, approach=''.join(actions)), tree


def factors(logits, legal, correct):
    from math import exp

    weights = [exp(x-max(logits)) for x in logits]
    total = fsum(weights)
    probs = dict(zip(ACTIONS, (w/total for w in weights), strict=True))
    continuing = fsum(probs[c] for c in ACTIONS if c != STOP)
    valid = fsum(probs[c] for c in legal)
    backward = fsum(probs[c] for c in correct)
    assert 0 < backward <= valid <= continuing <= 1.000000000000001
    return dict(continue_prob=continuing, legal_given_continue=valid/continuing,
                backward_given_legal=backward/valid,
                edge_mix={code: probs[code]/backward for code in correct},
                stop=probs[STOP], invalid=continuing-valid, correct_prob=backward,
                probabilities=probs)


def exact(nodes, prefix, steps):
    if len(prefix) == steps:
        return 1.
    node = nodes[prefix]
    reach = node['continue_prob'] * node['legal_given_continue'] * node['backward_given_legal']
    return reach * fsum(weight * exact(nodes, prefix + code, steps)
                        for code, weight in node['edge_mix'].items())


def hybrid(start, final, mask):
    fields = ('continue_prob', *COMPONENTS[1:])
    return {
        prefix: {field: (final if mask & (1 << i) else start)[prefix][field]
                 for i, field in enumerate(fields)}
        for prefix in start
    }


def outcome_summary(start, current, depth):
    first, alternate = sorted(start['']['edge_mix'])
    assert current.keys() == start.keys()
    values = {}
    for mask in range(16):
        nodes = hybrid(start, current, mask)
        values[mask] = {
            'canonical_exact': exact(nodes, first, depth),
            'alternate_exact': exact(nodes, alternate, depth),
            'joint_turn_and_return': exact(nodes, '', depth),
        }
    result = values[15] | {
        'canonical_fixed_stop': values[14]['canonical_exact'],
        'canonical_fixed_stop_and_legality': values[12]['canonical_exact'],
        'turn': current['']['correct_prob'],
    }
    result['return_given_policy_turn'] = result['joint_turn_and_return']/result['turn']
    for endpoint in ('canonical_exact', 'joint_turn_and_return'):
        parts = {}
        for i, label in enumerate(COMPONENTS):
            bit = 1 << i
            parts[label] = fsum(
                factorial(mask.bit_count()) * factorial(3-mask.bit_count()) / factorial(4)
                * (values[mask | bit][endpoint]-values[mask][endpoint])
                for mask in range(16) if not mask & bit)
        assert isclose(fsum(parts.values()), values[15][endpoint]-values[0][endpoint], abs_tol=1e-12)
        result.update({f'{endpoint}_change_from_{k}': v for k, v in parts.items()})
    continuation = [node for prefix, node in current.items() if prefix]
    for field in ('stop', 'invalid', 'legal_given_continue', 'backward_given_legal', 'correct_prob'):
        result[f'post_turn_{field}'] = fmean(node[field] for node in continuation)
    return result


def evaluate(policy, suite, batch_size, graph_batch, baseline=None):
    seeds, depth = suite['seeds'], suite['depth']
    results = {}
    for goal, approach in VARIANTS:
        for start in range(0, len(seeds), graph_batch):
            tasks = [cases(seed, depth, suite['budget'], goal, approach)
                     for seed in seeds[start:start+graph_batch]]
            entries = [(i, prefix, episode, correct) for i, (_, tree) in enumerate(tasks)
                       for prefix, episode, correct in tree]
            histories = [{} for _ in tasks]
            for position in range(0, len(entries), batch_size):
                batch = entries[position:position+batch_size]
                logits = policy.logits([policy.prompt(episode) for _, _, episode, _ in batch]).tolist()
                for (i, prefix, episode, correct), values in zip(batch, logits, strict=True):
                    legal = tuple(episode.options())
                    histories[i][prefix] = dict(logits=values, legal=legal, correct=correct,
                                                **factors(values, legal, correct))
            for (metadata, _), nodes in zip(tasks, histories, strict=True):
                key = metadata['seed'], goal, approach
                reference = nodes if baseline is None else baseline[key]['nodes']
                if baseline is not None:
                    assert all((node['legal'], node['correct']) ==
                               (reference[prefix]['legal'], reference[prefix]['correct'])
                               for prefix, node in nodes.items())
                results[key] = dict(**metadata, goal_variant=goal, approach_variant=approach,
                                    metrics=outcome_summary(reference, nodes, depth), nodes=nodes)
    return results


def archive_agreement(policy, source, arm, suite, batch_size):
    from graph_followup import forced_trace
    from graph_stop import exact_outcomes, score_trees

    saved = {row['seed']: row['policies'][arm]['actual']['returned']
             for line in (source/'per_graph.jsonl').open() if (row := json.loads(line))['depth'] == 3}
    traces = [forced_trace(seed, suite['depth'], suite['budget']) for seed in suite['seeds']]
    trees = [list(return_tree(trace[1][0], [target for _, target, _ in trace[1:]]))
             for trace in traces]
    rescored = score_trees(policy, trees, batch_size)
    errors = [abs(exact_outcomes(nodes, nodes, suite['depth']-1)['returned']-saved[seed])
              for seed, nodes in zip(suite['seeds'], rescored, strict=True)]
    largest = max(errors)
    assert largest <= .0001, (source, arm, largest)
    return dict(max_absolute=largest, mean_absolute=fmean(errors))


def run(args):
    import torch

    from graph_train import Policy

    seeds = (43,) if args.smoke else SEEDS
    sources = {seed: Path(f'runs/qwen-base-{RECIPES[args.cohort]}-seed{seed}/stop-diagnostic')
               for seed in seeds}
    configs = {seed: json.loads((source/'config.json').read_text()) for seed, source in sources.items()}
    reference = configs[seeds[0]]
    suite = next(s for s in reference['suites'] if s['depth'] == 3).copy()
    starting = Path(reference['checkpoints']['starting']).resolve(strict=True)
    checkpoints = {'starting': (starting, sources[seeds[0]], 'starting')}
    for seed, config in configs.items():
        assert next(s for s in config['suites'] if s['depth'] == 3) == suite
        assert Path(config['checkpoints']['starting']).resolve(strict=True) == starting
        assert config['alphabet'] == ACTIONS and config['batch_size'] == reference['batch_size']
        for arm in ('standard', 'masked'):
            path = Path(config['checkpoints'][arm]).resolve(strict=True)
            checkpoints[f'{arm}_{seed}'] = (path, sources[seed], arm)
    if args.smoke:
        suite['seeds'] = suite['seeds'][:8]
    hashes = {label: dict(path=str(path), model_sha256=digest(path/'model.safetensors'),
                          archive=str(source))
              for label, (path, source, _) in checkpoints.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'config.json', dict(
        checkpoints=hashes, suite=suite, rollout_seeds=seeds, variants=VARIANTS,
        evaluation_code_sha256=digest(Path(__file__)),
        slurm_job=os.environ.get('SLURM_JOB_ID'), smoke=args.smoke,
        cohort=args.cohort, temperature=1.0))
    torch.set_float32_matmul_precision('high')
    start = None
    audit = {}
    with torch.inference_mode(), (args.output/'per_graph.jsonl').open('x') as handle:
        for label, (path, source, arm) in checkpoints.items():
            print(f'Scoring {label}', flush=True)
            policy = Policy(path)
            audit[label] = archive_agreement(policy, source, arm, suite, reference['batch_size'])
            scored = evaluate(policy, suite, reference['batch_size'], reference['graph_batch'], start)
            if label == 'starting':
                start = scored
            for entry in scored.values():
                handle.write(json.dumps(dict(policy=label, **entry), allow_nan=False)+'\n')
            handle.flush()
            del policy
            print(f'Verified and scored {label}', flush=True)
    write_json(args.output/'archive-audit.json', audit)
    (args.output/'PASSED').touch()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, choices=RECIPES)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
