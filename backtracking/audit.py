"""Seven-action audit: STOP, legality, direction, and edge mix on shared depth-3 retreat histories.

python -m backtracking.audit {run,report} ...
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from itertools import product
from math import factorial, fsum, isclose
from pathlib import Path
from statistics import fmean

import numpy as np

from backtracking.common import digest, write_json
from backtracking.env import ACTIONS, STOP
from backtracking.returns import return_tree


COMPONENTS = ('continue', 'legal_given_continue', 'backward_given_legal', 'edge_mix')


VARIANTS = tuple(product(('recorded', 'swapped'), ('canonical', 'alternate')))


RECIPES = {'retrace': 'retrace-temp17', 'prompt': 'prompt'}


SEEDS = (42, 43, 44)


def cases(seed, depth, budget, goal_variant, approach):
    from backtracking.env import task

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
    from backtracking.followups import forced_trace
    from backtracking.returns import exact_outcomes, score_trees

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

    from backtracking.policy import Policy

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


def _run(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, choices=RECIPES)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args(argv))


def index_rows(directory, filename='per_graph.jsonl'):
    records = defaultdict(dict)
    with (directory/filename).open() as handle:
        for line in handle:
            row = json.loads(line)
            key = row['seed'], row['goal_variant'], row['approach_variant']
            group = records[row['policy']]
            assert key not in group
            group[key] = row
    return records


def paired(before, after, seeds, variants, bootstrap):
    start, final = [], []
    for seed in seeds:
        baselines, trained = [], []
        for goal, approach in variants:
            key = seed, goal, approach
            a, b = before[key], after[key]
            assert (a['goal'], a['wrong_leaf'], a['approach']) == (
                b['goal'], b['wrong_leaf'], b['approach'])
            assert a['nodes'].keys() == b['nodes'].keys()
            for prefix in a['nodes']:
                assert a['nodes'][prefix]['legal'] == b['nodes'][prefix]['legal']
                assert a['nodes'][prefix]['correct'] == b['nodes'][prefix]['correct']
            if a['policy'] == 'starting':
                baselines.append(a['metrics'])
                trained.append(b['metrics'])
            else:
                baselines.append(outcome_summary(a['nodes'], a['nodes'], 3))
                trained.append(outcome_summary(a['nodes'], b['nodes'], 3))
        start.append({k: fmean(m[k] for m in baselines) for k in baselines[0]})
        final.append({k: fmean(m[k] for m in trained) for k in trained[0]})

    result = {}
    for metric in start[0]:
        baseline = np.array([m[metric] for m in start])
        actual = np.array([m[metric] for m in final])
        delta = actual - baseline
        result[metric] = dict(before=float(baseline.mean()), after=float(actual.mean()),
                              change=float(delta.mean()),
                              graph_bootstrap_95=np.quantile(delta[bootstrap].mean(axis=1),
                                                            [.025, .975]).tolist())
    return result


def compare_policies(records, pairs, seeds, variants=VARIANTS, *, bootstrap_seed):
    """Keep the graph as the bootstrap unit across histories and policy pairs."""
    expected = {(seed, goal, approach) for seed in seeds for goal, approach in VARIANTS}
    for policy, rows in records.items():
        if rows.keys() != expected:
            raise ValueError(f'Unexpected graph or history coverage for {policy}')
    draws = np.random.default_rng(bootstrap_seed).integers(0, len(seeds), (10_000, len(seeds)))
    return {
        f'{after}_vs_{before}': paired(records[before], records[after], seeds, variants, draws)
        for before, after in pairs
    }


def stop_log_odds(node):
    logits = node['logits']
    return logits[-1] - np.logaddexp.reduce(logits[:-1])


def stop_shift_control(before, after, seeds):
    """Fit one STOP-logit offset on wrong-leaf arrivals and test on later prefixes."""
    results = []
    for split in (0, 1):
        calibration = [key for key in before if key[0] % 2 == split]
        odds = np.array([stop_log_odds(before[key]['nodes']['']) for key in calibration])
        target = fmean(after[key]['nodes']['']['stop'] for key in calibration)
        lower, upper = -200., 200.
        for _ in range(60):
            midpoint = (lower + upper)/2
            mean = (1/(1+np.exp(-np.clip(odds+midpoint, -200, 200)))).mean()
            if mean < target:
                lower = midpoint
            else:
                upper = midpoint
        bias = (lower + upper)/2
        held_out = [key for key in before if key[0] % 2 != split]
        corrected = []
        for key in held_out:
            baseline = before[key]['nodes']
            nodes = {
                prefix: node | {'continue_prob': float(1/(1+np.exp(
                    np.clip(stop_log_odds(node)+bias, -200, 200))))}
                for prefix, node in baseline.items()
            }
            first = min(baseline['']['edge_mix'])
            corrected.append(exact(nodes, first, 3))
        assert len(calibration)+len(held_out) == len(seeds)*len(VARIANTS)
        results.append(dict(calibration_parity=split, logit_shift=bias,
                            cases=len(held_out), predicted_total=sum(corrected),
                            before_total=sum(before[key]['metrics']['canonical_exact'] for key in held_out),
                            actual_total=sum(after[key]['metrics']['canonical_exact'] for key in held_out)))
    n = sum(split['cases'] for split in results)
    baseline = sum(split['before_total'] for split in results)/n
    return dict(folds=results,
                actual_change=sum(split['actual_total'] for split in results)/n-baseline,
                stop_shift_change=sum(split['predicted_total'] for split in results)/n-baseline)


def summarize(root):
    output = {}
    for cohort in ('retrace', 'prompt'):
        directory = root/cohort
        if not (directory/'PASSED').is_file():
            raise RuntimeError(f'Incomplete cohort: {directory}')
        config = json.loads((directory/'config.json').read_text())
        audit = json.loads((directory/'archive-audit.json').read_text())
        records = index_rows(directory)
        assert records.keys() == audit.keys()
        seeds = config['suite']['seeds']
        pairs = [('starting', name) for name in records if name != 'starting']
        pairs += [(f'standard_{seed}', f'masked_{seed}') for seed in config['rollout_seeds']]
        contrasts = {}
        for name, variants in [('balanced', VARIANTS), ('original_prefixes', (VARIANTS[0],))]:
            contrasts[name] = compare_policies(records, pairs, seeds, variants, bootstrap_seed=830_130)
        means = {}
        for suite, values in contrasts.items():
            means[suite] = {}
            for after, before in (('masked', 'starting'), ('standard', 'starting'), ('masked', 'standard')):
                runs = []
                for seed in config['rollout_seeds']:
                    reference = before if before == 'starting' else f'{before}_{seed}'
                    runs.append(values[f'{after}_{seed}_vs_{reference}'])
                means[suite][f'{after}_vs_{before}'] = aggregate(runs)
        stop_control = {arm: stop_shift_control(records['starting'], rows, seeds)
                        for arm, rows in records.items() if arm != 'starting'}
        output[cohort] = dict(config=config, audit=audit, contrasts=contrasts,
                              descriptive_seed_means=means, crossfit_stop_shift=stop_control)
    write_json(root/'summary.json', output)
    with (root/'paired.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('cohort','suite','contrast','metric','before','after','change','lower_95','upper_95'))
        for cohort, block in output.items():
            for suite, contrasts in block['contrasts'].items():
                for label, metrics in contrasts.items():
                    for metric, values in metrics.items():
                        writer.writerow((cohort, suite, label, metric, values['before'], values['after'],
                                         values['change'], *values['graph_bootstrap_95']))
    print(root/'summary.json')


def aggregate(runs):
    metrics = {}
    for metric in runs[0]:
        changes = [run[metric]['change'] for run in runs]
        metrics[metric] = dict(mean_change=fmean(changes), range=[min(changes), max(changes)])
    return metrics


def _report(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summarize(parser.parse_args(argv).root)


COMMANDS = {'run': _run, 'report': _report}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: python -m backtracking.audit {{{",".join(COMMANDS)}}} [options]')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
