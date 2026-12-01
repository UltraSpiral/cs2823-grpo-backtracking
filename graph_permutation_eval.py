"""Menu-permutation test: do the saved policies follow edge content or letter positions?

Each scored state is rebuilt on a copy of its graph whose edge list is reordered. Reordering the list
reassigns the menu letters at every node and throughout the history, while the topology, node names,
goal, and executed moves stay the same. The edge numbers shown in the menu change with the order.
A policy that chooses edges by direction and destination keeps its probability on each destination; a
policy that chooses by letter position keeps its probability on each letter. For every state, every
destination class k with at least two classes at the node, and every non-identity order, with
probabilities conditional on legal letters:

    p_perm(k) = lam * p_orig(k) + (1 - lam) * sum over edges e in k of p_orig[letter naming e after reordering]

lam near 1 means the policy follows the menu content; lam near 0 means it follows letter positions.
The least-squares lam pools states and orders; intervals resample layouts.

Suites, each scored under the original order and three reorderings:
  audit      post-turn states of the seven-action audit (128 layouts x 4 variants x 6 prefixes), original prompt
  nested     matched inner-fork states (128 layouts x 2 histories x 4 routes), neutral prompt, retracing policies
  post_goal  the retracing SFT construction on 128 fresh layouts (forward states, post-GOAL return states,
             and the fork after the return), original prompt

Subcommands: freeze and check (CPU), run (GPU, one policy per array index), report (CPU).
"""
import argparse
import copy
import gzip
import json
import os
import time
from collections import defaultdict
from math import exp, fsum
from pathlib import Path
from random import Random
from statistics import fmean

from graph_confirm import MODEL_FILES, digest, write_json
from graph_env import ACTIONS, STOP, Episode
from graph_nested import HISTORIES, RETURN_EDGES, NestedGraph, at_inner_fork

ORDERS = ('original', 'reversed', 'shuffle_1', 'shuffle_2')
POST_GOAL_SEEDS = tuple(range(9_100_000, 9_100_128))
BATCH_SIZE = 24
BOOTSTRAP_SEED = 1_202_001
BOOTSTRAP_DRAWS = 10_000
COHORTS = {'retrace': ('audit', 'nested', 'post_goal'), 'prompt': ('audit', 'post_goal')}
SOURCES = ('graph_env.py', 'graph_train.py', 'graph_nested.py', 'graph_nested_eval.py', 'graph_direction.py',
           'graph_stop.py', 'graph_confirm.py', 'graph_permutation_eval.py', 'graph_permutation_job.sh')


# ---------------------------------------------------------------- reordering

def reorder(graph, order):
    """Copy of `graph` with its edge list reordered, and the map from old to new edge index."""
    positions = list(range(len(graph.edges)))
    if order == 'reversed':
        positions.reverse()
    elif order.startswith('shuffle'):
        Random(f'{order}:{type(graph).__name__}:{graph.seed}').shuffle(positions)
    else:
        assert order == 'original'
    moved = copy.copy(graph)
    moved.edges = [graph.edges[i] for i in positions]
    return moved, {old: new for new, old in enumerate(positions)}


def transfer(episode, graph, position):
    """Replay `episode` on the reordered graph: every executed edge maps to the same physical edge."""
    moved = Episode(graph, episode.goal, episode.budget, stop_at_goal=episode.stop_at_goal)
    for move in episode.trace:
        if move['edge'] is None:
            code = move['action']
        else:
            code, = [c for c, (index, _, _) in moved.options().items() if index == position[move['edge']]]
        moved.step(code)
        last = moved.trace[-1]
        assert (last['direction'], last['source'], last['target']) == (move['direction'], move['source'], move['target'])
    assert (moved.node, moved.done, moved.success) == (episode.node, episode.done, episode.success)
    return moved


def menu(episode, inverse):
    """Legal letters with each edge's original index, direction, and destination."""
    return {code: [inverse[index], direction, target] for code, (index, direction, target) in episode.options().items()}


# ---------------------------------------------------------------- states

def audit_states(suite):
    from graph_direction import VARIANTS, cases

    for seed in suite['seeds']:
        for goal, approach in VARIANTS:
            _, tree = cases(seed, suite['depth'], suite['budget'], goal, approach)
            for prefix, episode, correct in tree:
                if prefix:
                    target = episode.options()[correct[0]][2]
                    yield dict(layout=seed, key=[seed, goal, approach, prefix], correct=target, phase='post_turn'), episode


def nested_states(layouts):
    for layout in layouts:
        graph = NestedGraph(layout['seed'])
        wrong = layout['wrong_index']
        for history in HISTORIES:
            right = graph.inner_middles[1 - wrong] if history == 'inner_available' else graph.fork
            for route in RETURN_EDGES:
                episode = at_inner_fork(graph, wrong, history, route)
                yield dict(layout=layout['seed'], key=[layout['seed'], history, list(route)], correct=right,
                           phase=history), episode


def post_goal_states(seeds):
    """States from the retracing SFT construction (graph_retrace.retracing_examples) on fresh layouts."""
    from graph_train import task

    for seed in seeds:
        episode = task(seed, stop_at_goal=False)
        goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
        for phase, targets in (('forward', goal_path[1:]), ('backward', goal_path[-2:0:-1])):
            for target in targets:
                if len(episode.options()) >= 4:
                    kind = 'fork' if episode.node == episode.graph.fork else 'interior'
                    yield dict(layout=seed, key=[seed, phase, len(episode.trace)], correct=target,
                               phase=f'{phase}_{kind}'), copy.deepcopy(episode)
                episode.step(episode.toward(target))
        assert episode.node == episode.graph.fork and episode.success
        yield dict(layout=seed, key=[seed, 'return', len(episode.trace)], correct=None, phase='returned_fork'), episode


def suite_states(manifest, suite):
    if suite == 'audit':
        return audit_states(manifest['audit_suite'])
    if suite == 'nested':
        return nested_states(manifest['nested_layouts'])
    return post_goal_states(manifest['post_goal_seeds'])


def scored_items(manifest, suite):
    """Every (state, order) to score, with the reordered episode."""
    for info, episode in suite_states(manifest, suite):
        for order in manifest['orders']:
            graph, position = reorder(episode.graph, order)
            moved = transfer(episode, graph, position)
            inverse = {new: old for old, new in position.items()}
            yield dict(suite=suite, order=order, menu=menu(moved, inverse), **info), moved


# ---------------------------------------------------------------- freeze, check, run

def freeze(output, smoke):
    output.mkdir(parents=True, exist_ok=True)
    path = output / ('smoke.json' if smoke else 'manifest.json')
    if path.exists():
        raise FileExistsError(path)
    nested = json.loads(Path('runs/nested-search/manifest.json').read_text())
    policies, sources = [], {}
    for cohort in COHORTS:
        config_path = Path(f'runs/direction-audit/results/{cohort}/config.json')
        config = json.loads(config_path.read_text())
        sources[str(config_path)] = digest(config_path)
        for label, spec in config['checkpoints'].items():
            if cohort == 'retrace':
                assert nested['checkpoints'][label]['files_sha256']['model.safetensors'] == spec['model_sha256']
            policies.append(dict(label=f'{cohort}_{label}', cohort=cohort, policy=label, path=spec['path'],
                                 model_sha256=spec['model_sha256'], suites=list(COHORTS[cohort])))
    audit_config = json.loads(Path('runs/direction-audit/results/retrace/config.json').read_text())
    audit_suite = dict(audit_config['suite'])
    layouts = nested['layouts']
    post_goal = list(POST_GOAL_SEEDS)
    if smoke:
        audit_suite['seeds'] = audit_suite['seeds'][:4]
        layouts, post_goal = layouts[:4], post_goal[:4]
        policies = [p for p in policies if p['label'] in ('retrace_starting', 'retrace_masked_43', 'prompt_starting')]
    manifest = dict(
        smoke=smoke, orders=ORDERS, batch_size=BATCH_SIZE, neutral_system=nested['system'],
        audit_suite=audit_suite, nested_layouts=layouts, post_goal_seeds=post_goal,
        policies=policies, audited_configs=sources,
        nested_manifest_sha256=digest(Path('runs/nested-search/manifest.json')),
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        primary_outcome='lambda at the destination-class level: 1 follows menu content, 0 follows letter position',
        source_sha256={name: digest(Path(name)) for name in SOURCES})
    with path.open('x') as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(path)


def check(manifest_path):
    """CPU check: rebuild every state under every order and test the estimator on synthetic policies."""
    manifest = json.loads(manifest_path.read_text())
    counts = defaultdict(int)
    rows = []
    for suite in ('audit', 'nested', 'post_goal'):
        for item, _ in scored_items(manifest, suite):
            counts[suite, item['order']] += 1
            rows.append(item)
    for key, value in sorted(counts.items()):
        print(key, value)
    for name, expected, logits in (('letter-only', 0., lambda item: [3., 2., 1., .5, .2, .1, -1.]),
                                   ('content-only', 1., lambda item: [
                                       {c: (Random(f'{item["layout"]}:{edge[0]}').random() * 4)
                                        for c, edge in item['menu'].items()}.get(c, -5.) for c in ACTIONS])):
        synthetic = [dict(item, logits=logits(item)) for item in rows]
        for suite in ('audit', 'nested', 'post_goal'):
            result = analyse([r for r in synthetic if r['suite'] == suite], draws=10)
            for level in ('class', 'edge'):
                value = result['lambda'][level]['estimate']
                assert abs(value - expected) < 1e-9, (name, suite, level, value)
        print(f'synthetic {name} policy: lambda = {expected} at both levels in every suite')


def run(manifest_path, index, root):
    import torch

    from graph_nested_eval import render
    from graph_train import Policy

    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen code has changed: {name}')
    spec = manifest['policies'][index]
    output = root / spec['label']
    if (output / 'PASSED').is_file():
        print(f'{spec["label"]} already complete', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    model = Path(spec['path'])
    if digest(model / 'model.safetensors') != spec['model_sha256']:
        raise ValueError(f'Checkpoint changed: {spec["label"]}')
    write_json(output / 'config.json', dict(
        policy=spec, manifest_sha256=digest(manifest_path), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        slurm_restart_count=os.environ.get('SLURM_RESTART_COUNT'), gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__, dtype='bfloat16 autocast',
        files_sha256={name: digest(model / name) for name in MODEL_FILES}))
    torch.set_float32_matmul_precision('high')
    partial = output / 'states.jsonl.gz.partial'
    started = time.monotonic()
    with torch.inference_mode():
        policy = Policy(model)
        neutral = lambda episode: render(policy, episode, manifest['neutral_system'])
        with gzip.open(partial, 'wt') as handle:
            for suite in spec['suites']:
                prompt = neutral if suite == 'nested' else policy.prompt
                batch = []

                def flush():
                    logits = policy.logits([prompt(episode) for _, episode in batch]).tolist()
                    for (item, _), values in zip(batch, logits, strict=True):
                        handle.write(json.dumps(dict(item, logits=[round(v, 6) for v in values]),
                                                allow_nan=False) + '\n')
                    batch.clear()

                for item in scored_items(manifest, suite):
                    batch.append(item)
                    if len(batch) == manifest['batch_size']:
                        flush()
                if batch:
                    flush()
                print(f'{spec["label"]}: scored {suite} at {time.monotonic() - started:.0f} s', flush=True)
    partial.rename(output / 'states.jsonl.gz')
    (output / 'PASSED').touch()


# ---------------------------------------------------------------- analysis

def legal_probabilities(item):
    top = max(item['logits'][ACTIONS.index(c)] for c in item['menu'])
    weights = {c: exp(item['logits'][ACTIONS.index(c)] - top) for c in item['menu']}
    total = fsum(weights.values())
    return {c: w / total for c, w in weights.items()}


def full_probabilities(item):
    top = max(item['logits'])
    weights = [exp(x - top) for x in item['logits']]
    total = fsum(weights)
    return [w / total for w in weights]


def analyse(rows, draws=BOOTSTRAP_DRAWS):
    """lambda at the class and edge levels, and correct-destination probability by order."""
    import numpy as np

    states = defaultdict(dict)
    for row in rows:
        states[json.dumps(row['key'])][row['order']] = row
    layouts = sorted({row['layout'] for row in rows})
    where = {layout: i for i, layout in enumerate(layouts)}
    sums = {level: np.zeros((len(layouts), 2)) for level in ('class', 'edge')}
    correct = defaultdict(lambda: defaultdict(list))
    informative = defaultdict(int)
    for orders in states.values():
        base = orders['original']
        p0 = legal_probabilities(base)
        edge_letter0 = {edge[0]: code for code, edge in base['menu'].items()}
        destination = {edge[0]: edge[2] for edge in base['menu'].values()}
        classes = sorted(set(destination.values()))
        a_edge = {e: p0[c] for e, c in edge_letter0.items()}
        a_class = {k: fsum(a_edge[e] for e in a_edge if destination[e] == k) for k in classes}
        i = where[base['layout']]
        if base['correct'] is not None:
            correct['original']['observed'].append(a_class.get(base['correct'], 0.))
        for order, row in orders.items():
            if order == 'original':
                continue
            assert {edge[0] for edge in row['menu'].values()} == set(a_edge)
            p = legal_probabilities(row)
            letter = {edge[0]: code for code, edge in row['menu'].items()}
            y_edge = {e: p[letter[e]] for e in a_edge}
            b_edge = {e: p0[letter[e]] for e in a_edge}
            for e in a_edge:
                if abs(a_edge[e] - b_edge[e]) > 1e-12:
                    sums['edge'][i] += ((y_edge[e] - b_edge[e]) * (a_edge[e] - b_edge[e]), (a_edge[e] - b_edge[e]) ** 2)
            if len(classes) >= 2:
                for k in classes:
                    y = fsum(y_edge[e] for e in a_edge if destination[e] == k)
                    b = fsum(b_edge[e] for e in a_edge if destination[e] == k)
                    if abs(a_class[k] - b) > 1e-12:
                        sums['class'][i] += ((y - b) * (a_class[k] - b), (a_class[k] - b) ** 2)
                        informative[order] += 1
            if row['correct'] is not None:
                k = row['correct']
                correct[order]['observed'].append(fsum(y_edge[e] for e in a_edge if destination[e] == k))
                correct[order]['letter_only'].append(fsum(b_edge[e] for e in a_edge if destination[e] == k))
                correct[order]['content_only'].append(a_class[k])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    index = rng.integers(0, len(layouts), (draws, len(layouts)))
    weights = np.stack([np.bincount(r, minlength=len(layouts)) for r in index]).astype(float)
    result = dict(layouts=len(layouts), states=len(states), informative_class_terms=dict(informative), **{'lambda': {}})
    for level, table in sums.items():
        num, den = table.sum(0)
        boot = (weights @ table[:, 0]) / (weights @ table[:, 1])
        result['lambda'][level] = dict(estimate=float(num / den) if den else None,
                                       interval_95=np.quantile(boot, [.025, .975]).tolist() if den else None)
    result['correct_destination_given_legal'] = {
        order: {name: fmean(values) for name, values in parts.items()} for order, parts in correct.items()}
    return result


def report(manifest_path, root, tex):
    manifest = json.loads(manifest_path.read_text())
    archived = archived_logits()
    summary = dict(manifest_sha256=digest(manifest_path), policies={})
    for spec in manifest['policies']:
        directory = root / spec['label']
        if not (directory / 'PASSED').is_file():
            raise ValueError(f'Incomplete policy: {spec["label"]}')
        with gzip.open(directory / 'states.jsonl.gz', 'rt') as handle:
            rows = [json.loads(line) for line in handle]
        entry = dict(archive_agreement=agreement(rows, archived, spec), suites={})
        for suite in spec['suites']:
            selected = [r for r in rows if r['suite'] == suite]
            entry['suites'][suite] = dict(all=analyse(selected))
            for phase in sorted({r['phase'] for r in selected}):
                entry['suites'][suite][phase] = analyse([r for r in selected if r['phase'] == phase])
            returned = [r for r in selected if r['phase'] == 'returned_fork' and r['order'] == 'original']
            if returned:
                entry['suites'][suite]['stop_at_returned_fork'] = fmean(full_probabilities(r)[-1] for r in returned)
        summary['policies'][spec['label']] = entry
        print(spec['label'], {s: v['all']['lambda']['class']['estimate'] for s, v in entry['suites'].items()},
              flush=True)
    write_json(root / 'summary.json', summary)
    if tex is not None:
        tex.write_text('\n'.join(table(summary, manifest)) + '\n')


def archived_logits():
    """Original-order logits saved by the seven-action audit and the nested evaluation."""
    out = {}
    for cohort in COHORTS:
        with open(f'runs/direction-audit/results/{cohort}/per_graph.jsonl') as handle:
            for line in handle:
                row = json.loads(line)
                for prefix, node in row['nodes'].items():
                    if prefix:
                        out['audit', f'{cohort}_{row["policy"]}', json.dumps(
                            [row['seed'], row['goal_variant'], row['approach_variant'], prefix])] = node['logits']
    nested = json.loads(Path('runs/nested-search/manifest.json').read_text())
    for label in nested['labels']:
        with open(f'runs/nested-search/results/{label}/per_graph.jsonl') as handle:
            for line in handle:
                row = json.loads(line)
                for history in HISTORIES:
                    for route, logits in zip(RETURN_EDGES, row['fork_logits'][history], strict=True):
                        out['nested', f'retrace_{label}', json.dumps([row['seed'], history, list(route)])] = logits
    return out


def agreement(rows, archived, spec):
    """Rescored original-order probabilities against the archived scores of the same states."""
    import numpy as np

    errors, pairs = defaultdict(list), defaultdict(list)
    for row in rows:
        if row['order'] != 'original' or row['suite'] == 'post_goal':
            continue
        saved = dict(row, logits=archived[row['suite'], spec['label'], json.dumps(row['key'])])
        ours, theirs = full_probabilities(row), full_probabilities(saved)
        errors[row['suite']].append(max(abs(x - y) for x, y in zip(ours, theirs)))
        p, q = legal_probabilities(row), legal_probabilities(saved)
        pairs[row['suite']].extend((p[c], q[c]) for c in p)
    # Differences come from bfloat16 rounding of the logits, which depends on batch padding.
    return {suite: dict(states=len(values), max_absolute_probability_difference=max(values),
                        mean_absolute_probability_difference=fmean(values),
                        legal_probability_correlation=float(np.corrcoef(np.array(pairs[suite]).T)[0, 1]))
            for suite, values in errors.items()}


def table(summary, manifest):
    yield '% Generated by graph_permutation_eval.py report. Do not edit.'
    yield r'\newcommand{\PermutationTable}{%'
    yield r'\begin{table}[htbp]'
    yield r'\centering\small'
    yield (r"\caption{Menu-permutation test. Each state was rescored after reordering the graph's edge list, "
           r'which reassigns letters while keeping the graph and history fixed. $\lambda$ is the weight on the '
           r'original probability of each destination ($\lambda=1$: follows menu content) against the original '
           r'probability of the letters that name it after reordering ($\lambda=0$: follows letter position), '
           r'with a 95\% layout-bootstrap interval.}')
    yield r'\begin{tabular}{lrrrrr}'
    yield r'\toprule'
    yield (r'Policy & Audit after DEAD & Nested fork & \shortstack{Post-GOAL\\return} & '
           r'\shortstack{Forward\\interior} \\')
    yield r'\midrule'
    for spec in manifest['policies']:
        suites = summary['policies'][spec['label']]['suites']
        cells = [spec['label'].replace('_', ' ')]
        for suite, phase in (('audit', 'all'), ('nested', 'all'), ('post_goal', 'backward_interior'),
                             ('post_goal', 'forward_interior')):
            value = suites.get(suite, {}).get(phase)
            if value is None or value['lambda']['class']['estimate'] is None:
                cells.append('--')
                continue
            lam = value['lambda']['class']
            lo, hi = lam['interval_95']
            cells.append(f"{lam['estimate']:.2f} [{lo:.2f}, {hi:.2f}]")
        yield ' & '.join(cells) + r' \\'
    yield r'\bottomrule'
    yield r'\end{tabular}'
    yield r'\label{tab:permutation}'
    yield r'\end{table}}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    frozen = commands.add_parser('freeze')
    frozen.add_argument('--output', type=Path, default=Path('runs/permutation-test'))
    frozen.add_argument('--smoke', action='store_true')
    checked = commands.add_parser('check')
    checked.add_argument('--manifest', type=Path, required=True)
    scored = commands.add_parser('run')
    scored.add_argument('--manifest', type=Path, required=True)
    scored.add_argument('--index', type=int, required=True)
    scored.add_argument('--output', type=Path, required=True)
    reported = commands.add_parser('report')
    reported.add_argument('--manifest', type=Path, required=True)
    reported.add_argument('--root', type=Path, required=True)
    reported.add_argument('--tex', type=Path)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.output, args.smoke)
    elif args.command == 'check':
        check(args.manifest)
    elif args.command == 'run':
        run(args.manifest, args.index, args.output)
    else:
        report(args.manifest, args.root, args.tex)
