"""GPU evaluation and follow-up experiments: forced-return and free-search scoring, the frozen-
endpoint scorer and optimizer-step probe used by the review experiments, gradient alignment,
and the tabular control.

python -m backtracking.followups {evaluate,free-search,alignment,tabular} ...
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from math import exp, fsum, log, sqrt
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch

from backtracking.env import ACTIONS, advantages, dead_end, STOP, task
from backtracking.policy import accumulate_update_gradients, Policy, rollout, score_actions, update
from backtracking.returns import decompose, exact_outcomes, return_tree, score_trees


CHECKPOINTS = {
    'starting': 'smoke-retry/starting_policy',
    'standard': 'standard/checkpoint',
    'masked': 'masked/checkpoint',
}


OUTCOMES = ('returned', 'stop', 'incorrect', 'budget')


SUITES = ((3, 14, 4_200_000), (6, 20, 4_300_000))


SAMPLING_SEED = 424_242


BOOTSTRAP_SEED = 424_243


BOOTSTRAP_DRAWS = 10_000


def forced_trace(seed, depth, budget):
    """Record canonical return prefixes and all correct codes at each state."""
    episode, targets = dead_end(seed, depth=depth, budget=budget)
    states = []
    for target in targets:
        options = episode.options()
        correct = tuple(code for code, (_, direction, destination) in options.items()
                        if direction == 'backward' and destination == target)
        canonical = episode.toward(target)
        assert len(correct) == 2 and canonical == correct[0]
        states.append((deepcopy(episode), target, correct))
        episode.step(canonical)
    assert episode.node == episode.graph.fork and not episode.done
    return states


def score_states(policy, traces):
    states = [state for trace in traces for state in trace]
    prompts = [policy.prompt(episode) for episode, _, _ in states]
    full_logp, alphabet_logp = score_actions(policy, prompts)
    rows = torch.arange(len(states), device=policy.codes.device)
    correct_indices = torch.tensor([[ACTIONS.index(code) for code in correct]
                                    for _, _, correct in states], device=rows.device)
    alphabet_correct = alphabet_logp.gather(1, correct_indices)
    pairs = alphabet_correct.exp().tolist()
    full_single = full_logp[rows, correct_indices[:, 0]].tolist()
    alphabet_single = alphabet_correct[:, 0].tolist()

    grouped = []
    for i, trace in enumerate(traces):
        results = []
        for step, (episode, target, correct) in enumerate(trace):
            index = i * len(trace) + step
            total = sum(pairs[index])
            assert 0 < total <= 1.000001 and math.isfinite(full_single[index])
            results.append(dict(
                backward_step=step + 1, node=episode.node, target=target,
                options=episode.options(), correct_codes=correct, canonical_code=correct[0],
                edge_alphabet_probs=dict(zip(correct, pairs[index])),
                total_correct_alphabet_prob=total,
                canonical_full_logp=full_single[index],
                canonical_alphabet_logp=alphabet_single[index],
            ))
        grouped.append(results)
    return grouped


def evaluate_suite(policy, suite, graph_batch):
    depth, budget = suite['depth'], suite['budget']
    replicates = suite['replicates']
    generator = torch.Generator().manual_seed(suite['sampling_seed'])
    all_uniforms = torch.rand((len(suite['seeds']), replicates, depth - 1),
                              generator=generator).to(policy.codes.device)
    for start in range(0, len(suite['seeds']), graph_batch):
        seeds = suite['seeds'][start:start + graph_batch]
        traces = [forced_trace(seed, depth, budget) for seed in seeds]
        scored = score_states(policy, traces)
        forced = [deepcopy(trace[1][0]) for trace in traces for _ in range(replicates)]
        uniforms = all_uniforms[start:start + len(seeds)].flatten(0, 1)
        _, outcomes = rollout(policy, forced, forced_return=True, uniforms=uniforms)
        for i, seed in enumerate(seeds):
            graph = traces[i][0][0].graph
            goal = traces[i][0][0].goal
            sampled = outcomes[i * replicates:(i + 1) * replicates]
            assert len(sampled) == replicates and set(sampled).issubset(OUTCOMES)
            yield dict(seed=seed, depth=depth, budget=budget, start=graph.start,
                       fork=graph.fork, goal=goal, edges=graph.edges,
                       approach=traces[i][0][0].trace, first=scored[i][0],
                       continuation=scored[i][1:], sampled_outcomes=sampled,
                       outcome_counts={key: sampled.count(key) for key in OUTCOMES})


def metrics(record):
    continuation = record['continuation']
    return dict(
        first_correct_prob=record['first']['total_correct_alphabet_prob'],
        continuation_correct_prob=fmean(x['total_correct_alphabet_prob'] for x in continuation),
        continuation_single_prob=fmean(x['edge_alphabet_probs'][x['canonical_code']]
                                       for x in continuation),
        continuation_single_full_logp=fmean(x['canonical_full_logp'] for x in continuation),
        continuation_single_alphabet_logp=fmean(x['canonical_alphabet_logp'] for x in continuation),
        return_rate=record['outcome_counts']['returned'] / len(record['sampled_outcomes']),
    )


def outcome_totals(records):
    totals = Counter()
    for record in records:
        totals.update(record['outcome_counts'])
    return {key: totals[key] for key in OUTCOMES}


def followup_summarize(records_by_policy):
    summary = {}
    for depth, _, _ in SUITES:
        records = {label: [row for row in rows if row['depth'] == depth]
                   for label, rows in records_by_policy.items()}
        baseline = records['starting']
        n = len(baseline)
        rng = np.random.default_rng(BOOTSTRAP_SEED + depth)
        indices = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
        before = [metrics(row) for row in baseline]
        policies = {}
        for label, rows in records.items():
            assert len(rows) == n
            for start, current in zip(baseline, rows):
                for key in ('seed', 'depth', 'budget', 'start', 'fork', 'goal', 'edges', 'approach'):
                    assert start[key] == current[key]
                for left, right in zip([start['first']] + start['continuation'],
                                       [current['first']] + current['continuation'], strict=True):
                    for key in ('node', 'target', 'correct_codes', 'canonical_code', 'options'):
                        assert left[key] == right[key]
            after = [metrics(row) for row in rows]
            means = {key: fmean(row[key] for row in after) for key in before[0]}
            by_step = [dict(
                backward_step=i + 2,
                correct_prob=fmean(row['continuation'][i]['total_correct_alphabet_prob']
                                   for row in rows),
                single_full_logp=fmean(row['continuation'][i]['canonical_full_logp']
                                       for row in rows),
            ) for i in range(depth - 1)]
            result = dict(mean=means, outcome_counts=outcome_totals(rows), continuation_by_step=by_step)
            if label != 'starting':
                paired = {}
                for key in means:
                    deltas = np.array([after_row[key] - before_row[key]
                                       for before_row, after_row in zip(before, after, strict=True)])
                    ci = np.quantile(deltas[indices].mean(axis=1), [.025, .975])
                    paired[key] = dict(change=float(deltas.mean()), graph_bootstrap_95=ci.tolist())
                gained, lost = 0, 0
                for left, right in zip(baseline, rows, strict=True):
                    for old, new in zip(left['sampled_outcomes'], right['sampled_outcomes'], strict=True):
                        gained += old != 'returned' and new == 'returned'
                        lost += old == 'returned' and new != 'returned'
                assert gained - lost == (result['outcome_counts']['returned']
                                          - policies['starting']['outcome_counts']['returned'])
                result['paired_vs_starting'] = paired
                result['paired_sampled_returns'] = dict(gained=gained, lost=lost)
            policies[label] = result
        summary[str(depth)] = dict(graphs=n, rollouts_per_graph=len(baseline[0]['sampled_outcomes']),
                                   policies=policies)
    return summary


@torch.inference_mode()
def followup_run(args):
    torch.set_float32_matmul_precision('high')
    if args.policy:
        checkpoints = {'starting': args.starting_policy.resolve(strict=True), **{
            label: Path(path).resolve(strict=True) for label, path in args.policy}}
    else:
        checkpoints = {label: (args.pilot / suffix).resolve(strict=True)
                       for label, suffix in CHECKPOINTS.items()
                       if label != 'starting' or args.starting_policy is None}
        if args.starting_policy is not None:
            checkpoints = {'starting': args.starting_policy.resolve(strict=True), **checkpoints}
    for directory in checkpoints.values():
        for filename in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'):
            if not (directory / filename).is_file():
                raise FileNotFoundError(directory / filename)
    graphs, replicates, offset = (3, 4, 1000) if args.smoke else (128, 32, 0)
    offset += args.seed_offset
    suites = [
        dict(depth=depth, budget=budget, seeds=list(range(seed + offset, seed + offset + graphs)),
             replicates=replicates, sampling_seed=SAMPLING_SEED + depth + offset)
        for depth, budget, seed in SUITES
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(checkpoints=checkpoints, suites=suites, alphabet=ACTIONS,
                    graph_batch=args.graph_batch, bootstrap_seed=BOOTSTRAP_SEED,
                    bootstrap_draws=BOOTSTRAP_DRAWS, torch_version=torch.__version__,
                    gpu=torch.cuda.get_device_name(), slurm_job_id=args.slurm_job_id)
    (args.output / 'config.json').write_text(json.dumps(settings, default=str, indent=2) + '\n')
    records = {}
    reference = None
    with (args.output / 'per_graph.jsonl').open('w') as output:
        for label, checkpoint in checkpoints.items():
            print(f'Loading {label} policy from {checkpoint}', flush=True)
            policy = Policy(checkpoint)
            tokenizer = (policy.codes.tolist(), policy.tokenizer.chat_template)
            if reference is None:
                reference = tokenizer
            assert tokenizer == reference
            records[label] = []
            for suite in suites:
                for row in evaluate_suite(policy, suite, args.graph_batch):
                    records[label].append(row)
                    output.write(json.dumps(dict(policy=label, **row), allow_nan=False) + '\n')
                output.flush()
                print(f"Scored {label}, depth {suite['depth']}, {len(suite['seeds'])} graphs",
                      flush=True)
            del policy
    summary = followup_summarize(records)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary), flush=True)
    (args.output / 'PASSED').touch()


def _evaluate(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--policy', action='append', nargs=2, metavar=('LABEL', 'CHECKPOINT'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--starting-policy', type=Path)
    parser.add_argument('--seed-offset', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--graph-batch', type=int, default=8)
    args = parser.parse_args(argv)
    if args.graph_batch < 1:
        parser.error('--graph-batch must be positive')
    if args.policy:
        labels = [label for label, _ in args.policy]
        if args.pilot is not None or args.starting_policy is None:
            parser.error('--policy requires --starting-policy without --pilot')
        if len(set(labels)) != len(labels) or 'starting' in labels:
            parser.error('Policy labels must be unique and exclude the reserved label starting')
    elif args.pilot is None:
        parser.error('--pilot or --policy is required')
    args.slurm_job_id = os.environ.get('SLURM_JOB_ID')
    followup_run(args)


RECIPES = {'prompt': 'prompt', 'shortest': 'shortest', 'retrace': 'retrace-temp17'}


REPLICATES = 8


GRAPH_BATCH = 8


RNG_SEED = 981_100


def trial_record(episode):
    wrong_leaves = set(episode.graph.leaves) - {episode.goal}
    wrong_leaf = next((i for i, action in enumerate(episode.trace)
                       if action['target'] in wrong_leaves), None)
    retreat = None
    if wrong_leaf is not None:
        leaf = episode.trace[wrong_leaf]['target']
        retreat = next((i for i in range(wrong_leaf + 1, len(episode.trace))
                        if episode.trace[i]['source'] == leaf
                        and episode.trace[i]['direction'] == 'backward'), None)
    returned = retreat is not None and any(
        action['target'] == episode.graph.fork for action in episode.trace[retreat:])
    return dict(success=episode.success, backward=episode.backward, moves=episode.move_count,
                attempts=len(episode.trace), stopped=episode.trace[-1]['direction']=='stop',
                invalid=sum(action['direction']=='invalid' for action in episode.trace),
                wrong_leaf_attempt=None if wrong_leaf is None else wrong_leaf + 1,
                retreat_attempt=None if retreat is None else retreat + 1,
                returned_after_retreat=returned)


def load_config(recipe, seed):
    root = Path('runs') / f'qwen-base-{RECIPES[recipe]}-seed{seed}'
    return json.loads((root/'return-eval/config.json').read_text())


def free_evaluate(policy, suite):
    generator = torch.Generator().manual_seed(RNG_SEED + suite['depth'])
    seeds = suite['seeds']
    budget = suite['budget']
    for start in range(0, len(seeds), GRAPH_BATCH):
        batch = seeds[start:start + GRAPH_BATCH]
        episodes = [task(seed, depth=suite['depth'], budget=budget) for seed in batch
                    for _ in range(REPLICATES)]
        uniforms = torch.rand((len(episodes), budget), generator=generator).to(policy.codes.device)
        rollout(policy, episodes, uniforms=uniforms)
        for index, seed in enumerate(batch):
            entries = episodes[index * REPLICATES:(index + 1) * REPLICATES]
            records = [trial_record(episode) for episode in entries]
            assert all(record['attempts']<=budget for record in records)
            yield dict(graph_seed=seed, depth=suite['depth'], budget=budget, rollouts=records)


def free_summarize(rows):
    result = {}
    for depth in ('3', '6'):
        baseline = rows['starting'][depth]
        n = len(baseline)
        resamples = np.random.default_rng(981_300+int(depth)).integers(0,n,size=(10_000,n))
        result[depth] = {}
        for label, suite in rows.items():
            selected = suite[depth]
            assert [r['graph_seed'] for r in selected]==[r['graph_seed'] for r in baseline]
            trials = [e for row in selected for e in row['rollouts']]
            successes = [e for e in trials if e['success']]
            report = dict(attempts=len(trials), successes=len(successes),
                          success_rate=len(successes)/len(trials),
                          backtracking_rate=fmean(e['backward'] for e in trials),
                          success_without_backtracking=sum(not e['backward'] for e in successes),
                          valid_action_rate=1-sum(e['invalid'] for e in trials)/sum(e['attempts'] for e in trials),
                          mean_moves_given_success=fmean(e['moves'] for e in successes) if successes else None,
                          mean_attempts_given_success=fmean(e['attempts'] for e in successes) if successes else None,
                          mean_moves_all_episodes=fmean(e['moves'] for e in trials),
                          stops=sum(e['stopped'] for e in trials),
                          budget_failures=sum(not e['stopped'] and not e['success'] for e in trials))
            if label!='starting':
                effects = {}
                for key in ('success', 'backward'):
                    delta = np.array([fmean(e[key] for e in after['rollouts']) -
                                      fmean(e[key] for e in before['rollouts'])
                                      for before, after in zip(baseline,selected,strict=True)])
                    effects[key] = dict(change=float(delta.mean()),
                                        graph_bootstrap_95=np.quantile(
                                            delta[resamples].mean(axis=1),[.025,.975]).tolist())
                report['paired_vs_starting'] = effects
            result[depth][label] = report
    return result


@torch.inference_mode()
def free_run(args):
    torch.set_float32_matmul_precision('high')
    configs = {seed:load_config(args.recipe, seed) for seed in (42,43,44)}
    suites = configs[42]['suites']
    starting = Path(configs[42]['checkpoints']['starting']).resolve(strict=True)
    checkpoints = {'starting':str(starting)}
    for seed,config in configs.items():
        assert config['suites']==suites
        assert Path(config['checkpoints']['starting']).resolve(strict=True)==starting
        for mode in ('standard','masked'):
            checkpoints[f'{mode}_{seed}'] = str(Path(config['checkpoints'][mode]).resolve(strict=True))
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(recipe=args.recipe, checkpoints=checkpoints, suites=suites,
                    rollout_replicates=REPLICATES, temperature=1.0, rng_seed=RNG_SEED)
    (args.output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    rows = {}
    with (args.output/'per_graph.jsonl').open('w') as handle:
        for label, path in checkpoints.items():
            print(f'Loading {label} from {path}',flush=True)
            policy = Policy(path)
            rows[label] = {}
            for suite in suites:
                data = list(free_evaluate(policy, suite))
                rows[label][str(suite['depth'])] = data
                for row in data:
                    handle.write(json.dumps(dict(policy=label, **row))+'\n')
                handle.flush()
                print(f"{label} depth {suite['depth']}: {sum(e['success'] for r in data for e in r['rollouts'])} successes",
                      flush=True)
            del policy
    (args.output/'summary.json').write_text(json.dumps(free_summarize(rows),indent=2,allow_nan=False)+'\n')
    (args.output/'PASSED').touch()


def _free_search(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',choices=RECIPES)
    parser.add_argument('--output',type=Path,required=True)
    free_run(parser.parse_args(argv))


SEEDS = (42, 43, 44)


TARGETS = ('two_edge_log_mass', 'two_edge_log_mass_given_no_stop')


ALIGNMENT_GRAPHS = 16


def target_gradients(policy, params, suite):
    contexts = []
    for seed in suite['seeds'][:ALIGNMENT_GRAPHS]:
        for state, _, correct in forced_trace(seed, suite['depth'], suite['budget'])[1:]:
            contexts.append((policy.prompt(state), [ACTIONS.index(code) for code in correct]))
    accumulated = {}
    for target in TARGETS:
        components = [torch.zeros_like(p) for p in params]
        for start in range(0, len(contexts), 4):
            prompts, targets = zip(*contexts[start:start+4])
            logits = policy.logits(prompts)
            columns = torch.tensor(targets,device=logits.device)
            numerator = logits.gather(1,columns).logsumexp(dim=-1)
            denominator = logits if target==TARGETS[0] else logits[:,:ACTIONS.index(STOP)]
            score = (numerator - denominator.logsumexp(dim=-1)).sum()/len(contexts)
            grads = torch.autograd.grad(score,params)
            for total, grad in zip(components,grads,strict=True):
                total.add_(grad)
        accumulated[target] = components
    return accumulated


def vector_dot(left, right):
    return torch.stack([torch.dot(a.reshape(-1),b.reshape(-1)) for a,b in zip(left,right,strict=True)]).sum()


def rollout_gradient(policy, params, record, temperature):
    episode=task(record['seed'])
    assert episode.goal==record['goal'] and not record['backward']
    prompts, actions=[],[]
    for entry in record['actions']:
        prompts.append(policy.prompt(episode))
        actions.append(ACTIONS.index(entry['action']))
        episode.step(entry['action'])
    assert episode.done and episode.trace==record['actions']
    logits=policy.logits(prompts)/temperature
    indices=torch.tensor(actions,device=logits.device)
    logp=logits.log_softmax(dim=-1).gather(1,indices[:,None]).mean()
    return torch.autograd.grad(logp,params)


def inspect_group(policy, group, suite, temperature):
    params=tuple(p for p in policy.model.parameters() if p.requires_grad)
    references=target_gradients(policy,params,suite)
    norms={key:torch.sqrt(vector_dot(g,g)) for key,g in references.items()}
    rows=[]
    for i,advantage in zip(group['retained'],group['advantages'],strict=True):
        record=group['episodes'][i]
        gradient=rollout_gradient(policy,params,record,temperature)
        norm=torch.sqrt(vector_dot(gradient,gradient))
        projections={}
        for name, reference in references.items():
            dot=vector_dot(gradient,reference)
            projections[name]=dict(raw_dot=dot.item(),
                                   cosine=(dot/(norm*norms[name])).item(),
                                   weighted_dot=(dot * advantage/len(group['retained'])).item())
        rows.append(dict(trajectory=i,success=record['success'],reward=record['reward'],
                         moves=len([a for a in record['actions'] if a['direction']=='forward']),
                         advantage=advantage,projections=projections))
    return rows


def alignment_run(args):
    torch.set_float32_matmul_precision('high')
    args.output.mkdir(parents=True,exist_ok=False)
    report={}
    for seed in SEEDS:
        root=Path('runs')/f'qwen-base-retrace-temp17-seed{seed}'
        config=json.loads((root/'return-eval/config.json').read_text())
        train=json.loads((root/'masked/config.json').read_text())
        suite=next(s for s in config['suites'] if s['depth']==3)
        with (root/'masked/metrics.jsonl').open() as handle:
            groups=[r for line in handle if (r:=json.loads(line))['event']=='trajectories'
                    and r['advantages']]
        assert groups
        report[seed]={}
        for phase,group,source in (('before_first_update',groups[0],'starting'),
                                   ('after_last_update',groups[-1],'masked')):
            policy=Policy(config['checkpoints'][source])
            rows=inspect_group(policy,group,suite,train['temperature'])
            summary={}
            for target in TARGETS:
                summary[target]={}
                for label, success in (('success',True),('failure',False)):
                    values=[r['projections'][target]['weighted_dot'] for r in rows if r['success']==success]
                    summary[target][label]=dict(trajectories=len(values),positive=sum(x>0 for x in values),
                                                negative=sum(x<0 for x in values),sum_weighted_dot=sum(values))
            entry=dict(checkpoint=config['checkpoints'][source],group=group['group'],
                       training_graph=group['episodes'][0]['seed'],temperature=train['temperature'],
                       target_graphs=suite['seeds'][:ALIGNMENT_GRAPHS],trajectory_projections=rows, summary=summary)
            report[seed][phase]=entry
            print(seed,phase,group['group'],json.dumps(summary),flush=True)
            del policy
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (args.output/'PASSED').touch()


def _alignment(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    alignment_run(parser.parse_args(argv))


GROUPS = 12


ROLLOUTS = 48


TEMPERATURE = 1.7


LEARNING_RATE = .1


class Table:
    def __init__(self):
        self.logits = {}

    @staticmethod
    def state(episode):
        return episode.graph.seed, episode.observation(), episode.backward

    def probabilities(self, episode, temperature=1.):
        state = self.state(episode)
        if state in self.logits:
            logits = self.logits[state]
        else:
            options = episode.options()
            weight = {'forward': 5., 'backward': 1.}
            logits = [log(weight[options[code][1]] if code in options else .8 if code == STOP else .05)
                      for code in ACTIONS]
        unnormalized = [exp((value - max(logits))/temperature) for value in logits]
        total = fsum(unnormalized)
        return state, logits, [value/total for value in unnormalized]

    def rollout(self, episode, rng):
        trace = []
        while not episode.done:
            state, logits, probabilities = self.probabilities(episode, TEMPERATURE)
            action, = rng.choices(range(len(ACTIONS)), weights=probabilities)
            trace.append((state, logits, probabilities, action))
            episode.step(ACTIONS[action])
        return trace

    def update(self, traces, retained, weights, masked):
        gradients = defaultdict(lambda: [0.] * len(ACTIONS))
        initial = {}
        for i, weight in zip(retained, weights, strict=True):
            trace = traces[i]
            scale = weight / (len(trace) * len(retained) * TEMPERATURE)
            for state, logits, probabilities, action in trace:
                if masked:
                    assert not state[-1]
                initial[state] = logits
                for j, probability in enumerate(probabilities):
                    gradients[state][j] += scale * (int(j == action) - probability)
        for state, gradient in gradients.items():
            self.logits[state] = [x + LEARNING_RATE * g for x,g in zip(initial[state],gradient)]


def tabular_evaluate(table, dead_end, suite):
    rows = []
    for seed in suite['seeds']:
        episode, targets = dead_end(seed, depth=suite['depth'], budget=suite['budget'])
        _, _, initial = table.probabilities(episode)
        first_moves = [code for code, (_, direction, dest) in episode.options().items()
                       if direction == 'backward' and dest == targets[0]]
        episode.step(episode.toward(targets[0]))
        scores = {}
        for prefix, current, correct in return_tree(episode, targets[1:]):
            _, _, probs = table.probabilities(current)
            p_stop = probs[ACTIONS.index(STOP)]
            non_stop = fsum(probs[:-1])
            scores[prefix] = (p_stop, non_stop,
                              {code: probs[ACTIONS.index(code)]/non_stop for code in correct})
        correct_mass = fmean(fmean(non_stop * fsum(choices.values())
                                  for prefix, (_, non_stop, choices) in scores.items() if len(prefix) == step)
                             for step in range(suite['depth'] - 1))
        rows.append(dict(graph_seed=seed, first_correct=fsum(initial[ACTIONS.index(c)] for c in first_moves),
                         continuation_correct=correct_mass,
                         **exact_outcomes(scores, scores, suite['depth'] - 1)))
    return rows


def tabular_train(table, task, seed, graph_seeds, masked):
    rng = Random(seed)
    rows = []
    for graph_seed in graph_seeds:
        episodes = [task(graph_seed) for _ in range(ROLLOUTS)]
        traces = [table.rollout(episode, rng) for episode in episodes]
        retained, weights, status = advantages(episodes, masked)
        if status == 'active':
            table.update(traces, retained, weights, masked)
        rows.append(dict(graph_seed=graph_seed, status=status, retained=len(retained),
                         contributing=len(retained) if status == 'active' else 0,
                         successes=sum(episode.success for episode in episodes)))
    return rows


def tabular_run(args):
    from backtracking.env import dead_end, task

    config = json.loads((args.evaluation/'config.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(groups=GROUPS, rollouts_per_group=ROLLOUTS, learning_rate=LEARNING_RATE,
                    temperature=TEMPERATURE, state='graph seed, observation, has backtracked',
                    objective='one group-relative policy gradient update per active group',
                    initial_action_weights=dict(forward=5, backward=1, stop=.8, invalid=.05),
                    held_out_suites=config['suites'])
    (args.output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    summary = {}
    with (args.output/'per_graph.jsonl').open('w') as output:
        for seed in (42,43,44):
            training_seeds = list(range(seed*1000,seed*1000+GROUPS))
            suites = {'training_depth_3':dict(depth=3,budget=14,seeds=training_seeds)}
            suites.update({f"held_out_depth_{s['depth']}":s for s in config['suites']})
            initial = {name:tabular_evaluate(Table(),dead_end,suite) for name,suite in suites.items()}
            summary[seed] = {}
            for mode in ('standard','masked'):
                table = Table()
                rows = tabular_train(table,task,seed,training_seeds,mode=='masked')
                touched = sum(state[-1] for state in table.logits)
                observed = {}
                for name,suite in suites.items():
                    after = tabular_evaluate(table,dead_end,suite)
                    before = initial[name]
                    for old,new in zip(before,after,strict=True):
                        assert old['graph_seed']==new['graph_seed']
                        output.write(json.dumps(dict(seed=seed,mode=mode,suite=name,before=old,after=new))+'\n')
                        if name.startswith('held_out'):
                            assert old==new
                        if mode=='masked':
                            assert all(old[k]==new[k] for k in ('continuation_correct','returned','stop','incorrect'))
                    observed[name] = {k:fmean(new[k]-old[k] for old,new in zip(before,after,strict=True))
                                      for k in ('first_correct','continuation_correct','returned')}
                status = Counter(row['status'] for row in rows)
                if mode=='masked':
                    assert touched==0 and status['active']>0
                else:
                    assert touched>0 and observed['training_depth_3']['continuation_correct']!=0
                summary[seed][mode] = dict(groups=rows, group_counts=status, learned_post_turn_states=touched,
                                           contributing=sum(r['contributing'] for r in rows), changes=observed)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('Verified exact post-turn invariance with masking, and changes under standard updates on training graphs.')
    (args.output/'PASSED').touch()


def _tabular(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    tabular_run(parser.parse_args(argv))


def after_first_edge(nodes, code):
    return {prefix[1:]: entry for prefix, entry in nodes.items() if prefix.startswith(code)}


def score_graph(suite, trace, local, nodes, baseline):
    steps = suite['depth'] - 1
    branches = {}
    for index, code in enumerate(trace[0][2]):
        current = after_first_edge(nodes, code)
        if baseline is None:
            result = dict(actual=exact_outcomes(current, current, steps))
        else:
            reference = after_first_edge(baseline, code)
            result = decompose(reference, current, steps)
        branches['canonical' if index == 0 else 'alternate'] = result
    continuation = local[1:]
    return dict(first_correct=local[0]['total_correct_alphabet_prob'],
                two_edge=fmean(row['total_correct_alphabet_prob'] for row in continuation),
                single_edge_full_logp=fmean(row['canonical_full_logp'] for row in continuation),
                **branches)


@torch.inference_mode()
def review_evaluate(policy, manifest, baseline=None):
    results, all_nodes = [], {}
    for suite in manifest['suites']:
        depth, budget = suite['depth'], suite['budget']
        replicates = suite['unforced_replicates']
        generator = torch.Generator().manual_seed(suite['unforced_sampling_seed'])
        draws = torch.rand((len(suite['seeds']), replicates, budget), generator=generator)
        graph_batch = manifest['eval_graph_batch']
        for start in range(0, len(suite['seeds']), graph_batch):
            seeds = suite['seeds'][start:start + graph_batch]
            traces = [forced_trace(seed, depth, budget) for seed in seeds]
            trees = [list(return_tree(trace[0][0], [target for _, target, _ in trace]))
                     for trace in traces]
            assert all(len(tree) == 2**depth - 1 for tree in trees)
            scored = score_trees(policy, trees, manifest['tree_batch_size'])
            local = score_states(policy, traces)
            free = [task(seed, depth=depth, budget=budget) for seed in seeds
                    for _ in range(replicates)]
            if free:
                uniforms = draws[start:start + len(seeds)].flatten(0, 1).to(policy.codes.device)
                rollout(policy, free, uniforms=uniforms)
            for index, (seed, trace, scores, nodes) in enumerate(zip(
                    seeds, traces, local, scored, strict=True)):
                all_nodes[seed] = nodes
                record = score_graph(suite, trace, scores, nodes,
                                     None if baseline is None else baseline[seed])
                trials = [trial_record(episode)
                          for episode in free[index * replicates:(index + 1) * replicates]]
                results.append(dict(seed=seed, depth=depth, budget=budget, free=trials, **record))
    return results, all_nodes


def exact_target(policy, traces):
    """Differentiable depth-3 exact return after the canonical forced first edge."""
    tree_states = []
    tree_edges = []
    for trace in traces:
        assert len(trace) == 3
        tree = list(return_tree(trace[1][0], [target for _, target, _ in trace[1:]]))
        assert len(tree) == 3
        tree_states.extend(episode for _, episode, _ in tree)
        tree_edges.extend([ACTIONS.index(code) for code in edges] for _, _, edges in tree)
    logits = policy.logits([policy.prompt(episode) for episode in tree_states])
    columns = torch.tensor(tree_edges, device=logits.device)
    probabilities = logits.double().softmax(-1).gather(1, columns)
    probabilities = probabilities.reshape(-1, 3, 2)
    return (probabilities[:, 0] * probabilities[:, 1:].sum(-1)).sum(-1)


def dot(left, right):
    return sum(torch.dot(a.flatten(), b.flatten()).item()
               for a, b in zip(left, right, strict=True))


def moment_summary(state):
    steps = {entry['step'].item() for entry in state.values()}
    assert len(steps) <= 1
    return dict(step=next(iter(steps), 0),
                first_moment_l2=sqrt(sum(
                    entry['exp_avg'].norm().square().item() for entry in state.values())),
                second_moment_l2=sqrt(sum(
                    entry['exp_avg_sq'].norm().square().item() for entry in state.values())))


def probe_step(policy, optimizer, episodes, actions, selected, weights, *, batch_size,
               temperature, normalizer, target_seeds):
    params = tuple(p for p in policy.model.parameters() if p.requires_grad)
    traces = [forced_trace(seed, 3, 14) for seed in target_seeds]
    optimizer.zero_grad(set_to_none=True)
    before_rate = 0.
    for i in range(0, len(traces), 2):
        target = exact_target(policy, traces[i:i + 2]).sum() / len(traces)
        before_rate += target.item()
        target.backward()
    reference = [p.grad.detach() for p in params]

    categories = {}
    for label, success in [('success', True), ('failure', False)]:
        terms = [(index, weight) for index, weight in zip(selected, weights, strict=True)
                 if episodes[index].success == success]
        optimizer.zero_grad(set_to_none=True)
        projection = 0.
        if terms:
            indices, category_weights = zip(*terms)
            accumulate_update_gradients(policy, actions, indices, category_weights,
                                        batch_size, temperature, normalizer)
            projection = -dot((p.grad.detach() for p in params), reference)
        categories[label] = dict(trajectories=len(terms), ascent_dot=projection)

    with torch.no_grad():
        before_params = [p.detach().clone() for p in params]
        before_state = deepcopy(optimizer.state_dict())['state']
    metrics = update(policy, optimizer, actions, selected, weights, batch_size,
                     temperature=temperature, normalizer=normalizer)
    with torch.no_grad():
        after_params = [p.detach().clone() for p in params]
        after_state = deepcopy(optimizer.state_dict())['state']
        displacement = [after - before for before, after in
                        zip(before_params, after_params, strict=True)]
        after_rate = sum(exact_target(policy, traces[i:i + 2]).sum().item()
                         for i in range(0, len(traces), 2)) / len(traces)
        probe = dict(before_exact=before_rate, after_exact=after_rate,
                     observed_change=after_rate-before_rate,
                     displacement_dot=dot(displacement, reference),
                     displacement_l2=sqrt(dot(displacement, displacement)),
                     return_gradient_l2=sqrt(dot(reference, reference)),
                     optimizer_before=moment_summary(before_state),
                     optimizer_after=moment_summary(after_state), raw_terms=categories)
    assert probe['optimizer_after']['step'] == probe['optimizer_before']['step'] + 1
    return metrics, probe


COMMANDS = {'evaluate': _evaluate, 'free-search': _free_search, 'alignment': _alignment, 'tabular': _tabular}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: python -m backtracking.followups {{{",".join(COMMANDS)}}} [options]')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
