"""Evaluate unforced goal search for the matched core grid."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from graph_train import Policy, rollout, task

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


def evaluate(policy, suite):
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


def summarize(rows):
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
def run(args):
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
                data = list(evaluate(policy, suite))
                rows[label][str(suite['depth'])] = data
                for row in data:
                    handle.write(json.dumps(dict(policy=label, **row))+'\n')
                handle.flush()
                print(f"{label} depth {suite['depth']}: {sum(e['success'] for r in data for e in r['rollouts'])} successes",
                      flush=True)
            del policy
    (args.output/'summary.json').write_text(json.dumps(summarize(rows),indent=2,allow_nan=False)+'\n')
    (args.output/'PASSED').touch()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',choices=RECIPES)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
