"""Train independent per-state logits under standard and masked group updates."""
import argparse
from collections import Counter, defaultdict
import json
from math import exp, fsum, log
from pathlib import Path
from random import Random
from statistics import fmean

from graph_env import ACTIONS, STOP, advantages
from graph_stop import exact_outcomes, return_tree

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


def evaluate(table, dead_end, suite):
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


def train(table, task, seed, graph_seeds, masked):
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


def run(args):
    from graph_train import dead_end, task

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
            initial = {name:evaluate(Table(),dead_end,suite) for name,suite in suites.items()}
            summary[seed] = {}
            for mode in ('standard','masked'):
                table = Table()
                rows = train(table,task,seed,training_seeds,mode=='masked')
                touched = sum(state[-1] for state in table.logits)
                observed = {}
                for name,suite in suites.items():
                    after = evaluate(table,dead_end,suite)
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
