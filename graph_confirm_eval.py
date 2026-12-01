"""Score the frozen return endpoint and unforced search on paired graphs."""
from statistics import fmean

import torch

from graph_env import ACTIONS
from graph_followup import forced_trace, score_states
from graph_free_eval import trial_record
from graph_stop import decompose, exact_outcomes, return_tree, score_trees
from graph_train import rollout, task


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
def evaluate(policy, manifest, baseline=None):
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
