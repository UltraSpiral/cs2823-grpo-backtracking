"""Prepare graph SFT initializations and check pilot readiness."""
import argparse
import json
from pathlib import Path

import torch

from graph_env import ACTIONS, STOP, advantages
from graph_followup import evaluate_suite, outcome_totals
from graph_train import FORMAT_LR, Policy, fit_format, group_metrics, rollout, save, target_trace, task

CALIBRATION_START = 5_100_000
SCOUT_START = 5_300_000
FREE_CALIBRATION_START = 5_120_000


def shortest_path_examples(policy, seed):
    episode = task(seed)
    goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
    examples = target_trace(policy, episode, goal_path[1:])
    assert episode.success and episode.done
    assert all(move['direction'] == 'forward' for move in episode.trace)
    return examples


def retracing_examples(policy, seed, forward_weight=1, stop_example=None, *, return_kinds=False):
    episode = task(seed, stop_at_goal=False)
    goal_path, = [path for path in episode.graph.paths if path[-1] == episode.goal]
    forward = target_trace(policy, episode, goal_path[1:])
    assert episode.node == episode.goal and episode.success and not episode.backward
    backward = target_trace(policy, episode, goal_path[-2:0:-1])
    assert episode.node == episode.graph.fork and episode.backward
    assert all(move['direction'] == 'forward' for move in episode.trace[:len(forward)])
    assert all(move['direction'] == 'backward' for move in episode.trace[len(forward):])
    examples = [(prompt, action, 'forward') for prompt, action in forward * forward_weight]
    examples += [(prompt, action, 'backward') for prompt, action in backward]
    examples.append((policy.prompt(episode), ACTIONS.index(STOP), 'stop'))
    if stop_example is not None:
        dead = task(seed)
        dead_path, = [path for path in dead.graph.paths if path[-1] != dead.goal]
        targets = dead_path[1:] if stop_example == 'dead' else dead_path[1:-1]
        examples += [(prompt, action, 'forward') for prompt, action in target_trace(policy, dead, targets)]
        assert dead.node == targets[-1] and not dead.success and not dead.backward
        examples.append((policy.prompt(dead), ACTIONS.index(STOP), 'stop'))
    return examples if return_kinds else [(prompt, action) for prompt, action, _ in examples]


@torch.inference_mode()
def forced_suite(policy, depth, budget, seed):
    suite = dict(depth=depth, budget=budget, seeds=list(range(seed, seed + 32)),
                 replicates=8, sampling_seed=73_000 + depth)
    records = list(evaluate_suite(policy, suite, graph_batch=8))
    return outcome_totals(records)


@torch.inference_mode()
def scout(policy, seed, groups, rollouts, temperature=1.0):
    torch.manual_seed(seed)
    rows = []
    for group in range(groups):
        graph_seed = SCOUT_START + group
        episodes = [task(graph_seed) for _ in range(rollouts)]
        rollout(policy, episodes, temperature=temperature)
        retained, _, status = advantages(episodes, masked=True)
        metrics = group_metrics(episodes, retained, status)
        rows.append(dict(graph_seed=graph_seed, **metrics,
                         retained_success=sum(episodes[i].success for i in retained),
                         initial_branch_backtracks=sum(
                             any(move['direction'] == 'backward'
                                 for move in episode.trace[:episode.graph.depth + 1])
                             for episode in episodes)))
    return rows


@torch.inference_mode()
def free_calibration(policy):
    generator = torch.Generator().manual_seed(74_000)
    successes = attempts = invalid = 0
    seeds = range(FREE_CALIBRATION_START, FREE_CALIBRATION_START + 128)
    for start in range(0, len(seeds), 8):
        episodes = [task(seed) for seed in seeds[start:start + 8] for _ in range(4)]
        draws = torch.rand((len(episodes), 14), generator=generator).to(policy.codes.device)
        rollout(policy, episodes, uniforms=draws)
        for episode in episodes:
            record = episode.record()
            successes += record['success']
            attempts += len(record['actions'])
            invalid += record['invalid_attempts']
    return dict(free_success=successes / (4 * len(seeds)), successes=successes,
                rollouts=4 * len(seeds), free_valid_action_rate=1 - invalid / attempts)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    demonstrations = 'shortest_path_only' if args.shortest_path else 'post_goal_only'
    config = vars(args) | dict(format_lr=FORMAT_LR, batch_size=4, demonstrations=demonstrations,
                               sft_seed_start=1_000_000 + 100 * args.seed,
                               calibration_seed_start=CALIBRATION_START,
                               scout_seed_start=SCOUT_START,
                               free_calibration_seed_start=FREE_CALIBRATION_START)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str) + '\n')

    def log(event, data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        print(line, flush=True)

    policy = Policy(args.checkpoint)
    log('before_sft', free_calibration(policy))

    def examples(model, seed):
        if args.shortest_path:
            return shortest_path_examples(model, seed)
        stop_example = None
        if (seed - config['sft_seed_start']) % args.stop_stride == 0:
            stop_example = 'dead' if args.dead_end_stops else 'early' if args.early_stops else None
        return retracing_examples(model, seed, args.forward_weight, stop_example)

    def check_readiness(step):
        if step != args.steps and step not in args.check_at:
            return False
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            after = free_calibration(policy)
            log('after_sft', dict(step=step, **after))
            counts = {str(depth): forced_suite(policy, depth, budget, CALIBRATION_START + offset)
                      for depth, budget, offset in ((3, 14, 0), (6, 20, 1000))}
            log('forced_return', dict(step=step, depths=counts))
        competence = dict(valid_actions=after['free_valid_action_rate'] >= .85,
                      free_success=after['free_success'] >= .25,
                      return_room=any(.05 <= row['returned'] / sum(row.values()) <= .95
                                      for row in counts.values()))
        for temperature in args.scout_temperatures:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                groups = scout(policy, args.seed, args.scout_groups, args.rollouts, temperature)
            for group in groups:
                log('masked_scout', dict(step=step, temperature=temperature, **group))
            active = [group for group in groups if group['status'] == 'active']
            signal = (len(active) >= 2 and sum(group['contributing'] for group in active) >= 12
                      and any(group['retained_success'] for group in active))
            log('checks', dict(step=step, temperature=temperature, **competence, masked_signal=signal))
            if all(competence.values()) and signal:
                save(policy, args.output / 'starting_policy')
                (args.output / 'selected.json').write_text(json.dumps(
                    dict(step=step, temperature=temperature), indent=2) + '\n')
                (args.output / 'PASSED').touch()
                return True
        return False

    fit_format(policy, args.seed, args.steps, 4, make_examples=examples, graph_count=args.sft_graphs,
               stop_after_step=check_readiness)
    if not (args.output / 'PASSED').exists():
        raise RuntimeError('Graph SFT readiness checks failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--base-revision', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=320)
    parser.add_argument('--check-at', type=int, nargs='*', default=[])
    parser.add_argument('--sft-graphs', type=int, default=48)
    parser.add_argument('--shortest-path', action='store_true')
    parser.add_argument('--forward-weight', type=int, default=1)
    stop_group = parser.add_mutually_exclusive_group()
    stop_group.add_argument('--dead-end-stops', action='store_true')
    stop_group.add_argument('--early-stops', action='store_true')
    parser.add_argument('--stop-stride', type=int, default=1)
    parser.add_argument('--scout-groups', type=int, default=8)
    parser.add_argument('--rollouts', type=int, default=12)
    parser.add_argument('--scout-temperatures', type=float, nargs='+', default=[1.0])
    args = parser.parse_args()
    if args.shortest_path and (args.dead_end_stops or args.early_stops or args.forward_weight != 1):
        parser.error('Shortest-path SFT uses only successful forward traces')
    if min(args.steps, args.sft_graphs, args.forward_weight, args.stop_stride) < 1:
        parser.error('steps, sft-graphs, forward-weight, and stop-stride must be positive')
    if min(args.scout_groups, args.rollouts) < 2:
        parser.error('at least two scout groups and two rollouts per group are required')
    if any(not 0 < step < args.steps for step in args.check_at):
        parser.error('--check-at steps must be positive and less than --steps')
    if any(not 0 < temperature < float('inf') for temperature in args.scout_temperatures):
        parser.error('Scout temperatures must be positive and finite')
    run(args)
