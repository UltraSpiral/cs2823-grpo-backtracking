"""Core grid: graph-format SFT starts, the matched backward-target SFT ablation, the GRPO pilot,
and the prompt-only scout.

python -m backtracking.pilot {train,sft,sft-ablation,scout} ...
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

from backtracking.env import ACTIONS, advantages, select_update_terms, STOP, task
from backtracking.followups import evaluate_suite, outcome_totals
from backtracking.policy import (
    evaluate,
    fit_format,
    FORMAT_LR,
    group_metrics,
    Policy,
    rollout,
    save,
    target_trace,
    update)


def pilot_run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(
        vars(args) | dict(kl=0, action_alphabet=ACTIONS, move_cost=.01,
                          learning_rate=3e-6, format_learning_rate=FORMAT_LR),
        default=str, indent=2))

    def log(event, **data):
        line = json.dumps(dict(event=event, **data), allow_nan=False)
        with (args.output / 'metrics.jsonl').open('a') as handle:
            handle.write(line + '\n')
        if event != 'trajectories':
            print(line, flush=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    policy = Policy(args.checkpoint)
    held_out = list(range(args.held_out_start, args.held_out_start + 8))
    log('held_out', step=0, **evaluate(policy, held_out))
    if args.mode == 'smoke':
        calibration = list(range(2_100_000, 2_100_012))
        metrics = evaluate(policy, calibration)
        log('format_before', **metrics)
        if not competent(metrics):
            fit_format(policy, args.seed, args.sft_steps, args.batch_size)
            metrics = evaluate(policy, calibration)
        log('format_after', **metrics)
        if not competent(metrics):
            raise RuntimeError('Graph competence smoke gate failed')
        save(policy, args.output / 'starting_policy')
        log('prepared_held_out', **evaluate(policy, held_out))
        del policy
        for mode in ('standard', 'masked'):
            model = Policy(args.output / 'starting_policy')
            if not train(model, args, mode, log, held_out, smoke=True):
                raise RuntimeError(f'{mode} smoke produced no usable gradient')
            del model
        (args.output / 'PASSED').touch()
    else:
        train(policy, args, args.mode, log, held_out)


def competent(metrics):
    return (metrics['forced_return']['returned'] >= .5
            and metrics['free_success'] >= .25
            and metrics['free_valid_action_rate'] >= .85)


def train(policy, args, mode, log, held_out, smoke=False):
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=3e-6, fused=True)
    active = False
    counts = Counter()
    contributing = 0
    subset = mode.removeprefix('masked-') if mode.startswith('masked-') else None
    for group in range(args.groups):
        seed = (3_000_000 if smoke else 0) + args.seed * 1000 + group
        episodes = [task(seed) for _ in range(args.rollouts)]
        actions, _ = rollout(policy, episodes, temperature=args.temperature)
        retained, weights, status = advantages(episodes, mode != 'standard')
        metrics = group_metrics(episodes, retained, status)
        selected, selected_weights = retained, weights
        if subset is not None and status == 'active':
            selected, selected_weights = select_update_terms(episodes, retained, weights, subset)
            metrics['contributing'] = len(selected)
            if not selected:
                metrics['status'] = 'empty_subset'
        if status == 'active' and selected:
            metrics.update(update(policy, optimizer, actions, selected, selected_weights,
                                  args.batch_size, temperature=args.temperature,
                                  normalizer=len(retained)))
            active |= metrics['grad_norm'] > 0
        counts[metrics['status']] += 1
        contributing += metrics['contributing']
        log('group', mode=mode, group=group + 1, **metrics)
        selection = {} if subset is None else dict(selected_loss_terms=selected if weights else [])
        log('trajectories', mode=mode, group=group + 1, retained=retained, **selection,
            advantages=weights, episodes=[episode.record() for episode in episodes])
        if not smoke and ((group + 1) % 4 == 0 or group + 1 == args.groups):
            log('held_out', step=group + 1, **evaluate(policy, held_out))
    recorded_statuses = ('too_few', 'flat', 'active') if subset is None else (
        'too_few', 'flat', 'active', 'empty_subset')
    log('training_summary', mode=mode, contributing=contributing, **{
        f'{status}_rate': counts[status] / args.groups for status in recorded_statuses
    })
    if not smoke:
        save(policy, args.output / 'checkpoint', archive=args.checkpoint_output)
    return active


def _train(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'standard', 'masked', 'masked-success', 'masked-failure'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint-output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--groups', type=int, default=12)
    parser.add_argument('--rollouts', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--sft-steps', type=int, default=120)
    parser.add_argument('--held-out-start', type=int, default=2_000_000)
    parser.add_argument('--temperature', type=float, default=1.0)
    args = parser.parse_args(argv)
    if min(args.groups, args.batch_size, args.sft_steps) < 1 or args.rollouts < 2:
        parser.error('positive groups, batch size and SFT steps, and at least two rollouts required')
    if not 0 < args.temperature < float('inf'):
        parser.error('--temperature must be positive and finite')
    pilot_run(args)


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


def sft_run(args):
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


def _sft(argv):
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
    args = parser.parse_args(argv)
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
    sft_run(args)


SEED = 42


STEPS = 320


BATCH = 4


ABLATION_GRAPHS = 256


def fit_backward_targets(policy, seed, graph_seed_start, backward_loss):
    examples = [
        row for i in range(ABLATION_GRAPHS)
        for row in retracing_examples(policy, graph_seed_start+i, forward_weight=2,
                                      stop_example='early' if i % 8 == 0 else None,
                                      return_kinds=True)
    ]
    data_hash = hashlib.sha256(
        json.dumps(examples,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    optimizer = torch.optim.AdamW(policy.model.parameters(),lr=FORMAT_LR,fused=True)
    rng = Random(seed)
    sample_hash = hashlib.sha256()
    used = Counter()
    for step in range(1, STEPS+1):
        indices = rng.sample(range(len(examples)),BATCH)
        sample_hash.update(bytes(str(indices),encoding='ascii'))
        prompts, actions, kinds = zip(*(examples[index] for index in indices))
        used.update(kinds)
        optimizer.zero_grad(set_to_none=True)
        logits=policy.logits(prompts,full=True)
        losses=F.cross_entropy(logits,policy.codes[list(actions)],reduction='none')
        enabled=losses.new_tensor([backward_loss or kind!='backward' for kind in kinds])
        loss=(losses*enabled).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(policy.model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step % 80==0:
            print(f'SFT step {step}, loss {loss.item():.4f}, gradient norm {norm.item():.4f}',
                  flush=True)
    return dict(backward_loss=backward_loss, seed=seed, graph_seed_start=graph_seed_start,
                learning_rate=FORMAT_LR, sft_graphs=ABLATION_GRAPHS, steps=STEPS, batch_size=BATCH,
                data_sha256=data_hash, schedule_sha256=sample_hash.hexdigest(),
                sampled_target_slots=dict(used),
                supervised_target_slots={k:v if backward_loss or k!='backward' else 0
                                         for k,v in used.items()})


def ablation_train(args):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    args.output.mkdir(parents=True, exist_ok=False)
    policy = Policy(args.checkpoint)
    report = fit_backward_targets(policy, SEED, 1_000_000 + 100 * SEED, args.backward_loss)
    with torch.inference_mode():
        report.update(base=str(args.checkpoint.resolve()),
                      free_calibration=free_calibration(policy),
                      masked_scout=scout(policy, seed=SEED, groups=16, rollouts=48, temperature=1.7))
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    save(policy,args.output/'starting_policy',archive=args.archive)
    print(json.dumps({k:v for k,v in report.items() if k!='masked_scout'}),flush=True)
    (args.output/'PASSED').touch()


def _sft_ablation(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--backward-loss',action='store_true')
    ablation_train(parser.parse_args(argv))


@torch.inference_mode()
def scout_run(args):
    torch.set_float32_matmul_precision('high')
    policy = Policy(args.checkpoint)
    calibration = free_calibration(policy)
    counts = {depth: forced_suite(policy, depth, budget, CALIBRATION_START + offset)
              for depth, budget, offset in ((3, 14, 0), (6, 20, 1000))}
    groups = scout(policy, seed=42, groups=16, rollouts=48, temperature=1.7)
    active = [row for row in groups if row['status'] == 'active']
    contributing = sum(row['contributing'] for row in active)
    goal_groups = sum(row['retained_success'] > 0 for row in active)
    result = dict(checkpoint=str(args.checkpoint.resolve(strict=True)), temperature=1.7,
                  free_calibration=calibration, forced_returns=counts, groups=groups,
                  total_retained=sum(row['retained'] for row in groups),
                  active_groups=len(active), contributing=contributing,
                  active_groups_with_retained_success=goal_groups,
                  sufficient_masked_signal=len(active) >= 2 and contributing >= 12 and goal_groups > 0)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)
    (args.output/'PASSED').touch()


def _scout(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    scout_run(parser.parse_args(argv))


COMMANDS = {'train': _train, 'sft': _sft, 'sft-ablation': _sft_ablation, 'scout': _scout}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        sys.exit(f'usage: python -m backtracking.pilot {{{",".join(COMMANDS)}}} [options]')
    COMMANDS[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
