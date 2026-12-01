"""Run graph format SFT, a GPU smoke check, or a fresh GRPO pilot."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from graph_env import ACTIONS, STOP, Episode, Graph, advantages, select_update_terms

FORMAT_LR = 2e-5

SYSTEM = (
    'Find the hidden goal leaf. Choose exactly one letter from the current menu. '
    'Follow forward edges to a leaf. When you see DEAD, take backward edges '
    'to the fork and try the other branch. After DEAD, keep going backward '
    'until the fork even when the current node says OPEN. G means STOP.'
)


class Policy:
    def __init__(self, checkpoint):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        assert self.tokenizer.chat_template
        codes = [self.tokenizer.encode(code, add_special_tokens=False) for code in ACTIONS]
        assert all(len(code) == 1 for code in codes)
        self.codes = torch.tensor([code[0] for code in codes], device='cuda')
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, torch_dtype=torch.float32).cuda()
        self.model.eval()
        self.tokenizer.padding_side = 'left'

    def prompt(self, episode):
        messages = [dict(role='system', content=SYSTEM)]
        graph = episode.graph
        replica = Episode(graph, episode.goal, episode.budget, stop_at_goal=episode.stop_at_goal)
        for index in range(len(episode.trace) + 1):
            observation = replica.observation()
            if index == 0:
                observation = f'Start {graph.start}, fork {graph.fork}. ' + observation
            messages.append(dict(role='user', content=observation))
            if index < len(episode.trace):
                action = episode.trace[index]['action']
                messages.append(dict(role='assistant', content=action))
                replica.step(action)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    def logits(self, prompts, full=False):
        batch = self.tokenizer(prompts, add_special_tokens=False, padding=True,
                               return_tensors='pt').to('cuda')
        mask = batch['attention_mask']
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = self.model.model(**batch, position_ids=positions,
                                      use_cache=False).last_hidden_state[:, -1]
            head = self.model.get_output_embeddings()
            logits = head(hidden) if full else F.linear(hidden, head.weight[self.codes])
        return logits.float()


def task(seed, *, depth=3, budget=14, stop_at_goal=True):
    graph = Graph(seed, depth=depth)
    return Episode(graph, random.Random(seed ^ 0x5ACDA).choice(graph.leaves), budget,
                   stop_at_goal=stop_at_goal)


def target_trace(policy, episode, targets):
    examples = []
    for target in targets:
        code = episode.toward(target)
        examples.append((policy.prompt(episode), ACTIONS.index(code)))
        episode.step(code)
    return examples


def demonstrations(policy, seed):
    episode = task(seed)
    wrong, = [path for path in episode.graph.paths if path[-1] != episode.goal]
    right, = [path for path in episode.graph.paths if path[-1] == episode.goal]
    direct = target_trace(policy, task(seed), right[1:])
    retreat = target_trace(policy, episode, wrong[1:] + wrong[-2:0:-1] + right[2:])
    stopped, _ = dead_end(seed)
    return direct + retreat + [(policy.prompt(stopped), ACTIONS.index(STOP))]


def rollout(policy, episodes, forced_return=False, *, uniforms=None, temperature=1.0):
    actions = [[] for _ in episodes]
    outcomes = [''] * len(episodes)
    for step in range(max(episode.budget for episode in episodes)):
        active = [i for i, episode in enumerate(episodes) if not episode.done and not outcomes[i]]
        if not active:
            break
        prompts = [policy.prompt(episodes[i]) for i in active]
        with torch.no_grad():
            if uniforms is None:
                log_probs = (policy.logits(prompts) / temperature).log_softmax(dim=-1)
                chosen = torch.multinomial(log_probs.exp(), 1)
            else:
                # Evaluate shared prefixes once. The uniform draw is indexed by
                # episode and step so early exits leave other draws in place.
                unique = {prompt: index for index, prompt in enumerate(dict.fromkeys(prompts))}
                log_probs = (policy.logits(list(unique)) / temperature).log_softmax(dim=-1)
                log_probs = log_probs[[unique[prompt] for prompt in prompts]]
                cdf = log_probs.exp().cumsum(dim=-1)
                cdf[:, -1] = 1.
                chosen = (uniforms[active, step, None] >= cdf).sum(dim=-1, keepdim=True)
            old = log_probs.gather(1, chosen).flatten().tolist()
        for i, prompt, choice, log_prob in zip(active, prompts, chosen.flatten().tolist(), old):
            episode = episodes[i]
            actions[i].append((prompt, choice, log_prob))
            episode.step(ACTIONS[choice])
            direction = episode.trace[-1]['direction']
            if forced_return:
                if episode.node == episode.graph.fork:
                    outcomes[i] = 'returned'
                elif direction != 'backward':
                    outcomes[i] = 'stop' if direction == 'stop' else 'incorrect'
    return actions, [outcome or 'budget' for outcome in outcomes]


def dead_end(seed, *, depth=3, budget=14):
    episode = task(seed, depth=depth, budget=budget)
    wrong, = [path for path in episode.graph.paths if path[-1] != episode.goal]
    for target in wrong[1:]:
        episode.step(episode.toward(target))
    return episode, wrong[-2:0:-1]


@torch.no_grad()
def score_actions(policy, prompts):
    logits = policy.logits(prompts, full=True)
    return logits.log_softmax(-1)[:, policy.codes], logits[:, policy.codes].log_softmax(-1)


def score(policy, examples):
    prompts, decisions = zip(*examples)
    full, conditional = score_actions(policy, prompts)
    rows = torch.arange(len(prompts), device='cuda')
    return (full[rows, list(decisions)].mean().item(),
            conditional[rows, list(decisions)].mean().item())


@torch.no_grad()
def evaluate(policy, seeds):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(1731)
        return evaluate_suite(policy, seeds)


def evaluate_suite(policy, seeds):
    first, continuation, forced = [], [], []
    for seed in seeds:
        episode, targets = dead_end(seed)
        trace = target_trace(policy, episode, targets)
        first.extend(trace[:1])
        continuation.extend(trace[1:])
        episode, targets = dead_end(seed)
        episode.step(episode.toward(targets[0]))
        forced.append(episode)
    first_ll, first_conditional = score(policy, first)
    continuation_ll, continuation_conditional = score(policy, continuation)
    _, outcomes = rollout(policy, forced, forced_return=True)
    free = [task(seed) for seed in seeds]
    rollout(policy, free)
    free_records = [episode.record() for episode in free]
    valid = 1 - sum(record['invalid_attempts'] for record in free_records) / sum(
        len(record['actions']) for record in free_records)
    return dict(free_valid_action_rate=valid, first_logp=first_ll, continuation_logp=continuation_ll,
                first_alphabet_logp=first_conditional,
                continuation_alphabet_logp=continuation_conditional,
                forced_return={name: outcomes.count(name) / len(outcomes)
                               for name in ('returned', 'stop', 'incorrect', 'budget')},
                free_backward=sum(episode.backward for episode in free) / len(free),
                free_success=sum(episode.success for episode in free) / len(free))


def group_metrics(episodes, retained, status):
    records = [episode.record() for episode in episodes]
    attempts = sum(len(record['actions']) for record in records)
    invalid = sum(record['invalid_attempts'] for record in records)
    return dict(valid_action_rate=1 - invalid / attempts,
                success_rate=sum(record['success'] for record in records) / len(records),
                backward_rate=sum(record['backward'] for record in records) / len(records),
                discard_rate=1 - len(retained) / len(episodes), retained=len(retained),
                contributing=len(retained) if status == 'active' else 0, status=status)


def accumulate_update_gradients(policy, actions, retained, weights, batch_size, temperature,
                                normalizer):
    examples = [(prompt, choice, old, weight / (normalizer * len(actions[index])))
                for index, weight in zip(retained, weights, strict=True)
                for prompt, choice, old in actions[index]]
    total = 0.
    for start in range(0, len(examples), batch_size):
        prompts, decisions, old, weights = zip(*examples[start:start + batch_size])
        log_probs = (policy.logits(prompts) / temperature).log_softmax(dim=-1)
        log_probs = log_probs[range(len(prompts)), list(decisions)]
        ratio = (log_probs - log_probs.new_tensor(old)).exp()
        weight = log_probs.new_tensor(weights)
        loss = -torch.minimum(ratio * weight, ratio.clamp(.8, 1.2) * weight).sum()
        loss.backward()
        total += loss.item()
    return total


def update(policy, optimizer, actions, retained, weights, batch_size, *, temperature=1.0,
           normalizer=None):
    count = len(retained) if normalizer is None else normalizer
    optimizer.zero_grad(set_to_none=True)
    total = accumulate_update_gradients(policy, actions, retained, weights, batch_size,
                                        temperature, count)
    norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=total, grad_norm=norm.item())


def fit_format(policy, seed, steps, batch_size, *, make_examples=demonstrations, graph_count=48,
               stop_after_step=None):
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=FORMAT_LR, fused=True)
    examples = [example for index in range(graph_count)
                for example in make_examples(policy, 1_000_000 + 100 * seed + index)]
    rng = random.Random(seed)
    for step in range(1, steps + 1):
        prompts, actions = zip(*rng.sample(examples, batch_size))
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(policy.logits(prompts, full=True), policy.codes[list(actions)])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if stop_after_step is not None and stop_after_step(step):
            return


def save(policy, path, archive=None):
    if archive is None:
        policy.model.save_pretrained(path)
        policy.tokenizer.save_pretrained(path)
        return
    checkpoint = archive.absolute()
    if checkpoint.exists() or checkpoint.is_symlink():
        raise FileExistsError(checkpoint)
    staging = checkpoint.with_name(f'.{checkpoint.name}.partial')
    staging.mkdir(parents=True)
    save(policy, staging)
    staging.rename(checkpoint)
    path.symlink_to(checkpoint, target_is_directory=True)


def run(args):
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


if __name__ == '__main__':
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
    args = parser.parse_args()
    if min(args.groups, args.batch_size, args.sft_steps) < 1 or args.rollouts < 2:
        parser.error('positive groups, batch size and SFT steps, and at least two rollouts required')
    if not 0 < args.temperature < float('inf'):
        parser.error('--temperature must be positive and finite')
    run(args)
