"""A faster policy.update with the same gradient: one forward pass per rollout instead of one per move.

policy.update scores every (prompt, letter) pair of a rollout as a separate sequence. The prompt of
move t is a prefix of the prompt of the last move, and the model is causal with position ids that
start at the first real token, so the hidden state at the end of prompt t inside the last prompt is
the hidden state policy.logits computes for prompt t alone. fast_update therefore runs each retained
rollout once, reads the action logits at the end of every prefix, and applies the same loss
(policy.accumulate_update_gradients): temperature-scaled log-probability over the seven action
tokens, clipped ratio against the sampling log-probability, weight / (normalizer * moves in rollout).

Rollouts whose prompts are not token-prefixes of their last prompt fall back to the reference path.

python -m backtracking.fast check --checkpoint C [--tree] [--groups 3]   # GPU: compares gradients
"""
import argparse
from pathlib import Path


def prefix_lengths(policy, prompts):
    """Token ids of the last prompt and the token length of every prompt, or None if not prefixes."""
    encoded = policy.tokenizer(list(prompts), add_special_tokens=False)['input_ids']
    last = encoded[-1]
    if any(ids != last[:len(ids)] for ids in encoded):
        return None
    return last, [len(ids) for ids in encoded]


def chunks(items, budget):
    """Greedy chunks of (tokens, ...) rows whose padded size stays within `budget` tokens."""
    out, current, longest = [], [], 0
    for item in sorted(items, key=lambda item: len(item[0])):
        longest = max(longest, len(item[0]))
        if current and longest * (len(current) + 1) > budget:
            out.append(current)
            current, longest = [], len(item[0])
        current.append(item)
    if current:
        out.append(current)
    return out


def accumulate(policy, actions, retained, weights, temperature, normalizer, token_budget, batch_size,
               step_weights=None):
    """Gradients of policy.accumulate_update_gradients, accumulated into .grad; returns the loss.

    `step_weights` (rollout index -> one multiplier per move) scales single moves of a rollout; with
    0/1 values it removes moves from the update and leaves every other term exactly as it was."""
    import torch
    import torch.nn.functional as F

    from backtracking.policy import accumulate_update_gradients

    rows, slow, slow_weights = [], [], []
    for index, weight in zip(retained, weights, strict=True):
        moves = actions[index]
        if not moves:
            continue
        found = prefix_lengths(policy, [prompt for prompt, _, _ in moves])
        if found is None:
            slow.append(index)
            slow_weights.append(weight)
            continue
        tokens, lengths = found
        scale = weight / (normalizer * len(moves))
        multipliers = [1.] * len(moves) if step_weights is None else step_weights[index]
        assert len(multipliers) == len(moves)
        rows.append((tokens, lengths, [choice for _, choice, _ in moves], [old for _, _, old in moves],
                     [scale * m for m in multipliers]))
    total = 0.
    pad = policy.tokenizer.pad_token_id
    head = policy.model.get_output_embeddings()
    for chunk in chunks(rows, token_budget):
        width = max(len(tokens) for tokens, *_ in chunk)
        ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        where, choices, old, weight = [], [], [], []
        for row, (tokens, lengths, decided, sampled, scale) in enumerate(chunk):
            offset = width - len(tokens)  # left padding, as policy.logits
            ids[row, offset:] = torch.tensor(tokens)
            mask[row, offset:] = 1
            where += [(row, offset + length - 1) for length in lengths]
            choices += decided
            old += sampled
            weight += scale
        ids, mask = ids.cuda(), mask.cuda()
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = policy.model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                        use_cache=False).last_hidden_state
            picked = hidden[[r for r, _ in where], [c for _, c in where]]
            logits = F.linear(picked, head.weight[policy.codes])
        log_probs = (logits.float() / temperature).log_softmax(dim=-1)
        log_probs = log_probs[range(len(choices)), choices]
        ratio = (log_probs - log_probs.new_tensor(old)).exp()
        scale = log_probs.new_tensor(weight)
        loss = -torch.minimum(ratio * scale, ratio.clamp(.8, 1.2) * scale).sum()
        loss.backward()
        total += loss.item()
    if slow:
        assert step_weights is None, 'step weights need the one-pass path'
        # accumulate_update_gradients divides each weight by normalizer * moves, as above.
        total += accumulate_update_gradients(policy, actions, slow, slow_weights, batch_size,
                                             temperature, normalizer)
    return total, len(slow)


def fast_update(policy, optimizer, actions, retained, weights, batch_size, *, temperature=1.0,
                normalizer=None, token_budget=3000, step_weights=None):
    """Drop-in for policy.update; also reports how many rollouts took the reference path."""
    import torch

    count = len(retained) if normalizer is None else normalizer
    optimizer.zero_grad(set_to_none=True)
    total, slow = accumulate(policy, actions, retained, weights, temperature, count, token_budget,
                             batch_size, step_weights)
    norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=total, grad_norm=norm.item(), reference_rollouts=slow)


def check(args):
    """On real sampled groups, compare the fast gradient with policy.accumulate_update_gradients."""
    import time

    import torch

    from backtracking.env import advantages, task
    from backtracking.policy import accumulate_update_gradients, Policy, rollout

    if args.tree:
        from backtracking import tree
        from backtracking.tree_start import TreePolicy
        policy = TreePolicy(args.checkpoint, 'neutral')
    else:
        policy = Policy(args.checkpoint)
    torch.manual_seed(0)

    def flat():
        return torch.cat([p.grad.flatten().cpu() for p in policy.model.parameters() if p.grad is not None]).double()

    worst = 0.
    for group in range(args.groups):
        if args.tree:
            episodes = [tree.task(900 + group, k=2, depth=1 + group // 2 % 2) for _ in range(args.rollouts)]
        else:
            episodes = [task(900 + group) for _ in range(args.rollouts)]
        actions, _ = rollout(policy, episodes, temperature=1.7)
        retained, weights, status = advantages(episodes, group % 2 == 1 and not args.tree)
        if status != 'active':
            print(f'group {group}: {status}, skipped')
            continue
        policy.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        started = time.monotonic()
        reference_loss = accumulate_update_gradients(policy, actions, retained, weights, args.batch_size,
                                                     1.7, len(retained))
        torch.cuda.synchronize()
        reference_seconds = time.monotonic() - started
        reference = flat()
        policy.model.zero_grad(set_to_none=True)
        again_loss = accumulate_update_gradients(policy, actions, retained, weights, max(args.batch_size // 2, 1),
                                                 1.7, len(retained))
        again = flat()
        policy.model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        fast_loss, slow = accumulate(policy, actions, retained, weights, 1.7, len(retained),
                                     args.token_budget, args.batch_size)
        torch.cuda.synchronize()
        fast_seconds = time.monotonic() - started
        fast = flat()
        cosine = torch.dot(reference, fast) / (reference.norm() * fast.norm())
        noise = torch.dot(reference, again) / (reference.norm() * again.norm())
        relative = (reference - fast).norm() / reference.norm()
        noise_relative = (reference - again).norm() / reference.norm()
        worst = min(worst, (cosine - noise).item())
        print(f'group {group}: moves {sum(len(actions[i]) for i in retained)} retained {len(retained)} '
              f'loss {reference_loss:.6f} / {fast_loss:.6f}; cosine {cosine:.6f} relative diff {relative:.4f} '
              f'(reference at another chunk size: cosine {noise:.6f} relative {noise_relative:.4f}, '
              f'loss {again_loss:.6f}); norm {reference.norm():.3f} / {fast.norm():.3f}; '
              f'{reference_seconds:.1f}s -> {fast_seconds:.1f}s; fallback rollouts {slow}; '
              f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
        assert slow == 0, 'prefix property failed'
    assert worst > -.002, worst  # the fast gradient is as close to the reference as the reference is to itself
    print('PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    checked = commands.add_parser('check')
    checked.add_argument('--checkpoint', type=Path, required=True)
    checked.add_argument('--tree', action='store_true')
    checked.add_argument('--groups', type=int, default=4)
    checked.add_argument('--rollouts', type=int, default=48)
    checked.add_argument('--batch-size', type=int, default=4)
    checked.add_argument('--token-budget', type=int, default=3000)
    check(parser.parse_args())
