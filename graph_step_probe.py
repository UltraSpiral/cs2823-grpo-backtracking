"""Compare an AdamW displacement with the exact-return gradient at the same step."""
from copy import deepcopy
from math import sqrt

import torch

from graph_confirm_eval import exact_target
from graph_followup import forced_trace
from graph_train import accumulate_update_gradients, update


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
