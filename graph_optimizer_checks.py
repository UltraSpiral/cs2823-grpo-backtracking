"""Exercise the production GRPO gradient and AdamW update on a deterministic CPU policy."""
from math import log
from types import SimpleNamespace

import torch

from graph_env import ACTIONS, advantages
from graph_train import accumulate_update_gradients, update

TEMPERATURE = 1.7


class Policy:
    def __init__(self):
        self.model = torch.nn.Linear(3, len(ACTIONS), bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.model.weight.copy_(torch.linspace(-.3, .3, len(ACTIONS) * 3).reshape(-1, 3))
        self.features = torch.tensor([[1., 0., 2.], [0., 1., -1.], [.6, .2, -.5], [1., -2., .5]],
                                     dtype=torch.float64)

    def logits(self, prompts):
        return self.model(self.features[list(prompts)])


def episodes(discarded_reward):
    return [SimpleNamespace(success=success, backward=backward, reward=reward)
            for success, backward, reward in [(True, False, .96), (False, False, -.02),
                                              (False, True, discarded_reward), (False, False, 0.)]]


def rollout_actions(policy, on_policy=False):
    specs = [[(0, 2, 1.25), (1, 3, .98)], [(1, 3, .7)], [(2, 1, 1.1), (1, 0, 1.)],
             [(0, 0, 1.1), (2, 4, 1.05), (3, 5, 1.2)]]
    with torch.no_grad():
        log_probs = (policy.logits(range(4)) / TEMPERATURE).log_softmax(-1)
    return [[(prompt, action, float(log_probs[prompt, action]) - (0. if on_policy else log(ratio)))
             for prompt, action, ratio in trajectory] for trajectory in specs]


def check_on_policy():
    policy = Policy()
    actions = rollout_actions(policy, on_policy=True)
    retained, weights, status = advantages(episodes(-.08), masked=True)
    assert status == 'active'
    log_probs = (policy.logits(range(4)) / TEMPERATURE).log_softmax(-1)
    reference_loss = -sum(weight * torch.stack([log_probs[prompt, action]
                                              for prompt, action, _ in actions[index]]).mean()
                          for index, weight in zip(retained, weights, strict=True)) / len(retained)
    expected, = torch.autograd.grad(reference_loss, policy.model.parameters())
    for batch_size in (1, 2, 12):
        policy.model.zero_grad(set_to_none=True)
        accumulate_update_gradients(policy, actions, retained, weights, batch_size, TEMPERATURE,
                                    len(retained))
        torch.testing.assert_close(policy.model.weight.grad, expected, rtol=0, atol=1e-12)
    print('PASS on-policy gradient equals the trajectory-normalized likelihood gradient')


def optimizer_step(discarded_reward, masked):
    policy = Policy()
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=3e-6)
    retained, weights, status = advantages(episodes(discarded_reward), masked=masked)
    assert status == 'active'
    actions = rollout_actions(policy)
    report = update(policy, optimizer, actions, retained, weights, batch_size=2,
                    temperature=TEMPERATURE)
    weight = policy.model.weight
    return (retained, weights, report), (weight.grad, weight, *optimizer.state[weight].values())


def check_discarded_reward():
    baseline, base_state = optimizer_step(-.08, masked=True)
    perturbed, perturbed_state = optimizer_step(.12, masked=True)
    assert baseline == perturbed and baseline[0] == [0, 1, 3]
    for before, after in zip(base_state, perturbed_state, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    _, (standard_grad, standard_weight, *_) = optimizer_step(-.08, masked=False)
    _, (changed_grad, changed_weight, *_) = optimizer_step(.12, masked=False)
    assert not torch.equal(standard_grad, changed_grad)
    assert not torch.equal(standard_weight, changed_weight)
    print('PASS discarded reward cannot change masked loss, gradients, weights, or AdamW state')
    print('PASS the same reward perturbation changes the unmasked update')


def check_tied_failures():
    failures = episodes(-.08)[1:]
    retained, _, status = advantages(failures, masked=True)
    assert retained == [0, 2] and status == 'active'
    assert advantages(failures, masked=True, tie_failures=True) == (retained, [], 'flat')
    print('PASS tying rewards makes a retained all-failure group flat')


if __name__ == '__main__':
    torch.set_num_threads(1)
    check_on_policy()
    check_discarded_reward()
    check_tied_failures()
