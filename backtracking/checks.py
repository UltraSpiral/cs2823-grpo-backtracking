"""Deterministic CPU checks of the simulator, masking, tabular control, and optimizer update.

python -m backtracking.checks [env|optimizer]   (both when no argument is given)
"""
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from math import log
from types import SimpleNamespace

from backtracking.env import ACTIONS, advantages, Episode, Graph, select_update_terms, STOP

torch = accumulate_update_gradients = update = None  # loaded by the optimizer command only


def travel(episode, targets):
    for target in targets:
        episode.step(episode.toward(target))


def tabular_control(episodes, return_start):
    logits = defaultdict(lambda: [0.] * len(ACTIONS))

    def probabilities(state):
        weights = [math.exp(value) for value in logits[state]]
        return [value / sum(weights) for value in weights]

    def decisions(episode):
        replica = Episode(episode.graph, episode.goal, episode.budget)
        for move in episode.trace:
            state = (episode.graph.seed, replica.observation(), replica.backward)
            action = ACTIONS.index(move['action'])
            yield state, action
            replica.step(move['action'])

    retained, weights, status = advantages(episodes, masked=True)
    assert status == 'active'
    retained_states = {state for index in retained for state, _ in decisions(episodes[index])}
    return_states = [state for state, _ in decisions(return_start) if state[-1]]
    assert return_states and not retained_states.intersection(return_states)
    assert any(state in retained_states for state, _ in decisions(return_start)
               if state[1].split(', ')[1] == 'DEAD' and not state[-1])
    before = [probabilities(state) for state in return_states]
    gradient = defaultdict(lambda: [0.] * len(ACTIONS))
    for index, weight in zip(retained, weights):
        episode_states = list(decisions(episodes[index]))
        for state, action in episode_states:
            for i, probability in enumerate(probabilities(state)):
                gradient[state][i] += weight * (int(action == i) - probability) / len(episode_states)
    for state, values in gradient.items():
        logits[state] = [value + .1 * change for value, change in zip(logits[state], values)]
    assert any(probabilities(state) != [1 / len(ACTIONS)] * len(ACTIONS)
               for state in retained_states)
    assert before == [probabilities(state) for state in return_states]


def check():
    graph = Graph(51)
    assert graph.edges == Graph(51).edges
    wrong, right = graph.paths
    hidden = Episode(graph, right[-1])
    swapped = Episode(graph, wrong[-1])
    for target in wrong[1:]:
        assert hidden.observation() == swapped.observation()
        travel(hidden, [target])
        travel(swapped, [target])
    assert 'DEAD' in hidden.observation() and 'GOAL' in swapped.observation()
    direct = Episode(graph, right[-1])
    travel(direct, right[1:])
    assert direct.success and direct.done and math.isclose(direct.reward, .96)
    stop = Episode(graph, right[-1])
    travel(stop, wrong[1:])
    stop.step(STOP)
    assert stop.done and not stop.backward and math.isclose(stop.reward, -.04)
    for target in wrong[-2:0:-1]:
        if hidden.backward:
            assert any(direction == 'forward' for _, direction, _ in hidden.options().values())
        travel(hidden, [target])
    assert hidden.backward and hidden.node == graph.fork and not hidden.done
    invalid = Episode(graph, right[-1], budget=1)
    invalid.step('F')
    assert invalid.done and invalid.record()['invalid_attempts'] == 1 and invalid.reward == 0
    assert advantages([hidden, stop], True)[2] == 'too_few'
    assert advantages([stop, stop], True)[2] == 'flat'
    assert advantages([hidden, direct, stop], False)[0] == [0, 1, 2]

    @dataclass
    class Outcome:
        reward: float
        backward: bool

    def terms(reward):
        retained, weights, status = advantages([direct, Outcome(reward, True), stop], True)
        ratios = [.8, 999., 1.3]
        loss = -sum(min(ratios[i] * weight, max(.8, min(1.2, ratios[i])) * weight)
                    for i, weight in zip(retained, weights)) / len(retained)
        return retained, weights, status, loss

    assert terms(-1.) == terms(10000.)
    episodes = [direct, hidden, stop]
    retained, weights, _ = advantages(episodes, True)
    success = select_update_terms(episodes, retained, weights, 'success')
    failure = select_update_terms(episodes, retained, weights, 'failure')
    assert dict(zip(*success)) | dict(zip(*failure)) == dict(zip(retained, weights))
    assert success[0] == [0] and math.isclose(success[1][0], 1.)
    assert failure[0] == [2] and math.isclose(failure[1][0], -1.)
    tabular_control([hidden, direct, stop], hidden)
    print('PASS transitions, goal hiding, alternate return actions, pre-statistics masking, '
          'discarded-reward loss invariance, tabular control')


def _env(argv):
    check()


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


def _optimizer(argv):
    global torch, accumulate_update_gradients, update
    import torch

    from backtracking.policy import accumulate_update_gradients, update
    torch.set_num_threads(1)
    check_on_policy()
    check_discarded_reward()
    check_tied_failures()


COMMANDS = {'env': _env, 'optimizer': _optimizer}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for command in argv[:1] or list(COMMANDS):
        if command not in COMMANDS:
            sys.exit(f'usage: python -m backtracking.checks [{"|".join(COMMANDS)}]')
        COMMANDS[command]([])


if __name__ == '__main__':
    main()
