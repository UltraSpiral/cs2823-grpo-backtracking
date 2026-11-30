"""Deterministic checks for the simulator, masking, and tabular control."""
import math
from collections import defaultdict
from dataclasses import dataclass

from graph_env import ACTIONS, STOP, Episode, Graph, advantages, select_update_terms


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


if __name__ == '__main__':
    check()
