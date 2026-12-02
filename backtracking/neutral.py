"""The single-fork policy with a system prompt that says nothing about dead ends or backtracking.

policy.Policy tells the model to go back after DEAD and to try the other branch. NeutralPolicy is the
same model class, the same observations and the same menu; only the system text differs. It is the
text of the tree task: "Find the hidden goal leaf. Choose exactly one letter from the current menu.
G means STOP."

load(checkpoint, 'instructed' | 'neutral') returns the matching policy.
"""
SYSTEMS = ('instructed', 'neutral')
NEUTRAL = 'Find the hidden goal leaf. Choose exactly one letter from the current menu. G means STOP.'


def load(checkpoint, system='instructed'):
    from backtracking import policy as base

    assert system in SYSTEMS, system
    if system == 'instructed':
        return base.Policy(checkpoint)

    class NeutralPolicy(base.Policy):
        def prompt(self, episode):
            text = super().prompt(episode)
            assert text.count(base.SYSTEM) == 1
            return text.replace(base.SYSTEM, NEUTRAL)

    return NeutralPolicy(checkpoint)
